use pokedr_agent::{
    NUM_PRIVATE_COMBOS, PDRDS_MAGIC, PDRSOB_MAGIC, ValueNetLeafEvaluator, WeightCodec,
    all_1326_combos, pdrsob_path_for,
};
use pokedr_core::{Board, Card, ComboWeight, LeafEvalContext, LeafValueEvaluator, Player};
use std::fs::File;
use std::io::{BufReader, Read};
use std::path::PathBuf;
use std::time::Instant;

struct ValSample {
    board: Board,
    can_donk: bool,
    pot: f32,
    eff_stack: f32,
    oop_range: Vec<f32>,
    ip_range: Vec<f32>,
    oop_cfv: Vec<f32>,
    ip_cfv: Vec<f32>,
    sob_gt: f32,
}

fn load_val_dataset(pdrds_path: &PathBuf) -> Result<Vec<ValSample>, String> {
    let mut f = BufReader::new(File::open(pdrds_path).map_err(|e| format!("open {}: {e}", pdrds_path.display()))?);
    let mut magic = [0u8; 8];
    f.read_exact(&mut magic).map_err(|e| format!("read magic: {e}"))?;
    if &magic != PDRDS_MAGIC {
        return Err(format!("unexpected pdrds magic {magic:?}"));
    }
    let mut b4 = [0u8; 4];
    let mut b8 = [0u8; 8];
    f.read_exact(&mut b4).map_err(|e| format!("read tag: {e}"))?;
    f.read_exact(&mut b8).map_err(|e| format!("read count: {e}"))?;
    let count = u64::from_le_bytes(b8) as usize;

    let sob_path = pdrsob_path_for(pdrds_path);
    let sob_vals: Vec<f32> = if sob_path.exists() {
        let mut sf = BufReader::new(File::open(&sob_path).map_err(|e| format!("open sob: {e}"))?);
        let mut sm = [0u8; 8];
        sf.read_exact(&mut sm).map_err(|e| format!("read sob magic: {e}"))?;
        if &sm != PDRSOB_MAGIC {
            return Err(format!("unexpected pdrsob magic {sm:?}"));
        }
        sf.read_exact(&mut b4).map_err(|e| format!("read sob tag: {e}"))?;
        sf.read_exact(&mut b8).map_err(|e| format!("read sob count: {e}"))?;
        let sc = u64::from_le_bytes(b8) as usize;
        if sc != count {
            return Err(format!("sob count {sc} != pdrds count {count}"));
        }
        let mut raw = vec![0u8; count * 4];
        sf.read_exact(&mut raw).map_err(|e| format!("read sob data: {e}"))?;
        raw.chunks_exact(4)
            .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect()
    } else {
        vec![f32::NAN; count]
    };

    let deck = Card::deck();
    let mut raw_f = vec![0u8; NUM_PRIVATE_COMBOS * 4];
    let read_vec = |f: &mut BufReader<File>, buf: &mut Vec<u8>| -> Result<Vec<f32>, String> {
        f.read_exact(buf).map_err(|e| format!("read vec: {e}"))?;
        Ok(buf
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect())
    };
    let mut out = Vec::with_capacity(count);
    for i in 0..count {
        let mut hdr = [0u8; 8];
        f.read_exact(&mut hdr).map_err(|e| format!("read hdr: {e}"))?;
        let blen = hdr[0] as usize;
        let cards: Vec<Card> = hdr[1..1 + blen].iter().map(|&idx| deck[idx as usize]).collect();
        let board = Board::new(cards)?;
        let can_donk = hdr[6] != 0;
        f.read_exact(&mut b4).map_err(|e| format!("read pot: {e}"))?;
        let pot = f32::from_le_bytes(b4);
        f.read_exact(&mut b4).map_err(|e| format!("read eff: {e}"))?;
        let eff_stack = f32::from_le_bytes(b4);
        let oop_range = read_vec(&mut f, &mut raw_f)?;
        let ip_range = read_vec(&mut f, &mut raw_f)?;
        let oop_cfv = read_vec(&mut f, &mut raw_f)?;
        let ip_cfv = read_vec(&mut f, &mut raw_f)?;
        out.push(ValSample {
            board,
            can_donk,
            pot,
            eff_stack,
            oop_range,
            ip_range,
            oop_cfv,
            ip_cfv,
            sob_gt: sob_vals[i],
        });
    }
    Ok(out)
}

#[derive(Default)]
struct StratumAcc {
    n: usize,
    v10_cmae_sum: f64,
    v11_cmae_sum: f64,
    v10_ev_err_sum: f64,
    v11_ev_err_sum: f64,
    sob_gt: Vec<f64>,
    sob_v11: Vec<f64>,
    sob_v10_fd: Vec<f64>,
}

fn pearson_r(x: &[f64], y: &[f64]) -> f64 {
    if x.len() < 2 {
        return f64::NAN;
    }
    let n = x.len() as f64;
    let mx = x.iter().sum::<f64>() / n;
    let my = y.iter().sum::<f64>() / n;
    let mut num = 0.0;
    let mut dx2 = 0.0;
    let mut dy2 = 0.0;
    for (&a, &b) in x.iter().zip(y) {
        let da = a - mx;
        let db = b - my;
        num += da * db;
        dx2 += da * da;
        dy2 += db * db;
    }
    num / (dx2.sqrt() * dy2.sqrt() + 1e-12)
}

fn sign_acc(x: &[f64], y: &[f64], min_abs: f64) -> (usize, usize) {
    let mut hit = 0usize;
    let mut tot = 0usize;
    for (&a, &b) in x.iter().zip(y) {
        if b.abs() >= min_abs {
            tot += 1;
            if (a >= 0.0 && b >= 0.0) || (a <= 0.0 && b <= 0.0) {
                hit += 1;
            }
        }
    }
    (hit, tot)
}

#[test]
#[ignore]
fn gate4b1_full_audit() {
    let root = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../..");
    let v10_path = std::env::var("GATE4B1_V10")
        .map(PathBuf::from)
        .unwrap_or_else(|_| root.join("work/models/flop_end_v12_champ_c48_r2_g53.pdrvn"));
    let v11_path = std::env::var("GATE4B1_V11")
        .map(PathBuf::from)
        .unwrap_or_else(|_| root.join("work/models/flop_end_v11_sobolev_c48_r2.pdrvn"));
    let val_path = std::env::var("GATE4B1_VAL")
        .map(PathBuf::from)
        .unwrap_or_else(|_| root.join("work/sobolev_flop/sob_val_400.pdrds"));

    println!("=== Gate 4B-1 Audit ===");
    println!("V10 baseline: {}", v10_path.display());
    println!("V11 candidate: {}", v11_path.display());
    println!("Val dataset:   {}", val_path.display());

    // 1. Model file size (FP32 <= 2.6 MiB, BF16 <= 1.4 MiB)
    let v10_bytes = std::fs::metadata(&v10_path).expect("v10 metadata").len();
    let v11_bytes = std::fs::metadata(&v11_path).expect("v11 metadata").len();
    let eval10 = ValueNetLeafEvaluator::load_file(&v10_path).expect("load v10");
    let eval11 = ValueNetLeafEvaluator::load_file(&v11_path).expect("load v11");

    let tmp_bf16 = root.join("work/sobolev_flop/_tmp_v11_bf16.pdrvnq");
    eval11
        .save_quantized_file(&tmp_bf16, WeightCodec::Bf16)
        .expect("save bf16");
    let v11_bf16_bytes = std::fs::metadata(&tmp_bf16).expect("bf16 metadata").len();
    let _ = std::fs::remove_file(&tmp_bf16);

    let v11_fp32_mib = v11_bytes as f64 / (1024.0 * 1024.0);
    let v11_bf16_mib = v11_bf16_bytes as f64 / (1024.0 * 1024.0);
    println!(
        "[1. Size] V10 FP32={:.3} MiB | V11 FP32={:.3} MiB (gate <= 2.60) | V11 BF16={:.3} MiB (gate <= 1.40)",
        v10_bytes as f64 / (1024.0 * 1024.0),
        v11_fp32_mib,
        v11_bf16_mib
    );

    let samples = load_val_dataset(&val_path).expect("load val dataset");
    let all = all_1326_combos();
    let mut strata: [StratumAcc; 4] = Default::default();
    let stratum_names = ["SPR [0.3, 1.5)", "SPR [1.5, 4.0)", "SPR [4.0,10.0)", "SPR [10.0, +inf)"];

    let mut max_s0_err = 0.0f64;
    let mut lat10_us = Vec::new();
    let mut lat11_us = Vec::new();

    for (si, s) in samples.iter().enumerate() {
        let mut oop_combos = Vec::new();
        let mut ip_combos = Vec::new();
        let mut oop_reach = Vec::new();
        let mut ip_reach = Vec::new();
        let mut oop_gt = Vec::new();
        let mut ip_gt = Vec::new();
        let mut oop_c = [0.0f64; 52];
        let mut ip_c = [0.0f64; 52];
        for (idx, &(c1, c2)) in all.iter().enumerate() {
            let wo = s.oop_range[idx];
            if wo > 0.0 {
                oop_combos.push(ComboWeight { first: c1, second: c2, weight: wo });
                oop_reach.push(wo);
                oop_gt.push(s.oop_cfv[idx]);
                oop_c[c1.index()] += wo as f64;
                oop_c[c2.index()] += wo as f64;
            }
            let wi = s.ip_range[idx];
            if wi > 0.0 {
                ip_combos.push(ComboWeight { first: c1, second: c2, weight: wi });
                ip_reach.push(wi);
                ip_gt.push(s.ip_cfv[idx]);
                ip_c[c1.index()] += wi as f64;
                ip_c[c2.index()] += wi as f64;
            }
        }
        let o_tot: f64 = oop_reach.iter().map(|&x| x as f64).sum();
        let i_tot: f64 = ip_reach.iter().map(|&x| x as f64).sum();
        let mut o_mass = Vec::with_capacity(oop_combos.len());
        let mut i_mass = Vec::with_capacity(ip_combos.len());
        let mut z_tot = 0.0f64;
        let mut gt_ev_o = 0.0f64;
        for (k, cw) in oop_combos.iter().enumerate() {
            let idx = pokedr_agent::combo_index_1326(cw.first, cw.second).unwrap();
            let mip = (i_tot - ip_c[cw.first.index()] - ip_c[cw.second.index()] + s.ip_range[idx] as f64).max(0.0);
            let w = (oop_reach[k] as f64) * mip;
            o_mass.push(w);
            z_tot += w;
            gt_ev_o += w * oop_gt[k] as f64;
        }
        for (k, cw) in ip_combos.iter().enumerate() {
            let idx = pokedr_agent::combo_index_1326(cw.first, cw.second).unwrap();
            let moop = (o_tot - oop_c[cw.first.index()] - oop_c[cw.second.index()] + s.oop_range[idx] as f64).max(0.0);
            i_mass.push((ip_reach[k] as f64) * moop);
        }
        if z_tot <= 1e-12 {
            continue;
        }
        gt_ev_o /= z_tot;

        let pot_u = (s.pot.round() as u32).max(100);
        let eff_u = (s.eff_stack.round() as u32).max(1);
        let spr = eff_u as f64 / pot_u as f64;

        let ctx = LeafEvalContext {
            board: &s.board,
            pot: pot_u,
            oop_total_commit: 0,
            ip_total_commit: 0,
            oop_stack: eff_u,
            ip_stack: eff_u,
            can_donk: s.can_donk,
            rake: pokedr_core::RakeConfig::NONE,
            update_player: Player::Oop,
            oop_combos: &oop_combos,
            ip_combos: &ip_combos,
            oop_reach: &oop_reach,
            ip_reach: &ip_reach,
        };

        let mut o10 = vec![0.0f32; oop_combos.len()];
        let mut i10 = vec![0.0f32; ip_combos.len()];
        let mut o11 = vec![0.0f32; oop_combos.len()];
        let mut i11 = vec![0.0f32; ip_combos.len()];

        // Warm exact-equity thread-local cache BEFORE timing so latency measures pure NN inference!
        eval10.evaluate_leaf_both(&ctx, &mut o10, &mut i10).expect("eval10");
        eval11.evaluate_leaf_both(&ctx, &mut o11, &mut i11).expect("eval11");

        if si >= 5 && si < 55 {
            let mut sum10 = 0.0f64;
            let mut sum11 = 0.0f64;
            for rep in 0..4 {
                if rep % 2 == 0 {
                    let t0 = Instant::now();
                    eval10.evaluate_leaf_both(&ctx, &mut o10, &mut i10).expect("eval10");
                    sum10 += t0.elapsed().as_secs_f64() * 1e6;
                    let t1 = Instant::now();
                    eval11.evaluate_leaf_both(&ctx, &mut o11, &mut i11).expect("eval11");
                    sum11 += t1.elapsed().as_secs_f64() * 1e6;
                } else {
                    let t1 = Instant::now();
                    eval11.evaluate_leaf_both(&ctx, &mut o11, &mut i11).expect("eval11");
                    sum11 += t1.elapsed().as_secs_f64() * 1e6;
                    let t0 = Instant::now();
                    eval10.evaluate_leaf_both(&ctx, &mut o10, &mut i10).expect("eval10");
                    sum10 += t0.elapsed().as_secs_f64() * 1e6;
                }
            }
            lat10_us.push(sum10 / 4.0);
            lat11_us.push(sum11 / 4.0);
        }

        // Check s = 0 exact boundary on first 20 samples
        if si < 20 {
            let ctx0 = LeafEvalContext { oop_stack: 0, ip_stack: 0, ..ctx };
            let (v0_o, v0_i, _, _, _) = eval11.evaluate_leaf_with_spr_deriv(&ctx0).expect("eval11 s0");
            max_s0_err = max_s0_err.max(((v0_o + v0_i) as f64 - 1.0).abs());
        }

        // Combo-weighted MAE (pot units)
        let eval_cmae = |po: &[f32], pi: &[f32]| -> (f64, f64) {
            let mut err_o = 0.0f64;
            let mut err_i = 0.0f64;
            let mut ev_o = 0.0f64;
            for k in 0..oop_combos.len() {
                let m = o_mass[k];
                if m > 0.0 {
                    let pred_pot = po[k] as f64 / (pot_u as f64 * (m / oop_reach[k] as f64));
                    err_o += m * (pred_pot - oop_gt[k] as f64).abs();
                    ev_o += m * pred_pot;
                }
            }
            for k in 0..ip_combos.len() {
                let m = i_mass[k];
                if m > 0.0 {
                    let pred_pot = pi[k] as f64 / (pot_u as f64 * (m / ip_reach[k] as f64));
                    err_i += m * (pred_pot - ip_gt[k] as f64).abs();
                }
            }
            (0.5 * (err_o + err_i) / z_tot, ev_o / z_tot)
        };
        let (cmae10, ev10) = eval_cmae(&o10, &i10);
        let (cmae11, ev11) = eval_cmae(&o11, &i11);

        let (_, _, dvo11_dw, _, _) = eval11.evaluate_leaf_with_spr_deriv(&ctx).expect("eval11 deriv");

        // Central FD for V10 baseline (to compare jagged SPR slope vs V11 analytical!)
        let dw = 0.02f64;
        let sp = ((1.0 + spr).ln() + dw).exp() - 1.0;
        let sm = (((1.0 + spr).ln() - dw).exp() - 1.0).max(0.0);
        let sp_u = ((pot_u as f64) * sp).round().max(1.0) as u32;
        let sm_u = ((pot_u as f64) * sm).round().max(1.0) as u32;
        let ctx_p = LeafEvalContext { oop_stack: sp_u, ip_stack: sp_u, ..ctx };
        let ctx_m = LeafEvalContext { oop_stack: sm_u, ip_stack: sm_u, ..ctx };
        let mut o10p = vec![0.0f32; oop_combos.len()];
        let mut i10p = vec![0.0f32; ip_combos.len()];
        let mut o10m = vec![0.0f32; oop_combos.len()];
        let mut i10m = vec![0.0f32; ip_combos.len()];
        eval10.evaluate_leaf_both(&ctx_p, &mut o10p, &mut i10p).expect("eval10p");
        eval10.evaluate_leaf_both(&ctx_m, &mut o10m, &mut i10m).expect("eval10m");
        let (_, ev10p) = eval_cmae(&o10p, &i10p);
        let (_, ev10m) = eval_cmae(&o10m, &i10m);
        let dvo10_fd = (ev10p - ev10m)
            / (((1.0 + sp_u as f64 / pot_u as f64).ln() - (1.0 + sm_u as f64 / pot_u as f64).ln()).max(1e-6));

        let b_idx = if spr < 1.5 {
            0
        } else if spr < 4.0 {
            1
        } else if spr < 10.0 {
            2
        } else {
            3
        };
        let acc = &mut strata[b_idx];
        acc.n += 1;
        acc.v10_cmae_sum += cmae10;
        acc.v11_cmae_sum += cmae11;
        acc.v10_ev_err_sum += (ev10 - gt_ev_o).abs();
        acc.v11_ev_err_sum += (ev11 - gt_ev_o).abs();
        if s.sob_gt.is_finite() {
            acc.sob_gt.push(s.sob_gt as f64);
            acc.sob_v11.push(dvo11_dw as f64);
            acc.sob_v10_fd.push(dvo10_fd);
        }
    }

    lat10_us.sort_by(|a, b| a.partial_cmp(b).unwrap());
    lat11_us.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let med10 = lat10_us[lat10_us.len() / 2];
    let med11 = lat11_us[lat11_us.len() / 2];
    println!(
        "[2. Latency] V10 med={:.1}us | V11 med={:.1}us | ratio={:.3}x (gate <= 1.10x)",
        med10, med11, med11 / med10.max(1.0)
    );
    println!("[3. s=0 Boundary] max |V_O + V_I - 1| = {:.3e} (gate < 1e-6)", max_s0_err);

    println!("\n[4. Stratified V_MAE & Sobolev dV_O/d[ln(1+s)] vs Exact 49-Turn GT]");
    println!(
        "{:<16} | {:>4} | {:>8} | {:>8} | {:>8} | {:>8} | {:>14} | {:>14}",
        "Stratum", "N", "V10_MAE", "V11_MAE", "V10_EV", "V11_EV", "V10_FD r/sgn", "V11_Sob r/sgn"
    );
    let mut all_gt = Vec::new();
    let mut all_v11 = Vec::new();
    let mut all_v10 = Vec::new();
    let (mut tot_n, mut tot_c10, mut tot_c11, mut tot_e10, mut tot_e11) = (0usize, 0.0, 0.0, 0.0, 0.0);
    for (name, acc) in stratum_names.iter().zip(&strata) {
        if acc.n == 0 {
            continue;
        }
        tot_n += acc.n;
        tot_c10 += acc.v10_cmae_sum;
        tot_c11 += acc.v11_cmae_sum;
        tot_e10 += acc.v10_ev_err_sum;
        tot_e11 += acc.v11_ev_err_sum;
        all_gt.extend_from_slice(&acc.sob_gt);
        all_v11.extend_from_slice(&acc.sob_v11);
        all_v10.extend_from_slice(&acc.sob_v10_fd);

        let r10 = pearson_r(&acc.sob_v10_fd, &acc.sob_gt);
        let (h10, t10) = sign_acc(&acc.sob_v10_fd, &acc.sob_gt, 0.0);
        let r11 = pearson_r(&acc.sob_v11, &acc.sob_gt);
        let (h11, t11) = sign_acc(&acc.sob_v11, &acc.sob_gt, 0.0);
        println!(
            "{:<16} | {:>4} | {:>8.5} | {:>8.5} | {:>8.5} | {:>8.5} | {:>6.3} / {:>5.1}% | {:>6.3} / {:>5.1}%",
            name,
            acc.n,
            acc.v10_cmae_sum / acc.n as f64,
            acc.v11_cmae_sum / acc.n as f64,
            acc.v10_ev_err_sum / acc.n as f64,
            acc.v11_ev_err_sum / acc.n as f64,
            r10,
            100.0 * h10 as f64 / t10.max(1) as f64,
            r11,
            100.0 * h11 as f64 / t11.max(1) as f64,
        );
    }
    let r10_all = pearson_r(&all_v10, &all_gt);
    let (h10_all, t10_all) = sign_acc(&all_v10, &all_gt, 0.0);
    let r11_all = pearson_r(&all_v11, &all_gt);
    let (h11_all, t11_all) = sign_acc(&all_v11, &all_gt, 0.0);
    let (h11_act, t11_act) = sign_acc(&all_v11, &all_gt, 0.002);
    let (h10_act, t10_act) = sign_acc(&all_v10, &all_gt, 0.002);
    let sob_mae11: f64 = all_v11.iter().zip(&all_gt).map(|(a, b)| (a - b).abs()).sum::<f64>() / all_gt.len().max(1) as f64;
    let sob_mae10: f64 = all_v10.iter().zip(&all_gt).map(|(a, b)| (a - b).abs()).sum::<f64>() / all_gt.len().max(1) as f64;
    println!(
        "{:<16} | {:>4} | {:>8.5} | {:>8.5} | {:>8.5} | {:>8.5} | {:>6.3} / {:>5.1}% | {:>6.3} / {:>5.1}%",
        "ALL",
        tot_n,
        tot_c10 / tot_n.max(1) as f64,
        tot_c11 / tot_n.max(1) as f64,
        tot_e10 / tot_n.max(1) as f64,
        tot_e11 / tot_n.max(1) as f64,
        r10_all,
        100.0 * h10_all as f64 / t10_all.max(1) as f64,
        r11_all,
        100.0 * h11_all as f64 / t11_all.max(1) as f64,
    );
    println!(
        "\n[5. Sobolev Summary] V10_FD: MAE={:.5} r={:.4} Sign(all)={:.1}% Sign(|dV|>=0.002)={:.1}% ({}/{})",
        sob_mae10, r10_all, 100.0 * h10_all as f64 / t10_all.max(1) as f64,
        100.0 * h10_act as f64 / t10_act.max(1) as f64, h10_act, t10_act
    );
    println!(
        "                    V11_Sob: MAE={:.5} r={:.4} Sign(all)={:.1}% Sign(|dV|>=0.002)={:.1}% ({}/{})",
        sob_mae11, r11_all, 100.0 * h11_all as f64 / t11_all.max(1) as f64,
        100.0 * h11_act as f64 / t11_act.max(1) as f64, h11_act, t11_act
    );
}
