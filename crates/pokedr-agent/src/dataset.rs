use crate::belief::{BeliefState, NUM_PRIVATE_COMBOS, all_1326_combos, combo_index_1326};
use crate::state::{HunlAction, HunlState, Seat};
use crate::subgame::{AgentMode, postflop_abstraction_for_spot};
use crate::value_net::ValueNetLeafEvaluator;
use pokedr_core::{
    Board, Card, ChanceExpansion, ComboWeight, DepthLimit, LeafValueEvaluator, NodeLocalCfrSolver,
    Player, RangeSpec, RealCfrAverageStrategy, RealCfrConfig, RealCfrVariant, Spot, Street,
    TreeBuilder, TreeTemplate,
};
use rayon::prelude::*;
use std::fs::File;
use std::io::{BufWriter, Write};
use std::path::Path;
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::Instant;

pub const PDRDS_MAGIC: &[u8; 8] = b"PDRDS001";

#[derive(Debug, Clone)]
pub struct DatasetSample {
    pub board_len: u8,
    pub board_cards: [u8; 5],
    pub pot: f32,
    pub eff_stack: f32,
    pub oop_range: Vec<f32>, // 1326, sum=1
    pub ip_range: Vec<f32>,  // 1326, sum=1
    pub oop_cfv: Vec<f32>,   // 1326, pot=1 normalized
    pub ip_cfv: Vec<f32>,    // 1326, pot=1 normalized
}

#[derive(Debug, Clone)]
pub struct DatasetGenConfig {
    /// `Street::River` generates 5-card river CFV data (for Turn->River Value Net).
    /// `Street::Turn` generates 4-card turn CFV data (for Flop->Turn Value Net).
    pub street: Street,
    pub num_samples: usize,
    pub iterations: u32,
    pub seed: u64,
    pub max_range_combos: Option<usize>,
    /// Optional Turn->River Value Net used as leaf evaluator when generating `Street::Turn` data.
    pub turn_leaf_evaluator: Option<Arc<dyn LeafValueEvaluator>>,
}

#[derive(Debug, Clone, Copy)]
struct FastRng(u64);

impl FastRng {
    fn new(seed: u64) -> Self {
        Self(seed.wrapping_add(0x9E37_79B9_7F4A_7C15))
    }

    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    fn next_f32(&mut self) -> f32 {
        ((self.next_u64() >> 40) as f32) / ((1u64 << 24) as f32)
    }

    fn sample_board(&mut self, n: usize) -> Board {
        let mut deck = Card::deck();
        for i in 0..n {
            let j = i + (self.next_u64() as usize % (deck.len() - i));
            deck.swap(i, j);
        }
        Board::new(deck[..n].to_vec()).unwrap()
    }
}

/// Sample a realistic + diversified pair of ranges (70% preflop-derived + random street filtering,
/// 30% randomized sparse Dirichlet-like range) along with log-uniform SPR.
fn sample_pbs(
    rng: &mut FastRng,
    board: &Board,
    max_combos: Option<usize>,
) -> (u32, u32, RangeSpec, RangeSpec) {
    // Log-uniform SPR in [0.35, 25.0]
    let log_spr = (0.35f32).ln() + rng.next_f32() * ((25.0f32).ln() - (0.35f32).ln());
    let spr = log_spr.exp();
    let pot = 1000u32;
    let eff_stack = ((pot as f32 * spr).round() as u32).clamp(200, 30_000);

    let mut belief = BeliefState::uniform();
    if rng.next_f32() < 0.70 {
        // Realistic preflop line: SRP (50%), 3-bet pot (30%), 4-bet pot (10%), Limp pot (10%)
        let u = rng.next_f32();
        let mut st = HunlState::new_slumbot_hand();
        let line: &[HunlAction] = if u < 0.50 {
            &[HunlAction::BetTo(250), HunlAction::Call]
        } else if u < 0.80 {
            &[
                HunlAction::BetTo(250),
                HunlAction::BetTo(1000),
                HunlAction::Call,
            ]
        } else if u < 0.90 {
            &[
                HunlAction::BetTo(250),
                HunlAction::BetTo(1000),
                HunlAction::BetTo(2500),
                HunlAction::Call,
            ]
        } else {
            &[HunlAction::Call, HunlAction::Check]
        };
        for &act in line {
            belief.update_preflop_action(&st, act);
            let _ = st.apply_action(act);
        }
        // Apply smooth multiplicative perturbation so postflop ranges cover wide belief variations.
        for seat in [Seat::Bb, Seat::Sb] {
            let sharp = 0.4 + rng.next_f32() * 2.2;
            let drop_prob = rng.next_f32() * 0.45;
            for w in belief.weights_mut(seat) {
                if *w > 0.0 {
                    if rng.next_f32() < drop_prob {
                        *w *= 0.05 + 0.15 * rng.next_f32();
                    } else {
                        *w *= rng.next_f32().max(1e-3).powf(sharp);
                    }
                }
            }
        }
    } else {
        // Pure diversified Dirichlet-like range over live combos
        for seat in [Seat::Bb, Seat::Sb] {
            let keep_rate = 0.08 + rng.next_f32() * 0.70;
            let power = 0.5 + rng.next_f32() * 2.5;
            for w in belief.weights_mut(seat) {
                if rng.next_f32() < keep_rate {
                    *w = rng.next_f32().max(1e-3).powf(power);
                } else {
                    *w = 0.0;
                }
            }
        }
    }
    belief.remove_board_conflicts(board);

    let oop = belief.to_range_spec(Seat::Bb, board, 0.01, max_combos, None);
    let ip = belief.to_range_spec(Seat::Sb, board, 0.01, max_combos, None);
    (pot, eff_stack, oop, ip)
}

fn solve_single_sample(cfg: &DatasetGenConfig, sample_idx: usize) -> Result<DatasetSample, String> {
    let mut rng = FastRng::new(
        cfg.seed
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(sample_idx as u64 + 1),
    );
    let board_len = match cfg.street {
        Street::Flop => 3,
        Street::Turn => 4,
        Street::River => 5,
    };
    let board = rng.sample_board(board_len);
    let (pot, eff_stack, oop_range, ip_range) = sample_pbs(&mut rng, &board, cfg.max_range_combos);
    let spr = eff_stack as f32 / pot.max(1) as f32;
    let abstraction = postflop_abstraction_for_spot(cfg.street, AgentMode::FastEval, spr);
    let depth_limit = match cfg.street {
        Street::River => DepthLimit::None,
        Street::Turn => {
            if cfg.turn_leaf_evaluator.is_some() {
                DepthLimit::AfterChance(Street::River)
            } else {
                DepthLimit::None
            }
        }
        Street::Flop => DepthLimit::AfterChance(Street::Turn),
    };
    let leaf_eval = match cfg.street {
        Street::Turn => cfg.turn_leaf_evaluator.clone(),
        _ => None,
    };

    let tree = TreeBuilder::new(TreeTemplate {
        action_abstraction: abstraction,
        chance_expansion: ChanceExpansion::Isomorphic,
    })
    .map_err(|e| format!("TreeBuilder::new failed: {e:?}"))?
    .build_with_depth_limit(
        Spot {
            board: board.clone(),
            pot,
            effective_stack: eff_stack,
            oop_range: oop_range.clone(),
            ip_range: ip_range.clone(),
            first_player: Player::Oop,
        },
        depth_limit,
    )
    .map_err(|e| format!("TreeBuilder::build_with_depth_limit failed: {e:?}"))?;

    let mut solver =
        NodeLocalCfrSolver::new_with_leaf_evaluator(tree, oop_range, ip_range, leaf_eval)?;
    let cfr_config = RealCfrConfig {
        iterations: cfg.iterations,
        variant: RealCfrVariant::DcfrPlus {
            alpha: 1.5,
            gamma: 2.0,
        },
        average_strategy: RealCfrAverageStrategy::ReachWeighted,
    };
    solver.run_with_progress(cfr_config, |_| {})?;

    let (oop_cfv_raw, ip_cfv_raw) = solver.root_cfv()?;
    let oop_combos = solver.oop_combos();
    let ip_combos = solver.ip_combos();
    let oop_sum: f32 = oop_combos.iter().map(|c| c.weight).sum();
    let ip_sum: f32 = ip_combos.iter().map(|c| c.weight).sum();
    if oop_sum <= 1e-9 || ip_sum <= 1e-9 {
        return Err("degenerate empty range in sample".to_string());
    }

    let mut oop_range_1326 = vec![0.0f32; NUM_PRIVATE_COMBOS];
    let mut ip_range_1326 = vec![0.0f32; NUM_PRIVATE_COMBOS];
    let mut oop_cfv_1326 = vec![0.0f32; NUM_PRIVATE_COMBOS];
    let mut ip_cfv_1326 = vec![0.0f32; NUM_PRIVATE_COMBOS];
    let mut oop_card_sum = [0.0f32; 52];
    let mut ip_card_sum = [0.0f32; 52];

    for cw in oop_combos {
        if let Some(idx) = combo_index_1326(cw.first, cw.second) {
            let v = cw.weight / oop_sum;
            oop_range_1326[idx] = v;
            oop_card_sum[cw.first.index()] += v;
            oop_card_sum[cw.second.index()] += v;
        }
    }
    for cw in ip_combos {
        if let Some(idx) = combo_index_1326(cw.first, cw.second) {
            let v = cw.weight / ip_sum;
            ip_range_1326[idx] = v;
            ip_card_sum[cw.first.index()] += v;
            ip_card_sum[cw.second.index()] += v;
        }
    }

    // Store conditional pot-fraction EV: CFV_root[h] / (pot * opp_non_blocked_reach[h]).
    // This factors out trivial blocker multiplication so the ValueNet predicts pure EV/pot.
    let pot_f = pot as f32;
    for (i, cw) in oop_combos.iter().enumerate() {
        if let Some(idx) = combo_index_1326(cw.first, cw.second) {
            let m_ip = (1.0 - ip_card_sum[cw.first.index()] - ip_card_sum[cw.second.index()]
                + ip_range_1326[idx])
                .max(0.0);
            let denom = pot_f * ip_sum * m_ip;
            if denom > 1e-9 {
                oop_cfv_1326[idx] = oop_cfv_raw[i] / denom;
            }
        }
    }
    for (j, cw) in ip_combos.iter().enumerate() {
        if let Some(idx) = combo_index_1326(cw.first, cw.second) {
            let m_oop = (1.0 - oop_card_sum[cw.first.index()] - oop_card_sum[cw.second.index()]
                + oop_range_1326[idx])
                .max(0.0);
            let denom = pot_f * oop_sum * m_oop;
            if denom > 1e-9 {
                ip_cfv_1326[idx] = ip_cfv_raw[j] / denom;
            }
        }
    }

    let mut board_cards = [255u8; 5];
    for (i, card) in board.cards().iter().enumerate() {
        board_cards[i] = card.index() as u8;
    }

    Ok(DatasetSample {
        board_len: board_len as u8,
        board_cards,
        pot: pot_f,
        eff_stack: eff_stack as f32,
        oop_range: oop_range_1326,
        ip_range: ip_range_1326,
        oop_cfv: oop_cfv_1326,
        ip_cfv: ip_cfv_1326,
    })
}

/// Generate `cfg.num_samples` exact CFV training samples in parallel across CPU threads
/// and write them to a flat `.pdrds` binary file ready for PyTorch `np.memmap` loading.
pub fn generate_cfv_dataset(
    cfg: &DatasetGenConfig,
    out_path: impl AsRef<Path>,
    log_interval: usize,
) -> Result<(usize, f64), String> {
    let started = Instant::now();
    if let Some(parent) = out_path.as_ref().parent() {
        if !parent.as_os_str().is_empty() {
            std::fs::create_dir_all(parent)
                .map_err(|e| format!("failed to create dir {}: {e}", parent.display()))?;
        }
    }

    let progress = AtomicUsize::new(0);
    let samples: Vec<DatasetSample> = (0..cfg.num_samples)
        .into_par_iter()
        .map(|idx| {
            let sample = solve_single_sample(cfg, idx)?;
            let done = progress.fetch_add(1, Ordering::Relaxed) + 1;
            if log_interval > 0 && (done % log_interval == 0 || done == cfg.num_samples) {
                let elapsed = started.elapsed().as_secs_f64();
                println!(
                    "dataset street={:?} samples={done}/{} rate={:.1}/s elapsed_s={:.1}",
                    cfg.street,
                    cfg.num_samples,
                    done as f64 / elapsed.max(1e-3),
                    elapsed
                );
            }
            Ok::<_, String>(sample)
        })
        .collect::<Result<Vec<_>, _>>()?;

    let file = File::create(out_path.as_ref())
        .map_err(|e| format!("failed to create {}: {e}", out_path.as_ref().display()))?;
    let mut w = BufWriter::new(file);
    w.write_all(PDRDS_MAGIC)
        .map_err(|e| format!("write error: {e}"))?;
    let street_tag: u32 = match cfg.street {
        Street::Flop => 3,
        Street::Turn => 4,
        Street::River => 5,
    };
    w.write_all(&street_tag.to_le_bytes())
        .map_err(|e| format!("write error: {e}"))?;
    w.write_all(&(samples.len() as u64).to_le_bytes())
        .map_err(|e| format!("write error: {e}"))?;

    let mut f32_buf = Vec::with_capacity(NUM_PRIVATE_COMBOS * 4);
    for s in &samples {
        let header = [
            s.board_len,
            s.board_cards[0],
            s.board_cards[1],
            s.board_cards[2],
            s.board_cards[3],
            s.board_cards[4],
            0u8,
            0u8,
        ];
        w.write_all(&header).map_err(|e| format!("write error: {e}"))?;
        w.write_all(&s.pot.to_le_bytes())
            .map_err(|e| format!("write error: {e}"))?;
        w.write_all(&s.eff_stack.to_le_bytes())
            .map_err(|e| format!("write error: {e}"))?;
        for slice in [&s.oop_range, &s.ip_range, &s.oop_cfv, &s.ip_cfv] {
            f32_buf.clear();
            for &v in slice {
                f32_buf.extend_from_slice(&v.to_le_bytes());
            }
            w.write_all(&f32_buf)
                .map_err(|e| format!("write error: {e}"))?;
        }
    }
    w.flush().map_err(|e| format!("flush error: {e}"))?;
    Ok((samples.len(), started.elapsed().as_secs_f64()))
}

/// Convenience helper for loading a `.pdrvn` as a `LeafValueEvaluator`.
pub fn load_leaf_evaluator(path: impl AsRef<Path>) -> Result<Arc<dyn LeafValueEvaluator>, String> {
    let eval = ValueNetLeafEvaluator::load_file(path)?;
    Ok(Arc::new(eval))
}

#[allow(dead_code)]
fn verify_combo_alignment(_combos: &[ComboWeight]) -> bool {
    let all = all_1326_combos();
    all.len() == NUM_PRIVATE_COMBOS
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn generates_exact_river_cfv_sample_that_is_zero_sum() {
        let cfg = DatasetGenConfig {
            street: Street::River,
            num_samples: 1,
            iterations: 96,
            seed: 123,
            max_range_combos: Some(120),
            turn_leaf_evaluator: None,
        };
        let sample = solve_single_sample(&cfg, 0).unwrap();
        assert_eq!(sample.board_len, 5);
        let oop_sum: f32 = sample.oop_range.iter().sum();
        let ip_sum: f32 = sample.ip_range.iter().sum();
        assert!((oop_sum - 1.0).abs() < 1e-4);
        assert!((ip_sum - 1.0).abs() < 1e-4);

        // Compute non-colliding pair mass M and verify E[oop_cfv] + E[ip_cfv] == M
        let all = all_1326_combos();
        let mut oop_card_sum = [0.0f32; 52];
        let mut ip_card_sum = [0.0f32; 52];
        for (idx, &(c1, c2)) in all.iter().enumerate() {
            let wo = sample.oop_range[idx];
            if wo > 0.0 {
                oop_card_sum[c1.index()] += wo;
                oop_card_sum[c2.index()] += wo;
            }
            let wi = sample.ip_range[idx];
            if wi > 0.0 {
                ip_card_sum[c1.index()] += wi;
                ip_card_sum[c2.index()] += wi;
            }
        }
        let mut pair_mass = 0.0f32;
        let mut ev_oop = 0.0f32;
        let mut ev_ip = 0.0f32;
        for (idx, &(c1, c2)) in all.iter().enumerate() {
            let rw = sample.oop_range[idx];
            if rw > 0.0 {
                let m_ip = (1.0 - ip_card_sum[c1.index()] - ip_card_sum[c2.index()]
                    + sample.ip_range[idx])
                    .max(0.0);
                pair_mass += rw * m_ip;
                ev_oop += rw * m_ip * sample.oop_cfv[idx];
            }
            let iw = sample.ip_range[idx];
            if iw > 0.0 {
                let m_oop = (1.0 - oop_card_sum[c1.index()] - oop_card_sum[c2.index()]
                    + sample.oop_range[idx])
                    .max(0.0);
                ev_ip += iw * m_oop * sample.ip_cfv[idx];
            }
        }
        assert!(
            (ev_oop + ev_ip - pair_mass).abs() < 0.02,
            "normalized river sample must be constant-sum: ev_oop={ev_oop} ev_ip={ev_ip} mass={pair_mass}"
        );
    }
}
