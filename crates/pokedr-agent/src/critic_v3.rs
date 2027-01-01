//! `PDRCR003` (`DeepSetsPlanCriticNet`): Permutation-Invariant DeepSets Candidate Tower +
//! Role-Aligned 16-Bin Equity/Volatility 1D-Conv State Tower Plan Critic `Q_theta(s, T_H)`.
//!
//! Permanently resolves `PDRCR002`'s multi-raise blindness (`c[13]` only seeing `hero_raises[0]`,
//! making 2-raise plans like `OOP-Q:NoDonk+XR(0.50,1.25)` structurally unselectable) by encoding
//! EVERY bet size through `BetSetEncoder(12 -> Dc -> Dc)` and EVERY raise size through
//! `RaiseSetEncoder(8 -> Dc -> Dc)` with exact permutation-invariant `[sum, max]` pooling,
//! while feeding a 16-bin `[hero_mass, vil_mass, hero_vol, vil_vol]` 1D-Conv profile into the
//! State Tower alongside all 122 canonicalized suit-invariant / pot-scale-invariant /
//! independently affine-utility-invariant features!

use crate::sizing_prior::CRITIC_V2_STATE_DIM;
use pokedr_core::{BetSizeSpec, HuUtilityCurve, Player, RaiseSizeSpec};
use std::io::{Read, Write};

pub const PDRCR3_MAGIC: &[u8; 8] = b"PDRCR003";
pub const PDRCRD3_MAGIC: &[u8; 8] = b"PDRCRD03";

pub const CRITIC_V3_PROFILE_BINS: usize = 16;
pub const CRITIC_V3_PROFILE_CH: usize = 4;
pub const CRITIC_V3_PROFILE_DIM: usize = CRITIC_V3_PROFILE_CH * CRITIC_V3_PROFILE_BINS; // 64
pub const CRITIC_V3_STATE_DIM: usize = CRITIC_V2_STATE_DIM + CRITIC_V3_PROFILE_DIM; // 186

pub const CRITIC_V3_MAX_BETS: usize = 4;
pub const CRITIC_V3_MAX_RAISES: usize = 4;
pub const CRITIC_V3_BET_ELEM_DIM: usize = 12;
pub const CRITIC_V3_RAISE_ELEM_DIM: usize = 8;
pub const CRITIC_V3_META_DIM: usize = 12;
/// Fixed flat f32 payload per candidate in `PDRCRD03` (excluding `ev, score`):
/// `n_bets(1) + bets(4*12=48) + n_raises(1) + raises(4*8=32) + meta(12) = 94` floats.
pub const CRITIC_V3_CAND_FLAT_DIM: usize =
    1 + CRITIC_V3_MAX_BETS * CRITIC_V3_BET_ELEM_DIM + 1 + CRITIC_V3_MAX_RAISES * CRITIC_V3_RAISE_ELEM_DIM + CRITIC_V3_META_DIM;

#[derive(Debug, Clone, Copy)]
pub struct CriticV3Candidate {
    pub n_bets: usize,
    pub bets: [[f32; CRITIC_V3_BET_ELEM_DIM]; CRITIC_V3_MAX_BETS],
    pub n_raises: usize,
    pub raises: [[f32; CRITIC_V3_RAISE_ELEM_DIM]; CRITIC_V3_MAX_RAISES],
    pub meta: [f32; CRITIC_V3_META_DIM],
}

impl CriticV3Candidate {
    pub fn to_flat_f32(&self) -> [f32; CRITIC_V3_CAND_FLAT_DIM] {
        let mut out = [0.0f32; CRITIC_V3_CAND_FLAT_DIM];
        let mut pos = 0usize;
        out[pos] = self.n_bets as f32;
        pos += 1;
        for b in 0..CRITIC_V3_MAX_BETS {
            out[pos..pos + CRITIC_V3_BET_ELEM_DIM].copy_from_slice(&self.bets[b]);
            pos += CRITIC_V3_BET_ELEM_DIM;
        }
        out[pos] = self.n_raises as f32;
        pos += 1;
        for r in 0..CRITIC_V3_MAX_RAISES {
            out[pos..pos + CRITIC_V3_RAISE_ELEM_DIM].copy_from_slice(&self.raises[r]);
            pos += CRITIC_V3_RAISE_ELEM_DIM;
        }
        out[pos..pos + CRITIC_V3_META_DIM].copy_from_slice(&self.meta);
        out
    }
}

/// Encode any Hero candidate action plan `(hero_bets, hero_raises, apply_on_donk)` into
/// permutation-invariant variable-length Bet & Raise element sets + 12-dim summary metadata.
/// Strictly independently affine-utility-invariant (`curve` primitives identically `0.0` in ChipEV).
#[allow(clippy::too_many_arguments)]
pub fn encode_critic_v3_candidate(
    hero_bets: &[BetSizeSpec],
    hero_raises: &[RaiseSizeSpec],
    apply_on_donk: bool,
    hero: Player,
    spr: f32,
    geo_xi: f32,
    kink_xi: f32,
    curve: &HuUtilityCurve,
) -> CriticV3Candidate {
    let s_f64 = (spr as f64).max(0.05);
    let h_oop = hero == Player::Oop;
    let v_oop = !h_oop;

    let mut bets = [[0.0f32; CRITIC_V3_BET_ELEM_DIM]; CRITIC_V3_MAX_BETS];
    let mut bet_xis: Vec<f32> = Vec::with_capacity(CRITIC_V3_MAX_BETS);
    let mut bet_fracs: Vec<f64> = Vec::with_capacity(CRITIC_V3_MAX_BETS);
    let mut reaches_ai = false;

    let n_bets = hero_bets.len().min(CRITIC_V3_MAX_BETS);
    for (idx, &b) in hero_bets.iter().take(n_bets).enumerate() {
        let (f_raw, is_ai_spec) = match b {
            BetSizeSpec::AllIn => (s_f64, true),
            BetSizeSpec::PotFraction(f) => ((f.clamp(0.08, 4.0) as f64).min(s_f64), false),
            BetSizeSpec::Geometric {
                max_pot_fraction, ..
            } => ((max_pot_fraction.min(spr).clamp(0.08, 4.0) as f64).min(s_f64), false),
        };
        let is_ai = is_ai_spec || f_raw >= s_f64 * 0.999;
        if is_ai {
            reaches_ai = true;
        }
        let xi = (1.0 + f_raw).ln().min(3.5) as f32;
        bet_xis.push(xi);
        bet_fracs.push(f_raw);

        let e = &mut bets[idx];
        e[0] = xi;
        e[1] = if is_ai { 1.0 } else { 0.0 };
        e[2] = (f_raw / s_f64).clamp(0.0, 1.0) as f32;
        e[3] = (xi - geo_xi).clamp(-2.5, 2.5);
        e[4] = (xi - geo_xi).abs().min(2.5);
        e[5] = if kink_xi > 0.01 {
            (xi - kink_xi).abs().min(2.5)
        } else {
            1.0
        };
        e[6] = (f_raw / (1.0 + 2.0 * f_raw)) as f32;
        if !curve.is_chipev {
            e[7] = curve.ell_bf_call(h_oop, f_raw) as f32;
            e[8] = curve.ell_bf_call(v_oop, f_raw) as f32;
            e[9] = curve.calling_risk_premium(v_oop, f_raw) as f32;
            e[10] = curve.c_tax(h_oop, f_raw) as f32;
            e[11] = curve.sigma_sat(h_oop, f_raw) as f32;
        }
    }

    let mut raises = [[0.0f32; CRITIC_V3_RAISE_ELEM_DIM]; CRITIC_V3_MAX_RAISES];
    let mut raise_xis: Vec<f32> = Vec::with_capacity(CRITIC_V3_MAX_RAISES);
    let n_raises = hero_raises.len().min(CRITIC_V3_MAX_RAISES);
    for (idx, &r) in hero_raises.iter().take(n_raises).enumerate() {
        let (fr_raw, is_ai_spec) = match r {
            RaiseSizeSpec::AllIn => (s_f64, true),
            RaiseSizeSpec::PotFraction(f) | RaiseSizeSpec::StreetPotFraction(f) => {
                ((f.clamp(0.25, 4.0) as f64).min(s_f64), false)
            }
            RaiseSizeSpec::PreviousBetMultiplier(m) => {
                (((m * 0.5).clamp(0.25, 4.0) as f64).min(s_f64), false)
            }
            RaiseSizeSpec::Geometric {
                max_pot_fraction, ..
            } => ((max_pot_fraction.min(spr).clamp(0.25, 4.0) as f64).min(s_f64), false),
        };
        let is_ai = is_ai_spec || fr_raw >= s_f64 * 0.999;
        if is_ai {
            reaches_ai = true;
        }
        let xi_r = (1.0 + fr_raw).ln().min(3.5) as f32;
        raise_xis.push(xi_r);

        let e = &mut raises[idx];
        e[0] = xi_r;
        e[1] = if is_ai { 1.0 } else { 0.0 };
        e[2] = (fr_raw / s_f64).clamp(0.0, 1.0) as f32;
        e[3] = (fr_raw / (1.0 + 2.0 * fr_raw)) as f32;
        if !curve.is_chipev {
            let fr_c = fr_raw.clamp(0.10_f64.min(s_f64), s_f64);
            e[4] = curve.ell_bf_call(h_oop, fr_c) as f32;
            e[5] = curve.ell_bf_call(v_oop, fr_c) as f32;
            e[6] = curve.calling_risk_premium(v_oop, fr_c) as f32;
            e[7] = curve.sigma_sat(h_oop, fr_c) as f32;
        }
    }

    let mut meta = [0.0f32; CRITIC_V3_META_DIM];
    meta[0] = (n_bets as f32) / 4.0;
    meta[1] = (n_raises as f32) / 4.0;
    meta[2] = if n_bets == 0 { 1.0 } else { 0.0 };
    meta[3] = if apply_on_donk { 1.0 } else { 0.0 };
    meta[4] = ((n_bets + n_raises) as f32) / 6.0;
    meta[5] = (4.0 + 3.0 * (n_bets as f32) + 2.0 * (n_raises as f32)) / 20.0;
    if bet_xis.len() >= 2 {
        let lo = bet_xis.iter().copied().fold(f32::INFINITY, f32::min);
        let hi = bet_xis.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        meta[6] = (hi - lo).max(0.0);
    }
    if raise_xis.len() >= 2 {
        let lo = raise_xis.iter().copied().fold(f32::INFINITY, f32::min);
        let hi = raise_xis.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        meta[7] = (hi - lo).max(0.0);
    }
    meta[8] = if reaches_ai { 1.0 } else { 0.0 };
    if !curve.is_chipev {
        if !bet_fracs.is_empty() {
            let mut peak_coercion = f64::NEG_INFINITY;
            for &f in &bet_fracs {
                let adv = curve.calling_risk_premium(v_oop, f) - curve.calling_risk_premium(h_oop, f);
                if adv > peak_coercion {
                    peak_coercion = adv;
                }
            }
            if peak_coercion.is_finite() {
                meta[9] = peak_coercion as f32;
            }
        }
        if reaches_ai {
            meta[10] = curve.delta_ko(h_oop) as f32;
            meta[11] = curve.delta_bust(h_oop) as f32;
        }
    }

    CriticV3Candidate {
        n_bets,
        bets,
        n_raises,
        raises,
        meta,
    }
}

#[inline(always)]
fn silu(x: f32) -> f32 {
    x / (1.0 + (-x.clamp(-60.0, 60.0)).exp())
}

#[inline(always)]
fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x.clamp(-60.0, 60.0)).exp())
}

fn read_u32_le<R: Read>(r: &mut R) -> Result<u32, String> {
    let mut b = [0u8; 4];
    r.read_exact(&mut b).map_err(|e| format!("read u32: {e}"))?;
    Ok(u32::from_le_bytes(b))
}

fn write_u32_le<W: Write>(w: &mut W, v: u32) -> Result<(), String> {
    w.write_all(&v.to_le_bytes())
        .map_err(|e| format!("write u32: {e}"))
}

fn read_f32_vec_le<R: Read>(r: &mut R, n: usize) -> Result<Vec<f32>, String> {
    let mut buf = vec![0u8; n * 4];
    r.read_exact(&mut buf)
        .map_err(|e| format!("read {n} f32s: {e}"))?;
    let mut out = Vec::with_capacity(n);
    for ch in buf.chunks_exact(4) {
        out.push(f32::from_le_bytes(ch.try_into().unwrap()));
    }
    Ok(out)
}

fn write_f32_slice_le<W: Write>(w: &mut W, vals: &[f32]) -> Result<(), String> {
    let mut buf = Vec::with_capacity(vals.len() * 4);
    for &v in vals {
        buf.extend_from_slice(&v.to_le_bytes());
    }
    w.write_all(&buf).map_err(|e| format!("write f32s: {e}"))
}

/// `PDRCR003` DeepSets + 16-Bin Profile Conv1d Plan Critic `Q_theta(s, T_H)`.
#[derive(Debug, Clone)]
pub struct DeepSetsPlanCriticModel {
    pub base_dim: usize,    // 122
    pub prof_ch: usize,     // 32 (Conv1d channels)
    pub h1: usize,          // 192
    pub h2: usize,          // 192
    pub embed_dim: usize,   // 96
    pub cand_h: usize,      // 64
    pub inter_h: usize,     // 96
    pub feat_mean: Vec<f32>,    // [base_dim]
    pub feat_inv_std: Vec<f32>, // [base_dim]
    // 16-bin 1D-Conv profile tower: Conv1d(4 -> prof_ch, k=3, pad=1) -> SiLU -> Conv1d(prof_ch -> prof_ch, k=3, pad=1) -> SiLU -> [mean, max] (2*prof_ch)
    pub prof_c1_w: Vec<f32>, // [prof_ch * 4 * 3]
    pub prof_c1_b: Vec<f32>, // [prof_ch]
    pub prof_c2_w: Vec<f32>, // [prof_ch * prof_ch * 3]
    pub prof_c2_b: Vec<f32>, // [prof_ch]
    // State MLP: (base_dim + 2*prof_ch) -> h1 -> h2 -> embed_dim
    pub s_fc1_w: Vec<f32>,
    pub s_fc1_b: Vec<f32>,
    pub s_fc2_w: Vec<f32>,
    pub s_fc2_b: Vec<f32>,
    pub s_fc3_w: Vec<f32>,
    pub s_fc3_b: Vec<f32>,
    pub vc_head_w: Vec<f32>,
    pub vc_head_b: f32,
    // DeepSets BetSetEncoder: 12 -> cand_h -> cand_h
    pub bet_fc1_w: Vec<f32>,
    pub bet_fc1_b: Vec<f32>,
    pub bet_fc2_w: Vec<f32>,
    pub bet_fc2_b: Vec<f32>,
    // DeepSets RaiseSetEncoder: 8 -> cand_h -> cand_h
    pub raise_fc1_w: Vec<f32>,
    pub raise_fc1_b: Vec<f32>,
    pub raise_fc2_w: Vec<f32>,
    pub raise_fc2_b: Vec<f32>,
    // Candidate fusion: (4 * cand_h + CRITIC_V3_META_DIM) -> cand_h -> embed_dim
    pub cf_fc1_w: Vec<f32>,
    pub cf_fc1_b: Vec<f32>,
    pub cf_fc2_w: Vec<f32>,
    pub cf_fc2_b: Vec<f32>,
    // Diff-Interaction Head: 2 * embed_dim -> inter_h -> 1
    pub i_fc1_w: Vec<f32>,
    pub i_fc1_b: Vec<f32>,
    pub i_out_w: Vec<f32>,
    pub i_out_b: f32,
}

impl DeepSetsPlanCriticModel {
    pub fn load_body<R: Read>(r: &mut R) -> Result<Self, String> {
        let base_dim = read_u32_le(r)? as usize;
        let prof_ch = read_u32_le(r)? as usize;
        let h1 = read_u32_le(r)? as usize;
        let h2 = read_u32_le(r)? as usize;
        let embed_dim = read_u32_le(r)? as usize;
        let cand_h = read_u32_le(r)? as usize;
        let inter_h = read_u32_le(r)? as usize;
        if base_dim != CRITIC_V2_STATE_DIM || prof_ch == 0 || embed_dim == 0 || cand_h == 0 {
            return Err(format!(
                "invalid PDRCR003 header base_dim={base_dim} prof_ch={prof_ch} embed_dim={embed_dim} cand_h={cand_h}"
            ));
        }
        let s_in = base_dim + 2 * prof_ch;
        let cf_in = 4 * cand_h + CRITIC_V3_META_DIM;

        let feat_mean = read_f32_vec_le(r, base_dim)?;
        let feat_inv_std = read_f32_vec_le(r, base_dim)?;

        let prof_c1_w = read_f32_vec_le(r, prof_ch * CRITIC_V3_PROFILE_CH * 3)?;
        let prof_c1_b = read_f32_vec_le(r, prof_ch)?;
        let prof_c2_w = read_f32_vec_le(r, prof_ch * prof_ch * 3)?;
        let prof_c2_b = read_f32_vec_le(r, prof_ch)?;

        let s_fc1_w = read_f32_vec_le(r, h1 * s_in)?;
        let s_fc1_b = read_f32_vec_le(r, h1)?;
        let s_fc2_w = read_f32_vec_le(r, h2 * h1)?;
        let s_fc2_b = read_f32_vec_le(r, h2)?;
        let s_fc3_w = read_f32_vec_le(r, embed_dim * h2)?;
        let s_fc3_b = read_f32_vec_le(r, embed_dim)?;
        let vc_head_w = read_f32_vec_le(r, embed_dim)?;
        let vc_head_b = read_f32_vec_le(r, 1)?[0];

        let bet_fc1_w = read_f32_vec_le(r, cand_h * CRITIC_V3_BET_ELEM_DIM)?;
        let bet_fc1_b = read_f32_vec_le(r, cand_h)?;
        let bet_fc2_w = read_f32_vec_le(r, cand_h * cand_h)?;
        let bet_fc2_b = read_f32_vec_le(r, cand_h)?;

        let raise_fc1_w = read_f32_vec_le(r, cand_h * CRITIC_V3_RAISE_ELEM_DIM)?;
        let raise_fc1_b = read_f32_vec_le(r, cand_h)?;
        let raise_fc2_w = read_f32_vec_le(r, cand_h * cand_h)?;
        let raise_fc2_b = read_f32_vec_le(r, cand_h)?;

        let cf_fc1_w = read_f32_vec_le(r, cand_h * cf_in)?;
        let cf_fc1_b = read_f32_vec_le(r, cand_h)?;
        let cf_fc2_w = read_f32_vec_le(r, embed_dim * cand_h)?;
        let cf_fc2_b = read_f32_vec_le(r, embed_dim)?;

        let i_fc1_w = read_f32_vec_le(r, inter_h * 2 * embed_dim)?;
        let i_fc1_b = read_f32_vec_le(r, inter_h)?;
        let i_out_w = read_f32_vec_le(r, inter_h)?;
        let i_out_b = read_f32_vec_le(r, 1)?[0];

        Ok(Self {
            base_dim,
            prof_ch,
            h1,
            h2,
            embed_dim,
            cand_h,
            inter_h,
            feat_mean,
            feat_inv_std,
            prof_c1_w,
            prof_c1_b,
            prof_c2_w,
            prof_c2_b,
            s_fc1_w,
            s_fc1_b,
            s_fc2_w,
            s_fc2_b,
            s_fc3_w,
            s_fc3_b,
            vc_head_w,
            vc_head_b,
            bet_fc1_w,
            bet_fc1_b,
            bet_fc2_w,
            bet_fc2_b,
            raise_fc1_w,
            raise_fc1_b,
            raise_fc2_w,
            raise_fc2_b,
            cf_fc1_w,
            cf_fc1_b,
            cf_fc2_w,
            cf_fc2_b,
            i_fc1_w,
            i_fc1_b,
            i_out_w,
            i_out_b,
        })
    }

    pub fn save_with_magic<W: Write>(&self, w: &mut W) -> Result<(), String> {
        w.write_all(PDRCR3_MAGIC)
            .map_err(|e| format!("write magic: {e}"))?;
        for v in [
            self.base_dim,
            self.prof_ch,
            self.h1,
            self.h2,
            self.embed_dim,
            self.cand_h,
            self.inter_h,
        ] {
            write_u32_le(w, v as u32)?;
        }
        write_f32_slice_le(w, &self.feat_mean)?;
        write_f32_slice_le(w, &self.feat_inv_std)?;
        write_f32_slice_le(w, &self.prof_c1_w)?;
        write_f32_slice_le(w, &self.prof_c1_b)?;
        write_f32_slice_le(w, &self.prof_c2_w)?;
        write_f32_slice_le(w, &self.prof_c2_b)?;
        write_f32_slice_le(w, &self.s_fc1_w)?;
        write_f32_slice_le(w, &self.s_fc1_b)?;
        write_f32_slice_le(w, &self.s_fc2_w)?;
        write_f32_slice_le(w, &self.s_fc2_b)?;
        write_f32_slice_le(w, &self.s_fc3_w)?;
        write_f32_slice_le(w, &self.s_fc3_b)?;
        write_f32_slice_le(w, &self.vc_head_w)?;
        write_f32_slice_le(w, &[self.vc_head_b])?;
        write_f32_slice_le(w, &self.bet_fc1_w)?;
        write_f32_slice_le(w, &self.bet_fc1_b)?;
        write_f32_slice_le(w, &self.bet_fc2_w)?;
        write_f32_slice_le(w, &self.bet_fc2_b)?;
        write_f32_slice_le(w, &self.raise_fc1_w)?;
        write_f32_slice_le(w, &self.raise_fc1_b)?;
        write_f32_slice_le(w, &self.raise_fc2_w)?;
        write_f32_slice_le(w, &self.raise_fc2_b)?;
        write_f32_slice_le(w, &self.cf_fc1_w)?;
        write_f32_slice_le(w, &self.cf_fc1_b)?;
        write_f32_slice_le(w, &self.cf_fc2_w)?;
        write_f32_slice_le(w, &self.cf_fc2_b)?;
        write_f32_slice_le(w, &self.i_fc1_w)?;
        write_f32_slice_le(w, &self.i_fc1_b)?;
        write_f32_slice_le(w, &self.i_out_w)?;
        write_f32_slice_le(w, &[self.i_out_b])?;
        Ok(())
    }

    /// Encode state (`base_feat[122]` + `profile[4 * 16]`) ONCE -> `(hs[embed_dim], p_vil_counter)`.
    pub fn encode_state(
        &self,
        base_feat: &[f32; CRITIC_V2_STATE_DIM],
        profile: &[f32; CRITIC_V3_PROFILE_DIM],
    ) -> (Vec<f32>, f32) {
        let pc = self.prof_ch;
        let bins = CRITIC_V3_PROFILE_BINS;

        // 1. Conv1d(4 -> pc, k=3, pad=1) -> SiLU
        let mut h_c1 = vec![0.0f32; pc * bins];
        for oc in 0..pc {
            let b_oc = self.prof_c1_b[oc];
            let w_oc = &self.prof_c1_w[oc * CRITIC_V3_PROFILE_CH * 3..(oc + 1) * CRITIC_V3_PROFILE_CH * 3];
            for pos in 0..bins {
                let mut acc = b_oc;
                for ic in 0..CRITIC_V3_PROFILE_CH {
                    let w_ic = &w_oc[ic * 3..(ic + 1) * 3];
                    let in_ch = &profile[ic * bins..(ic + 1) * bins];
                    if pos > 0 {
                        acc += w_ic[0] * in_ch[pos - 1];
                    }
                    acc += w_ic[1] * in_ch[pos];
                    if pos + 1 < bins {
                        acc += w_ic[2] * in_ch[pos + 1];
                    }
                }
                h_c1[oc * bins + pos] = silu(acc);
            }
        }
        // 2. Conv1d(pc -> pc, k=3, pad=1) -> SiLU -> [mean(pc), max(pc)]
        let mut prof_emb = vec![0.0f32; 2 * pc];
        let inv_b = 1.0 / (bins as f32);
        for oc in 0..pc {
            let b_oc = self.prof_c2_b[oc];
            let w_oc = &self.prof_c2_w[oc * pc * 3..(oc + 1) * pc * 3];
            let mut sum_v = 0.0f32;
            let mut max_v = f32::NEG_INFINITY;
            for pos in 0..bins {
                let mut acc = b_oc;
                for ic in 0..pc {
                    let w_ic = &w_oc[ic * 3..(ic + 1) * 3];
                    let in_ch = &h_c1[ic * bins..(ic + 1) * bins];
                    if pos > 0 {
                        acc += w_ic[0] * in_ch[pos - 1];
                    }
                    acc += w_ic[1] * in_ch[pos];
                    if pos + 1 < bins {
                        acc += w_ic[2] * in_ch[pos + 1];
                    }
                }
                let y = silu(acc);
                sum_v += y;
                if y > max_v {
                    max_v = y;
                }
            }
            prof_emb[oc] = sum_v * inv_b;
            prof_emb[pc + oc] = max_v;
        }

        // 3. Concat [standardized base_feat (122), prof_emb (2*pc)] -> MLP
        let s_in = self.base_dim + 2 * pc;
        let mut x = vec![0.0f32; s_in];
        for i in 0..self.base_dim {
            x[i] = ((base_feat[i] - self.feat_mean[i]) * self.feat_inv_std[i]).clamp(-8.0, 8.0);
        }
        x[self.base_dim..].copy_from_slice(&prof_emb);

        let mut z1 = vec![0.0f32; self.h1];
        for o in 0..self.h1 {
            let row = &self.s_fc1_w[o * s_in..(o + 1) * s_in];
            let mut acc = self.s_fc1_b[o];
            for i in 0..s_in {
                acc += row[i] * x[i];
            }
            z1[o] = silu(acc);
        }
        let mut z2 = vec![0.0f32; self.h2];
        for o in 0..self.h2 {
            let row = &self.s_fc2_w[o * self.h1..(o + 1) * self.h1];
            let mut acc = self.s_fc2_b[o];
            for i in 0..self.h1 {
                acc += row[i] * z1[i];
            }
            let h = silu(acc);
            z2[o] = if self.h2 == self.h1 { h + z1[o] } else { h };
        }
        let mut hs = vec![0.0f32; self.embed_dim];
        for o in 0..self.embed_dim {
            let row = &self.s_fc3_w[o * self.h2..(o + 1) * self.h2];
            let mut acc = self.s_fc3_b[o];
            for i in 0..self.h2 {
                acc += row[i] * z2[i];
            }
            hs[o] = silu(acc);
        }
        let mut vc_logit = self.vc_head_b;
        for j in 0..self.embed_dim {
            vc_logit += self.vc_head_w[j] * hs[j];
        }
        (hs, sigmoid(vc_logit))
    }

    /// Score one variable-length DeepSets candidate plan against pre-encoded state `hs`.
    pub fn score_candidate(&self, hs: &[f32], cand: &CriticV3Candidate) -> f32 {
        let ch = self.cand_h;
        let cf_in = 4 * ch + CRITIC_V3_META_DIM;
        let mut fused = vec![0.0f32; cf_in];

        // 1. BetSetEncoder: sum & max over active bet elements
        if cand.n_bets > 0 {
            let mut max_b = vec![f32::NEG_INFINITY; ch];
            let mut h1_tmp = vec![0.0f32; ch];
            for b in 0..cand.n_bets {
                let elem = &cand.bets[b];
                for o in 0..ch {
                    let row = &self.bet_fc1_w[o * CRITIC_V3_BET_ELEM_DIM..(o + 1) * CRITIC_V3_BET_ELEM_DIM];
                    let mut acc = self.bet_fc1_b[o];
                    for i in 0..CRITIC_V3_BET_ELEM_DIM {
                        acc += row[i] * elem[i];
                    }
                    h1_tmp[o] = silu(acc);
                }
                for o in 0..ch {
                    let row = &self.bet_fc2_w[o * ch..(o + 1) * ch];
                    let mut acc = self.bet_fc2_b[o];
                    for i in 0..ch {
                        acc += row[i] * h1_tmp[i];
                    }
                    let y = silu(acc);
                    fused[o] += y;
                    if y > max_b[o] {
                        max_b[o] = y;
                    }
                }
            }
            fused[ch..2 * ch].copy_from_slice(&max_b);
        }

        // 2. RaiseSetEncoder: sum & max over active raise elements
        if cand.n_raises > 0 {
            let mut max_r = vec![f32::NEG_INFINITY; ch];
            let mut h1_tmp = vec![0.0f32; ch];
            for r in 0..cand.n_raises {
                let elem = &cand.raises[r];
                for o in 0..ch {
                    let row = &self.raise_fc1_w[o * CRITIC_V3_RAISE_ELEM_DIM..(o + 1) * CRITIC_V3_RAISE_ELEM_DIM];
                    let mut acc = self.raise_fc1_b[o];
                    for i in 0..CRITIC_V3_RAISE_ELEM_DIM {
                        acc += row[i] * elem[i];
                    }
                    h1_tmp[o] = silu(acc);
                }
                for o in 0..ch {
                    let row = &self.raise_fc2_w[o * ch..(o + 1) * ch];
                    let mut acc = self.raise_fc2_b[o];
                    for i in 0..ch {
                        acc += row[i] * h1_tmp[i];
                    }
                    let y = silu(acc);
                    fused[2 * ch + o] += y;
                    if y > max_r[o] {
                        max_r[o] = y;
                    }
                }
            }
            fused[3 * ch..4 * ch].copy_from_slice(&max_r);
        }

        fused[4 * ch..].copy_from_slice(&cand.meta);

        // 3. Candidate fusion MLP -> hc[embed_dim]
        let mut cf1 = vec![0.0f32; ch];
        for o in 0..ch {
            let row = &self.cf_fc1_w[o * cf_in..(o + 1) * cf_in];
            let mut acc = self.cf_fc1_b[o];
            for i in 0..cf_in {
                acc += row[i] * fused[i];
            }
            cf1[o] = silu(acc);
        }
        let d = self.embed_dim;
        let mut hc = vec![0.0f32; d];
        for o in 0..d {
            let row = &self.cf_fc2_w[o * ch..(o + 1) * ch];
            let mut acc = self.cf_fc2_b[o];
            for i in 0..ch {
                acc += row[i] * cf1[i];
            }
            hc[o] = silu(acc);
        }

        // 4. Diff-interaction Head (ZERO unconditioned hc bypass!)
        let mut inter_in = vec![0.0f32; 2 * d];
        for j in 0..d {
            inter_in[j] = hs[j] * hc[j];
            inter_in[d + j] = hs[j] - hc[j];
        }
        let mut q = self.i_out_b;
        for o in 0..self.inter_h {
            let row = &self.i_fc1_w[o * (2 * d)..(o + 1) * (2 * d)];
            let mut acc = self.i_fc1_b[o];
            for j in 0..(2 * d) {
                acc += row[j] * inter_in[j];
            }
            q += self.i_out_w[o] * silu(acc);
        }
        q
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::sizing_prior::{AcmSizingPriorNet, extract_critic_v3_state_features};
    use pokedr_core::{Board, Card, ComboWeight, IcmConfig, PublicState, RakeConfig, RangeSpec, Street};
    use std::str::FromStr;

    fn make_test_model() -> DeepSetsPlanCriticModel {
        let base_dim = CRITIC_V2_STATE_DIM;
        let prof_ch = 32;
        let h1 = 192;
        let h2 = 192;
        let embed_dim = 96;
        let cand_h = 64;
        let inter_h = 96;
        let s_in = base_dim + 2 * prof_ch;
        let cf_in = 4 * cand_h + CRITIC_V3_META_DIM;
        let mut state = 0x1234_5678_9ABC_DEF0u64;
        let mut mk = |n: usize, scale: f32| -> Vec<f32> {
            (0..n)
                .map(|_| {
                    state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                    let u = ((state >> 40) as f32) / ((1u64 << 24) as f32);
                    (u * 2.0 - 1.0) * scale
                })
                .collect()
        };
        DeepSetsPlanCriticModel {
            base_dim,
            prof_ch,
            h1,
            h2,
            embed_dim,
            cand_h,
            inter_h,
            feat_mean: vec![0.0; base_dim],
            feat_inv_std: vec![1.0; base_dim],
            prof_c1_w: mk(prof_ch * CRITIC_V3_PROFILE_CH * 3, 0.15),
            prof_c1_b: mk(prof_ch, 0.05),
            prof_c2_w: mk(prof_ch * prof_ch * 3, 0.10),
            prof_c2_b: mk(prof_ch, 0.05),
            s_fc1_w: mk(h1 * s_in, 0.08),
            s_fc1_b: mk(h1, 0.02),
            s_fc2_w: mk(h2 * h1, 0.08),
            s_fc2_b: mk(h2, 0.02),
            s_fc3_w: mk(embed_dim * h2, 0.08),
            s_fc3_b: mk(embed_dim, 0.02),
            vc_head_w: mk(embed_dim, 0.08),
            vc_head_b: 0.05,
            bet_fc1_w: mk(cand_h * CRITIC_V3_BET_ELEM_DIM, 0.25),
            bet_fc1_b: mk(cand_h, 0.05),
            bet_fc2_w: mk(cand_h * cand_h, 0.20),
            bet_fc2_b: mk(cand_h, 0.05),
            raise_fc1_w: mk(cand_h * CRITIC_V3_RAISE_ELEM_DIM, 0.25),
            raise_fc1_b: mk(cand_h, 0.05),
            raise_fc2_w: mk(cand_h * cand_h, 0.20),
            raise_fc2_b: mk(cand_h, 0.05),
            cf_fc1_w: mk(cand_h * cf_in, 0.15),
            cf_fc1_b: mk(cand_h, 0.05),
            cf_fc2_w: mk(embed_dim * cand_h, 0.15),
            cf_fc2_b: mk(embed_dim, 0.05),
            i_fc1_w: mk(inter_h * 2 * embed_dim, 0.15),
            i_fc1_b: mk(inter_h, 0.05),
            i_out_w: mk(inter_h, 0.15),
            i_out_b: 0.01,
        }
    }

    #[test]
    fn pdrcr003_permutation_invariance_and_multi_raise_sensitivity() {
        let model = make_test_model();
        let curve = HuUtilityCurve::chipev(1000, 12000, 0, 0);
        let base = [0.1f32; CRITIC_V2_STATE_DIM];
        let prof = [0.2f32; CRITIC_V3_PROFILE_DIM];
        let (hs, _) = model.encode_state(&base, &prof);

        // 1. Exact permutation invariance over BOTH bets and raises
        let c1 = encode_critic_v3_candidate(
            &[BetSizeSpec::PotFraction(0.33), BetSizeSpec::PotFraction(1.25)],
            &[RaiseSizeSpec::PotFraction(0.50), RaiseSizeSpec::PotFraction(1.25)],
            false,
            Player::Ip,
            12.0,
            0.60,
            0.0,
            &curve,
        );
        let c2 = encode_critic_v3_candidate(
            &[BetSizeSpec::PotFraction(1.25), BetSizeSpec::PotFraction(0.33)],
            &[RaiseSizeSpec::PotFraction(1.25), RaiseSizeSpec::PotFraction(0.50)],
            false,
            Player::Ip,
            12.0,
            0.60,
            0.0,
            &curve,
        );
        let q1 = model.score_candidate(&hs, &c1);
        let q2 = model.score_candidate(&hs, &c2);
        assert!((q1 - q2).abs() < 1e-6, "permutation invariance failed: {q1} vs {q2}");

        // 2. Non-zero sensitivity to 2nd raise size (permanently fixes PDRCR002 multi-raise blindness!)
        let xr_single = encode_critic_v3_candidate(
            &[],
            &[RaiseSizeSpec::PotFraction(0.50)],
            true,
            Player::Oop,
            12.0,
            0.60,
            0.0,
            &curve,
        );
        let xr_polar_a = encode_critic_v3_candidate(
            &[],
            &[RaiseSizeSpec::PotFraction(0.50), RaiseSizeSpec::PotFraction(1.25)],
            true,
            Player::Oop,
            12.0,
            0.60,
            0.0,
            &curve,
        );
        let xr_polar_b = encode_critic_v3_candidate(
            &[],
            &[RaiseSizeSpec::PotFraction(0.50), RaiseSizeSpec::PotFraction(1.75)],
            true,
            Player::Oop,
            12.0,
            0.60,
            0.0,
            &curve,
        );
        let qa = model.score_candidate(&hs, &xr_polar_a);
        let qb = model.score_candidate(&hs, &xr_polar_b);
        let qs = model.score_candidate(&hs, &xr_single);
        assert!((qa - qb).abs() > 1e-4, "must distinguish 2nd raise size: {qa} vs {qb}");
        assert!((qa - qs).abs() > 1e-4, "must distinguish 2-raise vs 1-raise: {qa} vs {qs}");

        // 3. Round-trip save/load via AcmSizingPriorNet
        let mut bytes = Vec::new();
        model.save_with_magic(&mut bytes).expect("save");
        let loaded = AcmSizingPriorNet::load_bytes(&bytes).expect("load");
        match loaded {
            AcmSizingPriorNet::V38DeepSetsCritic(m2) => {
                let (hs2, _) = m2.encode_state(&base, &prof);
                assert!((m2.score_candidate(&hs2, &c1) - q1).abs() < 1e-7);
            }
            _ => panic!("expected V38DeepSetsCritic"),
        }
    }

    #[test]
    fn pdrcr003_suit_symmetry_and_affine_invariance() {
        let board_a = Board::new(vec![
            Card::from_str("Qs").unwrap(),
            Card::from_str("8h").unwrap(),
            Card::from_str("3h").unwrap(),
        ])
        .unwrap();
        // Swap suits (s<->c, h<->d)
        let board_b = Board::new(vec![
            Card::from_str("Qc").unwrap(),
            Card::from_str("8d").unwrap(),
            Card::from_str("3d").unwrap(),
        ])
        .unwrap();
        let oop = RangeSpec::new(vec![
            ComboWeight { first: Card::from_str("Ah").unwrap(), second: Card::from_str("Kh").unwrap(), weight: 1.0 },
            ComboWeight { first: Card::from_str("Ad").unwrap(), second: Card::from_str("Kd").unwrap(), weight: 1.0 },
            ComboWeight { first: Card::from_str("As").unwrap(), second: Card::from_str("Kc").unwrap(), weight: 1.0 },
            ComboWeight { first: Card::from_str("Ac").unwrap(), second: Card::from_str("Ks").unwrap(), weight: 1.0 },
            ComboWeight { first: Card::from_str("9h").unwrap(), second: Card::from_str("9d").unwrap(), weight: 1.0 },
            ComboWeight { first: Card::from_str("9s").unwrap(), second: Card::from_str("9c").unwrap(), weight: 1.0 },
        ])
        .unwrap();
        let ip = oop.clone();
        let mk_st = |b: Board, pot: u32, stack: u32| PublicState {
            street: Street::Flop,
            board: b,
            pot,
            oop_stack: stack,
            ip_stack: stack,
            oop_street_commit: 0,
            ip_street_commit: 0,
            last_raise_size: 0,
            raises_this_street: 0,
            checks_this_street: 0,
            can_donk: true,
            player: Player::Oop,
        };
        let st_a = mk_st(board_a, 1000, 12000);
        let st_b = mk_st(board_b, 2000, 24000); // 2x pot & stack -> exact pot-scale invariance too!
        let icm_a = IcmConfig::new(1000, 12000, 12000, vec![8000.0, 15000.0], vec![50.0, 30.0, 20.0]).unwrap();
        let icm_b = IcmConfig::new(2000, 24000, 24000, vec![16000.0, 30000.0], vec![500.0, 300.0, 200.0]).unwrap(); // 10x affine payouts!
        let ca = HuUtilityCurve::from_icm(&icm_a, 1000, 12000, 12000);
        let cb = HuUtilityCurve::from_icm(&icm_b, 2000, 24000, 24000);

        let (ba, pa) = extract_critic_v3_state_features(&st_a, &oop, &ip, Player::Oop, &ca, RakeConfig::NONE).unwrap();
        let (bb, pb) = extract_critic_v3_state_features(&st_b, &oop, &ip, Player::Oop, &cb, RakeConfig::NONE).unwrap();
        let max_b = ba.iter().zip(bb.iter()).map(|(x, y)| (x - y).abs()).fold(0.0f32, f32::max);
        let max_p = pa.iter().zip(pb.iter()).map(|(x, y)| (x - y).abs()).fold(0.0f32, f32::max);
        assert!(max_b < 1e-6 && max_p < 1e-6, "suit/pot/affine invariance failed: base={max_b:.2e} prof={max_p:.2e}");
    }

    #[test]
    fn pdrcr003_cross_language_pytorch_parity() {
        let Ok(dir) = std::env::var("POKEDR_CR3_PARITY_DIR") else {
            return;
        };
        let base_dir = std::path::PathBuf::from(dir);
        let loaded = AcmSizingPriorNet::load_file(base_dir.join("m_cr3.pdrcr3")).expect("load pdrcr3");
        let AcmSizingPriorNet::V38DeepSetsCritic(model) = loaded else {
            panic!("expected V38DeepSetsCritic");
        };
        let raw = std::fs::read(base_dir.join("fix_cr3.bin")).expect("read fix_cr3.bin");
        let mut off = 0usize;
        let mut read_vec = |n: usize| -> Vec<f32> {
            let v: Vec<f32> = (0..n)
                .map(|i| f32::from_le_bytes(raw[off + i * 4..off + i * 4 + 4].try_into().unwrap()))
                .collect();
            off += n * 4;
            v
        };
        let s_base_v = read_vec(CRITIC_V2_STATE_DIM);
        let s_prof_v = read_vec(CRITIC_V3_PROFILE_DIM);
        let mut s_base = [0.0f32; CRITIC_V2_STATE_DIM];
        let mut s_prof = [0.0f32; CRITIC_V3_PROFILE_DIM];
        s_base.copy_from_slice(&s_base_v);
        s_prof.copy_from_slice(&s_prof_v);
        let pt_vc = read_vec(1)[0];
        let n_cands = read_vec(1)[0] as usize;

        let (hs, rs_vc) = model.encode_state(&s_base, &s_prof);
        assert!((rs_vc - pt_vc).abs() < 1e-6, "vc parity failed: rs={rs_vc} pt={pt_vc}");

        let mut max_q_err = 0.0f32;
        for _ in 0..n_cands {
            let flat = read_vec(CRITIC_V3_CAND_FLAT_DIM);
            let pt_q = read_vec(1)[0];
            let mut p = 0usize;
            let n_bets = flat[p].round() as usize;
            p += 1;
            let mut bets = [[0.0f32; CRITIC_V3_BET_ELEM_DIM]; CRITIC_V3_MAX_BETS];
            for b in 0..CRITIC_V3_MAX_BETS {
                bets[b].copy_from_slice(&flat[p..p + CRITIC_V3_BET_ELEM_DIM]);
                p += CRITIC_V3_BET_ELEM_DIM;
            }
            let n_raises = flat[p].round() as usize;
            p += 1;
            let mut raises = [[0.0f32; CRITIC_V3_RAISE_ELEM_DIM]; CRITIC_V3_MAX_RAISES];
            for r in 0..CRITIC_V3_MAX_RAISES {
                raises[r].copy_from_slice(&flat[p..p + CRITIC_V3_RAISE_ELEM_DIM]);
                p += CRITIC_V3_RAISE_ELEM_DIM;
            }
            let mut meta = [0.0f32; CRITIC_V3_META_DIM];
            meta.copy_from_slice(&flat[p..p + CRITIC_V3_META_DIM]);
            let cand = CriticV3Candidate { n_bets, bets, n_raises, raises, meta };
            let rs_q = model.score_candidate(&hs, &cand);
            max_q_err = max_q_err.max((rs_q - pt_q).abs());
        }
        println!("PDRCR003 PyTorch<->Rust parity: max_q_err={max_q_err:.2e} vc_err={:.2e}", (rs_vc - pt_vc).abs());
        assert!(max_q_err < 1e-5, "PDRCR003 parity failed: max_q_err={max_q_err:.2e}");
    }
}
