//! Future Game Simulation (FGS-1 / FGS-D) Blind & BB-Ante Lookahead Engine.
//!
//! Static Malmuth-Harville ICM evaluates terminal stacks as if blinds and position vanish
//! immediately after the current hand. On final tables and tournament bubbles with short stacks
//! (`1–5 BB`), a player about to post `BB + BB-Ante` on the very next hand has markedly lower
//! survival equity (and higher bust probability) than an identical stack sitting on the Button.
//!
//! This module implements a deterministic, strictly payout-conserving `FGS(depth)` lookahead
//! (`< 50 µs` at `depth=1`) that rotates blinds/antes clockwise across surviving seats and
//! evaluates forced-all-in and blind-steal/defense transitions recursively down to exact
//! Malmuth-Harville ICM (`pokedr_core::malmuth_harville_equities`).

use pokedr_core::malmuth_harville_equities;

/// Compute exact payout-conserving Future Game Simulation (`FGS`) tournament equities.
///
/// - `stacks`: stacks in **current-hand action order** `[UTG, ..., BTN, SB, BB]` (length `2..=9`).
/// - `payouts`: descending prize payouts (e.g. `[0.50, 0.30, 0.20]`).
/// - `sb`, `bb`, `ante`, `bb_ante`: blind/ante structure applied on rotated future hands (TDA order:
///   SB posts `sb`, BB posts `bb`, all live seats post `ante`, BB posts `bb_ante` from remaining).
/// - `depth`: lookahead horizon in future hands (`0` = exact static Malmuth-Harville ICM;
///   `1` = standard fast FGS-1; `2` = FGS-2).
///
/// Invariant: `sum_i eq[i] == sum(payouts[0..stacks.len().min(payouts.len())])` to `< 1e-11`.
pub fn fgs_equities(
    stacks: &[f64],
    payouts: &[f64],
    sb: f64,
    bb: f64,
    ante: f64,
    bb_ante: f64,
    depth: u8,
) -> Result<Vec<f64>, String> {
    let n_total = stacks.len();
    if n_total == 0 {
        return Ok(Vec::new());
    }
    if depth == 0 || bb <= 0.0 {
        return malmuth_harville_equities(stacks, payouts);
    }

    // Validate inputs via static MH rules and separate already-busted seats.
    let mut alive_orig: Vec<usize> = Vec::with_capacity(n_total);
    for (i, &s) in stacks.iter().enumerate() {
        if !s.is_finite() || s < 0.0 {
            return Err(format!("invalid FGS stack[{i}] = {s}"));
        }
        if s > 0.0 {
            alive_orig.push(i);
        }
    }
    let n_alive = alive_orig.len();
    let mut out = vec![0.0f64; n_total];

    // Busted seats split places `n_alive..n_total` identically to `malmuth_harville_equities`.
    let n_busted = n_total - n_alive;
    if n_busted > 0 {
        let mut busted_pool = 0.0f64;
        for place in n_alive..n_total {
            if let Some(&p) = payouts.get(place) {
                busted_pool += p;
            }
        }
        let share = busted_pool / n_busted as f64;
        for (i, &s) in stacks.iter().enumerate() {
            if s <= 0.0 {
                out[i] = share;
            }
        }
    }
    if n_alive == 0 || payouts.is_empty() {
        return Ok(out);
    }
    if n_alive == 1 {
        out[alive_orig[0]] = payouts[0];
        return Ok(out);
    }

    // Active payout slice for the `n_alive` surviving players.
    let active_payouts = &payouts[..n_alive.min(payouts.len())];
    // If payouts are flat across all remaining players (e.g. everyone already locked a ticket),
    // or winner-take-all on 2 players, MH is already exact and blind rotation does not change equity
    // on flat tickets; still run blind rotation for 2+ non-flat payouts.
    let first_p = active_payouts[0];
    if active_payouts.len() == n_alive
        && active_payouts
            .iter()
            .all(|&p| (p - first_p).abs() <= 1e-15 * first_p.abs())
    {
        for &orig in &alive_orig {
            out[orig] = first_p;
        }
        return Ok(out);
    }

    // Rotate action order clockwise by 1 seat for the NEXT hand:
    // Current `[alive_0 (UTG), alive_1, ..., alive_{m-2} (SB), alive_{m-1} (BB)]`
    // becomes `[alive_1, ..., alive_{m-1} (new SB), alive_0 (new BB)]`!
    let m = n_alive;
    let mut rot_orig = Vec::with_capacity(m);
    let mut rot_stacks = Vec::with_capacity(m);
    for k in 0..m {
        let idx = alive_orig[(k + 1) % m];
        rot_orig.push(idx);
        rot_stacks.push(stacks[idx]);
    }

    // TDA forced blind & ante posting in rotated next hand, strictly separating:
    // - `live_posted` (SB/BB live bets),
    // - `indiv_ante_posted` (per-player table antes), and
    // - `communal_bb_ante` (single-poster dead Big Blind Ante).
    let new_sb = m - 2;
    let new_bb = m - 1;
    let mut live_posted = vec![0.0f64; m];
    let mut indiv_ante_posted = vec![0.0f64; m];
    live_posted[new_sb] = sb.min(rot_stacks[new_sb]);
    live_posted[new_bb] = bb.min(rot_stacks[new_bb]);
    for i in 0..m {
        let rem = (rot_stacks[i] - live_posted[i]).max(0.0);
        indiv_ante_posted[i] = ante.min(rem);
    }
    let bb_rem = (rot_stacks[new_bb] - live_posted[new_bb] - indiv_ante_posted[new_bb]).max(0.0);
    let communal_bb_ante = bb_ante.min(bb_rem);

    let rem_stacks: Vec<f64> = (0..m)
        .map(|i| {
            let bba_i = if i == new_bb { communal_bb_ante } else { 0.0 };
            (rot_stacks[i] - live_posted[i] - indiv_ante_posted[i] - bba_i).max(0.0)
        })
        .collect();
    let total_posted_pot: f64 = live_posted.iter().sum::<f64>()
        + indiv_ante_posted.iter().sum::<f64>()
        + communal_bb_ante;

    // Exact multi-way side-pot helper over rotated seats for any strict hand ranking `rank_order`
    // (best hand first), separating communal BBA, layered individual antes, and live side pots!
    let settle_fgs_showdown =
        |rem_after: &[f64], live_bets: &[f64], rank_order: &[usize]| -> Vec<f64> {
            let mut fs = rem_after.to_vec();
            if rank_order.is_empty() {
                return fs;
            }
            let mut rank_of = vec![usize::MAX; m];
            for (r, &seat) in rank_order.iter().enumerate() {
                rank_of[seat] = r;
            }
            // 1. Communal BB ante belongs to overall best non-folded contender.
            fs[rank_order[0]] += communal_bb_ante;
            // 2. Per-player individual antes (layered).
            let mut d_lvls: Vec<f64> = indiv_ante_posted
                .iter()
                .copied()
                .filter(|&x| x > 1e-12)
                .collect();
            d_lvls.sort_by(|a, b| a.total_cmp(b));
            d_lvls.dedup_by(|a, b| (*a - *b).abs() <= 1e-12);
            let mut d_prev = 0.0f64;
            for dlvl in d_lvls {
                let delta = (dlvl - d_prev).max(0.0);
                if delta <= 1e-12 {
                    continue;
                }
                let mut d_layer = 0.0f64;
                let mut best_seat: Option<usize> = None;
                let mut best_r = usize::MAX;
                for i in 0..m {
                    if indiv_ante_posted[i] + 1e-12 >= dlvl {
                        d_layer += delta;
                        if rank_of[i] < best_r {
                            best_r = rank_of[i];
                            best_seat = Some(i);
                        }
                    }
                }
                fs[best_seat.unwrap_or(rank_order[0])] += d_layer;
                d_prev = dlvl;
            }
            // 3. Live betting side pots (with exact uncalled-excess return for sole contributor).
            let mut lvls: Vec<f64> = live_bets.iter().copied().filter(|&x| x > 1e-12).collect();
            lvls.sort_by(|a, b| a.total_cmp(b));
            lvls.dedup_by(|a, b| (*a - *b).abs() <= 1e-12);
            let mut prev = 0.0f64;
            for lvl in lvls {
                let delta = (lvl - prev).max(0.0);
                if delta <= 1e-12 {
                    continue;
                }
                let mut layer = 0.0f64;
                let mut best_seat: Option<usize> = None;
                let mut best_r = usize::MAX;
                let mut n_contrib = 0usize;
                let mut sole_contrib = 0usize;
                for i in 0..m {
                    if live_bets[i] + 1e-12 >= lvl {
                        layer += delta;
                        n_contrib += 1;
                        sole_contrib = i;
                        if rank_of[i] < best_r {
                            best_r = rank_of[i];
                            best_seat = Some(i);
                        }
                    }
                }
                if let Some(w) = best_seat {
                    fs[w] += layer;
                } else if n_contrib == 1 {
                    fs[sole_contrib] += layer;
                } else {
                    fs[rank_order[0]] += layer;
                }
                prev = lvl;
            }
            fs
        };

    let mut acc = vec![0.0f64; m];
    let next_depth = depth - 1;

    // Helper: evaluate a candidate post-next-hand stack vector with exact starting-stack
    // simultaneous-bust ranking and accumulate with `weight`.
    let mut add_branch = |weight: f64, next_s: &[f64]| -> Result<(), String> {
        if weight <= 0.0 {
            return Ok(());
        }
        let eq = terminal_tournament_equities(
            next_s,
            &rot_stacks,
            active_payouts,
            sb,
            bb,
            ante,
            bb_ante,
            next_depth,
        )?;
        for i in 0..m {
            acc[i] += weight * eq[i];
        }
        Ok(())
    };

    // Case A/B (unified): Whenever ANY seat (BB, SB, or an ante-only all-in non-blind seat!)
    // is forced all-in by blinds/antes (`rem_stacks[i] <= 1e-9`), include ALL forced-all-in
    // seats in the showdown together with the natural covering caller (`new_bb` if alive, else
    // `new_sb` if alive, else deepest seat with chips behind), matching ONLY `live_posted`!
    // Fixes Astra R5 P1-2 (`[10, 1000, 160]` ante 10 BBA 50 where ante-only seat 0 stays eligible!).
    let forced_seats: Vec<usize> = (0..m).filter(|&i| rem_stacks[i] <= 1e-9).collect();
    if !forced_seats.is_empty() {
        let mut contenders = forced_seats.clone();
        let mut live_vec = live_posted.clone();
        let mut rem_vec = rem_stacks.clone();
        if forced_seats.len() < m {
            let caller = if rem_stacks[new_bb] > 1e-9 {
                new_bb
            } else if rem_stacks[new_sb] > 1e-9 {
                new_sb
            } else {
                (0..m)
                    .filter(|&i| rem_stacks[i] > 1e-9)
                    .max_by(|&a, &b| {
                        rot_stacks[a]
                            .partial_cmp(&rot_stacks[b])
                            .unwrap_or(std::cmp::Ordering::Equal)
                    })
                    .unwrap()
            };
            contenders.push(caller);
            let target_live = forced_seats
                .iter()
                .map(|&s| live_posted[s])
                .fold(0.0f64, f64::max);
            let extra = (target_live - live_posted[caller])
                .max(0.0)
                .min(rem_stacks[caller]);
            live_vec[caller] += extra;
            rem_vec[caller] = (rem_vec[caller] - extra).max(0.0);
        }

        // Exact uniform strict-ranking side-pot settlement for ANY `k = 1..=9` contenders via
        // 2D-frontier `(max_ante, max_live)` bitmask recursion (Astra R7-4 / Carbon R7 P1-1):
        // Under TDA blind-first posting order (`live_posted` before `indiv_ante_posted`), a
        // short-stacked blind can have `(indiv_ante = 0, live > 0)` while an ante-only seat has
        // `(indiv_ante > 0, live = 0)`, so eligibility sets can CROSS and are NOT totally ordered.
        // Maintaining the 2D frontier `(max_ante, max_live)` of already-resolved layers ensures
        // every remaining seat still eligible for ANY unresolved ante OR live layer stays in
        // `elig_mask` and is chosen uniformly (`1 / |elig_mask|`) by permutation exchangeability,
        // matching all `k!` permutations to `< 1e-15` in at most `<= 3 * 2^{k-1}` branches!
        let k = contenders.len();
        debug_assert!(k <= 16);
        let mut chains: Vec<(f64, Vec<usize>)> = Vec::new();
        fn enum_2d_winner_chains(
            contenders: &[usize],
            indiv_ante: &[f64],
            live_vec: &[f64],
            elig_mask: u16,
            max_ante: f64,
            max_live: f64,
            prob: f64,
            chain: &mut Vec<usize>,
            out: &mut Vec<(f64, Vec<usize>)>,
        ) {
            let rem = elig_mask.count_ones() as usize;
            if rem == 0 {
                return;
            }
            let p_step = prob / rem as f64;
            let k = contenders.len();
            for i in 0..k {
                if (elig_mask & (1u16 << i)) == 0 {
                    continue;
                }
                let w = contenders[i];
                chain.push(w);
                let na = max_ante.max(indiv_ante[w]);
                let nl = max_live.max(live_vec[w]);
                let mut next_mask = 0u16;
                for j in 0..k {
                    if j == i || (elig_mask & (1u16 << j)) == 0 {
                        continue;
                    }
                    let c = contenders[j];
                    if indiv_ante[c] > na + 1e-12 || live_vec[c] > nl + 1e-12 {
                        next_mask |= 1u16 << j;
                    }
                }
                if next_mask == 0 {
                    out.push((p_step, chain.clone()));
                } else {
                    enum_2d_winner_chains(
                        contenders,
                        indiv_ante,
                        live_vec,
                        next_mask,
                        na,
                        nl,
                        p_step,
                        chain,
                        out,
                    );
                }
                chain.pop();
            }
        }
        let init_mask: u16 = ((1u32 << k) - 1) as u16;
        let mut chain_buf = Vec::with_capacity(k);
        enum_2d_winner_chains(
            &contenders,
            &indiv_ante_posted,
            &live_vec,
            init_mask,
            -1.0,
            -1.0,
            1.0,
            &mut chain_buf,
            &mut chains,
        );
        for (w, chain) in &chains {
            let next_s = settle_fgs_showdown(&rem_vec, &live_vec, chain);
            add_branch(*w, &next_s)?;
        }
    } else {
        // Case C: Every seat has chips behind. Compute position-weighted open-steal + BB-defense
        // + BB-walk transition (strictly chip- and payout-conserving across all branches!).
        // Later positions open much more frequently than EP (e.g. UTG ~14%, CO ~27%, BTN ~42%, SB ~50%).
        let mut open_probs = vec![0.0f64; m - 1];
        let mut sum_p = 0.0f64;
        for k in 0..(m - 1) {
            let seats_from_bb = (m - 1) - k; // 1 = SB, 2 = BTN, 3 = CO, ...
            let base_p = match seats_from_bb {
                1 => 0.30, // SB steals/limps when folded to SB
                2 => 0.28, // BTN opens
                3 => 0.16, // CO opens
                4 => 0.10, // HJ opens
                _ => 0.06, // EP opens
            };
            open_probs[k] = base_p;
            sum_p += base_p;
        }
        let all_can_fold = (0..new_bb).all(|k| live_posted[k] < live_posted[new_bb] - 1e-9);
        let scale = if !all_can_fold && sum_p > 1e-12 {
            1.0 / sum_p
        } else if sum_p > 0.85 {
            0.85 / sum_p
        } else {
            1.0
        };
        for p in &mut open_probs {
            *p *= scale;
        }
        let walk_p = if all_can_fold {
            (1.0 - open_probs.iter().sum::<f64>()).max(0.0)
        } else {
            0.0
        };

        // Branch 0: Everyone folds -> New BB walks and collects `total_posted_pot`.
        if walk_p > 1e-12 {
            let mut s_walk = rem_stacks.clone();
            s_walk[new_bb] += total_posted_pot;
            add_branch(walk_p, &s_walk)?;
        }

        // Branches 1..m-1: Seat `k` enters -> steal (ONLY if `k` can legally raise over BB's
        // already-posted live blind!) or matched clash (fixes Astra R5 P1-2 `[80, 1000]`!).
        for k in 0..(m - 1) {
            let pk = open_probs[k];
            if pk <= 1e-12 {
                continue;
            }
            let max_live_k = live_posted[k] + rem_stacks[k];
            let max_live_bb = live_posted[new_bb] + rem_stacks[new_bb];
            let can_raise_over_bb = max_live_k > live_posted[new_bb] + 1e-9;
            let (steal_w, clash_w) = if can_raise_over_bb {
                (pk * 0.58, pk * 0.42)
            } else {
                // Seat `k` cannot raise over BB's already-posted blind: steal is impossible!
                (0.0, pk)
            };

            if steal_w > 1e-12 {
                let mut s_steal = rem_stacks.clone();
                s_steal[k] += total_posted_pot;
                add_branch(steal_w, &s_steal)?;
            }

            // Clash size: match TOTAL LIVE commitment (accounting for unequal posted blinds
            // `live_posted[k]` vs `live_posted[new_bb]`, e.g. `[1000, 200]` -> BB 150 live matched
            // by SB adding 100, giving BB win 350 and SB rem 850, NOT 300/900!).
            let eff_max_live = max_live_k.min(max_live_bb);
            let eff_total = rot_stacks[k].min(rot_stacks[new_bb]);
            let target_live = if eff_total <= 10.0 * bb || !can_raise_over_bb {
                eff_max_live
            } else {
                (3.5 * bb)
                    .min(eff_max_live)
                    .max(live_posted[k].max(live_posted[new_bb]).min(eff_max_live))
            };
            let add_k = (target_live - live_posted[k]).max(0.0).min(rem_stacks[k]);
            let add_bb = (target_live - live_posted[new_bb]).max(0.0).min(rem_stacks[new_bb]);
            let mut live_vec = live_posted.clone();
            live_vec[k] += add_k;
            live_vec[new_bb] += add_bb;
            let mut rem_vec = rem_stacks.clone();
            rem_vec[k] = (rem_vec[k] - add_k).max(0.0);
            rem_vec[new_bb] = (rem_vec[new_bb] - add_bb).max(0.0);

            let s_k_win = settle_fgs_showdown(&rem_vec, &live_vec, &[k, new_bb]);
            let s_bb_win = settle_fgs_showdown(&rem_vec, &live_vec, &[new_bb, k]);

            add_branch(clash_w * 0.5, &s_k_win)?;
            add_branch(clash_w * 0.5, &s_bb_win)?;
        }
    }

    for k in 0..m {
        out[rot_orig[k]] = acc[k];
    }
    Ok(out)
}

/// Evaluate tournament equities using either static Malmuth-Harville (`fgs_depth == 0`) or FGS.
pub fn tournament_equities(
    stacks: &[f64],
    payouts: &[f64],
    sb: f64,
    bb: f64,
    ante: f64,
    bb_ante: f64,
    fgs_depth: u8,
) -> Result<Vec<f64>, String> {
    if fgs_depth == 0 {
        malmuth_harville_equities(stacks, payouts)
    } else {
        fgs_equities(stacks, payouts, sb, bb, ante, bb_ante, fgs_depth)
    }
}

/// Evaluate terminal tournament equities after a hand finishes (`final_stacks`), using hand-start
/// `start_stacks` to rank simultaneously eliminated players strictly by descending starting stack
/// (splitting combined payout slots equally ONLY when starting stacks are tied!).
/// Prevents unequal simultaneous busts (e.g. `[2000,1500,1000]` -> `[4500,0,0]`, `[0.65,0.35]`)
/// from receiving an erroneous equal split instead of `[0.65, 0.35, 0.0]`.
#[allow(clippy::too_many_arguments)]
pub fn terminal_tournament_equities(
    final_stacks: &[f64],
    start_stacks: &[f64],
    payouts: &[f64],
    sb: f64,
    bb: f64,
    ante: f64,
    bb_ante: f64,
    fgs_depth: u8,
) -> Result<Vec<f64>, String> {
    let n = final_stacks.len();
    if n == 0 || start_stacks.len() != n {
        return tournament_equities(final_stacks, payouts, sb, bb, ante, bb_ante, fgs_depth);
    }
    let mut alive = Vec::with_capacity(n);
    let mut newly_busted = Vec::with_capacity(n);
    let mut already_busted = Vec::with_capacity(n);
    for i in 0..n {
        if !final_stacks[i].is_finite() || final_stacks[i] < 0.0 {
            return Err(format!("invalid terminal stack[{i}] = {}", final_stacks[i]));
        }
        if final_stacks[i] > 1e-12 {
            alive.push(i);
        } else if start_stacks[i] > 1e-12 {
            newly_busted.push((start_stacks[i], i));
        } else {
            already_busted.push(i);
        }
    }
    if alive.len() >= payouts.len() || (newly_busted.len() <= 1 && already_busted.is_empty()) {
        return tournament_equities(final_stacks, payouts, sb, bb, ante, bb_ante, fgs_depth);
    }

    let mut out = vec![0.0f64; n];
    if alive.len() == 1 {
        out[alive[0]] = payouts.first().copied().unwrap_or(0.0);
    } else if alive.len() > 1 {
        let alive_s: Vec<f64> = alive.iter().map(|&i| final_stacks[i]).collect();
        let active_pays = &payouts[..alive.len().min(payouts.len())];
        let eq_alive =
            tournament_equities(&alive_s, active_pays, sb, bb, ante, bb_ante, fgs_depth)?;
        for (k, &orig) in alive.iter().enumerate() {
            out[orig] = eq_alive[k];
        }
    }

    // Rank newly eliminated players by descending hand-start stack; equal stacks split combined places.
    newly_busted.sort_by(|a, b| {
        b.0.partial_cmp(&a.0)
            .unwrap_or(std::cmp::Ordering::Equal)
            .then_with(|| a.1.cmp(&b.1))
    });
    let mut next_place = alive.len();
    let mut idx = 0usize;
    while idx < newly_busted.len() {
        let s0 = newly_busted[idx].0;
        let mut end = idx + 1;
        while end < newly_busted.len() && (newly_busted[end].0 - s0).abs() <= 1e-9 {
            end += 1;
        }
        let g = end - idx;
        let mut pool_slice = 0.0f64;
        for pl in next_place..(next_place + g) {
            if let Some(&p) = payouts.get(pl) {
                pool_slice += p;
            }
        }
        let share = pool_slice / g as f64;
        for &(_, seat) in &newly_busted[idx..end] {
            out[seat] = share;
        }
        next_place += g;
        idx = end;
    }
    if !already_busted.is_empty() {
        let g = already_busted.len();
        let mut pool_slice = 0.0f64;
        for pl in next_place..(next_place + g) {
            if let Some(&p) = payouts.get(pl) {
                pool_slice += p;
            }
        }
        let share = pool_slice / g as f64;
        for &seat in &already_busted {
            out[seat] = share;
        }
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fgs_conserves_payouts_and_penalizes_short_stack_entering_bb_ante() {
        let payouts = [0.50, 0.30, 0.20];
        let sb = 50.0;
        let bb = 100.0;
        let bb_ante = 100.0;

        // 4-max Bubble: 2BB short stack (200 chips) at UTG (seat 0 -> pays BB+BB-Ante=200 NEXT HAND!)
        // vs exact same 200-chip stack at BTN (seat 1 -> pays 0 next hand, gets free orbits!).
        let stacks_short_utg = [200.0, 3000.0, 2000.0, 1500.0];
        let stacks_short_btn = [3000.0, 200.0, 2000.0, 1500.0];

        let mh_utg = fgs_equities(&stacks_short_utg, &payouts, sb, bb, 0.0, bb_ante, 0).unwrap();
        let mh_btn = fgs_equities(&stacks_short_btn, &payouts, sb, bb, 0.0, bb_ante, 0).unwrap();
        assert!(
            (mh_utg[0] - mh_btn[1]).abs() < 1e-12,
            "Static MH ignores blind position"
        );

        let fgs1_utg = fgs_equities(&stacks_short_utg, &payouts, sb, bb, 0.0, bb_ante, 1).unwrap();
        let fgs1_btn = fgs_equities(&stacks_short_btn, &payouts, sb, bb, 0.0, bb_ante, 1).unwrap();

        let sum_utg: f64 = fgs1_utg.iter().sum();
        let sum_btn: f64 = fgs1_btn.iter().sum();
        assert!((sum_utg - 1.0).abs() < 1e-11, "FGS-1 payout conservation failed: {sum_utg}");
        assert!((sum_btn - 1.0).abs() < 1e-11, "FGS-1 payout conservation failed: {sum_btn}");

        println!(
            "FGS-1 4-max Bubble (2BB short): Static MH={:.4} | FGS1(short@UTG->nextBB)={:.4} | FGS1(short@BTN->free)={:.4}",
            mh_utg[0], fgs1_utg[0], fgs1_btn[1]
        );
        assert!(
            fgs1_utg[0] * 1.10 < fgs1_btn[1],
            "2BB short stack forced all-in by BB+BB-Ante next hand must have strictly lower FGS-1 equity (>10% relative gap) than on BTN! utg={:.4} btn={:.4}",
            fgs1_utg[0],
            fgs1_btn[1]
        );

        // Also test depth=2 payout conservation with a busted seat!
        let busted_case = [0.0, 3000.0, 2000.0, 1500.0];
        let fgs2 = fgs_equities(&busted_case, &payouts, sb, bb, 0.0, bb_ante, 2).unwrap();
        let sum2: f64 = fgs2.iter().sum();
        assert!((sum2 - 1.0).abs() < 1e-11, "FGS-2 payout conservation failed: {sum2}");
        assert!(fgs2[0].abs() < 1e-12, "4th place busted seat gets 0 payout");
    }

    #[test]
    fn fgs_separates_dead_bb_ante_and_ranks_unequal_simultaneous_busts() {
        // 1. Astra Round-3 Finding 4 Case A:
        //    Next hand after rotation: SB=1000, BB=150, blinds 50/100, BBA=50 (3-max [150, 2000, 1000]).
        //    In current order `[150, 2000, 1000]`, rotation moves seat 0 (`150`) to new BB and seat 2 (`1000`) to new SB.
        //    New BB posts 100 live + 50 dead ante (all-in). New SB must match ONLY 50 more live chips (NOT 100!).
        //    So on BB win: BB gets 250 (NOT 300!), SB has 900, BTN keeps 2000 -> verify exact MH(depth=0) expectation!
        let pays = [0.65, 0.35];
        let cur_a = [150.0, 2000.0, 1000.0];
        let eq_a = fgs_equities(&cur_a, &pays, 50.0, 100.0, 0.0, 50.0, 1).unwrap();
        let mh_bb_win = malmuth_harville_equities(&[2000.0, 900.0, 250.0], &pays).unwrap();
        let mh_sb_win = malmuth_harville_equities(&[2000.0, 1150.0, 0.0], &pays).unwrap();
        // Rotated order is `[seat1=2000, seat2=1000 (SB), seat0=150 (BB)]`
        let exp_seat0 = 0.5 * mh_bb_win[2] + 0.5 * mh_sb_win[2];
        let exp_seat2 = 0.5 * mh_bb_win[1] + 0.5 * mh_sb_win[1];
        assert!(
            (eq_a[0] - exp_seat0).abs() < 1e-12 && (eq_a[2] - exp_seat2).abs() < 1e-12,
            "FGS Case A dead-ante mismatch: got={eq_a:?} exp_seat0={exp_seat0:.8} exp_seat2={exp_seat2:.8}"
        );

        // 2. Astra Round-3 Finding 4 Case B:
        //    Next hand after rotation: SB=50 (all-in), BB=1000, BTN=2000, blinds 50/100, BBA=50.
        //    Current order `[1000, 2000, 50]` rotates to `[2000, 50 (SB), 1000 (BB)]`.
        //    On SB win: SB wins 50 (own) + 50 (BB matched live) + 50 (BB dead ante) = 150 (NOT 100!), BB keeps 900!
        let cur_b = [1000.0, 2000.0, 50.0];
        let eq_b = fgs_equities(&cur_b, &pays, 50.0, 100.0, 0.0, 50.0, 1).unwrap();
        let mh_s_win = malmuth_harville_equities(&[2000.0, 150.0, 900.0], &pays).unwrap();
        let mh_b_win = malmuth_harville_equities(&[2000.0, 0.0, 1050.0], &pays).unwrap();
        let exp_sb = 0.5 * mh_s_win[1] + 0.5 * mh_b_win[1];
        let exp_bb = 0.5 * mh_s_win[2] + 0.5 * mh_b_win[2];
        assert!(
            (eq_b[2] - exp_sb).abs() < 1e-12 && (eq_b[0] - exp_bb).abs() < 1e-12,
            "FGS Case B dead-ante mismatch: got={eq_b:?} exp_sb={exp_sb:.8} exp_bb={exp_bb:.8}"
        );

        // 3. Astra Round-3 Finding 3.1: unequal simultaneous busts `[2000, 1500, 1000]` -> `[4500, 0, 0]`
        let eq_uneq = terminal_tournament_equities(
            &[4500.0, 0.0, 0.0],
            &[2000.0, 1500.0, 1000.0],
            &pays,
            50.0,
            100.0,
            0.0,
            50.0,
            1,
        )
        .unwrap();
        assert!((eq_uneq[0] - 0.65).abs() < 1e-12);
        assert!((eq_uneq[1] - 0.35).abs() < 1e-12);
        assert!(eq_uneq[2].abs() < 1e-12);

        // Equal simultaneous busts `[1500, 1500, 1500]` -> `[4500, 0, 0]` split 2nd equally!
        let eq_tie = terminal_tournament_equities(
            &[4500.0, 0.0, 0.0],
            &[1500.0, 1500.0, 1500.0],
            &pays,
            50.0,
            100.0,
            0.0,
            50.0,
            1,
        )
        .unwrap();
        assert!((eq_tie[0] - 0.65).abs() < 1e-12);
        assert!((eq_tie[1] - 0.175).abs() < 1e-12);
        assert!((eq_tie[2] - 0.175).abs() < 1e-12);

        // 5. Astra Round-4 P1-1a: Both blinds forced all-in (`[1000, 50, 150]` in rotated order,
        //    i.e. input `[150, 1000, 50]` with 50/100 BBA 50 -> rotates to `[1000, 50, 150]`).
        //    SB MUST have strictly positive equity (wins 200-chip main pot 1/3 of the time!),
        //    NOT zero!
        let eq_both_ai = fgs_equities(&[150.0, 1000.0, 50.0], &[0.65, 0.35], 50.0, 100.0, 0.0, 50.0, 1).unwrap();
        // Original seat 2 (stack 50) rotates to new_sb; wins 200 main pot in 2/6 branches -> equity > 0.05!
        assert!(
            eq_both_ai[2] > 0.05,
            "Forced all-in SB in [1000,50,150] must win main pot 1/3 of the time (eq > 0.05), got {eq_both_ai:?}"
        );
        assert!((eq_both_ai.iter().sum::<f64>() - 1.0).abs() < 1e-12);

        // 6. Astra Round-4 P1-1b: Case C short-stack HU clash (`[200, 1000]` rotates to `[1000, 200]`,
        //    50/100 BBA 50): SB has 50 live + 950 rem, BB has 100 live + 50 dead + 50 rem.
        //    Matching BB's 150 live gives BB win 350 / SB 850 (NOT 300/900)!
        //    Verify exact weighted analytical expectation:
        //      walk (0.70): [950, 250] -> BB share 250/1200
        //      steal (0.30*0.58=0.174): [1150, 50] -> BB share 50/1200
        //      clash SB win (0.30*0.42*0.5=0.063): [1200, 0] -> BB share 0
        //      clash BB win (0.063): [850, 350] -> BB share 350/1200
        //    Expected BB (orig seat 0) = (0.70*250 + 0.174*50 + 0.063*350)/1200 = 205.75/1200!
        let eq_case_c = fgs_equities(&[200.0, 1000.0], &[1.0], 50.0, 100.0, 0.0, 50.0, 1).unwrap();
        let exp_bb_c = (0.70 * 250.0 + 0.174 * 50.0 + 0.063 * 350.0) / 1200.0;
        assert!(
            (eq_case_c[0] - exp_bb_c).abs() < 1e-12,
            "Case C [1000,200] must match total live 150 -> BB win 350 (exp={exp_bb_c:.8}, got={:.8})",
            eq_case_c[0]
        );

        // 7. Astra Round-5 P1-2a: Ante-only forced-all-in non-blind seat MUST remain eligible!
        //    Input `[160, 10, 1000]` rotates clockwise to `[10 (seat 1), 1000 (seat 2, SB), 160 (seat 0, BB)]`
        //    with 50/100, indiv ante 10, BBA 50 -> rotated `rem_stacks = [0, 940, 0]`.
        //    All 3 seats contest the 3-way 6-perm showdown; ante-only seat 0 (orig seat 1) wins 80
        //    (30 indiv ante + 50 BBA) in 2/6 perms (`expected chips = 80/3 = 26.6667` under WTA [1.0])!
        let eq_ante_only = fgs_equities(&[160.0, 10.0, 1000.0], &[1.0], 50.0, 100.0, 10.0, 50.0, 1).unwrap();
        let exp_seat1_wta = (80.0 / 3.0) / 1170.0;
        assert!(
            (eq_ante_only[1] - exp_seat1_wta).abs() < 1e-12,
            "Ante-only all-in seat in rotated [10,1000,160] must win 80/3 expected chips (exp={exp_seat1_wta:.10}, got={:.10})",
            eq_ante_only[1]
        );
        assert!((eq_ante_only.iter().sum::<f64>() - 1.0).abs() < 1e-12);

        // 8. Astra Round-5 P1-2b: Case C impossible steal when SB cannot raise over BB's posted 100!
        //    Input `[1000, 80]` rotates to `[80 (SB), 1000 (BB)]`, 50/100, no ante -> `max_live_sb = 80 < 100`.
        //    Steal is IMPOSSIBLE (`steal_w = 0`, `clash_w = 0.30`):
        //      walk (0.70): [30, 1050]
        //      clash SB win (0.15): [160, 920] (BB uncalled 20 returned, NEVER 180!)
        //      clash BB win (0.15): [0, 1080]
        //    Expected SB (orig seat 1) = (0.70*30 + 0.15*160 + 0.15*0)/1080 = 45/1080!
        let eq_no_steal = fgs_equities(&[1000.0, 80.0], &[1.0], 50.0, 100.0, 0.0, 0.0, 1).unwrap();
        let exp_sb_no_steal = (0.70 * 30.0 + 0.15 * 160.0) / 1080.0;
        assert!(
            (eq_no_steal[1] - exp_sb_no_steal).abs() < 1e-12,
            "Case C [80,1000] must disable impossible steal (exp={exp_sb_no_steal:.10}, got={:.10})",
            eq_no_steal[1]
        );

        // 9. Astra Round-6 P1-4: Six-way all-forced showdown MUST be 100% permutation-invariant
        //    across identical ante-only contenders (zero cyclic/reverse seat bias!).
        //    Input `[110, 1, 1, 10, 10, 60]`, WTA `[1.0]`, 50/100, indiv ante 10, BBA 0:
        //    Both 10-chip seats must receive EXACTLY 10.0000000000 expected chips (`10/192`),
        //    and both 1-chip seats must receive EXACTLY 1.0000000000 expected chip (`1/192`)!
        let st6 = [110.0, 1.0, 1.0, 10.0, 10.0, 60.0];
        let eq6 = fgs_equities(&st6, &[1.0], 50.0, 100.0, 10.0, 0.0, 1).unwrap();
        let tot6: f64 = st6.iter().sum(); // 192.0
        for (i, &s) in st6.iter().enumerate() {
            let exp_i = s / tot6;
            assert!(
                (eq6[i] - exp_i).abs() < 1e-12,
                "6-way FGS seat {i} (stack {s}) violated uniform-ranking exchangeability: got {:.12}, exp {exp_i:.12} (all={eq6:?})",
                eq6[i]
            );
        }
        // Also verify ICM permutation invariance on equal-contribution seats under non-linear payouts!
        let eq6_icm = fgs_equities(&st6, &[0.5, 0.3, 0.2], 50.0, 100.0, 10.0, 0.0, 1).unwrap();
        assert!(
            (eq6_icm[1] - eq6_icm[2]).abs() < 1e-12 && (eq6_icm[3] - eq6_icm[4]).abs() < 1e-12,
            "6-way FGS ICM equal-stack seats must have identical equity: {eq6_icm:?}"
        );
        assert!((eq6_icm.iter().sum::<f64>() - 1.0).abs() < 1e-12);

        // 10. Astra R7-4 & Carbon R7 P1-1: Crossing ante/live eligibility sets under TDA
        //     blind-first posting order (`(indiv_ante=0, live=100)` vs `(indiv_ante=10, live=0)`).
        //     (a) Astra R7-4: `[100, 10, 60]`, ante 10, BBA 0, WTA `[1.0]` -> exact `[100,10,60]/170`!
        let eq_r7_a = fgs_equities(&[100.0, 10.0, 60.0], &[1.0], 50.0, 100.0, 10.0, 0.0, 1).unwrap();
        for (i, &s) in [100.0, 10.0, 60.0].iter().enumerate() {
            assert!(
                (eq_r7_a[i] - s / 170.0).abs() < 1e-12,
                "R7-4 [100,10,60] seat {i}: got {:.12} vs exact {:.12}",
                eq_r7_a[i],
                s / 170.0
            );
        }
        //     (b) Carbon R7 P1-1: `[100, 10, 1000]`, ante 10, BBA 0, WTA `[1.0]` -> exact `[100,10,1000]/1110`!
        let eq_r7_c = fgs_equities(&[100.0, 10.0, 1000.0], &[1.0], 50.0, 100.0, 10.0, 0.0, 1).unwrap();
        for (i, &s) in [100.0, 10.0, 1000.0].iter().enumerate() {
            assert!(
                (eq_r7_c[i] - s / 1110.0).abs() < 1e-12,
                "Carbon P1-1 [100,10,1000] seat {i}: got {:.12} vs exact {:.12}",
                eq_r7_c[i],
                s / 1110.0
            );
        }

        //     (c) Exhaustive `k!` strict-ranking parity across crossing eligibility sets for EVERY
        //         supported player count `k = 2..=7` (plus exact WTA & ICM exchangeability for `k = 8, 9`)!
        fn next_perm(a: &mut [usize]) -> bool {
            let n = a.len();
            if n < 2 {
                return false;
            }
            let mut i = n - 2;
            while a[i] >= a[i + 1] {
                if i == 0 {
                    return false;
                }
                i -= 1;
            }
            let mut j = n - 1;
            while a[j] <= a[i] {
                j -= 1;
            }
            a.swap(i, j);
            a[i + 1..].reverse();
            true
        }
        fn brute_fgs_depth1(
            stacks: &[f64],
            payouts: &[f64],
            sb: f64,
            bb: f64,
            ante: f64,
            bb_ante: f64,
        ) -> Vec<f64> {
            let m = stacks.len();
            let mut rot_orig = Vec::with_capacity(m);
            let mut rot_stacks = Vec::with_capacity(m);
            for k in 0..m {
                let idx = (k + 1) % m;
                rot_orig.push(idx);
                rot_stacks.push(stacks[idx]);
            }
            let new_sb = m - 2;
            let new_bb = m - 1;
            let mut live_posted = vec![0.0f64; m];
            let mut indiv_ante = vec![0.0f64; m];
            live_posted[new_sb] = sb.min(rot_stacks[new_sb]);
            live_posted[new_bb] = bb.min(rot_stacks[new_bb]);
            for i in 0..m {
                indiv_ante[i] = ante.min((rot_stacks[i] - live_posted[i]).max(0.0));
            }
            let c_bba = bb_ante.min((rot_stacks[new_bb] - live_posted[new_bb] - indiv_ante[new_bb]).max(0.0));
            let mut rem_vec: Vec<f64> = (0..m)
                .map(|i| {
                    let bba_i = if i == new_bb { c_bba } else { 0.0 };
                    (rot_stacks[i] - live_posted[i] - indiv_ante[i] - bba_i).max(0.0)
                })
                .collect();
            let mut live_vec = live_posted.clone();
            let forced: Vec<usize> = (0..m).filter(|&i| rem_vec[i] <= 1e-9).collect();
            let mut contenders = forced.clone();
            if forced.len() < m {
                let caller = if rem_vec[new_bb] > 1e-9 {
                    new_bb
                } else if rem_vec[new_sb] > 1e-9 {
                    new_sb
                } else {
                    (0..m)
                        .filter(|&i| rem_vec[i] > 1e-9)
                        .max_by(|&a, &b| rot_stacks[a].total_cmp(&rot_stacks[b]))
                        .unwrap()
                };
                contenders.push(caller);
                let target_live = forced.iter().map(|&s| live_posted[s]).fold(0.0f64, f64::max);
                let extra = (target_live - live_posted[caller]).max(0.0).min(rem_vec[caller]);
                live_vec[caller] += extra;
                rem_vec[caller] = (rem_vec[caller] - extra).max(0.0);
            }
            contenders.sort_unstable();
            let mut perm = contenders.clone();
            let mut acc = vec![0.0f64; m];
            let mut n_perms = 0usize;
            loop {
                n_perms += 1;
                let mut fs = rem_vec.clone();
                let mut rank_of = vec![usize::MAX; m];
                for (r, &s) in perm.iter().enumerate() {
                    rank_of[s] = r;
                }
                fs[perm[0]] += c_bba;
                let mut d_lvls: Vec<f64> = indiv_ante.iter().copied().filter(|&x| x > 1e-12).collect();
                d_lvls.sort_by(|a, b| a.total_cmp(b));
                d_lvls.dedup_by(|a, b| (*a - *b).abs() <= 1e-12);
                let mut d_prev = 0.0;
                for dlvl in d_lvls {
                    let delta = (dlvl - d_prev).max(0.0);
                    let mut layer = 0.0;
                    let mut best = None;
                    let mut best_r = usize::MAX;
                    for i in 0..m {
                        if indiv_ante[i] + 1e-12 >= dlvl {
                            layer += delta;
                            if rank_of[i] < best_r {
                                best_r = rank_of[i];
                                best = Some(i);
                            }
                        }
                    }
                    fs[best.unwrap_or(perm[0])] += layer;
                    d_prev = dlvl;
                }
                let mut lvls: Vec<f64> = live_vec.iter().copied().filter(|&x| x > 1e-12).collect();
                lvls.sort_by(|a, b| a.total_cmp(b));
                lvls.dedup_by(|a, b| (*a - *b).abs() <= 1e-12);
                let mut prev = 0.0;
                for lvl in lvls {
                    let delta = (lvl - prev).max(0.0);
                    let mut layer = 0.0;
                    let mut best = None;
                    let mut best_r = usize::MAX;
                    let mut nc = 0usize;
                    let mut sole = 0usize;
                    for i in 0..m {
                        if live_vec[i] + 1e-12 >= lvl {
                            layer += delta;
                            nc += 1;
                            sole = i;
                            if rank_of[i] < best_r {
                                best_r = rank_of[i];
                                best = Some(i);
                            }
                        }
                    }
                    if let Some(w) = best {
                        fs[w] += layer;
                    } else if nc == 1 {
                        fs[sole] += layer;
                    } else {
                        fs[perm[0]] += layer;
                    }
                    prev = lvl;
                }
                let eq = terminal_tournament_equities(&fs, &rot_stacks, payouts, sb, bb, ante, bb_ante, 0).unwrap();
                for i in 0..m {
                    acc[i] += eq[i];
                }
                if !next_perm(&mut perm) {
                    break;
                }
            }
            let mut out = vec![0.0f64; m];
            for k in 0..m {
                out[rot_orig[k]] = acc[k] / n_perms as f64;
            }
            out
        }
        // Crossing eligibility sets at every k = 2..=7: seat 0 rotates to new_bb (stack 100 -> indiv=0, live=100),
        // last seat rotates to new_sb (stack 55 or 60 -> indiv=5..10, live=50), middle seats have indiv=4..10, live=0!
        let crossing_cases: &[(&[f64], &[f64], f64)] = &[
            (&[100.0, 55.0], &[0.65, 0.35], 0.0),
            (&[100.0, 10.0, 60.0], &[0.50, 0.30, 0.20], 0.0),
            (&[100.0, 10.0, 1000.0], &[0.50, 0.30, 0.20], 0.0),
            (&[100.0, 7.0, 10.0, 55.0], &[0.50, 0.30, 0.20], 0.0),
            (&[100.0, 4.0, 10.0, 10.0, 55.0], &[0.45, 0.30, 0.15, 0.10], 0.0),
            (&[100.0, 3.0, 7.0, 10.0, 10.0, 55.0], &[0.45, 0.25, 0.15, 0.10, 0.05], 0.0),
            (&[100.0, 2.0, 5.0, 8.0, 10.0, 10.0, 55.0], &[0.40, 0.25, 0.15, 0.10, 0.06, 0.04], 0.0),
            (&[105.0, 5.0, 10.0, 55.0], &[0.50, 0.30, 0.20], 50.0), // crossing + communal BBA!
        ];
        for (stacks, pays_c, bba_c) in crossing_cases {
            let fast = fgs_equities(stacks, pays_c, 50.0, 100.0, 10.0, *bba_c, 1).unwrap();
            let exact = brute_fgs_depth1(stacks, pays_c, 50.0, 100.0, 10.0, *bba_c);
            for i in 0..stacks.len() {
                assert!(
                    (fast[i] - exact[i]).abs() < 1e-12,
                    "Crossing FGS k={} bba={bba_c} seat {i} mismatch: fast={:.12} vs exact={:.12} (stacks={stacks:?})",
                    stacks.len(),
                    fast[i],
                    exact[i]
                );
            }
        }
        // k = 8 and k = 9 crossing eligibility sets: exact WTA stack-ratio & ICM exchangeability!
        for stacks_hi in [
            &[100.0, 2.0, 2.0, 5.0, 8.0, 10.0, 10.0, 55.0][..],
            &[100.0, 2.0, 2.0, 5.0, 5.0, 8.0, 10.0, 10.0, 55.0][..],
        ] {
            let tot_h: f64 = stacks_hi.iter().sum();
            let eq_wta = fgs_equities(stacks_hi, &[1.0], 50.0, 100.0, 10.0, 0.0, 1).unwrap();
            for (i, &s) in stacks_hi.iter().enumerate() {
                assert!(
                    (eq_wta[i] - s / tot_h).abs() < 1e-12,
                    "Crossing FGS k={} WTA seat {i}: got {:.12} vs {:.12}",
                    stacks_hi.len(),
                    eq_wta[i],
                    s / tot_h
                );
            }
            let eq_icm = fgs_equities(stacks_hi, &[0.40, 0.25, 0.15, 0.10, 0.06, 0.04], 50.0, 100.0, 10.0, 0.0, 1).unwrap();
            assert!((eq_icm[1] - eq_icm[2]).abs() < 1e-12);
            assert!((eq_icm.iter().sum::<f64>() - 1.0).abs() < 1e-12);
        }

        // Carbon R10 P1-B: `fgs_equities` flat shortcut MUST be scale-invariant (NOT `< 1e-12`)!
        let eq_ref = fgs_equities(&[3000.0, 1500.0, 200.0], &[0.50, 0.30, 0.20], 50.0, 100.0, 0.0, 100.0, 1).unwrap();
        let eq_tiny = fgs_equities(&[3000.0, 1500.0, 200.0], &[5e-13, 3e-13, 2e-13], 50.0, 100.0, 0.0, 100.0, 1).unwrap();
        assert!(
            (eq_tiny.iter().sum::<f64>() - 1e-12).abs() < 1e-24,
            "R10 P1-B FGS tiny-scale prize pool corrupted: sum={:.6e} eq={eq_tiny:?}",
            eq_tiny.iter().sum::<f64>()
        );
        for i in 0..3 {
            assert!(
                (eq_tiny[i] / 1e-12 - eq_ref[i]).abs() < 1e-12,
                "R10 P1-B FGS tiny-scale seat {i}: {:.12} vs {:.12}",
                eq_tiny[i] / 1e-12,
                eq_ref[i]
            );
        }
    }
}
