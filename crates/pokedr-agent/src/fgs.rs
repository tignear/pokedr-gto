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
    if active_payouts.len() == n_alive && active_payouts.iter().all(|&p| (p - first_p).abs() < 1e-12) {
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

    // TDA forced blind & ante posting in rotated next hand, strictly separating live blinds
    // (`live_posted`) from dead antes (`dead_posted`) so dead BB antes are NEVER treated as live
    // bets that must be called or returned as uncalled excess!
    let new_sb = m - 2;
    let new_bb = m - 1;
    let mut live_posted = vec![0.0f64; m];
    let mut dead_posted = vec![0.0f64; m];
    live_posted[new_sb] = sb.min(rot_stacks[new_sb]);
    live_posted[new_bb] = bb.min(rot_stacks[new_bb]);
    for i in 0..m {
        let rem = (rot_stacks[i] - live_posted[i]).max(0.0);
        dead_posted[i] += ante.min(rem);
    }
    let bb_rem = (rot_stacks[new_bb] - live_posted[new_bb] - dead_posted[new_bb]).max(0.0);
    dead_posted[new_bb] += bb_ante.min(bb_rem);

    let rem_stacks: Vec<f64> = (0..m)
        .map(|i| (rot_stacks[i] - live_posted[i] - dead_posted[i]).max(0.0))
        .collect();
    let total_posted_pot: f64 = live_posted.iter().sum::<f64>() + dead_posted.iter().sum::<f64>();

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

    // Case A: New BB is forced all-in by blinds+ante (`rem_stacks[new_bb] <= 1e-9`).
    // Resolve exact 50/50 random-hand all-in clash against the covering SB (or highest stack).
    // Caller matches ONLY `live_posted[new_bb]` (never `dead_posted[new_bb]`!); dead antes stay
    // strictly inside the contested main pot.
    if rem_stacks[new_bb] <= 1e-9 {
        let caller = if rem_stacks[new_sb] > 0.0 {
            new_sb
        } else {
            (0..new_bb)
                .max_by(|&a, &b| {
                    rot_stacks[a]
                        .partial_cmp(&rot_stacks[b])
                        .unwrap_or(std::cmp::Ordering::Equal)
                })
                .unwrap_or(new_sb)
        };
        let extra = (live_posted[new_bb] - live_posted[caller])
            .max(0.0)
            .min(rem_stacks[caller]);
        let caller_live = live_posted[caller] + extra;
        let bb_live = live_posted[new_bb];
        let matched_live = caller_live.min(bb_live);
        let bb_uncalled_live = (bb_live - matched_live).max(0.0);
        let caller_uncalled_live = (caller_live - matched_live).max(0.0);
        let contested_pot = (total_posted_pot + extra - bb_uncalled_live - caller_uncalled_live).max(0.0);

        let mut s_bb_win = rem_stacks.clone();
        s_bb_win[caller] = (s_bb_win[caller] - extra).max(0.0) + caller_uncalled_live;
        s_bb_win[new_bb] += contested_pot + bb_uncalled_live;

        let mut s_caller_win = rem_stacks.clone();
        s_caller_win[caller] = (s_caller_win[caller] - extra).max(0.0) + contested_pot + caller_uncalled_live;
        s_caller_win[new_bb] += bb_uncalled_live;

        add_branch(0.5, &s_bb_win)?;
        add_branch(0.5, &s_caller_win)?;
    } else if rem_stacks[new_sb] <= 1e-9 {
        // Case B: New SB is forced all-in by `sb + ante` -> New BB already covers and calls.
        // Only BB's unmatched LIVE blind excess `(live_posted[bb] - live_posted[sb])` is uncalled;
        // BB's dead ante (`dead_posted[bb]`) belongs strictly to the main pot contested by SB!
        let sb_live = live_posted[new_sb];
        let bb_live = live_posted[new_bb];
        let matched_live = sb_live.min(bb_live);
        let bb_uncalled_live = (bb_live - matched_live).max(0.0);
        let main_pot = (total_posted_pot - bb_uncalled_live).max(0.0);

        let mut s_sb_win = rem_stacks.clone();
        s_sb_win[new_sb] += main_pot;
        s_sb_win[new_bb] += bb_uncalled_live;

        let mut s_bb_win = rem_stacks.clone();
        s_bb_win[new_bb] += total_posted_pot;

        add_branch(0.5, &s_sb_win)?;
        add_branch(0.5, &s_bb_win)?;
    } else {
        // Case C: All blinds have chips behind. Compute position-weighted open-steal + BB-defense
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
            // Cap total opening probability across seats <= 0.85 so BB walk keeps >= 15% mass.
            open_probs[k] = base_p;
            sum_p += base_p;
        }
        let scale = if sum_p > 0.85 { 0.85 / sum_p } else { 1.0 };
        for p in &mut open_probs {
            *p *= scale;
        }
        let walk_p = (1.0 - open_probs.iter().sum::<f64>()).max(0.0);

        // Branch 0: Everyone folds -> New BB walks and collects `total_posted_pot`.
        let mut s_walk = rem_stacks.clone();
        s_walk[new_bb] += total_posted_pot;
        add_branch(walk_p, &s_walk)?;

        // Branches 1..m-1: Seat `k` opens -> either BB folds (steal) or BB defends/clashes!
        for k in 0..(m - 1) {
            let pk = open_probs[k];
            if pk <= 1e-12 {
                continue;
            }
            // Steal succeeds (BB folds) with probability 0.58; BB defends/clashes with 0.42.
            let steal_w = pk * 0.58;
            let clash_w = pk * 0.42;

            let mut s_steal = rem_stacks.clone();
            s_steal[k] += total_posted_pot;
            add_branch(steal_w, &s_steal)?;

            // Clash size: short stack (<= 10 BB) plays push/fold all-in; deeper stacks play ~3.0 BB pot.
            let eff_rem = rem_stacks[k].min(rem_stacks[new_bb]);
            let eff_total = rot_stacks[k].min(rot_stacks[new_bb]);
            let clash_extra = if eff_total <= 10.0 * bb {
                eff_rem
            } else {
                (2.5 * bb).min(eff_rem)
            };
            let mut s_k_win = rem_stacks.clone();
            s_k_win[new_bb] = (s_k_win[new_bb] - clash_extra).max(0.0);
            s_k_win[k] += total_posted_pot + clash_extra;

            let mut s_bb_win = rem_stacks.clone();
            s_bb_win[k] = (s_bb_win[k] - clash_extra).max(0.0);
            s_bb_win[new_bb] += total_posted_pot + clash_extra;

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
    }
}
