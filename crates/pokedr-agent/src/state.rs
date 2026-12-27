use pokedr_core::{ActionKind, Board, Card, Player, PublicState, Street};

pub const HUNL_SMALL_BLIND: u32 = 50;
pub const HUNL_BIG_BLIND: u32 = 100;
pub const HUNL_DEFAULT_STACK: u32 = 20_000;

/// Full-hand street including preflop.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub enum HandStreet {
    Preflop,
    Flop,
    Turn,
    River,
}

impl HandStreet {
    pub fn to_postflop(self) -> Option<Street> {
        match self {
            Self::Preflop => None,
            Self::Flop => Some(Street::Flop),
            Self::Turn => Some(Street::Turn),
            Self::River => Some(Street::River),
        }
    }

    pub fn next(self) -> Option<Self> {
        match self {
            Self::Preflop => Some(Self::Flop),
            Self::Flop => Some(Self::Turn),
            Self::Turn => Some(Self::River),
            Self::River => None,
        }
    }
}

/// Seat in heads-up no-limit Hold'em.
///
/// Matches Slumbot conventions:
/// - `Sb` (Button): `client_pos == 1`, acts first preflop, acts second (IP) postflop.
/// - `Bb`: `client_pos == 0`, acts second preflop, acts first (OOP) postflop.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Seat {
    Bb,
    Sb,
}

impl Seat {
    pub fn from_slumbot_pos(pos: u8) -> Result<Self, String> {
        match pos {
            0 => Ok(Self::Bb),
            1 => Ok(Self::Sb),
            other => Err(format!("invalid Slumbot client_pos {other}")),
        }
    }

    pub fn to_slumbot_pos(self) -> u8 {
        match self {
            Self::Bb => 0,
            Self::Sb => 1,
        }
    }

    pub fn other(self) -> Self {
        match self {
            Self::Bb => Self::Sb,
            Self::Sb => Self::Bb,
        }
    }

    pub fn postflop_player(self) -> Player {
        match self {
            Self::Bb => Player::Oop,
            Self::Sb => Player::Ip,
        }
    }

    pub fn from_postflop_player(player: Player) -> Self {
        match player {
            Player::Oop => Self::Bb,
            Player::Ip => Self::Sb,
        }
    }
}

/// Action in Slumbot's incremental representation.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum HunlAction {
    Fold,
    Check,
    Call,
    /// Bet or raise to `street_to` total chips committed on the current street.
    BetTo(u32),
}

impl HunlAction {
    pub fn to_slumbot_incr(self) -> String {
        match self {
            Self::Fold => "f".to_string(),
            Self::Check => "k".to_string(),
            Self::Call => "c".to_string(),
            Self::BetTo(amount) => format!("b{amount}"),
        }
    }

    pub fn from_postflop_action(state: &HunlState, action: ActionKind) -> Self {
        let actor_commit = state.street_commit(state.to_act);
        match action {
            ActionKind::Fold => Self::Fold,
            ActionKind::Check => Self::Check,
            ActionKind::Call { .. } => Self::Call,
            ActionKind::Bet { amount } => Self::BetTo(actor_commit + amount),
            ActionKind::Raise { to } | ActionKind::AllIn { to } => Self::BetTo(to),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum HandOutcome {
    Ongoing,
    Folded { winner: Seat },
    Showdown,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ActionEvent {
    pub street: HandStreet,
    pub actor: Seat,
    pub action: HunlAction,
    pub pot_before: u32,
    pub to_call_before: u32,
    pub street_raises_before: u8,
    pub opp_commit_before: u32,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct HunlState {
    pub small_blind: u32,
    pub big_blind: u32,
    pub initial_stack: u32,
    pub street: HandStreet,
    pub board: Board,
    pub pot: u32,
    pub sb_stack: u32,
    pub bb_stack: u32,
    pub sb_street_commit: u32,
    pub bb_street_commit: u32,
    pub sb_total_commit: u32,
    pub bb_total_commit: u32,
    pub last_raise_size: u32,
    pub raises_this_street: u8,
    pub actions_this_street: u8,
    pub checks_this_street: u8,
    pub last_aggressor: Option<Seat>,
    pub can_donk: bool,
    pub to_act: Seat,
    pub outcome: HandOutcome,
    pub history: Vec<ActionEvent>,
}

impl HunlState {
    pub fn new_hand(small_blind: u32, big_blind: u32, stack: u32) -> Self {
        Self::new_hand_with_antes(small_blind, big_blind, stack, stack, 0, 0, 0)
    }

    /// Construct a heads-up hand with arbitrary asymmetric stacks, per-seat dead antes
    /// (`sb_ante`, `bb_ante`), and optional extra `dead_pot` (e.g., folded blinds/antes from
    /// multi-way tables).
    ///
    /// Follows standard TDA tournament BB-ante posting order: blinds are posted first (live
    /// `street_commit`), then dead antes are posted from the remaining stack (added to `pot`
    /// and `total_commit`, NOT `street_commit`, so antes never count toward calling a bet).
    pub fn new_hand_with_antes(
        small_blind: u32,
        big_blind: u32,
        sb_initial_stack: u32,
        bb_initial_stack: u32,
        sb_ante: u32,
        bb_ante: u32,
        dead_pot: u32,
    ) -> Self {
        let sb_post = small_blind.min(sb_initial_stack);
        let bb_post = big_blind.min(bb_initial_stack);
        let sb_ante_post = sb_ante.min(sb_initial_stack - sb_post);
        let bb_ante_post = bb_ante.min(bb_initial_stack - bb_post);
        let sb_total = sb_post + sb_ante_post;
        let bb_total = bb_post + bb_ante_post;
        Self {
            small_blind,
            big_blind,
            initial_stack: sb_initial_stack.min(bb_initial_stack),
            street: HandStreet::Preflop,
            board: Board::new(Vec::new()).unwrap(),
            pot: sb_total + bb_total + dead_pot,
            sb_stack: sb_initial_stack - sb_total,
            bb_stack: bb_initial_stack - bb_total,
            sb_street_commit: sb_post,
            bb_street_commit: bb_post,
            sb_total_commit: sb_total,
            bb_total_commit: bb_total,
            last_raise_size: bb_post.saturating_sub(sb_post).max(big_blind),
            raises_this_street: 0,
            actions_this_street: 0,
            checks_this_street: 0,
            last_aggressor: None,
            can_donk: false,
            to_act: Seat::Sb,
            outcome: HandOutcome::Ongoing,
            history: Vec::new(),
        }
    }

    pub fn new_slumbot_hand() -> Self {
        Self::new_hand(HUNL_SMALL_BLIND, HUNL_BIG_BLIND, HUNL_DEFAULT_STACK)
    }

    pub fn stack(&self, seat: Seat) -> u32 {
        match seat {
            Seat::Sb => self.sb_stack,
            Seat::Bb => self.bb_stack,
        }
    }

    pub fn street_commit(&self, seat: Seat) -> u32 {
        match seat {
            Seat::Sb => self.sb_street_commit,
            Seat::Bb => self.bb_street_commit,
        }
    }

    pub fn total_commit(&self, seat: Seat) -> u32 {
        match seat {
            Seat::Sb => self.sb_total_commit,
            Seat::Bb => self.bb_total_commit,
        }
    }

    pub fn to_call(&self) -> u32 {
        let actor = self.street_commit(self.to_act);
        let opp = self.street_commit(self.to_act.other());
        opp.saturating_sub(actor)
    }

    pub fn max_street_commit(&self, seat: Seat) -> u32 {
        self.street_commit(seat) + self.stack(seat)
    }

    pub fn min_bet_or_raise_to(&self) -> u32 {
        let actor = self.to_act;
        let opp_commit = self.street_commit(actor.other());
        let max_to = self.max_street_commit(actor);
        let min_inc = if opp_commit == 0 {
            self.big_blind
        } else {
            self.last_raise_size.max(self.big_blind)
        };
        (opp_commit + min_inc).min(max_to)
    }

    pub fn is_all_in(&self) -> bool {
        self.sb_stack == 0 || self.bb_stack == 0
    }

    pub fn to_postflop_public_state(&self) -> Result<PublicState, String> {
        let Some(street) = self.street.to_postflop() else {
            return Err("cannot build postflop PublicState during preflop".to_string());
        };
        let expected_cards = match street {
            Street::Flop => 3,
            Street::Turn => 4,
            Street::River => 5,
        };
        if self.board.cards().len() != expected_cards {
            return Err(format!(
                "board has {} cards but street is {street:?}",
                self.board.cards().len()
            ));
        }
        Ok(PublicState {
            street,
            board: self.board.clone(),
            pot: self.pot,
            oop_stack: self.bb_stack,
            ip_stack: self.sb_stack,
            oop_street_commit: self.bb_street_commit,
            ip_street_commit: self.sb_street_commit,
            last_raise_size: self.last_raise_size,
            raises_this_street: self.raises_this_street,
            checks_this_street: self.checks_this_street,
            can_donk: self.can_donk,
            player: self.to_act.postflop_player(),
        })
    }

    pub fn set_board(&mut self, cards: Vec<Card>) -> Result<(), String> {
        self.board = Board::new(cards)?;
        Ok(())
    }

    /// Apply an action to the state. Returns `true` if this action closed the current betting round.
    pub fn apply_action(&mut self, action: HunlAction) -> Result<bool, String> {
        if self.outcome != HandOutcome::Ongoing {
            return Err("cannot apply action to a finished hand".to_string());
        }
        let actor = self.to_act;
        let opp = actor.other();
        let to_call = self.to_call();
        let event = ActionEvent {
            street: self.street,
            actor,
            action,
            pot_before: self.pot,
            to_call_before: to_call,
            street_raises_before: self.raises_this_street,
            opp_commit_before: self.street_commit(opp),
        };
        self.history.push(event);

        match action {
            HunlAction::Fold => {
                self.outcome = HandOutcome::Folded { winner: opp };
                return Ok(true);
            }
            HunlAction::Check => {
                if to_call > 0 {
                    return Err(format!("illegal check facing bet of {to_call}"));
                }
                self.actions_this_street += 1;
                self.checks_this_street += 1;
                let closes = if self.street == HandStreet::Preflop {
                    // Preflop: only BB checking after SB limp closes the street.
                    actor == Seat::Bb
                } else {
                    self.checks_this_street >= 2
                };
                if closes {
                    self.advance_street_after_close(false);
                    return Ok(true);
                }
                self.to_act = opp;
                return Ok(false);
            }
            HunlAction::Call => {
                let add = to_call.min(self.stack(actor));
                self.commit(actor, add);
                self.actions_this_street += 1;
                // Preflop limp by SB does NOT close the street; BB still gets an option.
                let is_sb_limp = self.street == HandStreet::Preflop
                    && actor == Seat::Sb
                    && self.actions_this_street == 1
                    && self.sb_street_commit == self.big_blind
                    && !self.is_all_in();
                if is_sb_limp {
                    self.to_act = Seat::Bb;
                    return Ok(false);
                }
                let can_donk_next = actor == Seat::Bb && to_call > 0;
                self.advance_street_after_close(can_donk_next);
                return Ok(true);
            }
            HunlAction::BetTo(target_to) => {
                let current_commit = self.street_commit(actor);
                let max_to = self.max_street_commit(actor);
                if target_to <= current_commit || target_to > max_to {
                    return Err(format!(
                        "illegal BetTo({target_to}): current_commit={current_commit}, max_to={max_to}"
                    ));
                }
                let opp_commit = self.street_commit(opp);
                let add = target_to - current_commit;
                self.commit(actor, add);
                self.actions_this_street += 1;
                if target_to <= opp_commit {
                    // Treated as all-in call for less.
                    let can_donk_next = actor == Seat::Bb && to_call > 0;
                    self.advance_street_after_close(can_donk_next);
                    return Ok(true);
                }
                let raise_delta = target_to - opp_commit;
                if raise_delta >= self.last_raise_size || opp_commit == 0 {
                    self.last_raise_size = raise_delta.max(self.big_blind);
                }
                // Match `pokedr-core::TreeBuilder`: postflop opening bets (opp_commit == 0) do NOT
                // count as a raise; only actual raises (or preflop raises over the BB) increment
                // `raises_this_street`.
                if self.street == HandStreet::Preflop || opp_commit > 0 {
                    self.raises_this_street = self.raises_this_street.saturating_add(1);
                }
                self.last_aggressor = Some(actor);
                self.can_donk = false;
                self.to_act = opp;
                return Ok(false);
            }
        }
    }

    fn commit(&mut self, seat: Seat, amount: u32) {
        let actual = amount.min(self.stack(seat));
        self.pot += actual;
        match seat {
            Seat::Sb => {
                self.sb_stack -= actual;
                self.sb_street_commit += actual;
                self.sb_total_commit += actual;
            }
            Seat::Bb => {
                self.bb_stack -= actual;
                self.bb_street_commit += actual;
                self.bb_total_commit += actual;
            }
        }
    }

    fn advance_street_after_close(&mut self, can_donk_next: bool) {
        // Return any uncalled excess chips when an all-in call-for-less closes the street
        // (essential for asymmetric stacks and BB-ante spots where live stacks differ).
        if self.sb_street_commit != self.bb_street_commit {
            if self.sb_street_commit > self.bb_street_commit {
                let excess = self.sb_street_commit - self.bb_street_commit;
                self.sb_street_commit -= excess;
                self.sb_total_commit -= excess;
                self.sb_stack += excess;
                self.pot -= excess;
            } else {
                let excess = self.bb_street_commit - self.sb_street_commit;
                self.bb_street_commit -= excess;
                self.bb_total_commit -= excess;
                self.bb_stack += excess;
                self.pot -= excess;
            }
        }
        if self.is_all_in() || self.street == HandStreet::River {
            self.outcome = HandOutcome::Showdown;
            return;
        }
        if let Some(next_street) = self.street.next() {
            self.street = next_street;
            self.sb_street_commit = 0;
            self.bb_street_commit = 0;
            self.last_raise_size = self.big_blind;
            self.raises_this_street = 0;
            self.actions_this_street = 0;
            self.checks_this_street = 0;
            self.can_donk = can_donk_next;
            self.to_act = Seat::Bb;
        }
    }

    /// Reconstruct full `HunlState` from a Slumbot action string (e.g. `"b200c/kb300c/kk/b600"`)
    /// and current board cards.
    pub fn from_slumbot(action_str: &str, board_cards: Vec<Card>) -> Result<Self, String> {
        let mut state = Self::new_slumbot_hand();
        let parsed = parse_slumbot_action_string(action_str)?;
        for (street_idx, street_actions) in parsed.iter().enumerate() {
            // Attach partial board as we enter each postflop street.
            let target_board_len = match street_idx {
                0 => 0,
                1 => 3,
                2 => 4,
                3 => 5,
                _ => return Err(format!("too many streets in Slumbot action: {action_str:?}")),
            };
            if board_cards.len() >= target_board_len && target_board_len > 0 {
                state.set_board(board_cards[..target_board_len].to_vec())?;
            }
            for &act in street_actions {
                state.apply_action(act)?;
            }
        }
        // After processing all actions, ensure the latest board cards are reflected.
        let final_cards = match state.street {
            HandStreet::Preflop => 0,
            HandStreet::Flop => board_cards.len().min(3),
            HandStreet::Turn => board_cards.len().min(4),
            HandStreet::River => board_cards.len().min(5),
        };
        if final_cards > 0 {
            state.set_board(board_cards[..final_cards].to_vec())?;
        }
        Ok(state)
    }

    /// Clamp an intended action to legal Slumbot / NLHE bounds.
    pub fn clamp_action(&self, action: HunlAction) -> HunlAction {
        let to_call = self.to_call();
        let stack = self.stack(self.to_act);
        let commit = self.street_commit(self.to_act);
        let max_to = commit + stack;
        match action {
            HunlAction::Fold => {
                if to_call == 0 {
                    HunlAction::Check
                } else {
                    HunlAction::Fold
                }
            }
            HunlAction::Check => {
                if to_call == 0 {
                    HunlAction::Check
                } else {
                    HunlAction::Call
                }
            }
            HunlAction::Call => {
                if to_call == 0 {
                    HunlAction::Check
                } else {
                    HunlAction::Call
                }
            }
            HunlAction::BetTo(target) => {
                if stack <= to_call {
                    return if to_call == 0 {
                        HunlAction::Check
                    } else {
                        HunlAction::Call
                    };
                }
                let min_to = self.min_bet_or_raise_to();
                let clamped = target.clamp(min_to, max_to);
                if clamped <= commit {
                    if to_call == 0 {
                        HunlAction::Check
                    } else {
                        HunlAction::Call
                    }
                } else {
                    HunlAction::BetTo(clamped)
                }
            }
        }
    }
}

/// Parse Slumbot's action history string into per-street action sequences.
/// Example: `"b200c/kb300c/kk/b600"` -> `[ [BetTo(200), Call], [Check, BetTo(300), Call], [Check, Check], [BetTo(600)] ]`
pub fn parse_slumbot_action_string(action: &str) -> Result<Vec<Vec<HunlAction>>, String> {
    if action.is_empty() {
        return Ok(vec![Vec::new()]);
    }
    let mut streets = Vec::new();
    for segment in action.split('/') {
        let bytes = segment.as_bytes();
        let mut i = 0usize;
        let mut list = Vec::new();
        while i < bytes.len() {
            match bytes[i] {
                b'f' => {
                    list.push(HunlAction::Fold);
                    i += 1;
                }
                b'k' => {
                    list.push(HunlAction::Check);
                    i += 1;
                }
                b'c' => {
                    list.push(HunlAction::Call);
                    i += 1;
                }
                b'b' => {
                    i += 1;
                    let start = i;
                    while i < bytes.len() && bytes[i].is_ascii_digit() {
                        i += 1;
                    }
                    if i == start {
                        return Err(format!("missing bet size after 'b' in {action:?}"));
                    }
                    let amount = segment[start..i]
                        .parse::<u32>()
                        .map_err(|e| format!("invalid bet size in {action:?}: {e}"))?;
                    list.push(HunlAction::BetTo(amount));
                }
                other => {
                    return Err(format!(
                        "unexpected token '{}' in Slumbot action {action:?}",
                        other as char
                    ));
                }
            }
        }
        streets.push(list);
    }
    Ok(streets)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::str::FromStr;

    #[test]
    fn parses_slumbot_action_string() {
        let parsed = parse_slumbot_action_string("b200c/kb300c/kk/b600").unwrap();
        assert_eq!(parsed.len(), 4);
        assert_eq!(parsed[0], vec![HunlAction::BetTo(200), HunlAction::Call]);
        assert_eq!(
            parsed[1],
            vec![HunlAction::Check, HunlAction::BetTo(300), HunlAction::Call]
        );
        assert_eq!(parsed[2], vec![HunlAction::Check, HunlAction::Check]);
        assert_eq!(parsed[3], vec![HunlAction::BetTo(600)]);
    }

    #[test]
    fn replays_slumbot_hand_and_converts_to_public_state() {
        let board = vec![
            Card::from_str("As").unwrap(),
            Card::from_str("Kh").unwrap(),
            Card::from_str("Qd").unwrap(),
            Card::from_str("Jc").unwrap(),
            Card::from_str("2s").unwrap(),
        ];
        let state = HunlState::from_slumbot("b250c/kb400c/kk/b700", board).unwrap();
        assert_eq!(state.street, HandStreet::River);
        assert_eq!(state.to_act, Seat::Sb);
        assert_eq!(state.pot, 250 * 2 + 400 * 2 + 700);
        assert_eq!(state.bb_street_commit, 700);
        assert_eq!(state.sb_street_commit, 0);
        assert_eq!(state.to_call(), 700);
        let pub_state = state.to_postflop_public_state().unwrap();
        assert_eq!(pub_state.street, Street::River);
        assert_eq!(pub_state.player, Player::Ip);
        assert_eq!(pub_state.oop_street_commit, 700);
        assert_eq!(pub_state.ip_street_commit, 0);
        assert_eq!(
            pub_state.oop_stack + pub_state.oop_street_commit,
            pub_state.ip_stack + pub_state.ip_street_commit
        );
    }

    #[test]
    fn preflop_limp_gives_bb_option() {
        let mut state = HunlState::new_slumbot_hand();
        let closed = state.apply_action(HunlAction::Call).unwrap();
        assert!(!closed);
        assert_eq!(state.street, HandStreet::Preflop);
        assert_eq!(state.to_act, Seat::Bb);
        assert_eq!(state.to_call(), 0);
        let closed2 = state.apply_action(HunlAction::Check).unwrap();
        assert!(closed2);
        assert_eq!(state.street, HandStreet::Flop);
        assert_eq!(state.to_act, Seat::Bb);
        assert_eq!(state.pot, 200);
    }

    #[test]
    fn bb_ante_and_asymmetric_allin_returns_uncalled_chips() {
        // 20BB with 1BB BB-ante: SB posts 50 (1950 behind), BB posts 100 blind + 100 dead ante (1800 behind).
        let mut st = HunlState::new_hand_with_antes(50, 100, 2_000, 2_000, 0, 100, 0);
        assert_eq!(st.pot, 250);
        assert_eq!(st.sb_street_commit, 50);
        assert_eq!(st.bb_street_commit, 100);
        assert_eq!(st.sb_total_commit, 50);
        assert_eq!(st.bb_total_commit, 200);
        assert_eq!(st.sb_stack, 1_950);
        assert_eq!(st.bb_stack, 1_800);
        assert_eq!(st.to_call(), 50);

        // SB jams full 2000 (100 uncalled over BB's 1900 live max commit), BB calls all-in ->
        // uncalled 100 must be returned to SB so total contested pot = 3900, SB stack = 100, BB stack = 0.
        st.apply_action(HunlAction::BetTo(2_000)).unwrap();
        let closed = st.apply_action(HunlAction::Call).unwrap();
        assert!(closed);
        assert_eq!(st.outcome, HandOutcome::Showdown);
        assert_eq!(st.pot, 3_900);
        assert_eq!(st.sb_total_commit, 1_900);
        assert_eq!(st.bb_total_commit, 2_000);
        assert_eq!(st.sb_stack, 100);
        assert_eq!(st.bb_stack, 0);
        assert_eq!(st.sb_total_commit + st.bb_total_commit, st.pot);
    }
}
