"""Exact 24-way suit-isomorphism permutation tables matching `pokedr-core`.

Card index convention in `pokedr-core`:
    card_idx = rank_idx * 4 + suit_idx
    rank_idx in 0..13 (2..A), suit_idx in 0..4 (c, d, h, s)

Private combo index convention in `pokedr-agent`:
    All 1326 unordered pairs (a, b) with 0 <= a < b < 52 in lexicographical order.
"""

from __future__ import annotations

import itertools
from typing import Tuple

import numpy as np

NUM_CARDS = 52
NUM_COMBOS = 1326


def build_combo_tables() -> Tuple[np.ndarray, np.ndarray]:
    """Return `(combo_cards[1326, 2], pair_to_combo[52, 52])`."""
    combo_cards = np.zeros((NUM_COMBOS, 2), dtype=np.int64)
    pair_to_combo = np.full((NUM_CARDS, NUM_CARDS), -1, dtype=np.int64)
    idx = 0
    for a in range(NUM_CARDS):
        for b in range(a + 1, NUM_CARDS):
            combo_cards[idx, 0] = a
            combo_cards[idx, 1] = b
            pair_to_combo[a, b] = idx
            pair_to_combo[b, a] = idx
            idx += 1
    assert idx == NUM_COMBOS
    return combo_cards, pair_to_combo


def build_24_suit_permutations() -> Tuple[np.ndarray, np.ndarray]:
    """Return `(card_perms[24, 52], combo_perms[24, 1326])`.

    Applying permutation `p` maps source index `i` to destination index `perm[p, i]`,
    or equivalently `x_aug[:, dst] = x[:, src]` via gather `x[:, inv_perm[p]]`.
    We return inverse gather indices so `x_aug = x[..., gather_idx]` is a direct gather!
    """
    combo_cards, pair_to_combo = build_combo_tables()
    suit_perms = list(itertools.permutations(range(4)))  # 24 permutations
    card_gather = np.zeros((24, NUM_CARDS), dtype=np.int64)
    combo_gather = np.zeros((24, NUM_COMBOS), dtype=np.int64)

    for p_idx, sp in enumerate(suit_perms):
        # Forward map: old_suit -> sp[old_suit]
        fwd_card = np.zeros(NUM_CARDS, dtype=np.int64)
        inv_card = np.zeros(NUM_CARDS, dtype=np.int64)
        for r in range(13):
            for s in range(4):
                old_c = r * 4 + s
                new_c = r * 4 + sp[s]
                fwd_card[old_c] = new_c
                inv_card[new_c] = old_c
        card_gather[p_idx] = inv_card

        for c_idx in range(NUM_COMBOS):
            na = int(inv_card[combo_cards[c_idx, 0]])
            nb = int(inv_card[combo_cards[c_idx, 1]])
            combo_gather[p_idx, c_idx] = pair_to_combo[na, nb]

    return card_gather, combo_gather


if __name__ == "__main__":
    cg, kg = build_24_suit_permutations()
    assert cg.shape == (24, 52)
    assert kg.shape == (24, 1326)
    for p in range(24):
        assert len(set(cg[p].tolist())) == 52
        assert len(set(kg[p].tolist())) == 1326
    print("suit_aug self-test passed (24 exact bijections over 52 cards & 1326 combos)")
