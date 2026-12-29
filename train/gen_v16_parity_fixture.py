#!/usr/bin/env python3
"""Generate real cross-language PyTorch <-> Rust `PDRVN016` parity fixtures.

Reads `v16_inputs.bin` exported by Rust (`POKEDR_V16_EXPORT_INPUTS_DIR`), constructs a
deterministic NON-ZERO random-weight `TourneyIcmV16Net` (including NON-ZERO weights across
ALL 8 `TourneyAdapterV16` modules + `c_ko_raw`), exports `v16_rand.pdrvn`, runs exact FP32
`forward_v16(..., u_tie_o, u_tie_i, p_tie_o, p_tie_i)` + `project_conv_gamma_torch`, and
writes `v16_parity.bin` for `pdrvn16_pytorch_rust_bit_parity_gate`.
"""

from __future__ import annotations

import argparse
import struct
from pathlib import Path

import numpy as np
import torch

from model_v16 import TourneyIcmV16Net, project_conv_gamma_torch
from model_v2 import compute_eqv2_features_v14_gpu
from suit_aug import build_combo_tables
from train_v16_tourney import PDRTC2_DTYPE

NUM_COMBOS = 1326


def _read_u32(f) -> int:
    return struct.unpack("<I", f.read(4))[0]


def _read_f32_arr(f, n: int) -> np.ndarray:
    return np.frombuffer(f.read(n * 4), dtype="<f4").copy()


def _init_nonzero_v16_adapter(net: TourneyIcmV16Net, seed: int) -> None:
    """Populate ALL TourneyAdapterV16 parameters with deterministic non-zero weights."""
    g = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for name, p in net.named_parameters():
            if name.startswith(
                (
                    "g_risk_proj.",
                    "c1_ada_risk.",
                    "dec_ada_risk.",
                    "dom_risk.",
                    "nzs_transfer_o.",
                    "nzs_transfer_i.",
                    "ko_head.",
                )
            ):
                p.copy_(torch.randn(p.shape, generator=g, dtype=torch.float32) * 0.15)
        net.c_ko_raw.fill_(0.35)


def main() -> int:
    parser = argparse.ArgumentParser(description="Generate PDRVN016 PyTorch <-> Rust parity fixtures")
    parser.add_argument("--inputs", type=Path, required=True, help="Path to v16_inputs.bin")
    parser.add_argument("--out-dir", type=Path, required=True, help="Output dir for v16_rand.pdrvn + v16_parity.bin")
    parser.add_argument("--seed", type=int, default=20261230)
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device("cpu")

    net = TourneyIcmV16Net(
        global_h=256,
        global_blocks=3,
        context_dim=160,
        combo_h=48,
        num_eq_bins=16,
        num_heads=4,
        num_rounds=2,
        street_tag=3,
        global_in=53,
    ).to(device)
    _init_nonzero_v16_adapter(net, args.seed + 101)
    net.eval()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    model_path = args.out_dir / "v16_rand.pdrvn"
    net.export_pdrvn16(model_path)

    combo_cards = torch.from_numpy(build_combo_tables()[0]).to(device)

    cases = []
    with args.inputs.open("rb") as f:
        n_cases = _read_u32(f)
        for _ in range(n_cases):
            board_ascii = f.read(6)
            board_u8 = np.frombuffer(f.read(6), dtype=np.uint8).copy()
            pot = _read_u32(f)
            oop_stack = _read_u32(f)
            ip_stack = _read_u32(f)
            can_donk = _read_u32(f)
            pko_o, pko_i = struct.unpack("<ff", f.read(8))
            n_other = _read_u32(f)
            other_stacks = _read_f32_arr(f, n_other)
            n_pay = _read_u32(f)
            payouts = _read_f32_arr(f, n_pay)
            oop_r = _read_f32_arr(f, NUM_COMBOS)
            ip_r = _read_f32_arr(f, NUM_COMBOS)
            eq_o = _read_f32_arr(f, NUM_COMBOS)
            eq_i = _read_f32_arr(f, NUM_COMBOS)
            std_o = _read_f32_arr(f, NUM_COMBOS)
            std_i = _read_f32_arr(f, NUM_COMBOS)
            nut_o = _read_f32_arr(f, NUM_COMBOS)
            nut_i = _read_f32_arr(f, NUM_COMBOS)
            eq6_o = _read_f32_arr(f, NUM_COMBOS)
            eq6_i = _read_f32_arr(f, NUM_COMBOS)
            pt_o = _read_f32_arr(f, NUM_COMBOS)
            pt_i = _read_f32_arr(f, NUM_COMBOS)
            tc_raw = f.read(PDRTC2_DTYPE.itemsize)
            assert len(tc_raw) == PDRTC2_DTYPE.itemsize
            tc_rec = np.frombuffer(tc_raw, dtype=PDRTC2_DTYPE, count=1)[0]
            cases.append(
                (
                    board_ascii,
                    board_u8,
                    pot,
                    oop_stack,
                    ip_stack,
                    can_donk,
                    pko_o,
                    pko_i,
                    other_stacks,
                    payouts,
                    oop_r,
                    ip_r,
                    eq_o,
                    eq_i,
                    std_o,
                    std_i,
                    nut_o,
                    nut_i,
                    eq6_o,
                    eq6_i,
                    pt_o,
                    pt_i,
                    tc_rec,
                )
            )

    parity_path = args.out_dir / "v16_parity.bin"
    with parity_path.open("wb") as out_f, torch.no_grad():
        out_f.write(struct.pack("<I", len(cases)))
        for ci, c in enumerate(cases):
            (
                board_ascii,
                board_u8,
                pot,
                oop_stack,
                ip_stack,
                can_donk,
                pko_o,
                pko_i,
                other_stacks,
                payouts,
                oop_r,
                ip_r,
                eq_o,
                eq_i,
                std_o,
                std_i,
                nut_o,
                nut_i,
                eq6_o,
                eq6_i,
                pt_o,
                pt_i,
                tc_rec,
            ) = c
            eff = float(min(oop_stack, ip_stack))
            pot_f = float(max(pot, 1))
            spr = eff / pot_f
            meta = torch.tensor(
                [[
                    float(np.log1p(spr) / 4.0),
                    float(pot_f / max(pot_f + 2.0 * eff, 1.0)),
                    1.0 if int(board_u8[0]) == 3 else 0.0,
                    1.0 if int(board_u8[0]) == 4 else 0.0,
                    1.0 if int(board_u8[0]) == 5 else 0.0,
                    1.0 if can_donk != 0 else 0.0,
                ]],
                dtype=torch.float32,
                device=device,
            )
            boards_t = torch.from_numpy(board_u8[None, :]).to(device)
            oop_norm = oop_r / max(float(oop_r.sum()), 1e-12)
            ip_norm = ip_r / max(float(ip_r.sum()), 1e-12)
            t1 = lambda a: torch.from_numpy(np.array(a[None, :], dtype=np.float32, copy=True)).to(device)
            oop_rt, ip_rt = t1(oop_norm), t1(ip_norm)
            eq_ot, eq_it = t1(eq_o), t1(eq_i)
            std_ot, std_it = t1(std_o), t1(std_i)
            nut_ot, nut_it = t1(nut_o), t1(nut_i)
            eq6_ot, eq6_it = t1(eq6_o), t1(eq6_i)
            pt_ot, pt_it = t1(pt_o), t1(pt_i)

            g_in, f_o, f_i, m_ip, m_oop, pm = compute_eqv2_features_v14_gpu(
                meta, boards_t, oop_rt, ip_rt, eq_ot, eq_it, eq6_ot, eq6_it, std_ot, std_it, nut_ot, nut_it, combo_cards
            )
            wo = oop_rt * m_ip
            wi = ip_rt * m_oop

            ko = t1(tc_rec["kappa_oop"])
            ki = t1(tc_rec["kappa_ip"])
            uo_k = t1(tc_rec["u_o_knots"])
            ui_k = t1(tc_rec["u_i_knots"])
            hull = torch.from_numpy(np.ascontiguousarray(tc_rec["hull_pts"][None, :, :], dtype=np.float32)).to(device)
            s1 = lambda v: torch.tensor([float(v)], dtype=torch.float32, device=device)

            is_chipev = (
                int(tc_rec["regime_tag"]) == 0
                and np.allclose(tc_rec["kappa_oop"], 0.0, atol=1e-7)
                and np.allclose(tc_rec["kappa_ip"], 0.0, atol=1e-7)
                and abs(float(tc_rec["u_tie_o"]) - 0.5) < 1e-6
                and abs(float(tc_rec["u_tie_i"]) - 0.5) < 1e-6
                and abs(float(tc_rec["alpha_ceil_o"]) - 1.0) < 1e-6
                and abs(float(tc_rec["alpha_ceil_i"]) - 1.0) < 1e-6
                and float(tc_rec["delta_ko_raw_o"]) == 0.0
                and float(tc_rec["delta_ko_raw_i"]) == 0.0
            )

            po_raw, pi_raw, _ = net.forward_v16(
                g_in,
                f_o,
                f_i,
                eq_ot,
                eq_it,
                oop_rt,
                ip_rt,
                wo,
                wi,
                combo_cards,
                kappa_oop_14=ko,
                kappa_ip_14=ki,
                u_o_knots=uo_k,
                u_i_knots=ui_k,
                u_o_bust_plus=s1(tc_rec["u_o_bust_plus"]),
                u_o_ko_minus=s1(tc_rec["u_o_ko_minus"]),
                u_i_bust_plus=s1(tc_rec["u_i_bust_plus"]),
                u_i_ko_minus=s1(tc_rec["u_i_ko_minus"]),
                alpha_ceil_o=s1(tc_rec["alpha_ceil_o"]),
                alpha_ceil_i=s1(tc_rec["alpha_ceil_i"]),
                delta_ko_raw_o=s1(tc_rec["delta_ko_raw_o"]),
                delta_ko_raw_i=s1(tc_rec["delta_ko_raw_i"]),
                u_tie_o=s1(tc_rec["u_tie_o"]),
                u_tie_i=s1(tc_rec["u_tie_i"]),
                p_tie_o=pt_ot,
                p_tie_i=pt_it,
            )
            po_p, pi_p = project_conv_gamma_torch(
                po_raw,
                pi_raw,
                wo,
                wi,
                pm,
                s1(tc_rec["u_max_o"]),
                s1(tc_rec["u_max_i"]),
                hull_pts=None if is_chipev else hull,
            )
            po_np = po_p[0].cpu().numpy().astype("<f4")
            pi_np = pi_p[0].cpu().numpy().astype("<f4")
            print(
                f"Generated case {ci} ({board_ascii.decode()} spr={spr:.2f} reg={int(tc_rec['regime_tag'])} "
                f"u_tie=({float(tc_rec['u_tie_o']):.3f},{float(tc_rec['u_tie_i']):.3f}) "
                f"max_p_tie={max(float(pt_o.max()), float(pt_i.max())):.3f}): "
                f"po_mean={float((po_p * wo).sum() / pm):.4f} pi_mean={float((pi_p * wi).sum() / pm):.4f}"
            )

            out_f.write(board_ascii)
            out_f.write(struct.pack("<IIII", pot, oop_stack, ip_stack, can_donk))
            out_f.write(struct.pack("<ff", pko_o, pko_i))
            out_f.write(struct.pack("<I", len(other_stacks)))
            out_f.write(other_stacks.astype("<f4").tobytes())
            out_f.write(struct.pack("<I", len(payouts)))
            out_f.write(payouts.astype("<f4").tobytes())
            out_f.write(oop_r.astype("<f4").tobytes())
            out_f.write(ip_r.astype("<f4").tobytes())
            out_f.write(po_np.tobytes())
            out_f.write(pi_np.tobytes())

    print(f"Wrote {model_path} and {parity_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
