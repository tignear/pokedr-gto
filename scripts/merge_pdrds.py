#!/usr/bin/env python3
"""Merge multiple .pdrds (PDRDS001) or .pdrpbs (PDRPBS01) binary shards with zero re-encoding."""

import shutil
import struct
import sys
from pathlib import Path

HEADER_FMT = "<8sIQ"
HEADER_SIZE = struct.calcsize(HEADER_FMT)  # 20 bytes
VALID_MAGICS = (b"PDRDS001", b"PDRPBS01", b"PDRSOB01")


def main() -> None:
    if len(sys.argv) < 4:
        print(f"Usage: {sys.argv[0]} <out_path> <in_shard_1> <in_shard_2> [in_shard_3 ...]", file=sys.stderr)
        sys.exit(2)

    out_path = Path(sys.argv[1])
    in_paths = [Path(p) for p in sys.argv[2:]]

    magic0 = None
    tag0 = None
    rec_size0 = None
    total_count = 0

    for p in in_paths:
        sz = p.stat().st_size
        if sz < HEADER_SIZE:
            raise SystemExit(f"Shard too small: {p} ({sz} bytes)")
        with p.open("rb") as f:
            magic, tag, count = struct.unpack(HEADER_FMT, f.read(HEADER_SIZE))
        if magic not in VALID_MAGICS:
            raise SystemExit(f"Unknown magic {magic!r} in {p}")
        payload = sz - HEADER_SIZE
        if count > 0 and payload % count != 0:
            raise SystemExit(f"Corrupt payload size in {p}: payload={payload}, count={count}")
        rec_size = payload // count if count > 0 else 0
        if magic0 is None:
            magic0, tag0, rec_size0 = magic, tag, rec_size
        else:
            if magic != magic0 or tag != tag0:
                raise SystemExit(f"Header mismatch in {p}: ({magic}, {tag}) != ({magic0}, {tag0})")
            if count > 0 and rec_size0 and rec_size != rec_size0:
                raise SystemExit(f"Record size mismatch in {p}: {rec_size} != {rec_size0}")
        total_count += count

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("wb") as out_f:
        out_f.write(struct.pack(HEADER_FMT, magic0, tag0, total_count))
        for p in in_paths:
            with p.open("rb") as in_f:
                in_f.seek(HEADER_SIZE)
                shutil.copyfileobj(in_f, out_f, length=16 * 1024 * 1024)

    print(
        f"Merged {len(in_paths)} shards -> {out_path} "
        f"(magic={magic0.decode()}, tag={tag0}, count={total_count}, size={out_path.stat().st_size / 1e9:.2f} GB)"
    )


if __name__ == "__main__":
    main()
