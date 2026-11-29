#!/usr/bin/env python3
"""Writes an SOSD-format dataset of unique, uniformly random uint64 keys, in random order.

Usage: gen_uniform_dataset.py [out_path] [--num N] [--seed S]
Default out_path: <repo>/data/uniform_200M_uint64 (where download.sh puts the SOSD datasets); default --num 200M, --seed 42.

SOSD format: a uint64 key count, then count little-endian uint64 keys. Keys are drawn uniformly
from [1, 2^64 - 2] -- 0 and UINT64_MAX are left out, since PoCo-Tree uses
std::numeric_limits<K>::max() as the rightmost leaf's max-key sentinel. Duplicates (expected ~0.001
at 200M) are dropped and topped up, so the file holds exactly --num distinct keys.

The keys are shuffled (seeded by --seed) before writing, so any prefix of the file -- e.g. the
first loadNum keys benchmark --input reads -- is itself a uniform sample of the whole 64-bit key
space. Not usable with --appendInserts, which needs a sorted file; benchmark sorts the loaded keys
itself before bulkLoad in every other mode. Sorted first, then shuffled, so the output depends only
on --seed, not on set iteration order.
Pure standard library (no numpy); takes ~15 minutes and ~15 GB of RAM at 200M keys.
"""
import argparse
import os
import array
import random
import sys

U64_MAX = (1 << 64) - 1


def main():
    ap = argparse.ArgumentParser()
    default_out = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data",
                               "uniform_200M_uint64")
    ap.add_argument("out", nargs="?", default=default_out)
    ap.add_argument("--num", type=int, default=200_000_000)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    rng = random.Random(args.seed)
    draw = lambda: rng.randint(1, U64_MAX - 1)
    keys = set()
    while len(keys) < args.num:
        need = args.num - len(keys)
        keys.update(draw() for _ in range(need))
        print(f"{len(keys)} / {args.num} distinct keys", file=sys.stderr)
    ordered = sorted(keys)
    del keys
    rng.shuffle(ordered)
    out = array.array("Q", ordered)
    del ordered
    if sys.byteorder != "little":
        out.byteswap()
    with open(args.out, "wb") as f:
        f.write(len(out).to_bytes(8, "little"))
        out.tofile(f)
    print(f"wrote {len(out)} keys to {args.out}")


if __name__ == "__main__":
    main()
