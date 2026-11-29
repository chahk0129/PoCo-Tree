# PoCo-Tree

PoCo-Tree (Pointer-Coalesced Tree) is a lightweight disk-based B+-tree that coalesces the child
pointers of contiguous pages into a single pointer per block, reducing the index footprint while
lookups still read only the page they need. PoCo-Tree can also compress keys within each page to
shrink its footprint further.

## Directory layout

```
benchmark/     benchmark driver
index/         PoCo-Tree (poco_tree, poco_tree_compressed) and baselines
               (btree, btree_compressed, pgm, fiting_tree, ALEX, lipp)
compression/   key codecs
system/        file, page and buffer-pool management
util/          option parsing and helpers
test/          benchmark entry point and tests
scripts/       setup, dataset download and experiment scripts
```

## Prerequisites

Linux (x86-64), a C++17 compiler and CMake 3.16+. On Debian/Ubuntu:

```bash
./scripts/install.sh
```

## Build

```bash
cmake -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j
```

Build options include `KEY_CODEC` (`FOR`, `DBP`), `POCO_SPLIT_POLICY`, `POCO_REDISTRIBUTION`,
`POCO_MAX_PAGES` and `SMO_STATS`; see `CMakeLists.txt`.

## Datasets

```bash
./scripts/download.sh                      # SOSD datasets into ./data
```

## Run

A single benchmark run:

```bash
./build/benchmark --index pocotree --keyDistribution timestamp \
    --loadNum 10000000 --runNum 1000000 --lookup 1.0 --output /path/to/disk
```

See `./build/benchmark --help` for all options.

Experiments live in `scripts/experiments/` and are configured with environment variables (listed at
the top of each script). Logs are written to `results/`.

```bash
DISKS=/path/to/disk ./scripts/experiments/two_round.sh
EXPERIMENTS="two_round compression" DISKS=/path/to/disk ./scripts/run_all.sh
```
