#pragma once
#include <string>
#include <vector>
#include <cmath>
#include <iostream>
#include "system/global.h"

// One step of a --phases run (see Benchmark::runPhases): LOOKUP/SCAN/INSERT are pure workloads;
// BALANCED mixes inserts/lookups/scans by the --insert/--lookup/--scan ratios.
enum class PhaseType { LOOKUP, SCAN, INSERT, BALANCED };

struct Phase {
    PhaseType type;
    size_t num;
    size_t scanRange = 0; // SCAN only ("scan:<num>@<range>"); 0 = use options_t::scanRange
    // LOOKUP/SCAN only ("cold_lookup:<num>"): start with an empty buffer pool.
    bool cold = false;
};

struct options_t {
    KeyDistribution keyDist = KeyDistribution::RANDOM;
    IndexType indexType = IndexType::POCO_TREE;
    // IndexType indexType = IndexType::BTREE;
    size_t numOps = 100000; // default for both loadNum and runNum when they aren't given
    // Keys loaded in the load phase / operations run in the operations phase. 0 = use numOps. When
    // keys come from an --input dataset and the operations phase includes inserts, the last
    // ceil(insertRatio * runNum) of the loadNum keys read are held back from the load to serve as
    // those inserts' new keys, so the index is loaded with loadNum - that many.
    size_t loadNum = 0;
    size_t runNum = 0;

    // operation ratios for the mixed workload (test/run.cpp); must sum to 1.0
    double insertRatio = 0.0;
    double updateRatio = 0.0;
    double lookupRatio = 1.0;
    double scanRatio = 0.0;
    double deleteRatio = 0.0;
    size_t scanRange = 100; // number of entries requested per scan op
    // A second, independent scan ratio/range pair -- lets one mixed run combine two distinct scan
    // sizes (e.g. --scan/--scanRange for a short-range scan, this pair for a long-range scan)
    // instead of being limited to a single scan size per run.
    double scanRatio2 = 0.0;
    size_t scanRange2 = 1000;
    bool loadOnly = false; // skip runOperations entirely, just load and stop
    double fillFactor = 1.0; // target fill factor for bulk load (see system/global.h's kLoadFactor)
    bool insertLoad = false; // load via a per-key insert() loop instead of bulkLoad()
    std::string output = ""; // directory to write the index's .db file into (e.g. an HDD/SSD mount point)
    std::string input = ""; // path to an existing SOSD-format binary dataset to load keys from instead of synthetic generation

    // Bounded-capacity LRU page cache -- see system/buffer_pool.h. Disabled by default;
    // bufferPoolPages only matters when
    // bufferPool is true.
    bool bufferPool = false;
    size_t bufferPoolPages = 1024;
    // Cache only non-leaf pages (leaf accesses still consult the pool, so they count as misses).
    // Honored by poco_tree only; every other index ignores it.
    bool bufferPoolNonLeafOnly = false;

    // Multi-phase run on one loaded index (--phases "lookup:1000000,scan:10000,insert:50000000,
    // balanced:1000000"), run in order after the load instead of the single runOperations phase.
    std::vector<Phase> phases;
    // With --input: bulk load the file's first loadNum keys and hand out the file's NEXT keys, in
    // file (sorted) order, as the insert keys -- every insert is an append -- instead of shuffling
    // and holding back a uniform sample of the loadNum keys read.
    bool appendInserts = false;
    // With --phases: print the index's per-level keyStats() once, right after this (1-based) phase;
    // 0 = never.
    size_t keyStatsAfter = 0;
};

// Exact per-phase op counts: BALANCED splits num by the insert/lookup ratios (rounded) and gives
// the remainder to scans, so the insert count -- and so the keys reserved for it -- is exact.
inline size_t phaseInsertCount(const Phase& phase, const options_t& opt) {
    if (phase.type == PhaseType::INSERT) return phase.num;
    if (phase.type == PhaseType::BALANCED) return static_cast<size_t>(std::llround(opt.insertRatio * phase.num));
    return 0;
}

inline size_t phaseLookupCount(const Phase& phase, const options_t& opt) {
    if (phase.type == PhaseType::LOOKUP) return phase.num;
    if (phase.type == PhaseType::BALANCED) return static_cast<size_t>(std::llround(opt.lookupRatio * phase.num));
    return 0;
}

inline size_t phaseScanCount(const Phase& phase, const options_t& opt) {
    if (phase.type == PhaseType::SCAN) return phase.num;
    if (phase.type == PhaseType::BALANCED) return phase.num - phaseInsertCount(phase, opt) - phaseLookupCount(phase, opt);
    return 0;
}

inline std::string phaseTypeName(PhaseType type) {
    switch (type) {
        case PhaseType::LOOKUP: return "lookup";
        case PhaseType::SCAN: return "scan";
        case PhaseType::INSERT: return "insert";
        case PhaseType::BALANCED: return "balanced";
    }
    return "unknown";
}

inline std::ostream& operator<<(std::ostream& os, const options_t& opt){
    os << "Benchmark Options:\n";
    return os;
}