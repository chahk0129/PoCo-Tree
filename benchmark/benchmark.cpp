#include "benchmark/benchmark.h"
#include <fstream>

template <typename K, typename V>
void Benchmark<K, V>::printSummary(const std::string& label, size_t numOps, double elapsedSec) {
    auto ioStats = idx->ioStats();
    auto height = idx->height();
    auto footprintBreakdown = idx->footprintBreakdown();
    auto footprint = footprintBreakdown.leafBytes + footprintBreakdown.nonLeafBytes;
    auto utilization = idx->utilization();

    std::cout << "==================================================" << std::endl;
    std::cout << "[ " << label << " Summary ]" << std::endl;
    std::cout << "  Elapsed Time (sec): " << elapsedSec << std::endl;
    std::cout << "  Throughput (Kops/sec): " << numOps / elapsedSec / 1e3 << std::endl;
    std::cout << "  Total IO Stats (reads/writes): " << ioStats.readOps << " / " << ioStats.writeOps << std::endl;
    std::cout << "  Total IO Traffic (KB): " << ioStats.readBytes / 1024 << " (read), " << ioStats.writeBytes / 1024 << " (write)" << std::endl;
    std::cout << "  Index Height: " << height << std::endl;
    std::cout << "  Footprint (MB): " << footprint / 1024.0 / 1024.0 << " MB"
               << " (leaf: " << footprintBreakdown.leafBytes / 1024.0 / 1024.0 << " MB, non-leaf: "
               << footprintBreakdown.nonLeafBytes / 1024.0 / 1024.0 << " MB)" << std::endl;
    std::cout << "  Utilization (%): " << utilization * 100 << " %" << std::endl;
#ifdef SMO_STATS
    SMOStats smo;
    if (idx->smoStats(smo))
        std::cout << "  SMO Counts (leaf grow/split/redistribute, internal grow/split/redistribute, root split): "
                  << smo.leafGrow << " / " << smo.leafSplit << " / " << smo.leafRedistribute << ", "
                  << smo.internalGrow << " / " << smo.internalSplit << " / " << smo.internalRedistribute << ", "
                  << smo.rootSplit << std::endl;
    if (idx->smoStats(smo)) {
        const std::pair<const char*, const SMOVolume*> vols[] = {
            {"leafGrow", &smo.leafGrowVol}, {"leafSplit", &smo.leafSplitVol},
            {"leafRedistribute", &smo.leafRedistributeVol}, {"internalGrow", &smo.internalGrowVol},
            {"internalSplit", &smo.internalSplitVol}, {"internalRedistribute", &smo.internalRedistributeVol},
            {"rootSplit", &smo.rootSplitVol}};
        std::cout << "  SMO Volume (moved entries / moved bytes / pages written):";
        for (const auto& [name, v] : vols)
            std::cout << " " << name << "=" << v->movedEntries << "/" << v->movedBytes << "/" << v->pagesWritten;
        std::cout << std::endl;
    }
#endif
    if (g_bufferPool->enabled()) {
        const auto& bp = g_bufferPool->getStats();
        const uint64_t totalLookups = bp.hits + bp.misses;
        const double hitRate = totalLookups > 0 ? (100.0 * bp.hits / totalLookups) : 0.0;
        std::cout << "  Buffer Pool: hits=" << bp.hits << ", misses=" << bp.misses
                   << ", hit rate=" << hitRate << "%, evictions=" << bp.evictions << std::endl;
    }
    std::cout << "==================================================" << std::endl;
}

template <typename K, typename V>
void Benchmark<K, V>::printKeyStats(const std::string& label) {
    const auto levels = idx->keyStats();
    if (levels.empty()) {
        std::cout << "[ " << label << " Key Stats ] not supported by this index" << std::endl;
        return;
    }
    std::cout << "[ " << label << " Key Stats ]" << std::endl;
    for (size_t i = 0; i < levels.size(); ++i) {
        const auto& l = levels[i];
        std::cout << "  [keyStats] Level " << i << " (" << (l.leaf ? "leaf" : "non-leaf") << "): nodes=" << l.nodes
                  << ", pages=" << l.pages << ", entries=" << l.entries
                  << ", avgEntriesPerNode=" << static_cast<double>(l.entries) / l.nodes
                  << ", avgEntriesPerPage=" << static_cast<double>(l.entries) / l.pages << std::endl;
    }
}

template <typename K, typename V>
std::vector<std::pair<K, V>> Benchmark<K, V>::loadKeysFromFile(const std::string& path, size_t num) {
    std::ifstream file(path, std::ios::binary);
    if (!file.is_open()) {
        std::cerr << "unable to open " << path << std::endl;
        exit(EXIT_FAILURE);
    }
    uint64_t fileCount = 0;
    file.read(reinterpret_cast<char*>(&fileCount), sizeof(uint64_t));
    size_t toRead = std::min(num, static_cast<size_t>(fileCount));
    if (toRead < num)
        std::cerr << "warning: requested " << num << " keys but " << path
                   << " only has " << fileCount << std::endl;

    std::vector<K> keys(toRead);
    file.read(reinterpret_cast<char*>(keys.data()), toRead * sizeof(K));
    file.close();

    std::vector<std::pair<K, V>> data;
    data.reserve(toRead);
    for (auto& k : keys)
        data.push_back({k, static_cast<V>(k)});
    return data;
}

template <typename K, typename V>
void Benchmark<K, V>::runLoad(KeyDistribution keyDist, size_t num, bool insertLoad, const std::string& inputPath,
                              size_t insertReserve, bool appendInserts) {
    const bool usingInputFile = !inputPath.empty() && keyDist != KeyDistribution::TIMESTAMP;
    std::cout << "Begin Load (" << keyDistributionName(keyDist) << ", num=" << num
              << (insertLoad ? ", via insert()" : ", via bulkLoad()")
              << (usingInputFile ? ", from " + inputPath : "") << ")" << std::endl;
    if (!usingInputFile)
        insertReserve = 0; // synthetic keys are generated on demand, nothing to hold back

    std::vector<std::pair<K, V>> data;
    bool needsSortForBulkLoad = true;
    if (usingInputFile) {
        data = loadKeysFromFile(inputPath, num);
        for (const auto& kv : data)
            lastKey = std::max(lastKey, kv.first); // new keys past the dataset can never collide with it

        const size_t reserve = std::min(insertReserve, data.size());
        if (reserve >= data.size() && reserve > 0) {
            std::cerr << "Error: holding back " << reserve << " keys for the operations phase's inserts"
                      << " leaves nothing of the " << data.size() << " keys read to load; raise --loadNum"
                      << " or lower --runNum/--insert" << std::endl;
            exit(EXIT_FAILURE);
        }
        if (appendInserts) {
            // The tail of a sorted file is exactly the keys right after the loaded ones, so no
            // shuffle: the held-back tail, kept in order, turns every insert into an append.
            const bool sorted = std::is_sorted(data.begin(), data.end(),
                                               [](const auto& a, const auto& b) { return a.first < b.first; });
            if (!sorted) {
                std::cerr << "Error: --appendInserts needs a sorted dataset, " << inputPath << " is not" << std::endl;
                exit(EXIT_FAILURE);
            }
        }
        // Shuffle first (fixed seed) so the held-back keys are a uniform sample of the dataset --
        // the file is sorted, so taking its tail would turn every insert into an append.
        else if (reserve > 0 || keyDist == KeyDistribution::RANDOM) {
            std::mt19937_64 rng(42);
            std::shuffle(data.begin(), data.end(), rng);
        }
        insertPool.clear();
        insertPoolPos = 0;
        for (size_t i = data.size() - reserve; i < data.size(); i++)
            insertPool.push_back(data[i].first);
        data.resize(data.size() - reserve);

        if (appendInserts)
            needsSortForBulkLoad = false; // already in sorted file order
        else if (keyDist == KeyDistribution::SEQUENTIAL) {
            std::sort(data.begin(), data.end(), [](const auto& a, const auto& b) { return a.first < b.first; });
            std::sort(insertPool.begin(), insertPool.end());
            needsSortForBulkLoad = false;
        }
        // RANDOM: needsSortForBulkLoad stays true: bulkLoad/the insertLoad bootstrap slice still
        // needs a sorted view regardless of the shuffle used for the actual insert order.
        if (reserve > 0)
            std::cout << "  Loading " << data.size() << " keys; holding back " << reserve
                      << " for the operations phase's inserts" << std::endl;
    } else {
        data.reserve(num);
        for (size_t i = 0; i < num; i++) {
            K key = getNextKey(keyDist);
            data.push_back({key, static_cast<V>(key)});
        }
        // bulkLoad requires sorted, unique keys regardless of distribution.
        std::sort(data.begin(), data.end(), [](const auto& a, const auto& b) { return a.first < b.first; });
        needsSortForBulkLoad = false;
    }

    allKeys.reserve(allKeys.size() + data.size());
    allKeys.insert(allKeys.end(), data.begin(), data.end());
    keyValueMap.reserve(keyValueMap.size() + data.size());
    keyValueMap.insert(data.begin(), data.end());

    idx->resetIOStats();
#ifdef SMO_STATS
    idx->resetSMOStats();
#endif
    g_bufferPool->resetStats();
    clock.start();
    if (insertLoad) {
        // Some indexes (e.g. poco_tree, poco_tree_compressed, alex) have no from-scratch
        // init() of their own -- a fresh instance only gets a valid root/leaf structure through
        // bulkLoad() itself. Bootstrap with a small (1/10) bulkLoad first so insert() always has
        // a real tree to land on, then insert the rest one at a time (in `data`'s own order --
        // meaningful when inputPath's RANDOM shuffle applies; sorted ascending otherwise).
        const size_t bootstrapCount = std::min(data.size(), std::max<size_t>(1, data.size() / 10));
        std::vector<std::pair<K, V>> bootstrap(data.begin(), data.begin() + bootstrapCount);
        if (needsSortForBulkLoad)
            std::sort(bootstrap.begin(), bootstrap.end(), [](const auto& a, const auto& b) { return a.first < b.first; });
        idx->bulkLoad(bootstrap);
        for (size_t i = bootstrapCount; i < data.size(); i++)
            idx->insert(data[i].first, data[i].second);
    } else if (needsSortForBulkLoad) {
        std::vector<std::pair<K, V>> sorted(data);
        std::sort(sorted.begin(), sorted.end(), [](const auto& a, const auto& b) { return a.first < b.first; });
        idx->bulkLoad(sorted);
    } else {
        idx->bulkLoad(data);
    }
    clock.stop();

    printSummary("Load", data.size(), clock.durationSec());
}

template <typename K, typename V>
void Benchmark<K, V>::runOperations(size_t num, const options_t& options) {
    assert(!allKeys.empty()); // must have a prior runLoad to seed existing keys for update/lookup/scan/delete

    // Enable the buffer pool only now, empty: nothing cached during the load phase can be stale.
    g_bufferPool->setCapacity(bufferPoolPages);

    // The buffer pool never invalidates on write, so a run mixing
    // it with any structural-change op can silently serve stale cached pages afterward.
    // Deliberately just a warning, not a hard failure -- this is a benchmarking tool, and a
    // load-then-pure-lookup/scan protocol (the intended use) never hits this path.
    // Leaf pages are cacheable too, so every update() that mutates leaf data can leave a stale
    // copy behind, not just structural changes (grow/split/redistribute/rebuild).
    if (g_bufferPool->enabled() && (options.insertRatio + options.updateRatio + options.deleteRatio) > 0.0) {
        std::cerr << "Warning: --bufferPool is enabled together with a nonzero insert/update/delete "
                     "ratio in this run -- cached pages (leaf and non-leaf alike) are never "
                     "invalidated, so results may be stale after ANY insert/update/delete in this "
                     "run, not just a structural change (grow/split/redistribute/rebuild). "
                     "The buffer pool is only meant to be benchmarked with pure lookup/scan "
                     "workloads run after a separate load phase." << std::endl;
    }

    std::cout << "Begin Operations (insert=" << options.insertRatio << ", update=" << options.updateRatio
              << ", lookup=" << options.lookupRatio << ", scan=" << options.scanRatio
              << ", scanRatio2=" << options.scanRatio2
              << ", delete=" << options.deleteRatio << ")" << std::endl;

    size_t numInsert = 0, numUpdate = 0, numLookup = 0, numScan = 0, numScan2 = 0,
           numDelete = 0, numSkipped = 0;
    int lookupMismatches = 0, scanMismatches = 0, deleteMismatches = 0;
    const int insertCutoff = static_cast<int>(options.insertRatio * RAND_MAX);
    const int updateCutoff = insertCutoff + static_cast<int>(options.updateRatio * RAND_MAX);
    const int lookupCutoff = updateCutoff + static_cast<int>(options.lookupRatio * RAND_MAX);
    const int scanCutoff = lookupCutoff + static_cast<int>(options.scanRatio * RAND_MAX);
    const int scan2Cutoff = scanCutoff + static_cast<int>(options.scanRatio2 * RAND_MAX);
    // remainder up to RAND_MAX (ratios validated by Parser::parse to sum to 1.0) is the delete ratio

    idx->resetIOStats();
#ifdef SMO_STATS
    idx->resetSMOStats();
#endif
    g_bufferPool->resetStats();
    clock.start();
    for (size_t i = 0; i < num; i++) {
        int r = rand();
        if (r < insertCutoff) { // insert: brand-new key
            K key = getNextKey(options.keyDist);
            V value = static_cast<V>(key);
            idx->insert(key, value);
            allKeys.push_back({key, value});
            keyValueMap[key] = value;
            ++numInsert;
            continue;
        }

        // every other op needs an existing key; delete can drain allKeys, so guard here
        if (allKeys.empty()) {
            ++numSkipped;
            continue;
        }
        size_t pick = rand() % allKeys.size();

        if (r < updateCutoff) { // update: re-insert an existing key with a new value
            auto& kv = allKeys[pick];
            V newValue = static_cast<V>(rdtsc());
            idx->insert(kv.first, newValue);
            kv.second = newValue;
            keyValueMap[kv.first] = newValue;
            ++numUpdate;
        }
        else if (r < lookupCutoff) { // lookup: find an existing key
            const auto& kv = allKeys[pick];
            V v;
            bool ret = idx->find(kv.first, v);
            if (!ret || v != kv.second) lookupMismatches++;
            ++numLookup;
        }
        else if (r < scanCutoff) { // scan: range scan starting at an existing key
            const auto& kv = allKeys[pick];
            std::vector<V> results;
            int numFound = idx->scan(kv.first, static_cast<int>(options.scanRange), results);
            if (numFound == 0 || results[0] != kv.second) scanMismatches++;
            ++numScan;
        }
        else if (r < scan2Cutoff) { // scanRatio2: independent second fixed-size scan
            const auto& kv = allKeys[pick];
            std::vector<V> results;
            int numFound = idx->scan(kv.first, static_cast<int>(options.scanRange2), results);
            if (numFound == 0 || results[0] != kv.second) scanMismatches++;
            ++numScan2;
        }
        else { // delete: remove an existing key
            K key = allKeys[pick].first;
            bool ret = idx->remove(key);
            if (!ret) deleteMismatches++;
            keyValueMap.erase(key);
            allKeys[pick] = allKeys.back(); // swap-and-pop: sampling order doesn't matter
            allKeys.pop_back();
            ++numDelete;
        }
    }
    clock.stop();

    std::cout << "  Operations: " << num << " (insert=" << numInsert << ", update=" << numUpdate
              << ", lookup=" << numLookup << ", scan=" << numScan << ", scan2=" << numScan2
              << ", delete=" << numDelete << ")" << std::endl;
    if (insertPoolExhausted != 0)
        std::cout << "  Insert ops beyond the reserved dataset keys (used keys above the dataset's max): "
                  << insertPoolExhausted << std::endl;
    if (numSkipped != 0)
        std::cout << "  Skipped (ran out of existing keys): " << numSkipped << std::endl;
    printSummary("Operations", num, clock.durationSec());
    if (lookupMismatches != 0)
        std::cerr << "Warning: " << lookupMismatches << " lookups not found or value mismatch" << std::endl;
    if (scanMismatches != 0)
        std::cerr << "Warning: " << scanMismatches << " scans not found or value mismatch" << std::endl;
    if (deleteMismatches != 0)
        std::cerr << "Warning: " << deleteMismatches << " deletes reported key not found" << std::endl;
}

template <typename K, typename V>
void Benchmark<K, V>::runPhases(const options_t& options) {
    assert(!allKeys.empty()); // must have a prior runLoad to seed the sampling pool

    // The buffer pool is switched per phase (see below), never on during a phase with inserts.

    enum : uint8_t { OP_INSERT, OP_LOOKUP, OP_SCAN };
    for (size_t phaseIdx = 0; phaseIdx < options.phases.size(); phaseIdx++) {
        const Phase& phase = options.phases[phaseIdx];
        const size_t numInsert = phaseInsertCount(phase, options);
        const size_t numLookup = phaseLookupCount(phase, options);
        const size_t numScan = phaseScanCount(phase, options);
        const size_t scanRange = phase.scanRange ? phase.scanRange : options.scanRange;

        // Frozen for this phase: lookups/scans never target keys this phase inserts itself.
        const size_t pool = allKeys.size();
        if (numScan > 0 && pool < scanRange) {
            std::cerr << "Error: scan phase needs at least " << scanRange << " keys, only " << pool << " present" << std::endl;
            exit(EXIT_FAILURE);
        }
        std::mt19937_64 rng(42 + phaseIdx);
        std::uniform_int_distribution<size_t> lookupPick(0, pool - 1);
        std::uniform_int_distribution<size_t> scanPick(0, pool >= scanRange ? pool - scanRange : 0);

        // Exact op counts, interleaved in a fixed-seed shuffled order (a no-op for pure phases).
        std::vector<uint8_t> ops;
        ops.reserve(phase.num);
        ops.insert(ops.end(), numInsert, OP_INSERT);
        ops.insert(ops.end(), numLookup, OP_LOOKUP);
        ops.insert(ops.end(), numScan, OP_SCAN);
        std::shuffle(ops.begin(), ops.end(), rng);

        // The buffer pool never invalidates on write, so a phase
        // with inserts runs with it disabled (dropping whatever it held): inserts go straight to the
        // index file. A read-only phase re-enables it, empty, if it is off; a cold_ phase always
        // starts with it empty (the OS page cache is left as is).
        if (numInsert > 0)
            g_bufferPool->setCapacity(0);
        else if (phase.cold || !g_bufferPool->enabled())
            g_bufferPool->setCapacity(bufferPoolPages);

        const std::string label = "Phase " + std::to_string(phaseIdx + 1) + " " + (phase.cold ? "cold_" : "")
                                  + phaseTypeName(phase.type);
        std::cout << "Begin " << label << " (num=" << phase.num << ", insert=" << numInsert << ", lookup="
                  << numLookup << ", scan=" << numScan << " x " << scanRange << ", sampling pool=" << pool
                  << " keys)" << std::endl;

        const size_t exhaustedBefore = insertPoolExhausted;
        int lookupMismatches = 0, scanMismatches = 0;
        std::vector<V> results;
        idx->resetIOStats();
#ifdef SMO_STATS
        idx->resetSMOStats();
#endif
        g_bufferPool->resetStats();
        clock.start();
        for (uint8_t op : ops) {
            if (op == OP_INSERT) {
                K key = getNextKey(options.keyDist);
                V value = static_cast<V>(key);
                idx->insert(key, value);
                allKeys.push_back({key, value});
                keyValueMap[key] = value;
            }
            else if (op == OP_LOOKUP) {
                const auto& kv = allKeys[lookupPick(rng)];
                V v;
                bool ret = idx->find(kv.first, v);
                if (!ret || v != kv.second) lookupMismatches++;
            }
            else { // OP_SCAN
                const auto& kv = allKeys[scanPick(rng)];
                results.clear();
                int numFound = idx->scan(kv.first, static_cast<int>(scanRange), results);
                if (numFound != static_cast<int>(scanRange) || results[0] != kv.second) scanMismatches++;
            }
        }
        clock.stop();

        if (insertPoolExhausted != exhaustedBefore)
            std::cout << "  Insert ops beyond the reserved dataset keys (used keys above the dataset's max): "
                      << insertPoolExhausted - exhaustedBefore << std::endl;
        printSummary(label, phase.num, clock.durationSec());
        if (phaseIdx + 1 == options.keyStatsAfter)
            printKeyStats(label);
        if (lookupMismatches != 0)
            std::cerr << "Warning: " << label << ": " << lookupMismatches << " lookups not found or value mismatch" << std::endl;
        if (scanMismatches != 0)
            std::cerr << "Warning: " << label << ": " << scanMismatches << " scans short or value mismatch" << std::endl;
    }
}

template class Benchmark<Key, Value>;
