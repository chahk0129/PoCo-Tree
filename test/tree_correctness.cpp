// Whole-tree correctness check for the compressed indexes, against a std::map oracle. Exercises
// whichever key codec this binary was configured with (cmake -DKEY_CODEC=...), so running it from
// both a DDRLE and a FOR build checks that swapping the codec leaves every index's observable
// behaviour unchanged.
//
// Scenarios per (index, key distribution):
//   bulk    -- bulkLoad everything, then verify
//   mixed   -- bulkLoad half (every other key), insert the other half in random order (middle
//              inserts -> splices/splits), then append keys beyond the max (tail inserts), then
//              update a sample of existing keys
//   inserts -- bulkLoad a handful of keys, then build the whole tree by random-order insert()
// Verify = every key found with its current value, a sample of absent keys not found, and scans
// from random (present and absent) start keys matching the oracle's next `num` values.
//
// Usage: tree_correctness [numKeys=200000] [dataDir=.] [indexFilter] [distFilter]
// (filters: exact match on the index / distribution names below; empty = all)
#include "system/global.h"
#include "system/manager.h"
#include "system/buffer_pool.h"
#include "index/wrapper.h"

#include <algorithm>
#include <cstdlib>
#include <iostream>
#include <map>
#include <random>
#include <set>
#include <vector>

static std::mt19937_64 rng(2026);
static int g_failures = 0;

static Value valueOf(Key k, int version) { return k * 2654435761ULL + static_cast<Value>(version); }

static std::vector<Key> genKeys(const std::string& dist, size_t n) {
    std::set<Key> s;
    if (dist == "sequential") {
        std::vector<Key> v(n);
        for (size_t i = 0; i < n; ++i) v[i] = 1 + i;
        return v;
    }
    if (dist == "gaps") { // random gaps, 1..2^20
        std::vector<Key> v(n);
        Key x = 1;
        for (size_t i = 0; i < n; ++i) { x += 1 + rng() % (1u << 20); v[i] = x; }
        return v;
    }
    if (dist == "timestamp") { // regular stride with jitter and rare jumps
        std::vector<Key> v(n);
        Key x = 1600000000000000000ULL;
        for (size_t i = 0; i < n; ++i) { x += 1000 + rng() % 64 + ((rng() % 211 == 0) ? 50000000 : 0); v[i] = x; }
        return v;
    }
    // uniform over (almost) the whole 64-bit space -- wide slots; keep clear of the very top so
    // append inserts above the max still have room.
    while (s.size() < n) s.insert(1 + (rng() >> 2));
    return std::vector<Key>(s.begin(), s.end());
}

static void verify(Index<Key, Value>* idx, const std::map<Key, Value>& oracle, const std::string& tag) {
    int bad = 0;
    for (auto& [k, v] : oracle) {
        Value got = 0;
        if (!idx->find(k, got) || got != v) {
            if (bad++ < 5)
                std::cerr << "  [" << tag << "] find(" << k << ") -> " << (idx->find(k, got) ? "wrong value" : "missing") << "\n";
        }
    }
    // absent keys
    std::vector<Key> keys;
    keys.reserve(oracle.size());
    for (auto& kv : oracle) keys.push_back(kv.first);
    for (int t = 0; t < 2000; ++t) {
        const Key k = keys[rng() % keys.size()] + 1;
        if (oracle.count(k)) continue;
        Value got;
        if (idx->find(k, got)) {
            if (bad++ < 5) std::cerr << "  [" << tag << "] find(" << k << ") found an absent key\n";
        }
    }
    // scans
    for (int t = 0; t < 500; ++t) {
        Key start = keys[rng() % keys.size()];
        if (t & 1) start += 1; // usually absent: scan must start at the next present key
        if (t == 0) start = 0;
        const int num = 1 + static_cast<int>(rng() % 300);
        std::vector<Value> got;
        idx->scan(start, num, got);
        std::vector<Value> want;
        for (auto it = oracle.lower_bound(start); it != oracle.end() && static_cast<int>(want.size()) < num; ++it)
            want.push_back(it->second);
        if (got != want) {
            if (bad++ < 5)
                std::cerr << "  [" << tag << "] scan(" << start << ", " << num << ") returned " << got.size()
                          << " values, expected " << want.size() << "\n";
        }
    }
    // poco_tree_compressed also has a key-bounded range scan(startKey, endKey) (not part of the
    // Index interface) -- check it the same way.
    if (auto* bb = dynamic_cast<PocoTreeCompressedIndex<Key, Value>*>(idx)) {
        for (int t = 0; t < 500; ++t) {
            Key start = keys[rng() % keys.size()] + (t & 1);
            const size_t span = 1 + rng() % 400;
            auto it0 = oracle.lower_bound(start);
            Key end = start;
            {
                auto it = it0;
                for (size_t j = 0; j < span && it != oracle.end(); ++j, ++it) end = it->first;
                if (t & 2) end += 1; // end key usually absent too
            }
            std::vector<Value> got;
            bb->getUnderlyingTreeTEMP()->scan(start, end, got);
            std::vector<Value> want;
            for (auto it = it0; it != oracle.end() && it->first <= end; ++it) want.push_back(it->second);
            if (got != want) {
                if (bad++ < 5)
                    std::cerr << "  [" << tag << "] rangeScan(" << start << ", " << end << ") returned " << got.size()
                              << " values, expected " << want.size() << "\n";
            }
        }
    }
    if (bad) {
        std::cerr << "  [" << tag << "] " << bad << " mismatches\n";
        ++g_failures;
    }
}

static Index<Key, Value>* fresh(IndexType type) {
    delete g_manager;
    g_manager = new Manager<Key, Value>();
    auto idx = Index<Key, Value>::create(type);
    g_manager->setIndex(idx);
    return idx;
}

int main(int argc, char** argv) {
    const size_t n = argc > 1 ? std::strtoull(argv[1], nullptr, 10) : 200000;
    if (argc > 2) kDataFile = std::string(argv[2]) + "/tree_correctness.db";
#if defined(KEY_CODEC_FOR)
    std::cout << "key codec: FOR\n";
#elif defined(KEY_CODEC_DBP)
    std::cout << "key codec: DBP\n";
#endif
    g_bufferPool = new BufferPool(0);

    const std::vector<std::pair<std::string, IndexType>> indexes = {
        {"btreecompressed", IndexType::BTREE_COMPRESSED},
        {"pocotreecompressed", IndexType::POCO_TREE_COMPRESSED},
    };
    const std::vector<std::string> dists = {"sequential", "gaps", "timestamp", "uniform"};

    const std::string indexFilter = argc > 3 ? argv[3] : "";
    const std::string distFilter = argc > 4 ? argv[4] : "";
    for (auto& [iname, itype] : indexes) {
        if (!indexFilter.empty() && iname != indexFilter) continue;
        for (auto& dist : dists) {
            if (!distFilter.empty() && dist != distFilter) continue;
            const auto keys = genKeys(dist, n);

            { // bulk
                std::map<Key, Value> oracle;
                std::vector<std::pair<Key, Value>> data;
                for (Key k : keys) { data.push_back({k, valueOf(k, 0)}); oracle[k] = valueOf(k, 0); }
                auto idx = fresh(itype);
                idx->bulkLoad(data);
                verify(idx, oracle, iname + "/" + dist + "/bulk");
                delete idx;
            }
            { // mixed
                std::map<Key, Value> oracle;
                std::vector<std::pair<Key, Value>> data;
                std::vector<Key> later;
                for (size_t i = 0; i < keys.size(); ++i) {
                    if (i % 2 == 0) { data.push_back({keys[i], valueOf(keys[i], 0)}); oracle[keys[i]] = valueOf(keys[i], 0); }
                    else later.push_back(keys[i]);
                }
                auto idx = fresh(itype);
                idx->bulkLoad(data);
                std::shuffle(later.begin(), later.end(), rng);
                for (Key k : later) { idx->insert(k, valueOf(k, 1)); oracle[k] = valueOf(k, 1); }
                Key x = keys.back();
                for (size_t i = 0; i < n / 10; ++i) { x += 1 + rng() % 5000; idx->insert(x, valueOf(x, 2)); oracle[x] = valueOf(x, 2); }
                std::vector<Key> all;
                for (auto& kv : oracle) all.push_back(kv.first);
                for (size_t i = 0; i < n / 10; ++i) { Key k = all[rng() % all.size()]; idx->insert(k, valueOf(k, 3)); oracle[k] = valueOf(k, 3); }
                verify(idx, oracle, iname + "/" + dist + "/mixed");
                delete idx;
            }
            { // inserts
                std::map<Key, Value> oracle;
                std::vector<Key> order(keys.begin(), keys.end());
                std::shuffle(order.begin(), order.end(), rng);
                std::vector<Key> seed(order.begin(), order.begin() + 16);
                std::sort(seed.begin(), seed.end());
                std::vector<std::pair<Key, Value>> data;
                for (Key k : seed) { data.push_back({k, valueOf(k, 0)}); oracle[k] = valueOf(k, 0); }
                auto idx = fresh(itype);
                idx->bulkLoad(data);
                for (size_t i = 16; i < order.size(); ++i) { idx->insert(order[i], valueOf(order[i], 1)); oracle[order[i]] = valueOf(order[i], 1); }
                verify(idx, oracle, iname + "/" + dist + "/inserts");
                delete idx;
            }
            std::cout << "  done " << iname << " / " << dist << std::endl;
        }
    }
    std::cout << (g_failures ? "FAILURES: " + std::to_string(g_failures) : std::string("ALL PASSED")) << std::endl;
    return g_failures ? 1 : 0;
}
