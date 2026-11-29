#pragma once
#include "system/global.h"
#include "system/manager.h"
#include "system/buffer_pool.h"
#include "index/wrapper.h"
#include "benchmark/clock.h"
#include "util/options.h"
#include <algorithm>
#include <iomanip>
#include <random>
#include <unordered_set>

template <typename K, typename V>
class Benchmark {
public:
    // bufferPool/bufferPoolPages size the global page cache (system/buffer_pool.h). g_bufferPool
    // is always constructed (never null) -- capacity 0 when bufferPool is false is how "disabled"
    // is expressed (BufferPool::enabled() reports this). g_bufferPool also owns the
    // kMaxTreeHeight scratch-buffer rings Manager<K,V> forwards to (see
    // system/buffer_pool.h/system/manager.h) -- some trees' constructors (e.g. btree's, via
    // init()'s g_manager->getBuffer(0)) touch that ring immediately, so g_bufferPool MUST exist
    // before Index<K,V>::create() runs, not after. It starts disabled (capacity 0) either way and
    // only gets its requested capacity at the start of runOperations, so the load phase never
    // populates it (see BufferPool::setCapacity).
    Benchmark(IndexType type, bool bufferPool = false, size_t bufferPoolPages = 0)
        : lastKey(0), bufferPoolPages(bufferPool ? bufferPoolPages : 0) {
        g_bufferPool = new BufferPool(0);
        g_manager = new Manager<K, V>();
        idx = Index<K, V>::create(type);
        g_manager->setIndex(idx);
    }

    ~Benchmark() = default;

    // Generates `num` fresh keys (TIMESTAMP: real rdtsc() values; otherwise sequential from
    // lastKey) -- or, if `inputPath` is non-empty and keyDist != TIMESTAMP, reads the first `num`
    // keys from that SOSD-format binary dataset instead, reordering them per keyDist (SEQUENTIAL:
    // sorted ascending; RANDOM: shuffled). In the dataset case, `insertReserve` of those `num` keys
    // (chosen uniformly at random) are held back from the load and queued as the new keys for
    // runOperations' insert ops (see getNextKey), so only num - insertReserve keys get loaded;
    // lastKey is set past every key read so any inserts beyond the reserve can't collide with the
    // dataset either. Seeds allKeys/keyValueMap so subsequent
    // runOperations calls have a key pool to sample from, then loads them into the index -- via a
    // single bulkLoad() call, or (if insertLoad) via a per-key insert() loop instead. A separate
    // call from runOperations rather than being expressed as a ratio, since it always runs first
    // and exactly once.
    // appendInserts (dataset case only): skip the shuffle, so the held-back keys are the file's
    // last insertReserve of the `num` read -- the keys right after the loaded ones, kept in file
    // order -- and every later insert is an append. The file must be sorted.
    void runLoad(KeyDistribution keyDist, size_t num, bool insertLoad = false, const std::string& inputPath = "",
                 size_t insertReserve = 0, bool appendInserts = false);

    // The one operation loop: runs `num` operations sampled from {insert, update, lookup, scan,
    // delete} according to options' ratio fields (must sum to 1.0). A "pure" single-type
    // benchmark is just the degenerate case of one ratio at 1.0. Requires a prior runLoad to seed
    // existing keys for update/lookup/scan/delete to target. insert = brand-new key; update =
    // re-insert an existing key with a new value; delete = remove an existing key.
    void runOperations(size_t num, const options_t& options);

    // Runs options.phases in order on the already-loaded index, printing a summary per phase.
    // Lookups/scans sample uniformly from the keys present when the phase starts (allKeys'
    // prefix, frozen for the phase, so a balanced phase never targets its own inserts), and a
    // scan's start is capped so all scanRange entries it reads lie inside that prefix -- which
    // requires allKeys to be sorted (runLoad with appendInserts on a sorted file guarantees it).
    // Op counts per phase are exact (see phaseInsertCount & co.), mixed in a shuffled order.
    void runPhases(const options_t& options);

private:
    // util functions
    uint64_t rdtsc() {
        unsigned int lo, hi;
        __asm__ __volatile__ ("rdtsc" : "=a" (lo), "=d" (hi));
        return ((uint64_t)hi << 32) | lo;
    }

    void printSummary(const std::string& label, size_t numOps, double elapsedSec);
    // Per-level node/page/entry counts (--keyStatsAfter), printed once after the chosen phase.
    void printKeyStats(const std::string& label);

    // Reads the first `num` keys from an SOSD-format binary dataset (uint64_t count header,
    // followed by count * sizeof(K) raw key bytes) and pairs each with static_cast<V>(key), matching the
    // synthetic-generation path's own key/value convention.
    std::vector<std::pair<K, V>> loadKeysFromFile(const std::string& path, size_t num);

    // Computes the next brand-new insertion key for the given distribution (TIMESTAMP: a real
    // rdtsc() value; otherwise the next reserved dataset key if runLoad held any back, else the
    // next sequential key) and advances lastKey accordingly so subsequent calls (whether from
    // runLoad's bulk-generation loop or runOperations' insert branch) never collide with an
    // already-used key.
    K getNextKey(KeyDistribution keyDist) {
        if (keyDist == KeyDistribution::TIMESTAMP) {
            K key = static_cast<K>(rdtsc());
            lastKey = std::max(lastKey, key);
            return key;
        }
        if (!insertPool.empty()) {
            if (insertPoolPos < insertPool.size())
                return insertPool[insertPoolPos++];
            ++insertPoolExhausted; // more inserts than reserved keys: fall through to past-the-dataset keys
        }
        return ++lastKey;
    }

    Index<K, V>* idx;
    Clock clock;
    K lastKey;
    size_t bufferPoolPages; // capacity g_bufferPool is switched to at the start of runOperations
    std::vector<K> insertPool; // dataset keys held back from the load, handed out as new insert keys
    size_t insertPoolPos = 0;
    size_t insertPoolExhausted = 0; // getNextKey calls that outran insertPool
    std::vector<std::pair<K, V>> allKeys; // for random access in operation loops
    std::unordered_map<K, V> keyValueMap; // for quick key-value lookup
};
