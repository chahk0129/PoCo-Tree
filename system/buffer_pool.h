#pragma once
#include "system/global.h"
#include "util/buffer.h"
#include <cstdint>
#include <cstring>
#include <list>
#include <unordered_map>
#include <vector>

// Bounded-capacity LRU cache of on-disk pages, keyed by {fileId, absolute file Offset}. One
// entry = one kPageSize page. Deliberately minimal: no write-invalidation.
// Every module that hooks into this only ever calls tryGet()/peek()/put() from read-only
// traversal (find/scan-style) code; insert/remove paths never touch it. Any node type (leaf or
// non-leaf) is cacheable.
//
// `fileId` defaults to 0 and almost every module never passes anything else (one on-disk file per
// module, one implicit namespace is fine). It only matters for the two modules backed by *two*
// separate FileManager instances -- ALEX (modelFile_ + dataFile_) and fiting_tree (its own `sm`
// for segment data, plus nav's separate `sm`) -- once *both* of a module's files have cacheable
// pages. Without this tag, a page at the same byte offset in each of the two files would collide
// in this single pool and silently serve the wrong file's bytes. Callers for a module's "other"
// file pass a distinct fileId (1 by convention); single-file modules just use the default.
//
// Also owns two *physically separate* kMaxTreeHeight round-robin rings of heap-allocated,
// kBlockSize Buffer<Key> scratch buffers:
//   - the insert ring backs Manager<K,V>'s getBuffer()/getCurrentBuffer()/getNextBuffer()
//     forwarding, used by every module's own insert()-path reads (unrelated to caching).
//   - the read ring backs cachedRead()-style code's own cache-miss scratch needs exclusively
//     (btree/poco_tree/stx_btree's cachedRead, ALEX's cachedReadModelPtr) via
//     getNextReadBuffer().
// Kept as two rings, not one, deliberately: insert()'s own split-propagation path can hold several
// of *its* ring's buffers alive simultaneously across one call (bounded by kMaxTreeHeight, one per
// tree level) -- a fundamentally different lifetime pattern than a read-only descent's (at most a
// couple of *its* ring's buffers alive at once, briefly). If insert() ever gains its own
// cache-consulting path in the future, it must draw scratch buffers from getNextReadBuffer() (the
// same ring cachedRead already uses), never getNextBuffer() -- otherwise an insert-path draw could
// round-robin over a buffer a concurrent-in-the-same-call read-path pointer still depends on, or
// vice versa. Buffer<Key> (not a template on this class's own K, since BufferPool itself isn't
// templated and this codebase only ever instantiates Manager<Key, Value> in practice) gives
// posix_memalign'd, kBlockSize-capable storage -- compatible with every real disk-page/block use
// in this codebase, not just single kPageSize pages.
class BufferPool {
public:
    struct Stats {
        uint64_t hits = 0;
        uint64_t misses = 0;
        uint64_t puts = 0;
        uint64_t evictions = 0;
    };

    explicit BufferPool(size_t capacityPages) : capacity(capacityPages) {
        for (size_t i = 0; i < kMaxTreeHeight; i++) {
            insertRingBuffers.push_back(new Buffer<Key>(kBlockSize));
            readRingBuffers.push_back(new Buffer<Key>(kBlockSize));
        }
    }
    ~BufferPool() {
        for (auto* buffer : insertRingBuffers) delete buffer;
        for (auto* buffer : readRingBuffers) delete buffer;
    }

    // Copies kPageSize bytes into `dst` and marks the page MRU on a hit. Always a miss (no crash)
    // when capacity is 0, which is how "disabled" is expressed by callers that still construct a
    // BufferPool rather than leaving g_bufferPool null.
    bool tryGet(Offset offset, char* dst, int fileId = 0) {
        auto it = index.find(CacheKey{fileId, offset});
        if (it == index.end()) {
            ++stats.misses;
            return false;
        }
        entries.splice(entries.begin(), entries, it->second); // move to front (MRU)
        std::memcpy(dst, it->second->data, kPageSize);
        ++stats.hits;
        return true;
    }

    // Returns a pointer straight into the cached page's own storage on a hit (and marks it MRU),
    // or nullptr on a miss -- no copy at all, unlike tryGet(). For callers that only need a small
    // sub-range of the page (ALEX/lipp/pgm's model/segment-index structs), this lets them do
    // exactly one memcpy (straight from here into their real destination) on a hit instead of
    // tryGet()'s "copy the whole page into a scratch, then copy the sub-range out of that".
    // The returned pointer is only
    // valid until the next BufferPool call that could evict this entry (another tryGet/peek miss,
    // or put()) -- callers must extract what they need before making any such call.
    const char* peek(Offset offset, int fileId = 0) {
        auto it = index.find(CacheKey{fileId, offset});
        if (it == index.end()) {
            ++stats.misses;
            return nullptr;
        }
        entries.splice(entries.begin(), entries, it->second); // move to front (MRU)
        ++stats.hits;
        return it->second->data;
    }

    // Inserts (or refreshes, if already present) one page's worth of bytes, evicting the current
    // LRU victim first if at capacity. No-op when capacity is 0.
    void put(Offset offset, const char* src, int fileId = 0) {
        if (capacity == 0)
            return;
        ++stats.puts;

        const CacheKey key{fileId, offset};
        auto it = index.find(key);
        if (it != index.end()) { // already cached -- refresh in place and touch MRU
            std::memcpy(it->second->data, src, kPageSize);
            entries.splice(entries.begin(), entries, it->second);
            return;
        }

        if (entries.size() >= capacity) {
            auto victim = std::prev(entries.end());
            index.erase(victim->key);
            entries.erase(victim);
            ++stats.evictions;
        }

        entries.push_front(Entry{key, {}});
        std::memcpy(entries.front().data, src, kPageSize);
        index[key] = entries.begin();
    }

    // Drops every cached page and resizes to `capacityPages` (0 = disabled). Lets the benchmark
    // keep the pool disabled through the load phase and only switch it on for runOperations --
    // load-phase inserts can go through cached read paths (e.g. fiting_tree's insert() via
    // nav.findFloor()) and, with no write-invalidation, would leave stale routing pages behind.
    void setCapacity(size_t capacityPages) {
        entries.clear();
        index.clear();
        capacity = capacityPages;
    }

    const Stats& getStats() const { return stats; }
    void resetStats() { stats = Stats{}; }

    // True only when constructed with a nonzero capacity (i.e. --bufferPool was actually passed).
    // g_bufferPool itself is always non-null (it also owns the scratch-buffer rings), so callers
    // that need "is caching on" -- e.g. the mixed-workload warning, the printed hit-rate line --
    // check this instead of nullness.
    bool enabled() const { return capacity > 0; }

    // Whether leaf pages may be put() into the pool (--bufferPoolNonLeafOnly clears it). Not
    // enforced here -- put() doesn't know node types -- so each module checks it before caching a
    // leaf. Only poco_tree does so far.
    bool cacheLeaves() const { return leavesCacheable; }
    void setCacheLeaves(bool v) { leavesCacheable = v; }

    // Insert ring -- moved from system/manager.h verbatim (same round-robin semantics, same
    // kMaxTreeHeight sizing). getBuffer()/getCurrentBuffer() return whatever the ring is
    // currently pointing at without advancing it; getNextBuffer() advances first. Forwarded to by
    // Manager<K,V>'s own methods of the same name -- see the class comment above for why this
    // ring is kept separate from the read ring below.
    Buffer<Key>* getBuffer(int idx) { return insertRingBuffers[idx % insertRingBuffers.size()]; }
    Buffer<Key>* getCurrentBuffer() { return insertRingBuffers[insertRingIdx % insertRingBuffers.size()]; }
    Buffer<Key>* getNextBuffer() {
        insertRingIdx++;
        return insertRingBuffers[insertRingIdx % insertRingBuffers.size()];
    }

    // Read ring -- used only by cachedRead()-style code's own cache-miss scratch needs (never by
    // insert()). See the class comment above for why this is a separate ring from the one above,
    // not a shared one.
    Buffer<Key>* getNextReadBuffer() {
        readRingIdx++;
        return readRingBuffers[readRingIdx % readRingBuffers.size()];
    }

private:
    // See the class comment above for what `fileId` is for. Ordinary equality/hash pair so the
    // map behaves exactly as it did when keyed by bare Offset, just with one more field.
    struct CacheKey {
        int fileId;
        Offset offset;
        bool operator==(const CacheKey& o) const { return fileId == o.fileId && offset == o.offset; }
    };
    struct CacheKeyHash {
        size_t operator()(const CacheKey& k) const {
            return std::hash<Offset>()(k.offset) ^ (std::hash<int>()(k.fileId) << 1);
        }
    };
    struct Entry {
        CacheKey key;
        char data[kPageSize];
    };

    size_t capacity;
    bool leavesCacheable = true;
    std::list<Entry> entries; // front = MRU, back = LRU
    std::unordered_map<CacheKey, std::list<Entry>::iterator, CacheKeyHash> index;
    Stats stats;
    std::vector<Buffer<Key>*> insertRingBuffers;
    uint32_t insertRingIdx = 0;
    std::vector<Buffer<Key>*> readRingBuffers;
    uint32_t readRingIdx = 0;
};
