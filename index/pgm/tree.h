#pragma once

#include "index/pgm/level.h"
#include "index/pgm/segment.h"
#include "system/file.h"
#include "system/page_table.h"
#include <cstdint>
#include <string>
#include <vector>

namespace PGM {

// Native disk-based PGM-index port.
//
// A log-structured (LSM-style) multi-level structure, ported from DynamicPGMIndex:
// levels[0] is the small, unindexed "buffer" level supporting direct
// positional insert; levels[1..] are geometrically larger (levelCapacity(i) = kBase^(i+3), as
// upstream's max_size); levels[kMinIndexLevel..] each carry a recursive PGM segment index, generalized from upstream's single-level
// design. Insert always lands in the buffer first (update-in-place on an existing key);
// once the buffer fills, a cascade of pairwise merges folds it into the first level with enough
// room, exactly mirroring upstream's insert_on_disk_internal/pairwise_merge_on_disk (`erase`/
// full-iterator LoserTree support is not ported, same as upstream's own on-disk surface never
// having them either).
template <typename K, typename V>
class Tree {
public:
    Tree(std::string indexFile, bool truncate = true);

    bool insert(const K& key, const V& value);
    bool find(const K& key, V& value);
    bool remove(const K& key);
    int scan(const K& key, int num, std::vector<V>& results);
    void bulkLoad(std::vector<std::pair<K, V>>& data);
    int height();
    uint64_t footprint();
    FootprintBreakdown footprintBreakdown();
    double utilization();
    void print();

    FileManager::IOStats ioStats() const { return sm.getIOStats(); }
    void resetIOStats() { sm.resetIOStats(); }

private:
    // Matches upstream PGMIndex's own default (see index/pgm/pgm/pgm_index.hpp's
    // `PGMIndex<K, Epsilon = 64, ...>`). Controls the size of the [lo, hi) window a segment's
    // position estimate is guaranteed accurate within.
    static constexpr size_t kEpsilon = 64;
    // Upstream PGMIndex's EpsilonRecursive default: error bound of the index levels above the
    // bottom one (each searched by a short linear scan, as upstream does for values this small).
    static constexpr size_t kEpsilonRecursive = 4;

    // Level sizes as upstream DynamicPGMIndex with its defaults (base 8, min_level 3): levels[0]
    // (the buffer) plays upstream's level min_level = 3, whose capacity buffer_max_size is
    // max_size(0) + ... + max_size(3) = 1 + 8 + 64 + 512 = 585; levels[i] for i>=1 plays upstream
    // level i+3, capacity max_size(i+3) = 8^(i+3).
    static constexpr int64_t kBase = 8;
    static constexpr int kMinLevel = 3;
    static constexpr int64_t kBufferCapacity = 1 + 8 + 64 + 512;
    // Lowest level carrying a learned (PGM segment) index; levels below it (and the buffer) are
    // searched by binary search over their data, as upstream does below its min_index_level.
    static constexpr int kMinIndexLevel = 3;
    int64_t levelCapacity(int i) const;

    // ---- insert path ----
    void ensureBufferAllocated();
    // Positional insert of (key,value) at buffer position `pos` (shifts [pos, itemCount) right
    // by one). Caller has already confirmed the buffer has room and `key` isn't already present.
    void insertIntoBuffer(int64_t pos, const K& key, const V& value);
    // Buffer is full and `key` isn't present at `insertionPoint` -- cascades a chain of pairwise
    // merges (buffer, then levels[1..j-1] as needed) into the first level j with enough free
    // capacity, allocating a new level if none of the existing ones fit. Mirrors
    // insert_on_disk_internal's cascade.
    void mergeCascade(const K& key, const V& value, int64_t insertionPoint);
    // Frees every chunk (data + index) a level owns and resets it to an empty LevelMeta.
    void freeLevel(LevelMeta<K>& level);

    // ---- read path (shared by find/scan) ----
    // Writes the level's data and, if `indexed`, its header page + recursive segment index.
    void buildLevel(LevelMeta<K>& level, const K* keys, const V* values, int64_t count, bool indexed);

    // Narrows [lo, hi) to the segment-predicted window for `key` within `level` (only valid for
    // an indexed level, i.e. i >= 1 -- the buffer is searched directly over its whole range by
    // callers instead). Mirrors PGMIndex::search/segment_for_key_disk: descends the recursive
    // index top-down, one prediction plus a short linear scan per index level.
    void searchRange(const LevelMeta<K>& level, const K& key, int64_t& lo, int64_t& hi);

    // Binary-searches level's on-disk data within [lo, hi) for the first item with key >= `key`,
    // as upstream's lower_bound_bl_disk: probes one item at a time in place (pageAt), reading a
    // page only when the probe moves to a different one. Returns its absolute position
    // (== level.itemCount if none); on an exact match sets *exactMatch / *valueOut (if non-null).
    // Used for unindexed levels (buffer, levels below kMinIndexLevel) over their whole range and
    // for indexed levels over searchRange's window.
    int64_t lowerBoundOnDisk(const LevelMeta<K>& level, const K& key, int64_t lo, int64_t hi,
                             bool* exactMatch, V* valueOut);

    // Page-aligned reads/writes of a contiguous item/segment range, transparently spanning
    // chunk boundaries -- always reads/writes whole kPageSize pages (like every other index
    // here), even though the requested [start, start+count) range need not itself be
    // page-aligned. writeItems is read-modify-write (preserves surrounding bytes sharing a
    // page) -- used for the buffer's small in-place edits; buildLevel writes fresh chunks
    // directly instead since there's nothing there yet worth preserving.
    void readItems(const LevelMeta<K>& level, int64_t start, int64_t count, Item<K, V>* out);
    void writeItems(const LevelMeta<K>& level, int64_t start, int64_t count, const Item<K, V>* in);

    Offset getOffset(PageID blockID);
    PageID alloc(size_t size, PageID blockID = static_cast<PageID>(-1));
    void free(Offset offset);
    void read(char* buffer, PageID blockID, int pageIdx, size_t size);
    void write(char* ptr, PageID blockID, int pageIdx, size_t size);

    // In-place page access for find()/scan()/insert's searches, as upstream's read_block_or_not:
    // a cursor holds one page (its own buffer, or a buffer-pool frame when the pool is on) and
    // callers examine items/segments directly in it -- no range is copied out of a page. A cursor
    // remembers only its last page (upstream's per-call last_block). A returned pointer stays
    // valid until the same cursor fetches a different page.
    struct PageCursor {
        char buf[kPageSize];
        const char* page = nullptr;
        Offset offset = 0;
        bool valid = false;
        void set(Offset off, const char* p) {
            offset = off;
            page = p;
            valid = true;
        }
    };
    const char* pageAt(PageCursor& cur, PageID blockID, size_t pageIdx);
    const Item<K, V>* itemAt(PageCursor& cur, const LevelMeta<K>& level, int64_t pos);
    // idx is the logical segment index (header page skipped).
    const Segment<K>* segmentAt(PageCursor& cur, const LevelMeta<K>& level, int64_t idx);

    // Single-slot page cache for read() (used by readItems/writeItems on the insert and merge
    // paths; searches use PageCursor instead). A cache hit skips sm.read() entirely, so it also doesn't increment
    // ioStats().readOps -- matching upstream's own counting convention (their block-counter only
    // increments on an actual miss too). write() unconditionally invalidates it -- simple and
    // always correct, at the cost of a few avoidable misses immediately after a write.
    bool cacheValid = false;
    PageID cacheBlockID = 0;
    int cachePageIdx = 0;
    size_t cacheSize = 0;
    std::vector<char> cacheData;

    // levels[0] = buffer (unindexed, fixed kBufferCapacity). levels[i>=1] = geometrically
    // larger; those from kMinIndexLevel up have their own PGM segment index. A key present in a lower-numbered level
    // always shadows (is fresher than) the same key in a higher-numbered level, so find()/scan()
    // must check levels in ascending order and prefer the first (lowest-index) match.
    std::vector<LevelMeta<K>> levels;
    FileManager sm;
    PageTable pageTable;
};

} // namespace PGM
