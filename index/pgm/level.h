#pragma once

#include "index/pgm/segment.h"
#include "system/global.h"
#include <cstdint>
#include <vector>

namespace PGM {

// One packed on-disk (key, value) pair -- the unit stored in a level's data chunks. No node
// header of any kind (unlike poco_tree's LeafNode/InternalNode pages): a level's data is just
// a flat sorted array of these, so there's nothing to reconstruct on open beyond the in-memory
// LevelMeta below -- consistent with this repo's convention of never persisting/reloading tree
// state across process restarts.
template <typename K, typename V>
struct Item {
    K key;
    V value;
} __attribute__((packed));

template <typename K, typename V>
constexpr size_t kItemsPerPage = kPageSize / sizeof(Item<K, V>);

template <typename K>
constexpr size_t kSegmentsPerPage = kPageSize / sizeof(Segment<K>);

// A level's data/index array is split into "chunks" of at most kChunkPages pages each --
// FileManager's Allocator hard-caps a single alloc() call at kMaxPages pages (the same bound
// every other index's block size already respects), and a level routinely needs far more than
// that once it holds more than a few thousand items. Each chunk gets its own PageID via a plain
// alloc() call (always <= kMaxPages, so never at risk of exceeding that cap), and the chunk list
// is kept in memory as part of LevelMeta -- again fine since nothing here persists across
// restarts anyway. This is the multi-block analog of how poco_tree itself handles data that
// doesn't fit in one block, just with the chain kept in memory instead of as on-disk
// nextBlockID-style pointers.
static constexpr size_t kChunkPages = kMaxPages;

template <typename K, typename V>
constexpr size_t kItemsPerChunk = kItemsPerPage<K, V> * kChunkPages;

template <typename K>
constexpr size_t kSegmentsPerChunk = kSegmentsPerPage<K> * kChunkPages;

// In-memory bookkeeping for one on-disk level: a sorted run of Items (its "data" chunks) plus,
// for levels from kMinIndexLevel up (see tree.h), a header page plus a recursive Segment<K> index (its
// "index" chunks) built by PGM::buildRecursiveSegments over the data. Mirrors DynamicPGMIndex's
// per-level state; the index's on-disk header page (see Tree::buildLevel) mirrors these fields,
// but searches read this in-memory copy, as upstream reads its in-memory levels_offsets.
template <typename K>
struct LevelMeta {
    std::vector<PageID> dataChunks;
    std::vector<PageID> indexChunks;
    int64_t itemCount = 0;
    int64_t segmentCount = 0; // all index levels, sentinels included (see segment.h); 0 for
                               // unindexed levels (buffer, levels below kMinIndexLevel)
    // Start of each index level within the segment array, bottom (over the items) first, plus a
    // final end offset -- indexLevelOffsets.size() == index height + 1.
    std::vector<int64_t> indexLevelOffsets;
    int64_t dataPageCount = 0;  // total pages across all dataChunks (sum, not per-chunk)
    int64_t indexPageCount = 0; // total pages across all indexChunks
    K firstKey = K();

    bool hasIndex() const { return segmentCount > 0; }
    bool empty() const { return itemCount == 0; }
};

} // namespace PGM
