#pragma once

#include "system/global.h"
#include <cstdint>
#include <vector>

namespace FITingTree {

// One packed on-disk (key, value) pair -- the unit stored in a segment's own data chunks.
template <typename K, typename V>
struct Item {
    K key;
    V value;
} __attribute__((packed));

template <typename K, typename V>
constexpr size_t kItemsPerPage = kPageSize / sizeof(Item<K, V>);

// Same "kChunkPages" reasoning as index/pgm/level.h: FileManager's Allocator hard-caps a single
// alloc() call at kMaxPages pages, and a segment's own data (real items + reserved local-insert
// buffer) can in principle exceed that, so storage is split into independent <=kMaxPages chunks
// instead of one contiguous span.
static constexpr size_t kChunkPages = kMaxPages;

template <typename K, typename V>
constexpr size_t kItemsPerChunk = kItemsPerPage<K, V> * kChunkPages;

// Matches the reference's own BufferSize -- local-insert capacity reserved per segment up front
// (as part of the same chunk allocation as its real items), so a local insert only ever needs to
// rewrite a page, never grow the segment's chunk list. When this fills, the segment gets folded
// back into one sorted run and re-segmented rather than growing indefinitely, mirroring the
// reference's own per-segment re-segmentation trigger.
static constexpr int32_t kSegmentBufferCapacity = 256;

// In-memory bookkeeping for one segment's own physical storage: [0, itemCount) are its real,
// immutable-until-resegmented items; [itemCount, itemCount+bufferCount) are locally-inserted
// items appended since the last (re)build, kept sorted the same way the reference's per-segment
// buffer is. Kept purely in-memory (chunk list, counts) rather than persisted -- consistent with
// every index in this repo never reloading state across process restarts.
template <typename K, typename V>
struct SegmentStore {
    std::vector<PageID> chunks;
    int32_t itemCount = 0;  // real (post-segmentation) item count
    int32_t bufferCount = 0; // locally-inserted items appended since the last (re)build
    int64_t dataPageCount = 0; // total pages across all chunks (for footprint())
    bool live = false;       // false once freed by a re-segmentation -- see BTree::segments

    // Redundant copy of this segment's own linear model / first key (also stored in the
    // SegmentPointer registered in `nav`) -- kept here too so a SegmentStore is self-sufficient
    // for position prediction without a round trip back through `nav` (which has no reverse
    // "segment index -> its own nav key" lookup).
    K key = K();
    float slope = 0;
    int32_t intercept = 0;

    int32_t capacity() const { return itemCount + kSegmentBufferCapacity; }
};

} // namespace FITingTree
