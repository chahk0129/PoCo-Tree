#pragma once

#include <iostream>
#include <cstdint>
#include <cstddef>
#include <vector>
#include <string>
#include <cstring>
#include <unistd.h>
#include <cassert>
#include <algorithm>
#include <limits>
#include <type_traits>
#include <utility>
#include <stdexcept>

#define BINARY_SEARCH_THRESHOLD 16

extern std::string kDataFile;
extern std::string kMetaFile;

using Key = uint64_t;
using Value = uint64_t;
using PageID = uint32_t;
using Offset = uint64_t;

// Shared across every index's footprint()/footprintBreakdown() -- splits total on-disk footprint
// by node kind, so fence-key/pointer overhead (root+internal) can be isolated from actual leaf
// data. One shared type (rather than a per-namespace struct) so Index<K,V>'s abstract interface
// can expose it uniformly across all index implementations.
struct FootprintBreakdown {
    uint64_t leafBytes;
    uint64_t nonLeafBytes; // root + internal
};

// One tree level's node/page/entry totals (see benchmark's --keyStatsAfter). entries = keys stored
// for a leaf level, child pointers for a non-leaf one; pages = kPageSize pages, which differs from
// nodes only for trees whose nodes span several pages (poco_tree*).
struct LevelKeyStats {
    bool leaf;
    uint64_t nodes;
    uint64_t pages;
    uint64_t entries;
};

#ifdef SMO_STATS
// Structural-modification (SMO) counts -- how many times each grow / split / redistribute ran,
// per node level. Only compiled in with SMO_STATS (cmake -DSMO_STATS=ON); a normal build has no
// counters at all, so the measured code paths are untouched. poco_tree and btree report them.
//
// Per SMO kind, an SMOVolume accumulates what a contents-carrying (physiological) log record for
// that SMO would have to hold if the SMO were applied in place:
//   movedEntries  entries whose logical location (node, page index) changes -- e.g. a B-tree
//                 split's right half, or the entries a poco_tree redistribute shifts across
//                 page boundaries (computed from the old vs new per-page counts)
//   movedBytes    movedEntries x the entry size at that level
//   pagesWritten  node pages the SMO writes, excluding the parent page update
struct SMOVolume {
    uint64_t movedEntries = 0, movedBytes = 0, pagesWritten = 0;
    void add(uint64_t entries, uint64_t bytes, uint64_t pages) {
        movedEntries += entries; movedBytes += bytes; pagesWritten += pages;
    }
};
struct SMOStats {
    uint64_t leafGrow = 0, leafSplit = 0, leafRedistribute = 0;
    uint64_t internalGrow = 0, internalSplit = 0, internalRedistribute = 0;
    uint64_t rootSplit = 0;
    SMOVolume leafGrowVol, leafSplitVol, leafRedistributeVol;
    SMOVolume internalGrowVol, internalSplitVol, internalRedistributeVol;
    SMOVolume rootSplitVol;
};
#endif

// Value type for the key->segment navigating BTree<K, SegmentPointer> instantiation
// index/fiting_tree reuses from index/stx_btree (see its findFloor) -- a compact pointer to one
// segment's own dedicated data block range, mirroring the reference's LeafNodeItermOnDisk.
// Defined here (rather than in index/fiting_tree) so the tree modules can explicitly instantiate
// it without depending on index/fiting_tree.
struct SegmentPointer {
    Key key;            // the segment's own first key (needed for slope*(target-key)+intercept;
                         // stored redundantly here rather than extending findFloor
                         // to also return the matched key)
    float slope;
    int32_t intercept; // relative to the segment's own start -- see index/fiting_tree/segment.h
    PageID blockID;     // opaque handle (not a literal on-disk PageID) identifying the segment's
                         // own physical storage -- see index/fiting_tree/store.h's SegmentStore
    int32_t itemCount;
};


/////////////
// [Index] //
/////////////
// Target fill factor for bulk load (and, in modules that reuse it, ongoing split sizing) --
// mutable (not constexpr) so --fillFactor can set it once at startup; see system/global.cpp for
// the definition and default.
extern double kLoadFactor;
static constexpr size_t kPageSize = 4096;
// Max pages per PoCo-Tree node block; set with cmake -DPOCO_MAX_PAGES=<n> (default 32).
#ifndef POCO_MAX_PAGES
#define POCO_MAX_PAGES 32
#endif
static constexpr size_t kMaxPages = POCO_MAX_PAGES;
static constexpr size_t kBlockSize = kPageSize * kMaxPages;
static constexpr size_t kMaxTreeHeight = 16;

///////////////////
// [Compression] //
///////////////////
namespace Compression {
template <typename K> struct DeltaCodec;
template <typename K> struct DeltaOfDeltaCodec;
template <typename K> struct DeltaOfDeltaRLECodec;
template <typename K> struct DeltaBitPackCodec;
template <typename K> struct FrameOfReferenceCodec;
} // namespace Compression
// Key codec used by every compressed index, selected at configure time:
// cmake -DKEY_CODEC=FOR (frame of reference + bit packing, the default) or -DKEY_CODEC=DBP
// (delta + bit packing).
#if defined(KEY_CODEC_FOR)
using CompressionType = Compression::FrameOfReferenceCodec<Key>;
#elif defined(KEY_CODEC_DBP)
using CompressionType = Compression::DeltaBitPackCodec<Key>;
#else
#error "No key codec selected: configure with cmake -DKEY_CODEC=FOR or -DKEY_CODEC=DBP"
#endif


///////////////
// [Manager] //
///////////////
template <typename K, typename V> class Manager;
extern Manager<Key, Value>* g_manager;

///////////////////
// [Buffer Pool] //
///////////////////
// Bounded-capacity LRU page cache -- see system/buffer_pool.h. Always non-null once the benchmark
// starts; BufferPool::enabled() says whether caching is actually on.
class BufferPool;
extern BufferPool* g_bufferPool;


/////////////////
// [Benchmark] //
/////////////////
enum class IndexType {
    POCO_TREE = 0,
    BTREE,
    BTREE_COMPRESSED,
    POCO_TREE_COMPRESSED,
    PGM_INDEX, // native disk-based PGM-index port -- LSM-style leveled cascade. Full
               // bulkLoad/insert/find/scan; remove() is a stub.
    FITING_TREE, // native disk-based FITing-Tree port -- PGM-style segments with a small
                 // per-segment insert buffer. Full bulkLoad/insert/find/scan; remove() is a stub.
    ALEX, // native disk-based ALEX port. Full
          // bulkLoad/insert/find/scan (cost-model-driven resize/split cascade, no root domain
          // expansion yet); remove() is a stub.
    LIPP, // native disk-based LIPP port. Full
          // bulkLoad/insert/find/scan (FMCD model fitting, conflict-node creation,
          // root-to-leaf rebuild-trigger cascade); remove() is a stub.
};

enum class KeyDistribution {
    SEQUENTIAL,
    RANDOM,
    TIMESTAMP,
};

std::string indexTypeName(IndexType indexType);
std::string keyDistributionName(KeyDistribution keyDist);
IndexType indexTypeFromString(const std::string& str);
KeyDistribution keyDistributionFromString(const std::string& str);