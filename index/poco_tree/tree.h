#pragma once

#include "index/poco_tree/node.h"
#include "system/file.h"
#include "system/page_table.h"
#include <cstdint>
#include <array>
#include <string>
#include <tuple>

// Counts one SMO in BTree::smo when built with SMO_STATS (see system/global.h's SMOStats); expands
// to nothing otherwise, so a normal build carries no counting code.
#ifdef SMO_STATS
#define POCO_TREE_COUNT_SMO(field) (++smo.field)
#else
#define POCO_TREE_COUNT_SMO(field) ((void)0)
#endif

namespace PocoTree {

static constexpr size_t kNumInitialPages = 4;
// splitLeafNode/splitInternalNode's SPLIT_SMALL_MIGRATE policy starts the new (right) half at a
// modest fraction of a maxed-out block instead of pessimistically reserving the full kMaxPages --
// same constant and role as poco_tree_compressed's own kSplitPages. Floored at 1 page: plain
// kMaxPages / 8 is 0 for kMaxPages < 8, which made the split alloc() a 0-page block (out-of-bounds
// freeList[-1] in Allocator::alloc) and try to fit every entry into the left node.
static constexpr size_t computeSplitPages() {
    if constexpr (kMaxPages / 8 == 0)
        return 1;
    else
        return kMaxPages / 8;
}
static constexpr size_t kSplitPages = computeSplitPages();

// growLeafNode/growInternalNode's tapered growth factor breakpoints (as totalPages, not entries):
// generous (2x) while a block is small -- cheap to over-provision, avoids frequent regrows --
// tapering down (1.5x, then 1.25x) as totalPages approaches kMaxPages, so a single grow at scale
// doesn't waste a large absolute page count. Reuses kSplitPages (kMaxPages/8, floored at 1) as the
// low breakpoint rather than a separate constant -- the floor changes nothing here, since
// totalPages >= 1 means "totalPages < 1" is never true, just like "totalPages < 0".
static constexpr size_t kGrowTaperLow = kSplitPages; // max(1, kMaxPages / 8)
static constexpr size_t kGrowTaperMid = kMaxPages / 2;

class Node;
template <typename K> class RootNode;
template <typename K> class InternalNode;
template <typename K, typename V> class LeafNode;

template <typename K, typename V>
class BTree {
public:
    BTree(std::string indexFile, bool truncate=true);

    bool insert(const K& key, const V& value);
    bool find(const K& key, V& value);
    // Count-bounded scan: collects up to `num` records starting at `key`. Sizes each leaf read
    // via a fill-factor-based page-count estimate (there's no exact target to narrow against, the
    // way a range scan's endKey provides), but still avoids a metadata-probe read when chaining
    // into a later sibling leaf block whose own (blockID, childPages) was already visible on the
    // leaf-adjacent internal page read to locate `key` -- see ScanHint<K> (common.h).
    int scan(const K& key, int num, std::vector<V>& results);
    // Range scan bounded by [startKey, endKey] (both inclusive) instead of a record count. Unlike
    // the count-based scan()'s fill-factor-based page-count guess, this narrows the exact
    // block/page range top-down: at each level already being read to locate startKey, endKey is
    // also compared against the same in-memory entries -- zero extra I/O -- so once the whole
    // remaining range is known to fit within one child subtree, the leaf-level read is sized
    // exactly rather than estimated. Even when it doesn't fit in one subtree, the leaf-adjacent
    // internal page's own later sibling entries are checked too: if endKey's entry is visible
    // there, every leaf block strictly between startKey's and endKey's own entries is known to be
    // entirely relevant and gets read wholesale by its own already-known page count (no metadata
    // pre-read), and the final block is read up to its own exact ending page -- falling back to
    // today's incremental next-pointer discovery only once the range extends past what any
    // level's own page could see. A distinct overload rather than a distinct name (K may itself be
    // an integer type, so an `int` count literal and a `K` endKey are only guaranteed to resolve
    // unambiguously when callers actually pass `num` as a real `int`, which every call site in
    // this codebase already does). See RangeBound<K> (common.h), root_node.h's lowerBoundRange,
    // and internal_node.h's scanRange for the full per-level mechanism.
    int scan(const K& startKey, const K& endKey, std::vector<V>& results);
    void bulkLoad(std::vector<std::pair<K, V>>& data);
    int height();
    uint64_t footprint();
    FootprintBreakdown footprintBreakdown();
    double utilization();
    // Per-level node/page/entry totals, root level first (see system/global.h's LevelKeyStats).
    std::vector<LevelKeyStats> keyStats();

    void print();
    FileManager::IOStats ioStats() const { return sm.getIOStats(); }
    void resetIOStats() { sm.resetIOStats(); }
#ifdef SMO_STATS
    const SMOStats& smoStats() const { return smo; }
    void resetSMOStats() { smo = SMOStats(); }
#endif

private:
    struct PathInfo {
        char* ptr;
        BlockInfo info;

        PathInfo() : ptr(nullptr) { }
        void record(BlockInfo& _info, char* _ptr) { info = _info; ptr = _ptr; }
        bool isEmpty() const { return info.isEmpty(); }
    };

    ChildEntry<K> makeChildEntry(PageID childID, Node* childNode) const;

    // Shared by growLeafNode/growInternalNode: tapered growth-factor target (see kGrowTaperLow/
    // kGrowTaperMid), clamped to never go below the exact minimum pages `totalEntries` needs
    // (a correctness floor, not the target -- see tree.cpp) or above kMaxPages.
    static int computeGrowNumPages(int totalPages, long totalEntries, size_t firstPageCap, size_t pageCap);

    // root node operations
    void updateRoot(const ChildEntry<K>& entry);
    void insertRoot(const ChildEntry<K>& originalEntry, const ChildEntry<K>& newEntry);
    void splitRoot(RootNode<K>* rootNode, const ChildEntry<K>& originalEntry, const ChildEntry<K>& newEntry, int targetIdx);

    // internal node operations
    void insertInternal(const ChildEntry<K>& updateEntry, const ChildEntry<K>& insertEntry);
    void updateInternal(const ChildEntry<K>& entry);
    void balanceInternalNode(char* page, const ChildEntry<K>& originalEntry, const ChildEntry<K>& newEntry, BlockInfo& info);
    void growInternalNode(InternalNode<K>* node, const ChildEntry<K>* entries, const NodeStat& stat, BlockInfo& info);
    void redistributeInternalNode(InternalNode<K>* node, const ChildEntry<K>* entries, const NodeStat& nodeStat, BlockInfo& info);
    void splitInternalNode(InternalNode<K>* node, const ChildEntry<K>* entries, const NodeStat& nodeStat, BlockInfo& info);

    // leaf node operations
    void balanceLeafNode(char* page, const K& key, const V& value, BlockInfo& info);
    void growLeafNode(LeafNode<K, V>* node, const KeyValueType<K, V>* entries, const NodeStat& stat, BlockInfo& info);
    void redistributeLeafNode(LeafNode<K, V>* node, const KeyValueType<K, V>* entries, const NodeStat& stat, BlockInfo& info);
    void splitLeafNode(LeafNode<K, V>* node, const KeyValueType<K, V>* entries, const NodeStat& stat, BlockInfo& info);
    
    void adjustPageStats(NodeStat& newNodeStat, bool isLeaf=true); // fair redistribution
    void adjustPageStats(NodeStat& newNodeStat, const NodeStat& nodeStat, bool isLeaf=true); // inverse utilization
    // bool migratePageStats(int excess, int* pageStats, Stack& stack, int pageIndex, int firstPageCap, int pageCap);
    void init(bool truncate);
    void printNodeInfo();
    void sanityCheck();

    size_t getNodeSize(PageID blockID);
    size_t getAllocatedPages(Offset offset);
    char* read(PageID blockID, int pageIdx, size_t size);
    void read(char* buffer, PageID blockID, int pageIdx, size_t size);
    // Single-kPageSize-page read used only from find()/scan()'s read-only traversal. Returns a
    // pointer directly into g_bufferPool's own storage on a hit (via BufferPool::peek() -- no
    // copy at all, safe here since every node type needs no more than natural 8-byte alignment
    // and BufferPool's heap-allocated entries are at least that aligned) or into a g_manager
    // scratch buffer on a miss (same buffer source as the raw, pointer-returning read() above --
    // caches the page, any node type including LEAF unless --bufferPoolNonLeafOnly).
    // insert()/remove()/height()/footprint()/print()/utilization() use the raw read() above.
    char* cachedRead(PageID blockID, int pageIdx);
    // Scatter-gather multi-page leaf read, used only from scan()'s leaf-reading phase -- see
    // leaf_node.h's comment on why `pages` need not be contiguous. gatherLeafPages() fills `pages[i]` for i in
    // [0, numPages) with either a zero-copy pointer straight into g_bufferPool's own storage (a
    // cache hit) or a pointer into the caller-owned `scratch` buffer (freshly read -- one read()
    // per contiguous run of missed pages, never a page-at-a-time read). It never calls
    // BufferPool::put(), deliberately: the caller must finish consuming every pointer in `pages`
    // (e.g. via LeafNode<K,V>::scan/scanRange) before calling cacheLeafPages() below, since put()
    // can evict (and actually destroy) another entry this same call already handed out via
    // peek() -- see the implementation's own comment for why that ordering is load-bearing, not
    // cosmetic.
    void gatherLeafPages(char** pages, bool* fresh, char* scratch, PageID blockID, int pageIdx, int numPages);
    // Caches every page gatherLeafPages() marked `fresh` (i.e. not already in the pool). Call only
    // after the caller is done dereferencing every pointer gatherLeafPages() returned for this
    // same span.
    void cacheLeafPages(char* const* pages, const bool* fresh, PageID blockID, int pageIdx, int numPages);
    void write(Node* node, PageID blockID, int pageIdx, size_t size);
    void write(char* ptr, PageID blockID, int pageIdx, size_t size);
    Offset getOffset(PageID pageID);
    PageID alloc(size_t size, PageID blockID=-1);
    void free(Offset offset);
    int getHeight() const { return _height; }

    int _height;
    PageID rootID;
    FileManager sm;
    PageTable pageTable;
#ifdef SMO_STATS
    SMOStats smo;
#endif
};

} // namespace PocoTree
