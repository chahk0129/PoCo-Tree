#pragma once

#include "index/poco_tree_compressed/node.h"
#include "system/file.h"
#include "system/page_table.h"
#include <cstdint>
#include <array>
#include <string>
#include <tuple>

namespace PocoTreeCompressed {

static constexpr size_t kNumInitialPages = 4;
// splitLeafNode/splitInternalNode's two new halves rarely need anywhere near kMaxPages/2 pages
// each once repacked -- start each at a modest fraction of a maxed-out block instead of
// pessimistically reserving the full kMaxPages, and grow (by kGrowTaper*, same convention as
// everywhere else) only if that guess turns out too small.
static constexpr size_t kSplitPages = kMaxPages / 8;

// growLeafNode/growInternalNode's tapered growth factor breakpoint (as totalPages, not entries):
// generous (2x) while a block is small -- cheap to over-provision, avoids frequent regrows --
// dropping to a single, deliberately conservative 1.25x beyond that (NOT poco_tree's 3-tier
// 2x/1.5x/1.25x taper): growLeafNode/growInternalNode here distribute entries across the target
// page count by count (adjustPageStats' fair share), not by a greedy pack-as-dense-as-possible
// fill the way bulkLoad does -- so a larger candidate page count directly means fewer entries per
// page, which can hurt that page's own compression ratio (shorter RLE-style runs, more per-page
// header overhead), on top of the added pages' overhead. buildFromSortedEntries's shrink-to-actual
// only trims fully-empty trailing pages -- it can't undo a used page that compressed less densely
// because it was asked to hold fewer entries than it could have. Measured: poco_tree's 3-tier
// factors regressed footprint 2-8% under scattered (shuffled/random) insert order for exactly this
// reason; this flatter, more conservative curve stays at or below the old flat-kNumGrowthPages(4)
// footprint across virtually the whole size range instead of crossing above it in the middle.
static constexpr size_t kGrowTaperLow = kSplitPages; // kMaxPages / 8

class Node;
template <typename K, typename CompressionCodec> class RootNode;
template <typename K, typename CompressionCodec> class InternalNode;
template <typename K, typename V, typename CompressionCodec> class LeafNode; // no default on any of these -- BTree isn't templated on the codec (matching poco_tree's original convention), so tree.h always spells out e.g. InternalNode<K, CompressionType> explicitly instead of relying on each node type's own default (not visible until its own header is included)

template <typename K, typename V>
class BTree {
public:
    BTree(std::string indexFile, bool truncate=true);

    bool insert(const K& key, const V& value);
    bool find(const K& key, V& value);
    // Count-bounded scan: collects up to `num` records starting at `key`. Sizes each leaf read
    // via an observed-compression-ratio estimate, but avoids a metadata-probe read when chaining
    // into a later sibling leaf block whose own (blockID, childPages) was already visible on the
    // leaf-adjacent internal page read to locate `key` -- see ScanHint<K> (common.h).
    int scan(const K& key, int num, std::vector<V>& results);
    // Range scan bounded by [startKey, endKey] (both inclusive) instead of a record count. Ported
    // from index/poco_tree/tree.cpp's own scan(startKey, endKey, ...) -- see that file's
    // declaration comment for the full per-level mechanism; identical here, just resolved via
    // CompressionCodec::seek() (RootNode::lowerBoundRange, InternalNode::scanRange,
    // LeafNode::scanRange) instead of array binary search. A distinct overload rather than a
    // distinct name for the same reason noted there (K may itself be an integer type; every call
    // site in this codebase already passes `num` as a genuine int, so it resolves unambiguously
    // in practice).
    int scan(const K& startKey, const K& endKey, std::vector<V>& results);
    void bulkLoad(std::vector<std::pair<K, V>>& data);
    int height();
    uint64_t footprint();
    FootprintBreakdown footprintBreakdown();
    double utilization();
    // Per-level node/page/entry totals, root level first (see system/global.h's LevelKeyStats).
    std::vector<LevelKeyStats> keyStats();
    // Diagnostic (see tree.cpp) -- prints, per level, the min/avg/max number of flat
    // keys a single seek() call at that level actually has to walk.
    void printSeekKeyStats();
    // Diagnostic (see tree.cpp) -- dumps every leaf page's (count, keySize, raw
    // compressed key bytes) to `filename`, e.g. to feed real page shapes into a standalone
    // seek microbenchmark.
    void dumpLeafPageShapes(const std::string& filename);
    // Diagnostic (see tree.cpp) -- same as dumpLeafPageShapes, but for internal-node
    // pages (the concatenated ChildEntry fence-key flat streams) instead of leaf pages.
    void dumpInternalPageShapes(const std::string& filename);

    void print();
    FileManager::IOStats ioStats() const { return sm.getIOStats(); }
    void resetIOStats() { sm.resetIOStats(); }

private:
    // path (tree.cpp) caches each ancestor's already-read (BlockInfo, Buffer<K>*) as we descend,
    // so a balance cascading upward from a child split/grow can mutate an ancestor already in
    // memory instead of re-reading it from disk. Buffer<K>* rather than a bare char* -- internal
    // and root pages now need their own decode scratch too (same reason leaf pages did), and the
    // buffer must stay alive as long as the pointer into it is on the path.

    // root node operations -- these pull (info, buffer) from path.back() themselves (root is
    // never popped off path, unlike internal levels, since it's the base of the descent), matching
    // the original's own convention rather than taking it as a parameter.
    void updateRoot(const ChildEntry<K>& entry);
    void insertRoot(const ChildEntry<K>& originalEntry, const ChildEntry<K>& newEntry);
    // newEntry == nullptr means "update in place, no count change" (updateRoot's fallback, needed
    // only because compression can make a same-count update() fail to fit); non-null means
    // "insert a new child" (a split's originalEntry+newEntry pair) -- same nullable convention as
    // balanceInternalNode's newEntry.
    void splitRoot(Buffer<K>* buffer, RootNode<K, CompressionType>* rootNode, const ChildEntry<K>& originalEntry, const ChildEntry<K>* newEntry, int targetIdx);

    // Shared by growLeafNode/growInternalNode: tapered growth-factor target (see kGrowTaperLow/
    // kGrowTaperMid), clamped to never go below the exact minimum pages `totalEntries` needs
    // assuming nominal (uncompressed-equivalent) per-page capacity -- a conservative safety floor,
    // not the target; buildFromSortedEntries's own bool-return/split-fallback is the real backstop
    // if this guess is still too small (compression makes exact capacity data-dependent, unlike
    // poco_tree's version of this helper).
    static int computeGrowNumPages(int totalPages, long totalEntries, size_t firstPageCap, size_t pageCap);

    // internal node operations
    void insertInternal(const ChildEntry<K>& updateEntry, const ChildEntry<K>& insertEntry);
    void updateInternal(const ChildEntry<K>& entry);
    // newEntry == nullptr means "update in place, no count change" (updateInternal's fallback,
    // needed only because compression can newly make a same-count update() fail to fit); non-null
    // means "insert a new child" (a split's originalEntry+newEntry pair) -- see
    // InternalNode::collectData's own nullable newEntry for the same reason.
    void balanceInternalNode(Buffer<K>* buffer, const ChildEntry<K>& originalEntry, const ChildEntry<K>* newEntry, BlockInfo& info);
    void growInternalNode(InternalNode<K, CompressionType>* node, const ChildEntry<K>* entries, const NodeStat& stat, BlockInfo& info);
    void redistributeInternalNode(InternalNode<K, CompressionType>* node, const ChildEntry<K>* entries, const NodeStat& nodeStat, BlockInfo& info);
    void splitInternalNode(InternalNode<K, CompressionType>* node, const ChildEntry<K>* entries, const NodeStat& nodeStat, BlockInfo& info);

    // leaf node operations
    void balanceLeafNode(Buffer<K>* buffer, const K& key, const V& value, BlockInfo& info);
    void growLeafNode(LeafNode<K, V, CompressionType>* node, const K* keys, const V* values, const NodeStat& stat, BlockInfo& info);
    void redistributeLeafNode(LeafNode<K, V, CompressionType>* node, const K* keys, const V* values, const NodeStat& stat, BlockInfo& info);
    void splitLeafNode(LeafNode<K, V, CompressionType>* node, const K* keys, const V* values, const NodeStat& stat, BlockInfo& info);

    void adjustPageStats(NodeStat& newNodeStat, bool isLeaf=true); // fair redistribution
    void adjustPageStats(NodeStat& newNodeStat, const NodeStat& nodeStat, bool isLeaf=true); // adaptive redistribution
    // bool migratePageStats(int excess, int* pageStats, Stack& stack, int pageIndex, int firstPageCap, int pageCap);
    void init(bool truncate);
    void printNodeInfo();
    void sanityCheck();

    size_t getNodeSize(PageID blockID);
    size_t getAllocatedPages(Offset offset);
    Buffer<K>* read(PageID blockID, int pageIdx, size_t size);
    void read(char* buffer, PageID blockID, int pageIdx, size_t size);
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
};

} // namespace PocoTreeCompressed
