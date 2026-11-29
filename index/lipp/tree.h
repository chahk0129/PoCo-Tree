#pragma once

#include "index/lipp/node.h"
#include "system/file.h"
#include "system/packed_space.h"
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace LIPP {

// Native disk-based LIPP port.
//
// Unlike PGM/FITing-Tree/ALEX, LIPP has no separate model-node/data-node split: every node is
// the same shape (a small linear-model header + an item array), and each item slot directly
// holds either a (key,value) pair, a pointer to a child node, or nothing. bulkLoad/rebuild fit
// each node's model via the paper's own FMCD procedure (buildNode); insert() places a new key
// directly into an empty slot when possible, or resolves a model collision by spinning off a
// tiny 2-key child node -- and periodically rebuilds a whole subtree from scratch when a
// root-to-leaf scan finds one that's accumulated too much collision traffic relative to its size
// (the exact trigger condition is ported from the reference).
template <typename K, typename V>
class Tree {
public:
    Tree(std::string indexFile, bool truncate = true);

    void bulkLoad(std::vector<std::pair<K, V>>& data);
    bool insert(const K& key, const V& value);
    bool find(const K& key, V& value) const;
    bool remove(const K& key) const;
    int scan(const K& key, int num, std::vector<V>& results) const;

    int height() const;
    uint64_t footprint() const;
    FootprintBreakdown footprintBreakdown() const;
    double utilization() const;
    void print() const;

    FileManager::IOStats ioStats() const { return sm.getIOStats(); }
    void resetIOStats() { sm.resetIOStats(); }

private:
    // ---------------------------------------------------------------------------------------
    // On-disk node I/O
    // ---------------------------------------------------------------------------------------

    // A node's header plus the kPageSize block it sits in, which also holds items [0, c1).
    struct NodeHandle {
        Offset addr;
        NodeHeader header;
        NodeLayout<K, V> layout;
        Offset blockAddr; // address of `block`
        bool hasBlock;    // `block` holds the header's block as read raw from disk (items may be served from it)
        alignas(kPageSize) char block[kPageSize];
    };

    NodeHandle readNode(Offset addr) const;
    // find()/scanFrom()-only twin of readNode(), going through the buffer pool. LIPP has no clean
    // leaf/non-leaf page split (DATA and CHILD items interleave within one node's own item array,
    // and packed nodes share blocks), so the handle carries no block of its own. insert()'s
    // descent calls readNode() above.
    NodeHandle readNodeCached(Offset addr) const;
    // Buffer-pool-backed byte-range read backing readNodeCached() only -- same page-stitching
    // shape as index/ALEX's cachedReadModel/index/pgm's cachedReadIndexPages (unconditional cache
    // use when g_bufferPool is set, no flag).
    void cachedReadRange(char* dst, Offset offset, size_t len) const;
    // Rewrites only the fixed-size header fields at `addr` -- used for the
    // size/numInserts/numInsertToData bookkeeping bump every node on an insert's path receives.
    void writeHeaderFields(Offset addr, const NodeHeader& header) const;

    // Items [0, c1) come straight from nh.block; any other item costs one kPageSize block read.
    Item<K, V> readItem(const NodeHandle& nh, int64_t pos) const;
    void writeItem(const NodeHandle& nh, int64_t pos, const Item<K, V>& item) const;
    // Every item of the node -- used by collectAndFree's subtree walk and walkTree's
    // footprint/utilization accounting, both of which need every item anyway.
    std::vector<Item<K, V>> readAllItems(const NodeHandle& nh) const;
    // Batched read of items [start, start+count): items still in nh.block are copied from it, the
    // rest come from one read spanning their (contiguous) full blocks. Used by insert()/
    // collectAndFree()/rebuildSubtree()/walkTree(), always with a readNode()-built handle --
    // scan()'s own SAT-mode sweep calls the cached twin below instead. kScanBatchItems (one
    // block's worth per batch, matching the reference's own range_core_len exactly -- it reads
    // one block at a time, only advancing to the next once the current one is exhausted and more
    // results are still needed) lives on scanFrom(), not here -- see its comment for why a larger
    // pre-fetch is avoided.
    std::vector<Item<K, V>> readItemsRange(const NodeHandle& nh, int64_t start, int64_t count) const;
    // find()/scanFrom()-only twin of readItemsRange() above, going through the buffer pool.
    // Since kScanBatchItems is one block, a call here is bounded to roughly single-page
    // granularity, where per-page caching pays off (on multi-page spans, per-page peek()/put()
    // bookkeeping can cost more than one big raw read). Always called with a readNodeCached()-built
    // handle (hasBlock == false), so -- same reasoning as readItemCached() -- there's no
    // "already in nh.block" shortcut to preserve for the [0, c1) run either.
    std::vector<Item<K, V>> readItemsRangeCached(const NodeHandle& nh, int64_t start, int64_t count) const;

    // find()-only twin of readItem() above, going through the buffer pool. Always
    // called with a readNodeCached()-built handle (hasBlock == false), so unlike the original
    // there's no "already in nh.block" shortcut to preserve -- goes through cachedReadRange()
    // unconditionally. A single ItemOnDisk-sized read (almost always one page) has none of
    // the large-span bookkeeping cost. insert()/collectAndFree()/rebuildSubtree()/walkTree() call
    // the raw readItem() above (always with a readNode()-built handle).
    Item<K, V> readItemCached(const NodeHandle& nh, int64_t pos) const;

    // Releases one node's extent (its layout is recomputed from addr + numItems).
    void freeNode(Offset addr, int64_t numItems);

    // ---------------------------------------------------------------------------------------
    // FMCD node construction (shared by bulkLoad and insert()'s rebuild path)
    // ---------------------------------------------------------------------------------------

    // An in-memory node still being built: its header (size/buildSize/numItems/slope/intercept
    // already final) and item array, where CHILD slots may still point at a not-yet-written
    // PendingNode (see `children`) rather than a real on-disk address; writeSubtree() assigns
    // every address before writing anything.
    struct PendingNode {
        NodeHeader header;
        std::vector<Item<K, V>> items;
        std::vector<std::pair<int64_t, std::unique_ptr<PendingNode>>> children; // by slot, ascending
        Offset addr = 0; // assigned by writeSubtree's placement pass
    };

    // Fits a linear model over keys[0..size) via LIPP's FMCD procedure and partitions the keys
    // into this node's item array, recursively building a child PendingNode for every model
    // collision (a predicted slot claimed by more than one key). Ported from bulk_load_disk's
    // per-segment body (the `else` branch, size > 2).
    std::unique_ptr<PendingNode> buildNode(const K* keys, const V* values, int64_t size) const;
    // The reference's own build_node_two: a fixed 8-slot node for exactly 2 keys, via a simpler
    // two-point model fit. Used both for size==2 inside buildNode and for the conflict-resolution
    // node insert() spins off when a DATA slot collides with a new key.
    std::unique_ptr<PendingNode> buildNodeTwo(K key1, V value1, K key2, V value2) const;
    // Minimal 0- or 1-key node -- an empty tree, or a rebuild that collects down to <2 keys.
    // Not reachable from the reference's own bulk_load_disk (never called with size < 2 there --
    // its FMCD path unconditionally reads keys[size-2], which is out of bounds for size == 1);
    // this port's own explicit fix for that gap.
    static std::unique_ptr<PendingNode> makeTrivialNode();
    // Writes a whole pending subtree contiguously in preorder (a node, then its children's
    // subtrees left to right): a placement pass assigns every node's address, then the bytes are
    // streamed out in large sequential writes. Returns the subtree root's address.
    Offset writeSubtree(PendingNode& root);
    // Placement pass helpers: total minimum bytes, end offset when laid out from `cursor`, and
    // the address-assigning version of the same walk.
    static uint64_t subtreeRawBytes(const PendingNode& node);
    static uint64_t subtreeEnd(const PendingNode& node, uint64_t cursor);
    static uint64_t assignAddresses(PendingNode& node, uint64_t cursor);

    // Predicts an item slot for `key` under `header`'s linear model, clamped to
    // [0, header.numItems). Ported from storage_management.h's predict_pos, including its exact
    // "long-double multiply, but compare/clamp on a double" quirk.
    static int64_t predictPos(const NodeHeader& header, const K& key);

    // ---------------------------------------------------------------------------------------
    // insert()'s rebuild path
    // ---------------------------------------------------------------------------------------

    // One entry of insert()'s root-to-leaf traversal path -- kept so the rebuild-trigger scan
    // and the actual rebuild (if triggered) don't need to re-traverse from the root.
    struct PathEntry {
        Offset addr;
        NodeHeader header; // as read during the descent, before this insert's own bump
        int64_t pos;       // this node's predicted slot for the key being inserted
    };

    // In-order collection of every (key,value) pair in the subtree rooted at `addr`, releasing
    // each node's extent as it's consumed.
    void collectAndFree(Offset addr, std::vector<K>& keys, std::vector<V>& values);
    // Rebuilds path[i]'s whole subtree from scratch and splices the result back in (either as
    // the new root, if i == 0, or by patching path[i-1]'s already-known slot). Not const: the
    // i == 0 case reassigns `root`.
    void rebuildSubtree(std::vector<PathEntry>& path, size_t i);

    // ---------------------------------------------------------------------------------------
    // Tree walk (footprint/height/utilization/scan's SAT-mode recursion)
    // ---------------------------------------------------------------------------------------

    struct WalkStats {
        uint64_t leafBytes = 0;
        uint64_t nonLeafBytes = 0;
        int64_t numItemSlots = 0; // sum of numItems across every node -- utilization denominator
        int64_t numKeys = 0;      // sum of DATA items actually present -- utilization numerator
        int maxDepth = 0;
    };
    void walkTree(Offset addr, int depth, WalkStats& stats) const;

    // scan()'s in-order sweep, ported from storage_management.h's range_core_len. `sat` mirrors
    // the reference's own SAT flag: once true, every item in the (sub)tree rooted at `addr` is
    // unconditionally collected (we're already past `key` in key order); while false, this call
    // is still descending toward the predicted starting position.
    void scanFrom(Offset addr, const K& key, bool sat, int num, std::vector<V>& results) const;

    Offset root;
    mutable FileManager sm;

    PackedSpace space{kNodeHeaderSize};
};

} // namespace LIPP
