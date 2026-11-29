#pragma once
#include "system/global.h"
#include <vector>

namespace PocoTree {

// Design knobs, set at configure time (cmake -DPOCO_SPLIT_POLICY=..., -DPOCO_REDISTRIBUTION=...;
// see CMakeLists.txt). The fallbacks below are the defaults: redistribute (adaptive) before
// splitting, and split with SPLIT_SMALL_MIGRATE.
#ifndef POCO_REBALANCE
#define POCO_REBALANCE 1
#endif
#ifndef POCO_BALANCE_POLICY
#define POCO_BALANCE_POLICY 1
#endif
#ifndef POCO_SPLIT_POLICY
#define POCO_SPLIT_POLICY 1
#endif
static constexpr bool REBALANCE = POCO_REBALANCE;
static constexpr int BALANCE_FAIR = 0;
static constexpr int BALANCE_ADAPTIVE = 1; // diffusion-based redistribution toward node-average utilization
static constexpr int BALANCE_POLICY = POCO_BALANCE_POLICY;
static constexpr int SPLIT_FULL = 0;
static constexpr int SPLIT_SMALL_MIGRATE = 1;
static constexpr int SPLIT_POLICY = POCO_SPLIT_POLICY;
static_assert(BALANCE_POLICY == BALANCE_FAIR || BALANCE_POLICY == BALANCE_ADAPTIVE, "bad POCO_BALANCE_POLICY");
static_assert(SPLIT_POLICY == SPLIT_FULL || SPLIT_POLICY == SPLIT_SMALL_MIGRATE, "bad POCO_SPLIT_POLICY");

static constexpr float kPageSplitRightRatio = 0.5f;
static constexpr float kNodeSplitRightRatio = 0.3f;
static constexpr float kSplitTargetFillFactor = 0.7f;
static constexpr float kNodeRedistributeThreshold = 0.8f;
// Redistribution write policy (cmake -DPOCO_REDISTRIBUTE_REWRITE=ON): false writes only the changed
// page range in place; true relocates the block to a fresh extent (same blockID) and writes it whole.
#ifdef POCO_TREE_REDISTRIBUTE_REWRITE
static constexpr bool kRedistributeRewrite = true;
#else
static constexpr bool kRedistributeRewrite = false;
#endif
static constexpr float kAdaptiveRedistributeAlpha = 0.7f; // fixed diffusion rate; tune empirically later

enum class NodeType {
    LEAF = 0,
    INTERNAL,
    ROOT
};

struct BlockInfo {
    int pageIndex;
    int entryIndex; // ChildEntry slot within the parent page that led here during descent --
                     // lets SMO propagation splice the parent directly instead of re-searching
    int totalPages;
    PageID blockID;
    PageID nextBlockID; // for scan
    bool rightmostBlock;

    BlockInfo() :
        pageIndex(-1),
        entryIndex(-1),
        totalPages(0),
        blockID(0),
        nextBlockID(0),
        rightmostBlock(false) { }
    
    BlockInfo(const BlockInfo& other) { memcpy(this, &other, sizeof(BlockInfo)); }

    bool isEmpty() const { return blockID == 0; }
};

template <typename K>
struct ChildEntry {
    PageID blockID;
    int childPages;
    K keys[kMaxPages];

    ChildEntry() : blockID(0), childPages(0) { }
    ChildEntry(PageID blockID, int childPages = 0) : blockID(blockID), childPages(childPages) { }
    ChildEntry(const ChildEntry& other) { memcpy(this, &other, sizeof(ChildEntry)); }

    bool isFull() const { return childPages == kMaxPages; }
    PageID getBlockID() const { return blockID; }
    int getChildPages() const { return childPages; }
    K getMaxKey() const { return keys[childPages - 1]; }
    K getMinKey() const { return keys[0]; }
    void setMaxKey(const K& key) { keys[childPages - 1] = key; }

    bool operator<(const ChildEntry& other) const { return getMaxKey() < other.getMaxKey(); }
    bool operator>(const ChildEntry& other) const { return !(*this < other); }
    
    bool operator<=(const ChildEntry& other) const { return getMaxKey() <= other.getMaxKey(); }
    bool operator>=(const ChildEntry& other) const { return !(*this <= other); }

    ChildEntry& operator=(const ChildEntry& other) {
        blockID = other.blockID;
        childPages = other.childPages;
        memcpy(keys, other.keys, sizeof(K) * childPages);
        return *this;
    }

    void print() const {
        std::cout << "ChildEntry: blockID=" << blockID << ", childPages=" << childPages << ", keys=[";
        for (int i = 0; i < childPages; ++i) {
            std::cout << keys[i];
            if (i < childPages - 1)
                std::cout << ", ";
        }
        std::cout << "]\n";
    }

    bool sanityCheck() const {
        if (blockID == 0) return false; // blockID starts from 1
        if (childPages == 0) return false; // should include at least one childPage
        for (int i = 0; i < childPages - 1; ++i) {
            for (int j = i + 1; j < childPages; ++j) {
                if (keys[i] >= keys[j])
                    return false;
            }
        }
        return true;
    }
};

// Just enough of a ChildEntry to size a wholesale block read -- no keys, since a block captured
// in RangeBound::knownFutureEntries either needs no per-key check at all (an entry strictly
// between startKey's and endKey's own index is entirely contained, by construction) or has
// already had its own ending page resolved against its real fence keys at the point it was
// captured (see RangeBound's own comment). Kept lean deliberately: a ChildEntry<K> carries
// kMaxPages keys it would be wasteful to copy just to find out how many pages to read.
struct KnownBlock {
    PageID blockID;
    int childPages;
};

// Threaded through scanRange()'s descent (root -> each internal level), narrowing what's known
// about the query's endKey as more of the tree is examined. Populated fresh at every level from
// data already being read for startKey -- no extra I/O at any point.
template <typename K>
struct RangeBound {
    // True iff endKey is known (from an entries array already read for startKey) to fall within
    // the same child subtree startKey is descending into. Monotonic across the descent: once an
    // ancestor level rules it out (endKey exceeds that whole subtree's own max key), it can never
    // become true again deeper in the same subtree, so callers skip the extra search entirely
    // once this is already false rather than just discarding its result.
    bool endWithinSubtree = true;
    // Valid whenever endWithinSubtree is true (refined at each level to that level's own exact
    // ending child-page index) OR whenever knownFutureComplete below is true (in which case it
    // describes the ending page within knownFutureEntries's own last element instead).
    int endPageIndex = -1;
    // Populated whenever endWithinSubtree is false but this same page's later sibling entries
    // (beyond startKey's own) are visible -- stack-allocated, no heap allocation at any point.
    // Every entry here, up to knownFutureCount, is a DEFINITELY fully-contained block regardless
    // of whether the range's true end was also pinned down: it's either strictly between
    // startKey's and endKey's own index (entirely contained, no per-key check needed at all), or
    // -- only when knownFutureComplete is also true -- endKey's own entry itself, the *last*
    // element, partially needed up to endPageIndex (resolved against that entry's own fence keys
    // at the point it was captured, since KnownBlock itself carries no keys to resolve it from
    // later). When knownFutureComplete is false, every captured entry is still a guaranteed
    // wholesale-read block, but the range's actual end lies beyond what this page could show, and
    // must still be discovered incrementally once these are exhausted -- "at least identify if
    // the next block needs a full-page fetch or not," even without knowing exactly where the
    // range ends yet. Reset at the start of every level's own search, so only the most recent
    // level's finding survives -- a match found several levels above the leaves describes blocks
    // at that ancestor's own granularity (e.g. other internal nodes, not leaves), and isn't
    // directly actionable without a further descent this design doesn't attempt; only a finding
    // at the leaf-adjacent level (whichever call happens to be last) ever actually gets used by
    // the leaf-level continuation loop.
    static constexpr size_t kMaxKnownFutureEntries = kPageSize / sizeof(ChildEntry<K>);
    KnownBlock knownFutureEntries[kMaxKnownFutureEntries];
    int knownFutureCount = 0;
    bool knownFutureComplete = false;
};

// Threaded through the count-based scan()'s descent (root -> each internal level), capturing
// every later sibling ChildEntry visible on the same already-resident page -- no extra I/O.
// Unlike RangeBound<K> there's no endKey to narrow against, so every entry after the one key
// resolves to is captured unconditionally. Reset (knownFutureCount = 0) at the start of every
// level's own search, same reasoning as RangeBound: a match found several levels above the
// leaves describes sibling blocks at that ancestor's own granularity, not leaves, so only the
// leaf-adjacent level's own capture ends up being used by scan()'s leaf continuation loop.
template <typename K>
struct ScanHint {
    static constexpr size_t kMaxKnownFutureEntries = kPageSize / sizeof(ChildEntry<K>);
    KnownBlock knownFutureEntries[kMaxKnownFutureEntries];
    int knownFutureCount = 0;
};

struct NodeStat {
    int numPages;
    int totalEntries;
    int overFlowPage;
    int page[kMaxPages];

    NodeStat(int numPages=0, int totalEntries=0)
        : numPages(numPages), totalEntries(totalEntries), overFlowPage(-1) { }
};

struct Stack {
    int index;
    int data[kMaxPages - 1];

    Stack(): index(-1) { }

    int top() const { assert(!isEmpty()); return data[index]; }
    bool isEmpty() const { return index == -1; }
    void push(int value) { data[++index] = value; }
    void pop() { index--; }
};

struct Queue {
    int _front;
    int _back;
    int data[kMaxPages - 1];

    Queue(): _front(0), _back(0) { }

    int front() const { assert(!isEmpty()); return data[_front]; }
    int size() const { return _back - _front; }
    bool isEmpty() const { return _front == _back; }
    void push(int value) { assert(_back < kMaxPages - 1); data[_back++] = value; }
    void pop() { assert(!isEmpty()); _front++; }
};

template <typename K, typename V>
using KeyValueType = std::pair<K, V>;
} // namespace PocoTree