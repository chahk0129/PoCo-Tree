#pragma once
#include "system/global.h"
#include <vector>

namespace PocoTreeCompressed {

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
static constexpr float kAdaptiveRedistributeAlpha = 0.7f; // fixed diffusion rate; tune empirically later

enum class NodeType : uint8_t {
    LEAF = 0,
    INTERNAL,
    ROOT
};

struct BlockInfo {
    int pageIndex;
    int entryIndex; // ChildEntry slot within the parent page that led here during descent --
                     // lets SMO propagation splice the parent directly instead of re-seeking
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
// as "known future" either needs no per-key check at all (an entry strictly between startKey's
// and endKey's own index is entirely contained, by construction) or has already had its own
// ending page resolved against its real fence keys at the point it was captured. Kept lean
// deliberately: a ChildEntry<K> carries kMaxPages keys it would be wasteful to copy just to find
// out how many pages to read.
struct KnownBlock {
    PageID blockID;
    int childPages;
};

// Threaded through the count-based scan()'s descent (root -> each internal level), capturing
// every later sibling ChildEntry visible on the same already-resident page -- no extra I/O.
// Unlike RangeBound<K> there's no endKey to narrow against, so every entry after the one key
// resolves to is captured unconditionally. Reset (knownFutureCount = 0) at the start of every
// level's own search, same reasoning as RangeBound: a match found several levels above the
// leaves describes sibling blocks at that ancestor's own granularity, not leaves, so only the
// leaf-adjacent level's own capture ends up being used by scan()'s leaf continuation loop.
// Sized as a loose upper bound (blockID+key-end-offset metadata is always raw, never compressed
// -- see ChildEntryPageCodec's own comment -- so it alone bounds how many entries could ever fit
// on one page, same reasoning as InternalNode::kFirstPageMaxCap/kPageMaxCap).
template <typename K>
struct ScanHint {
    static constexpr size_t kMaxKnownFutureEntries = kPageSize / (sizeof(PageID) + sizeof(int));
    KnownBlock knownFutureEntries[kMaxKnownFutureEntries];
    int knownFutureCount = 0;
};

// Threaded through scan(startKey, endKey, ...)'s descent (root -> each internal level),
// narrowing what's known about the query's endKey as more of the tree is examined. Populated
// fresh at every level from data already being read for startKey -- no extra I/O at any point
// (each level's own seek() call is O(log runs), not a decode). See PocoTree::RangeBound<K>
// (index/poco_tree/common.h) for the original, fuller comment; semantics here are identical,
// just populated via two independent CompressionCodec::seek() calls (startKey, endKey) instead
// of a quick-check-then-resumed-array-search -- seek() is already sublinear in stored bytes
// regardless of position, so there's no equivalent benefit to resuming from startKey's own
// result the way a plain-array binary search gets from a narrower range.
template <typename K>
struct RangeBound {
    bool endWithinSubtree = true;
    int endPageIndex = -1;
    static constexpr size_t kMaxKnownFutureEntries = kPageSize / (sizeof(PageID) + sizeof(int));
    KnownBlock knownFutureEntries[kMaxKnownFutureEntries];
    int knownFutureCount = 0;
    bool knownFutureComplete = false;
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
} // namespace PocoTreeCompressed
