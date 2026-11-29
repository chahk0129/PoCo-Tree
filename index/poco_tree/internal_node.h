#pragma once
#include "index/poco_tree/node.h"

namespace PocoTree {

template <typename K>
class alignas(kBlockSize) InternalNode : public Node {
public:
    static constexpr size_t kPageHeaderBytes = sizeof(Node);
    static constexpr size_t kFirstPageHeaderBytes = kPageHeaderBytes + sizeof(int);
    static constexpr size_t kChildEntryBytes = sizeof(ChildEntry<K>);
    static constexpr size_t kFirstPageCap = (kPageSize - kFirstPageHeaderBytes) / kChildEntryBytes;
    static constexpr size_t kFirstPagePadding = kPageSize - kFirstPageHeaderBytes - kFirstPageCap * kChildEntryBytes;
    static constexpr size_t kPageCap = (kPageSize - sizeof(NodeType) - sizeof(int)) / kChildEntryBytes;
    static constexpr size_t kMaxCnt = kFirstPageCap + (kMaxPages - 1) * kPageCap;

    struct alignas(kPageSize) Page {
        NodeType type;
        int count;
        ChildEntry<K> data[kPageCap];
    };

    static_assert(kFirstPageHeaderBytes + kFirstPageCap * sizeof(ChildEntry<K>) + kFirstPagePadding == kPageSize);
    static_assert(sizeof(Page) == kPageSize);

    InternalNode(int numPages=1);

    static void insert(char* page, const ChildEntry<K>& entry, int pageIdx, int entryIdx=-1);
    static void update(char* page, const ChildEntry<K>& entry, int pageIdx, int entryIdx);
    // Also captures -- from this same already-read page, zero extra I/O -- every later sibling
    // entry beyond the one key resolves to (see ScanHint<K>'s own comment).
    static void scan(char* page, const K& key, BlockInfo& info, ScanHint<K>& hint);
    // Like scan(), but also narrows the endKey side: if bound.endWithinSubtree is (still) true
    // coming in, checks whether endKey's own entry on this page is the same one startKey resolves
    // to -- if so, stays true and endPageIndex is refined to this level's exact child-page index;
    // if not, searches this same page's later sibling entries for endKey too, populating
    // bound.knownFutureEntries when found there. If bound.endWithinSubtree was already false
    // coming in (an ancestor level already ruled out the whole current subtree), the search is
    // skipped entirely -- it's guaranteed to fail again here too, since this page's own entries
    // are all bounded by that same ancestor's fence key -- and any knownFutureEntries left over
    // from that ancestor's own (different-granularity) finding is discarded rather than kept. See
    // RangeBound<K>'s own comment (common.h) for the full contract. No extra I/O either way:
    // reuses the page already read for startKey.
    static void scanRange(char* page, const K& startKey, const K& endKey, BlockInfo& info, RangeBound<K>& bound);
    // returns the ChildEntry index within this page that was followed to reach the next level --
    // callers stash it (BlockInfo::entryIndex) so a later SMO can splice this entry back in
    // without re-searching for it.
    static int lowerBound(char* page, const K& key, BlockInfo& info);
    static int lowerBoundPage(const ChildEntry<K>* entries, int count, const K& key);
    static int lowerBoundEntry(const K* keys, int count, const K& key);
    int lowerBoundPage(const K& key) const;
    int lowerBoundEntry(const K& key, int pageIdx) const;
    void updateAndInsert(const ChildEntry<K>& updateEntry, const ChildEntry<K>& insertEntry);
    std::pair<int, int> update(const ChildEntry<K>& entry);
    void insert(const ChildEntry<K>& entry, int pageIdx=-1, int entryIdx=-1);

    void collectData(NodeStat& stat, ChildEntry<K>* entries, const ChildEntry<K>& originalEntry, const ChildEntry<K>& newEntry, int targetPageIdx, int targetEntryIdx);
    int collectData(ChildEntry<K>* entries);
    void buildFromSortedEntries(const ChildEntry<K>* entries, ChildEntry<K>& parentEntry, const NodeStat& stat);
    void buildFromSortedEntries(const ChildEntry<K>* entries, int count, ChildEntry<K>& parentEntry); // for root split
    void buildFromSortedEntries(const ChildEntry<K>* entries, const std::vector<int>& pageCounts); // for bulkload
    // redistribute in place: reuses pages whose data hasn't actually changed instead of
    // rebuilding every page from scratch. Returns the [first, last] range of pages this call
    // actually wrote to, so the caller can write just that range back to disk.
    std::pair<int, int> redistributeInPlace(const ChildEntry<K>* entries, ChildEntry<K>& parentEntry,
                                             const NodeStat& oldStat, NodeStat& newStat);

    bool isFull() const { return getCount() == kMaxCnt; }
    static bool isPageFull(const char* ptr, int pageIdx) { return pageCountAt(ptr, pageIdx) == pageCapacity(pageIdx); }
    PageID getChild(int index) const { return entryAt(index).blockID; }
    K getPageMaxKey(int pageIdx) const;
    int getPageFenceKeys(K* keys) const;

    int getCount() const;
    void setCount(int newCount); 
    const ChildEntry<K>& pageEntryAt(const char* page, int index, bool firstPage) const;

    static NodeType getPageType(const char* page) { return *reinterpret_cast<const NodeType*>(page); }
    static void setPageCount(char* page, int pageIdx, int newCount);
    static int pageCountAt(const char* page, int pageIdx);
    static int pageCapacity(int pageIdx) { return pageIdx == 0 ? kFirstPageCap : kPageCap; }
    static ChildEntry<K>* pageDataAt(char* page, int pageIdx);
    void sanityCheck() const;
    void print(PageID blockID=0) const;

private:
    int getPageCount(int pageIdx) const;
    void setPageCount(int pageIdx, int newCount);
    ChildEntry<K>* getPageData(int pageIdx);
    const ChildEntry<K>* getPageData(int pageIdx) const;

    ChildEntry<K>& entryAt(int index); 
    const ChildEntry<K>& entryAt(int index) const;

    // first page contents (including node header)
    int firstPageCount;
    char firstPagePadding[kFirstPagePadding];
    ChildEntry<K> firstPageData[kFirstPageCap];
    // rest pages
    Page restPages[kMaxPages - 1];
};

} // namespace PocoTree