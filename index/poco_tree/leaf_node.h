#pragma once
#include "index/poco_tree/node.h"

namespace PocoTree {

template <typename K, typename V>
class alignas(kBlockSize) LeafNode : public Node {
public:
    static constexpr size_t kPageHeaderBytes = sizeof(Node);
    static constexpr size_t kFirstPageHeaderBytes = kPageHeaderBytes + sizeof(int) + sizeof(PageID);
    static constexpr size_t kFirstPageCap = (kPageSize - kFirstPageHeaderBytes) / sizeof(KeyValueType<K, V>);
    static constexpr size_t kFirstPagePadding = kPageSize - kFirstPageHeaderBytes - kFirstPageCap * sizeof(KeyValueType<K, V>);
    static constexpr size_t kPageCap = (kPageSize - sizeof(NodeType) - sizeof(int)) / sizeof(KeyValueType<K, V>);
    static constexpr size_t kMaxCnt = kFirstPageCap + (kMaxPages - 1) * kPageCap;

    struct alignas(kPageSize) Page {
        NodeType type;
        int count;
        KeyValueType<K, V> data[kPageCap];
    };

    static_assert(kFirstPageHeaderBytes + kFirstPageCap * sizeof(KeyValueType<K, V>) + kFirstPagePadding == kPageSize);
    static_assert(sizeof(Page) == kPageSize);

    LeafNode(int numPages=1, PageID next=0);
   
    // data functions
    bool insert(const K& key, const V& value);
    int scan(const K& key, int num, std::vector<V>& results) const;
    // `pages` is one pointer per loaded page (pages[i] = the i-th page of this read, i in
    // [0, numPagesLoaded)) rather than one contiguous buffer -- each page is self-contained
    // (pageCountAt/pageDataAt only ever dereference a single page's own pointer, never cross a
    // page boundary), so the pages backing one read need not be physically contiguous. This lets
    // tree.cpp's cachedRead-style callers mix cache-hit pages (pointers straight into
    // g_bufferPool's own storage) with freshly-read pages (pointers into a caller-owned scratch
    // buffer) in the same call (scatter-gather).
    static int scan(char* const* pages, const K& key, std::vector<V>& values, int numValues, int numPagesLoaded, BlockInfo& info);
    // Range counterpart to scan(): collects every entry with key in [startKey, endKey] from the
    // already-loaded pages starting at info.pageIndex, stopping as soon as a key exceeding endKey
    // is found (reachedEnd) instead of after a fixed count. The caller uses reachedEnd to tell
    // whether the true end of the range has now been located (no more blocks need reading) or
    // whether this read was deliberately bounded elsewhere (by block/page count) and more may
    // follow. See scan()'s own comment above for why `pages` is a per-page pointer array.
    static int scanRange(char* const* pages, const K& startKey, const K& endKey, std::vector<V>& values, int numPagesLoaded, BlockInfo& info, bool& reachedEnd);
    static int lowerBound(const KeyValueType<K, V>* entries, int count, const K& key);
    static bool search(char* page, const K& key, V& value, BlockInfo& info);
    static bool insert(char* page, const K& key, const V& value, BlockInfo& info);
    int lowerBoundPage(const K& key) const;
    int lowerBoundEntry(const K& key, int pageIdx) const;

    void collectData(NodeStat& stat, KeyValueType<K, V>* buffer, const K& key, const V& value, int pageIndex) const;
    int collectData(KeyValueType<K, V>* buffer) const;
    void buildFromSortedEntries(const KeyValueType<K, V>* entries, ChildEntry<K>& parentEntry, const NodeStat& stat);
    void buildFromSortedEntries(const KeyValueType<K, V>* entries, const std::vector<int>& pageCounts);
    // redistribute in place: reuses pages whose data hasn't actually changed instead of
    // rebuilding every page from scratch. Returns the [first, last] range of pages this call
    // actually wrote to, so the caller can write just that range back to disk.
    std::pair<int, int> redistributeInPlace(const KeyValueType<K, V>* entries, ChildEntry<K>& parentEntry,
                                             const NodeStat& oldStat, NodeStat& newStat);

    // metadata functions
    bool isFull() const { return getCount() == kMaxCnt; }
    static bool isPageFull(const char* ptr, int pageIdx) { return pageCountAt(ptr, pageIdx) >= pageCapacity(pageIdx); }
    PageID getNext() const { return next; }
    void setNext(PageID nextID) { next = nextID; }
    int getCount() const;
    K maxKey() const { return getPageMaxKey(static_cast<int>(getNumPages()) - 1); } 
    K minKey() const { return getPageData(0)[0].first; }
    K getPageMaxKey(int pageIdx) const { return getPageData(pageIdx)[getPageCount(pageIdx) - 1].first; }
    static NodeType getPageType(const char* page) { return *reinterpret_cast<const NodeType*>(page); }
    static int pageCountAt(const char* page, int pageIdx);
    static int pageCapacity(int pageIdx) { return pageIdx == 0 ? kFirstPageCap : kPageCap; }
    static void setPageCount(char* page, int pageIdx, int newCount); 
    static KeyValueType<K, V>* pageDataAt(char* page, int pageIdx);
    int getPageFenceKeys(K* keys) const;
    void sanityCheck() const;
    void print(PageID blockID=0) const;
    
private:
    int getPageCount(int pageIdx) const;
    void setPageCount(int pageIdx, int newCount);
    KeyValueType<K, V>* getPageData(int pageIdx);
    const KeyValueType<K, V>* getPageData(int pageIdx) const;
    K pageFenceKey(int pageIdx) const { return getPageMaxKey(pageIdx); }

    // first page contents (including node header + prev pointer + next pointer)
    PageID next;
    char firstPagePadding[kFirstPagePadding];
    int firstPageCount;
    KeyValueType<K, V> firstPageData[kFirstPageCap];
    // rest pages
    Page restPages[kMaxPages - 1];
};

} // namespace PocoTree