#include "index/poco_tree/leaf_node.h"
#include "index/poco_tree/internal_node.h"

namespace PocoTree {

template <typename K, typename V>
LeafNode<K, V>::LeafNode(int numPages, PageID next) 
    : Node(NodeType::LEAF, numPages), firstPageCount(0), next(next) {
    for (int i=0; i<numPages-1; ++i) {
        restPages[i].type = NodeType::LEAF;
        restPages[i].count = 0;
    }
}

template <typename K, typename V>
int LeafNode<K, V>::getCount() const {
    int total = firstPageCount;
    for (int pageIdx = 1; pageIdx < numPages; ++pageIdx)
        total += getPageCount(pageIdx);
    return total;
}

// static function for page-based access
template <typename K, typename V>
int LeafNode<K, V>::lowerBound(const KeyValueType<K, V>* entries, int count, const K& key) {
    int left = 0;
    int right = count;
    while (left < right) {
        int mid = left + (right - left) / 2;
        if (entries[mid].first < key)
            left = mid + 1;
        else
            right = mid;
    }
    return left;
}

template <typename K, typename V>
int LeafNode<K, V>::scan(char* const* pages, const K& key, std::vector<V>& values, int numValues, int numPagesLoaded, BlockInfo& info) {
    int countValues = 0;
    bool completed = false;
    for (int i=0; i<numPagesLoaded; ++i) {
        char* ptr = pages[i];
        int pageIndex = info.pageIndex + i;
        int count = static_cast<int>(pageCountAt(ptr, pageIndex));
        auto* entries = pageDataAt(ptr, pageIndex);
        if (count == 0) continue;

        int left = 0;
        int right = count;
        while (left < right) {
            int mid = left + (right - left) / 2;
            if (key <= entries[mid].first)
                right = mid;
            else
                left = mid + 1;
        }

        for (int idx = left; idx < count; ++idx) {
            values.push_back(entries[idx].second);
            countValues++;
            if (countValues == numValues) {
                completed = true;
                break;
            }
        }
        if (completed) break;
    }
    return countValues;
}

template <typename K, typename V>
int LeafNode<K, V>::scanRange(char* const* pages, const K& startKey, const K& endKey, std::vector<V>& values, int numPagesLoaded, BlockInfo& info, bool& reachedEnd) {
    int countValues = 0;
    reachedEnd = false;
    for (int i = 0; i < numPagesLoaded; ++i) {
        char* ptr = pages[i];
        int pageIndex = info.pageIndex + i;
        int count = static_cast<int>(pageCountAt(ptr, pageIndex));
        auto* entries = pageDataAt(ptr, pageIndex);
        if (count == 0) continue;

        // Only matters for i==0 (the first loaded page): entries on any later page in this same
        // read already exceed startKey, so this naturally resolves to 0 there -- cheap enough to
        // just run it uniformly rather than special-case i==0, matching scan()'s own pattern.
        int left = 0;
        int right = count;
        while (left < right) {
            int mid = left + (right - left) / 2;
            if (startKey <= entries[mid].first)
                right = mid;
            else
                left = mid + 1;
        }

        for (int idx = left; idx < count; ++idx) {
            if (entries[idx].first > endKey) {
                reachedEnd = true;
                break;
            }
            values.push_back(entries[idx].second);
            countValues++;
        }
        if (reachedEnd) break;
    }
    return countValues;
}

template <typename K, typename V>
bool LeafNode<K, V>::search(char* page, const K& key, V& value, BlockInfo& info) {
    int count = static_cast<int>(pageCountAt(page, info.pageIndex));
    auto* entries = pageDataAt(page, info.pageIndex);
    assert(count >= 0);
    if (count == 0) return false;
    int idx = lowerBound(entries, count, key);
    if (idx < count && entries[idx].first == key) {
        value = entries[idx].second;
        return true;
    }
    return false;
}

// static function for page-based access
template <typename K, typename V>
bool LeafNode<K, V>::insert(char* page, const K& key, const V& value, BlockInfo& info) {
    int count = LeafNode<K, V>::pageCountAt(page, info.pageIndex);
    assert(count <= pageCapacity(info.pageIndex));
    auto* entries = LeafNode<K, V>::pageDataAt(page, info.pageIndex);
    int entryIdx = lowerBound(entries, count, key);
    bool inserted = false;
    if (entryIdx < count && entries[entryIdx].first == key) // update existing key
        entries[entryIdx].second = value;
    else {
        if (count) {
            memmove(entries + entryIdx + 1, entries + entryIdx, (count - entryIdx) * sizeof(KeyValueType<K, V>));
            entries[entryIdx] = {key, value};
        }
        else
            entries[0] = {key, value};
        assert(count + 1 <= pageCapacity(info.pageIndex));
        LeafNode<K, V>::setPageCount(page, info.pageIndex, count + 1);
        inserted = true;
    }
    return inserted;
}

template <typename K, typename V>
int LeafNode<K, V>::lowerBoundPage(const K& key) const {
    int left = 0;
    int right = numPages;
    while (left < right) {
        int mid = left + (right - left) / 2;
        if (pageFenceKey(mid) < key)
            left = mid + 1;
        else
            right = mid;
    }
    if (left >= numPages)
        return numPages - 1;
    return left;
}

template <typename K, typename V>
int LeafNode<K, V>::lowerBoundEntry(const K& key, int pageIdx) const {
    int left = 0;
    int right = getPageCount(pageIdx);
    auto* pageData = getPageData(pageIdx);
    while (left < right) {
        int mid = left + (right - left) / 2;
        if (pageData[mid].first < key)
            left = mid + 1;
        else
            right = mid;
    }
    return left;
}

template <typename K, typename V>
bool LeafNode<K, V>::insert(const K& key, const V& value) {
    int pageIdx = lowerBoundPage(key);
    int entryIdx = lowerBoundEntry(key, pageIdx);
    int pageCnt = getPageCount(pageIdx);
    auto* pageData = getPageData(pageIdx);
    assert(entryIdx <= pageCnt);
    if (entryIdx < pageCnt && pageData[entryIdx].first == key) { // update existing key
        pageData[entryIdx].second = value;
        return false;
    }
    // insert at entryIdx
    memmove(pageData + entryIdx + 1, pageData + entryIdx, (pageCnt - entryIdx) * sizeof(KeyValueType<K, V>));
    pageData[entryIdx] = {key, value};
    setPageCount(pageIdx, pageCnt + 1);
    return true;
}

// static function for page-based access
template <typename K, typename V>
int LeafNode<K, V>::scan(const K& key, int num, std::vector<V>& results) const {
    int pageIdx = lowerBoundPage(key);
    int entryIdx = lowerBoundEntry(key, pageIdx);
    int count = 0;
    while (pageIdx < getNumPages() && count < num) {
        uint16_t pageCnt = getPageCount(pageIdx);
        auto* pageData = getPageData(pageIdx);
        for (; entryIdx < pageCnt && count < num; ++entryIdx) {
            if (pageData[entryIdx].first >= key) {
                results.push_back(pageData[entryIdx].second);
                ++count;
            }
        }
        ++pageIdx;
        entryIdx = 0;
    }
    return count;
}

template <typename K, typename V>
void LeafNode<K, V>::collectData(NodeStat& stat, KeyValueType<K, V>* buffer, const K& key, const V& value, int targetPageID) const {
    // sanityCheck();
    int count = 0;
    int numPages = getNumPages();
    stat.numPages = numPages;
    for (int pageIdx = 0; pageIdx < numPages; ++pageIdx) {
        int pageCnt = getPageCount(pageIdx);
        int pageCap = (pageIdx == 0) ? kFirstPageCap : kPageCap;
        auto* pageData = getPageData(pageIdx);
        if (pageIdx == targetPageID) {
            // find the idx of the new entry
            int entryIdx = lowerBoundEntry(key, pageIdx);
            assert(entryIdx <= pageCnt);
            // there is no update case, should have been detected before balancing the node
            memcpy(buffer + count, pageData, entryIdx * sizeof(KeyValueType<K, V>));
            buffer[count + entryIdx] = {key, value}; // squeeze in the new entry
            memcpy(buffer + count + entryIdx + 1, pageData + entryIdx, (pageCnt - entryIdx) * sizeof(KeyValueType<K, V>));
            ++pageCnt;
            if (pageCnt > pageCap) {
                assert(stat.overFlowPage == -1); // should only have one overflow page
                stat.overFlowPage = pageIdx;
            }
        }
        else
            memcpy(buffer + count, pageData, pageCnt * sizeof(KeyValueType<K, V>));
        count += pageCnt;
        stat.page[pageIdx] = pageCnt;
    }
    stat.totalEntries = count;
}

template <typename K, typename V>
int LeafNode<K, V>::collectData(KeyValueType<K, V>* buffer) const {
    // sanityCheck();
    int count = 0;
    int numPages = getNumPages();
    for (int pageIdx = 0; pageIdx < numPages; ++pageIdx) {
        int pageCnt = getPageCount(pageIdx);
        auto* pageData = getPageData(pageIdx);
        memcpy(buffer + count, pageData, pageCnt * sizeof(KeyValueType<K, V>));
        assert(pageCnt <= ((pageIdx == 0) ? kFirstPageCap : kPageCap));
        count += pageCnt;
    }
    return count;
}

// for split/redistribute (fair)
template <typename K, typename V>
void LeafNode<K, V>::buildFromSortedEntries(const KeyValueType<K, V>* entries, ChildEntry<K>& parentEntry, const NodeStat& stat) {
    int pageIdx = 0;
    // first page
    firstPageCount = stat.page[pageIdx];
    assert(firstPageCount <= kFirstPageCap);
    memcpy(firstPageData, entries, firstPageCount * sizeof(KeyValueType<K, V>));
    int entryIdx = firstPageCount;
    parentEntry.childPages = numPages;
    parentEntry.keys[pageIdx] = entries[entryIdx - 1].first;
    ++pageIdx;

    // rest pages
    for (; pageIdx < numPages; ++pageIdx) {
        int pageCnt = stat.page[pageIdx];
        restPages[pageIdx - 1].type = NodeType::LEAF;
        restPages[pageIdx - 1].count = pageCnt;
        assert(pageCnt <= kPageCap);
        memcpy(restPages[pageIdx - 1].data, entries + entryIdx, pageCnt * sizeof(KeyValueType<K, V>));
        entryIdx += pageCnt;
        parentEntry.keys[pageIdx] = entries[entryIdx - 1].first;
    }
    assert(entryIdx == stat.totalEntries);
}

// redistribute in place: `this` already holds the current on-disk content of every page (it was
// read from disk before the caller decided to redistribute), so a page whose position in the
// sorted sequence didn't move needs no work at all. A page whose start stayed put but whose count
// only shrank at the tail needs no copy either -- just a smaller count. Only a page whose start
// actually shifted, or whose count grew past what's already there, needs bytes from `entries`.
// Exception: oldStat.page[] already includes the pending insert's +1 at oldStat.overFlowPage (see
// collectData), so that one page's *physical* count is one less than oldStat reports, and its
// physical data doesn't contain the new entry anywhere -- it always needs a full copy regardless
// of what the count comparison alone would suggest.
template <typename K, typename V>
std::pair<int, int> LeafNode<K, V>::redistributeInPlace(const KeyValueType<K, V>* entries, ChildEntry<K>& parentEntry,
                                                          const NodeStat& oldStat, NodeStat& newStat) {
    parentEntry.childPages = numPages;
    int targetPageIdx = oldStat.overFlowPage;
    assert(targetPageIdx >= 0 && targetPageIdx < numPages);
    int firstChangedPage = -1, lastChangedPage = -1;
    int oldPos = 0, newPos = 0;
    for (int pageIdx = 0; pageIdx < numPages; ++pageIdx) {
        bool isTarget = (pageIdx == targetPageIdx);
        int oldCnt = oldStat.page[pageIdx] - (isTarget ? 1 : 0); // true physical on-disk count
        int newCnt = newStat.page[pageIdx];
        // entries[] already contains the pending insert, so every page after targetPageIdx is
        // shifted by +1 relative to the physical on-disk sequence (oldPos tracks physical
        // position; newPos tracks position in entries[]).
        int shift = (pageIdx > targetPageIdx) ? 1 : 0;
        bool sameStart = (oldPos + shift == newPos);
        bool unchanged = sameStart && (oldCnt == newCnt) && !isTarget;

        if (!unchanged) {
            if (firstChangedPage == -1) firstChangedPage = pageIdx;
            lastChangedPage = pageIdx;
            KeyValueType<K, V>* dst = (pageIdx == 0) ? firstPageData : restPages[pageIdx - 1].data;
            if (isTarget || !sameStart) // target page or shifted start: nothing reusable
                memcpy(dst, entries + newPos, newCnt * sizeof(KeyValueType<K, V>));
            else if (newCnt > oldCnt) // tail growth: [0, oldCnt) already correct in place
                memcpy(dst + oldCnt, entries + newPos + oldCnt, (newCnt - oldCnt) * sizeof(KeyValueType<K, V>));
            // else: sameStart && newCnt <= oldCnt (pure shrink) -- nothing to copy at all

            if (pageIdx == 0) {
                firstPageCount = newCnt;
                assert(firstPageCount <= kFirstPageCap);
            } else {
                restPages[pageIdx - 1].type = NodeType::LEAF;
                restPages[pageIdx - 1].count = newCnt;
                assert(newCnt <= kPageCap);
            }
        }

        parentEntry.keys[pageIdx] = unchanged ? getPageMaxKey(pageIdx) : entries[newPos + newCnt - 1].first;
        oldPos += oldCnt;
        newPos += newCnt;
    }
    assert(newPos == newStat.totalEntries);
    return {firstChangedPage, lastChangedPage};
}

// for bulkload
template <typename K, typename V>
void LeafNode<K, V>::buildFromSortedEntries(const KeyValueType<K, V>* entries, const std::vector<int>& pageCounts) {
    size_t pageIdx = 0;
    size_t entryIdx = pageCounts[pageIdx];
    firstPageCount = pageCounts[pageIdx++];
    memcpy(firstPageData, entries, firstPageCount * sizeof(KeyValueType<K, V>));

    for (; pageIdx < pageCounts.size(); ++pageIdx) {
        int pageCnt = pageCounts[pageIdx];
        restPages[pageIdx - 1].count = pageCnt;
        assert(pageCnt <= kPageCap);
        memcpy(restPages[pageIdx - 1].data, entries + entryIdx, pageCnt * sizeof(KeyValueType<K, V>));
        entryIdx += pageCnt;
    }
}

template <typename K, typename V>
int LeafNode<K, V>::pageCountAt(const char* page, int pageIdx) {
    if (pageIdx == 0)
        return reinterpret_cast<const LeafNode<K, V>*>(page)->firstPageCount;
    else
        return reinterpret_cast<const Page*>(page)->count;
} 

template <typename K, typename V>
void LeafNode<K, V>::setPageCount(char* page, int pageIdx, int newCount) {
    if (pageIdx == 0) {
        reinterpret_cast<LeafNode<K, V>*>(page)->firstPageCount = newCount;
        assert(newCount <= kFirstPageCap);
    }
    else {
        reinterpret_cast<Page*>(page)->count = newCount;
        assert(newCount <= kPageCap);
    }
}

template <typename K, typename V>
KeyValueType<K, V>* LeafNode<K, V>::pageDataAt(char* page, int pageIdx) {
    if (pageIdx == 0)
        return reinterpret_cast<LeafNode<K, V>*>(page)->firstPageData;
    else
        return reinterpret_cast<Page*>(page)->data;
}

template <typename K, typename V>
int LeafNode<K, V>::getPageFenceKeys(K* keys) const {
    int numPages = getNumPages();
    for (int pageIdx = 0; pageIdx < numPages; ++pageIdx)
        keys[pageIdx] = pageFenceKey(pageIdx);
    return numPages;
}

template <typename K, typename V>
int LeafNode<K, V>::getPageCount(int pageIdx) const {
    if (pageIdx == 0) 
        return firstPageCount;
    else 
        return restPages[pageIdx - 1].count;
}

template <typename K, typename V>
void LeafNode<K, V>::setPageCount(int pageIdx, int newCount) {
    if (pageIdx == 0) {
        firstPageCount = newCount;
        assert(firstPageCount <= kFirstPageCap);
    }
    else {
        restPages[pageIdx - 1].count = newCount;
        assert(restPages[pageIdx - 1].count <= kPageCap);
    }
}

template <typename K, typename V>
KeyValueType<K, V>* LeafNode<K, V>::getPageData(int pageIdx) {
    if (pageIdx == 0) 
        return firstPageData;
    else 
        return restPages[pageIdx - 1].data;
}

template <typename K, typename V>
const KeyValueType<K, V>* LeafNode<K, V>::getPageData(int pageIdx) const {
    if (pageIdx == 0) 
        return firstPageData;
    else 
        return restPages[pageIdx - 1].data;
}

template <typename K, typename V>
void LeafNode<K, V>::sanityCheck() const {
    int numPages = getNumPages();
    for (int pageIdx = 0; pageIdx < numPages; ++pageIdx) {
        int pageCnt = getPageCount(pageIdx);
        auto* pageData = getPageData(pageIdx);
        for (int entryIdx = 0; entryIdx < pageCnt - 1; ++entryIdx) {
            for (int nextIdx = entryIdx + 1; nextIdx < pageCnt; ++nextIdx) {
                assert(pageData[entryIdx].first < pageData[nextIdx].first);
            }
        }

        if (pageIdx < numPages - 1) {
            auto thisPageMaxKey = pageData[pageCnt - 1].first;
            for (int nextPageIdx = pageIdx + 1; nextPageIdx < numPages; ++nextPageIdx) {
                auto* nextPageData = getPageData(nextPageIdx);
                int nextPageCnt = getPageCount(nextPageIdx);
                assert(thisPageMaxKey < nextPageData[0].first);
            }
        }
    }
}

template <typename K, typename V>
void LeafNode<K, V>::print(PageID blockID) const {
    int numPages = getNumPages();
    std::cout << "LeafNode (" << blockID << "): numPages=" << static_cast<int>(numPages) << ", next=" << next << "\n";
    for (int pageIdx = 0; pageIdx < numPages; ++pageIdx) {
        int pageCnt = getPageCount(pageIdx);
        auto* pageData = getPageData(pageIdx);
        std::cout << "  Page " << pageIdx << ": count=" << pageCnt << ", keys=[";
        for (int i = 0; i < pageCnt; ++i) {
            std::cout << pageData[i].first;
            if (i < pageCnt - 1)
                std::cout << ", ";
        }
        std::cout << "]\n";
    }
}
template class LeafNode<Key, Value>;
} // namespace PocoTree