#include "index/poco_tree/internal_node.h"

namespace PocoTree {

template <typename K>
InternalNode<K>::InternalNode(int numPages) 
    : Node(NodeType::INTERNAL, numPages) {
    firstPageCount = 0;
    for (size_t i = 0; i < numPages - 1; ++i) {
        restPages[i].type = NodeType::INTERNAL;
        restPages[i].count = 0;
    }
}

template <typename K>
int InternalNode<K>::getCount() const {
    int total = firstPageCount;
    for (int pageIdx = 1; pageIdx < numPages; ++pageIdx)
        total += restPages[pageIdx - 1].count;
    return total;
}

template <typename K>
void InternalNode<K>::setCount(int newCount) {
    setNumPages(newCount);
}

// static function for page-based access
template <typename K>
int InternalNode<K>::lowerBoundPage(const ChildEntry<K>* entries, int count, const K& key) {
    int left = 0;
    int right = count;
    while (left < right) {
        int mid = left + (right - left) / 2;
        if (entries[mid].getMaxKey() < key)
            left = mid + 1;
        else
            right = mid;
    }
    return left;
}

// static function for page-based access
template <typename K>
int InternalNode<K>::lowerBoundEntry(const K* keys, int count, const K& key) {
    int left = 0;
    int right = count;
    while (left < right) {
        int mid = left + (right - left) / 2;
        if (keys[mid] < key)
            left = mid + 1;
        else
            right = mid;
    }
    return left;
}

// static function for page-based access
template <typename K>
void InternalNode<K>::scan(char* page, const K& key, BlockInfo& info, ScanHint<K>& hint) {
    int count = static_cast<int>(pageCountAt(page, info.pageIndex));
    auto* entries = pageDataAt(page, info.pageIndex);
    assert(count >= 0);

    // 1. search for the right entry in current page (block-level search within the page)
    int idx = lowerBoundPage(entries, count, key);
    if (idx >= count) {
        idx = count - 1;
        // next block may exist in the right page, but not present in the current page
        // if rightmostBlock is false, it means the next block should be claimed by additional I/O for metadata in its child access
        // otherwise, it means the child is the rightmost page as well as the rightmost block
        info.nextBlockID = 0;
    }
    else if (idx + 1 < count) { // next block is present in the current page, directly claim it without additional I/O for metadata in its child access
        info.rightmostBlock = false;
        info.nextBlockID = entries[idx + 1].blockID;
    }
    else { // idx is the last valid entry in this page -- no next-in-page entry to read; same as the out-of-page case above
        info.nextBlockID = 0;
    }

    // Capture every later sibling entry beyond this one -- free (already loaded), and lets
    // scan()'s leaf continuation loop skip a metadata-probe read for any of them it ends up
    // needing. Cleared and refreshed at every level, so only the LAST (leaf-adjacent) level's
    // own finding survives to be used -- see ScanHint<K>'s own comment.
    hint.knownFutureCount = 0;
    for (int i = idx + 1; i < count; ++i)
        hint.knownFutureEntries[hint.knownFutureCount++] = KnownBlock{entries[i].blockID, entries[i].childPages};

    // 2. search for the right child page in the entry (page-level search within the entry --
    // n-1 stored fence keys naturally resolve to n pages, no clamp needed)
    const auto& entry = entries[idx];
    idx = lowerBoundEntry(entry.keys, entry.childPages - 1, key);

    info.pageIndex = idx;
    info.totalPages = entry.childPages;
    info.blockID = entry.blockID;
    assert(info.blockID != 0);
    assert(info.pageIndex != -1);
}

// static function for page-based access
template <typename K>
void InternalNode<K>::scanRange(char* page, const K& startKey, const K& endKey, BlockInfo& info, RangeBound<K>& bound) {
    int count = static_cast<int>(pageCountAt(page, info.pageIndex));
    auto* entries = pageDataAt(page, info.pageIndex);
    assert(count >= 0);

    // 1. search for the right entry in current page (identical to scan())
    int idx = lowerBoundPage(entries, count, startKey);
    const int rawIdx = idx; // unclamped -- needed below to compare against endKey's own index
    if (idx >= count) {
        idx = count - 1;
        info.nextBlockID = 0;
    }
    else if (idx + 1 < count) {
        info.rightmostBlock = false;
        info.nextBlockID = entries[idx + 1].blockID;
    }
    else {
        info.nextBlockID = 0;
    }

    // Always clear -- discards any knownFutureEntries an ancestor level may have left behind
    // (those describe blocks at that ancestor's own granularity, not this page's; stale once
    // we've descended past the level that found them).
    bound.knownFutureCount = 0;
    bound.knownFutureComplete = false;

    if (bound.endWithinSubtree) {
        // Quick check first (avoids any search at all in the common case where the whole range
        // stays put), then -- searching only the remainder of the page starting right after
        // startKey's own resolved index, since endKey >= startKey guarantees its own entry index
        // can't be smaller -- look for endKey among this same page's later sibling entries.
        if (rawIdx < count && endKey <= entries[rawIdx].getMaxKey()) {
            // bound.endWithinSubtree stays true
        }
        else {
            bound.endWithinSubtree = false;
            const int searchStart = rawIdx + 1;
            const int idxEnd = (searchStart < count)
                ? lowerBoundPage(entries + searchStart, count - searchStart, endKey) + searchStart
                : count;
            // Capture every entry known to be visible beyond startKey's own, regardless of
            // whether endKey's own entry was ALSO found: entries strictly before idxEnd (or
            // before count, if idxEnd wasn't found at all) are guaranteed fully-contained blocks
            // either way.
            const int captureEnd = std::min(idxEnd, count);
            for (int i = searchStart; i < captureEnd; ++i)
                bound.knownFutureEntries[bound.knownFutureCount++] = KnownBlock{entries[i].blockID, entries[i].childPages};
            if (idxEnd < count) {
                // endKey's own entry IS visible on this same page -- the true end of the range is
                // now fully known. Resolve its exact ending child-page index right here, against
                // its own real fence keys (KnownBlock itself carries none to resolve it from
                // later).
                const auto& endEntry = entries[idxEnd];
                bound.endPageIndex = lowerBoundEntry(endEntry.keys, endEntry.childPages - 1, endKey);
                bound.knownFutureEntries[bound.knownFutureCount++] = KnownBlock{endEntry.blockID, endEntry.childPages};
                bound.knownFutureComplete = true;
            }
            // else: entries[searchStart..count-1] (just captured above, if any) are still
            // guaranteed relevant, but the range's true end lies beyond this page --
            // scanRange()'s leaf continuation loop discovers it incrementally once these are
            // exhausted.
        }
    }
    // else: bound.endWithinSubtree was already false coming in -- an ancestor level already ruled
    // out this whole subtree, so this page's own entries (all bounded by that same ancestor's
    // fence key) are guaranteed not to contain endKey either; skip the search entirely rather than
    // pay for a comparison sequence proven to fail.

    // 2. search for the right child page in the entry (identical to scan())
    const auto& entry = entries[idx];
    idx = lowerBoundEntry(entry.keys, entry.childPages - 1, startKey);

    info.pageIndex = idx;
    info.totalPages = entry.childPages;
    info.blockID = entry.blockID;
    assert(info.blockID != 0);
    assert(info.pageIndex != -1);

    // If resolved within this same entry, its own fence keys are searched again for endKey --
    // resolves the exact ending child-page index, no extra I/O. (The knownFutureEntries case
    // already resolved bound.endPageIndex eagerly above, against entries[idxEnd]'s own real fence
    // keys, since KnownBlock itself carries none to resolve it from later.)
    if (bound.endWithinSubtree)
        bound.endPageIndex = lowerBoundEntry(entry.keys, entry.childPages - 1, endKey);
}

// static function for page-based access
template <typename K>
int InternalNode<K>::lowerBound(char* page, const K& key, BlockInfo& info) {
    int pageIdx = info.pageIndex;
    int count = pageCountAt(page, pageIdx);
    auto* entries = pageDataAt(page, pageIdx);
    assert(count >= 0);

    // 1. search for the right entry in current page (block-level search within the page)
    int entryIdx = lowerBoundPage(entries, count, key);
    if (entryIdx >= count)
        entryIdx = count - 1;

    // 2. search for the right child page in the entry (page-level search within the entry --
    // n-1 stored fence keys naturally resolve to n pages, no clamp needed)
    const auto& entry = entries[entryIdx];
    int childIdx = lowerBoundEntry(entry.keys, entry.childPages - 1, key);

    info.pageIndex = childIdx;
    info.totalPages = entry.childPages;
    info.blockID = entry.blockID;
    assert(info.blockID != 0);
    assert(info.pageIndex != -1);
    return entryIdx;
}

template <typename K>
int InternalNode<K>::lowerBoundPage(const K& key) const {
    int left = 0;
    int right = numPages;
    while (left < right) {
        int mid = left + (right - left) / 2;
        if (getPageCount(mid) == 0) {
            right = mid;
            continue;
        }
        if (getPageMaxKey(mid) < key)
            left = mid + 1;
        else
            right = mid;
    }
    if (left >= getCount())
        return getCount() - 1;
    return left;
}

template <typename K>
int InternalNode<K>::lowerBoundEntry(const K& key, int pageIdx) const {
    assert(pageIdx < numPages);
    auto* pageData = getPageData(pageIdx);
    int left = 0;
    int right = getPageCount(pageIdx);
    int count = right;
    while (left < right) {
        int mid = left + (right - left) / 2;
        if (pageData[mid].getMaxKey() < key)
            left = mid + 1;
        else
            right = mid;
    }
    if (left >= count)
        return count - 1;
    return left;
}

template <typename K>
void InternalNode<K>::updateAndInsert(const ChildEntry<K>& updateEntry, const ChildEntry<K>& insertEntry) {
    std::pair<int, int> updatePos = update(updateEntry);
    insert(insertEntry, updatePos.first, updatePos.second + 1);
}

template <typename K>
void InternalNode<K>::update(char* ptr, const ChildEntry<K>& entry, int pageIdx, int entryIdx) {
    int count = pageCountAt(ptr, pageIdx);
    auto* entries = pageDataAt(ptr, pageIdx);
    assert(count > 0);
    assert(entryIdx >= 0 && entryIdx < count); // caller already located this entry during descent
    entries[entryIdx] = entry; // only copies entry.childPages live keys, not the full kMaxPages
}

template <typename K>
void InternalNode<K>::insert(char* ptr, const ChildEntry<K>& entry, int pageIdx, int entryIdx) {
    int count = pageCountAt(ptr, pageIdx);
    auto* entries = pageDataAt(ptr, pageIdx);

    if (entryIdx == -1)
        entryIdx = lowerBoundPage(entries, count, entry.getMinKey());
        // entryIdx = lowerBoundPage(entries, count, entry.getMaxKey());
    assert(entryIdx < pageCapacity(pageIdx));
    memmove(entries + entryIdx + 1, entries + entryIdx, (count - entryIdx) * sizeof(ChildEntry<K>));
    entries[entryIdx] = entry; // only copies entry.childPages live keys, not the full kMaxPages
    setPageCount(ptr, pageIdx, count + 1);
}

template <typename K>
std::pair<int, int> InternalNode<K>::update(const ChildEntry<K>& entry) {
    K entryKey = entry.getMaxKey();
    int pageIdx = lowerBoundPage(entryKey);
    int entryIdx = lowerBoundEntry(entryKey, pageIdx);
    // Update the child entry in the appropriate page
    auto* pageData = getPageData(pageIdx);
    memcpy(pageData + entryIdx, &entry, sizeof(ChildEntry<K>));
    return {pageIdx, entryIdx};
}

template <typename K>
void InternalNode<K>::insert(const ChildEntry<K>& entry, int pageIdx, int entryIdx) {
    if (pageIdx == -1) {
        assert(entryIdx == -1);
        K entryKey = entry.getMaxKey();
        pageIdx = lowerBoundPage(entryKey);
        entryIdx = lowerBoundEntry(entryKey, pageIdx);
    }
    auto* pageData = getPageData(pageIdx);
    int count = getPageCount(pageIdx);
    memmove(pageData + entryIdx + 1, pageData + entryIdx, (count - entryIdx) * sizeof(ChildEntry<K>));
    memcpy(pageData + entryIdx, &entry, sizeof(ChildEntry<K>));
    setPageCount(pageIdx, count + 1);
}

template <typename K>
void InternalNode<K>::collectData(NodeStat& stat, ChildEntry<K>* entries, const ChildEntry<K>& originalEntry, const ChildEntry<K>& newEntry, int targetPageIdx, int targetEntryIdx) {
    // sanityCheck();
    // targetPageIdx/targetEntryIdx are the slot found during descent (BlockInfo::pageIndex /
    // entryIndex) -- no need to re-search for originalEntry's position here.
    int count = 0;
    stat.numPages = numPages;
    for (int pageIdx = 0; pageIdx < numPages; ++pageIdx) {
        int pageCount = getPageCount(pageIdx);
        if (pageCount > 0) {
            auto pageData = getPageData(pageIdx);
            if (pageIdx == targetPageIdx) {
                memcpy(entries + count, pageData, targetEntryIdx * sizeof(ChildEntry<K>));
                // only copies each entry's live keys, not the full kMaxPages
                entries[count + targetEntryIdx] = originalEntry;
                entries[count + targetEntryIdx + 1] = newEntry;
                memcpy(entries + count + targetEntryIdx + 2, pageData + targetEntryIdx + 1, (pageCount - targetEntryIdx - 1) * sizeof(ChildEntry<K>));
                ++pageCount; // account for the new entry
                if (pageCount > pageCapacity(pageIdx)) {
                    assert(stat.overFlowPage == -1); // should only have one overflow page
                    stat.overFlowPage = pageIdx;
                }
            }
            else
                memcpy(entries + count, pageData, pageCount * sizeof(ChildEntry<K>));
        }
        count += pageCount;
        stat.page[pageIdx] = pageCount;
    }
    stat.totalEntries = count;
}

template <typename K>
int InternalNode<K>::collectData(ChildEntry<K>* entries) {
    // sanityCheck();
    int count = 0;
    for (int pageIdx = 0; pageIdx < numPages; ++pageIdx) {
        int pageCount = getPageCount(pageIdx);
        if (pageCount > 0) {
            assert(count + pageCount <= kFirstPageCap + (numPages - 1) * kPageCap);
            memcpy(entries + count, getPageData(pageIdx), pageCount * sizeof(ChildEntry<K>));
            count += pageCount;
        }
    }
    return count;
}

// execution plan is already give by stat
template <typename K>
void InternalNode<K>::buildFromSortedEntries(const ChildEntry<K>* entries, ChildEntry<K>& parentEntry, const NodeStat& stat) {
    int pageIdx = 0;
    // first page
    firstPageCount = stat.page[pageIdx];
    assert(firstPageCount <= kFirstPageCap);
    memcpy(firstPageData, entries, firstPageCount * sizeof(ChildEntry<K>));
    int entryIdx = firstPageCount;
    parentEntry.childPages = numPages;
    parentEntry.keys[pageIdx] = entries[entryIdx - 1].getMaxKey();
    ++pageIdx;

    // rest pages
    for (; pageIdx < numPages; ++pageIdx) {
        int pageCnt = stat.page[pageIdx];
        restPages[pageIdx - 1].type = NodeType::INTERNAL;
        restPages[pageIdx - 1].count = pageCnt;
        assert(pageCnt <= kPageCap);
        memcpy(restPages[pageIdx - 1].data, entries + entryIdx, pageCnt * sizeof(ChildEntry<K>));
        entryIdx += pageCnt;
        parentEntry.keys[pageIdx] = entries[entryIdx - 1].getMaxKey();
    }
    assert(entryIdx == stat.totalEntries);
}

// redistribute in place: `this` already holds the current on-disk content of every page (it was
// read from disk before the caller decided to redistribute), so a page whose position in the
// sorted sequence didn't move needs no work at all. A page whose start stayed put but whose count
// only shrank at the tail needs no copy either -- just a smaller count. Only a page whose start
// actually shifted, or whose count grew past what's already there, needs entries from `entries`.
// Exception: oldStat.page[] already includes the pending update's +1 at oldStat.overFlowPage (see
// collectData -- it both replaces an existing entry's key and inserts a new one there), so that
// page's *physical* count is one less than oldStat reports, and its physical data doesn't match
// the new content anywhere -- it always needs a full copy regardless of what the count comparison
// alone would suggest.
template <typename K>
std::pair<int, int> InternalNode<K>::redistributeInPlace(const ChildEntry<K>* entries, ChildEntry<K>& parentEntry,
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
        // entries[] already contains the pending update, so every page after targetPageIdx is
        // shifted by +1 relative to the physical on-disk sequence (oldPos tracks physical
        // position; newPos tracks position in entries[]).
        int shift = (pageIdx > targetPageIdx) ? 1 : 0;
        bool sameStart = (oldPos + shift == newPos);
        bool unchanged = sameStart && (oldCnt == newCnt) && !isTarget;

        if (!unchanged) {
            if (firstChangedPage == -1) firstChangedPage = pageIdx;
            lastChangedPage = pageIdx;
            ChildEntry<K>* dst = (pageIdx == 0) ? firstPageData : restPages[pageIdx - 1].data;
            if (isTarget || !sameStart) // target page or shifted start: nothing reusable
                memcpy(dst, entries + newPos, newCnt * sizeof(ChildEntry<K>));
            else if (newCnt > oldCnt) // tail growth: [0, oldCnt) already correct in place
                memcpy(dst + oldCnt, entries + newPos + oldCnt, (newCnt - oldCnt) * sizeof(ChildEntry<K>));
            // else: sameStart && newCnt <= oldCnt (pure shrink) -- nothing to copy at all

            if (pageIdx == 0) {
                firstPageCount = newCnt;
                assert(firstPageCount <= kFirstPageCap);
            } else {
                restPages[pageIdx - 1].type = NodeType::INTERNAL;
                restPages[pageIdx - 1].count = newCnt;
                assert(newCnt <= kPageCap);
            }
        }

        parentEntry.keys[pageIdx] = unchanged ? getPageMaxKey(pageIdx) : entries[newPos + newCnt - 1].getMaxKey();
        oldPos += oldCnt;
        newPos += newCnt;
    }
    assert(newPos == newStat.totalEntries);
    return {firstChangedPage, lastChangedPage};
}

// used when root grows (count is guaranteed to be smaller enough to fit in the root node, so no need to worry about overflow)
template <typename K>
void InternalNode<K>::buildFromSortedEntries(const ChildEntry<K>* entries, int count, ChildEntry<K>& parentEntry) {
    int numPages = getNumPages();
    int numRemainingEntries = count;
    int slotLeft = numPages;
    int numEntries = std::min((numRemainingEntries + slotLeft - 1) / slotLeft, numRemainingEntries); // ceil
    assert(numEntries <= kFirstPageCap);
    firstPageCount = numEntries;
    memcpy(firstPageData, entries, numEntries * sizeof(ChildEntry<K>));
    int entryIdx = numEntries;
    parentEntry.childPages = numPages;
    parentEntry.keys[0] = entries[entryIdx - 1].getMaxKey();
    numRemainingEntries -= numEntries;

    for (int i = 0; i < numPages - 1; ++i) {
        slotLeft = numPages - i - 1;
        numEntries = std::min((numRemainingEntries + slotLeft - 1) / slotLeft, numRemainingEntries); // ceil
        assert(numEntries <= kPageCap);
        restPages[i].type = NodeType::INTERNAL;
        restPages[i].count = numEntries;
        memcpy(restPages[i].data, entries + entryIdx, numEntries * sizeof(ChildEntry<K>));
        entryIdx += numEntries;
        parentEntry.keys[i + 1] = entries[entryIdx - 1].getMaxKey();
        numRemainingEntries -= numEntries;
    }
    assert(numRemainingEntries == 0);
}

// for bulkload
template <typename K>
void InternalNode<K>::buildFromSortedEntries(const ChildEntry<K>* entries, const std::vector<int>& pageCounts) {
    int numPageCount = pageCounts.size();
    int pageIdx = 0;
    firstPageCount = pageCounts[pageIdx];
    size_t entryIdx = pageCounts[pageIdx++];
    memcpy(firstPageData, entries, firstPageCount * sizeof(ChildEntry<K>));

    for (; pageIdx < numPageCount; ++pageIdx) {
        const int pageCnt = pageCounts[pageIdx];
        restPages[pageIdx - 1].count = pageCnt;
        memcpy(restPages[pageIdx - 1].data, entries + entryIdx, pageCnt * sizeof(ChildEntry<K>));
        entryIdx += pageCnt;
    }
}

template <typename K>
int InternalNode<K>::getPageCount(int pageIdx) const {
    if (pageIdx == 0) 
        return firstPageCount;
    else 
        return restPages[pageIdx - 1].count;
}

template <typename K>
void InternalNode<K>::setPageCount(int pageIdx, int newCount) {
    if (pageIdx == 0) 
        firstPageCount = newCount;
    else 
        restPages[pageIdx - 1].count = newCount;
}

template <typename K>
void InternalNode<K>::setPageCount(char* page, int pageIdx, int newCount) {
    if (pageIdx == 0) 
        reinterpret_cast<InternalNode*>(page)->firstPageCount = newCount;
    else 
        reinterpret_cast<Page*>(page)->count = newCount;
}

template <typename K>
const ChildEntry<K>& InternalNode<K>::pageEntryAt(const char* page, int index, bool firstPage) const {
     if (firstPage)
        return reinterpret_cast<const InternalNode*>(page)->firstPageData[index];
    else
        return reinterpret_cast<const Page*>(page)->data[index];
}

template <typename K>
int InternalNode<K>::getPageFenceKeys(K* keys) const {
    int numPages = getNumPages();
    for (int pageIdx = 0; pageIdx < numPages; ++pageIdx)
        keys[pageIdx] = getPageMaxKey(pageIdx);
    return numPages;
}

template <typename K>
ChildEntry<K>* InternalNode<K>::getPageData(int pageIdx) {
    if (pageIdx == 0) 
        return firstPageData;
    else 
        return restPages[pageIdx - 1].data;
}

template <typename K>
const ChildEntry<K>* InternalNode<K>::getPageData(int pageIdx) const {
    if (pageIdx == 0) 
        return firstPageData;
    else 
        return restPages[pageIdx - 1].data;
}

template <typename K>
int InternalNode<K>::pageCountAt(const char* page, int pageIdx) {
    if (pageIdx == 0)
        return reinterpret_cast<const InternalNode*>(page)->firstPageCount;
    else
        return reinterpret_cast<const Page*>(page)->count;
}

template <typename K>
ChildEntry<K>* InternalNode<K>::pageDataAt(char* page, int pageIdx) {
    if (pageIdx == 0)
        return reinterpret_cast<InternalNode*>(page)->firstPageData;
    else
        return reinterpret_cast<Page*>(page)->data;
}

template <typename K>
ChildEntry<K>& InternalNode<K>::entryAt(int index) {
    int remaining = index;
    if (remaining < firstPageCount)
        return firstPageData[remaining];
    remaining -= firstPageCount;
    for (int pageIdx = 1; pageIdx < getNumPages(); ++pageIdx) {
        if (remaining < getPageCount(pageIdx))
            return getPageData(pageIdx)[remaining];
        remaining -= getPageCount(pageIdx);
    }
    assert(false);
    return firstPageData[0];
}

template <typename K>
const ChildEntry<K>& InternalNode<K>::entryAt(int index) const {
    int remaining = index;
    if (remaining < firstPageCount)
        return firstPageData[remaining];
    remaining -= firstPageCount;
    for (int pageIdx = 1; pageIdx < getNumPages(); ++pageIdx) {
        if (remaining < getPageCount(pageIdx))
            return getPageData(pageIdx)[remaining];
        remaining -= getPageCount(pageIdx);
    }
    assert(false);
    return firstPageData[0];
}

template <typename K>
K InternalNode<K>::getPageMaxKey(int pageIdx) const {
    auto* pageData = getPageData(pageIdx);
    int pageCount = getPageCount(pageIdx);
    return pageData[pageCount - 1].getMaxKey();
}

template <typename K>
void InternalNode<K>::sanityCheck() const {
    int numPages = getNumPages();
    assert(numPages > 0);
    for (int pageIdx = 0; pageIdx < numPages; ++pageIdx) {
        int pageCnt = getPageCount(pageIdx);
        assert(pageCnt > 0);
        auto* pageData = getPageData(pageIdx);
        for (int entryIdx = 0; entryIdx < pageCnt - 1; ++entryIdx) {
            assert(pageData[entryIdx].childPages > 0);
            for (int nextEntryIdx = entryIdx + 1; nextEntryIdx < pageCnt; ++nextEntryIdx)
                assert(pageData[entryIdx].getMaxKey() < pageData[nextEntryIdx].getMaxKey());
        }
        assert(pageData[pageCnt - 1].childPages > 0);
        if (pageIdx < numPages - 1) {
            auto thisPageMaxKey = pageData[pageCnt - 1].getMaxKey();
            for (int nextPageIdx = pageIdx + 1; nextPageIdx < numPages; ++nextPageIdx) {
                auto* nextPageData = getPageData(nextPageIdx);
                int nextPageCnt = getPageCount(nextPageIdx);
                if (nextPageCnt > 0) {
                    auto nextPageMaxKey = nextPageData[nextPageCnt - 1].getMaxKey();
                    assert(thisPageMaxKey < nextPageMaxKey);
                }
            }
        }
    }
}

template <typename K>
void InternalNode<K>::print(PageID blockID) const {
    int numPages = getNumPages();
    std::cout << "InternalNode (" << blockID << "): numPages=" << static_cast<int>(numPages) << "\n";
    for (int pageIdx = 0; pageIdx < numPages; ++pageIdx) {
        int pageCnt = getPageCount(pageIdx);
        auto* pageData = getPageData(pageIdx);
        std::cout << "  Page " << pageIdx << ": count=" << pageCnt << ", entries=[";
        for (int entryIdx = 0; entryIdx < pageCnt; ++entryIdx) {
            std::cout << "{childID=" << pageData[entryIdx].blockID 
                << ", childPages=" << pageData[entryIdx].childPages 
                << ", keys=[";
            for (int keyIdx = 0; keyIdx < pageData[entryIdx].childPages; ++keyIdx) {
                std::cout << pageData[entryIdx].keys[keyIdx];
                if (keyIdx < pageData[entryIdx].childPages - 1)
                    std::cout << ", ";
            }
            std::cout << "]}";
            if (entryIdx < pageCnt - 1)
                std::cout << ", ";
        }
        std::cout << "]\n";
    }
}

template class InternalNode<Key>;
} // namespace PocoTree