#include "index/poco_tree/root_node.h"

namespace PocoTree {

template <typename K>
RootNode<K>::RootNode(PageID childID, int numPages) 
    : Node(NodeType::ROOT, numPages) {
    entries[0].childPages = 1;
    entries[0].blockID = childID;
}

template <typename K>
RootNode<K>::RootNode(const ChildEntry<K>& left, const ChildEntry<K>& right)
    : Node(NodeType::ROOT, 2) {
    entries[0] = left;
    entries[1] = right;
}

template <typename K>
int RootNode<K>::lowerBound(const K& key, BlockInfo& info) {
    // 1. search the page to find the right child block
    int left = 0;
    int right = getCount();
    int count = right;
    if constexpr (kPageCap <= BINARY_SEARCH_THRESHOLD) { // LINEAR_SEARCH
         for (; left < right; ++left) {
            auto entry = entryAt(left);
            if (key <= entry.keys[entry.childPages - 1])
                break;
        }
    }
    else { // BINARY_SEARCH
        while (left < right) {
            int mid = left + (right - left) / 2;
            auto entry = entryAt(mid);
            if (key <= entry.keys[entry.childPages - 1])
                right = mid;
            else
                left = mid + 1;
        }
    }
    if (left >= count) {
        left = count - 1;
        info.rightmostBlock = true;
    }
    else
        info.nextBlockID = entries[left + 1].blockID;

    const int rootEntryIdx = left; // stash before `left` gets reused for the within-entry search

    // 2. search within the entry to find the right child page (n-1 stored fence keys naturally
    // resolve to n pages, no clamp needed)
    const auto& entry = entries[rootEntryIdx];
    left = 0;
    right = entry.childPages - 1;
    if constexpr (kMaxPages <= BINARY_SEARCH_THRESHOLD) { // LINEAR_SEARCH
        for (; left < right; ++left) {
            if (key <= entry.keys[left])
                break;
        }
    }
    else { // BINARY_SEARCH
        while (left < right) {
            int mid = left + (right - left) / 2;
            if (key <= entry.keys[mid])
                right = mid;
            else
                left = mid + 1;
        }
    }

    assert(left >= 0);
    // assert(key <= entry.keys[left]);
    info.pageIndex = left;
    info.totalPages = entry.childPages;
    info.blockID = entry.blockID;

    assert(info.pageIndex != -1);
    assert(info.blockID != 0);
    return rootEntryIdx;
}

template <typename K>
void RootNode<K>::lowerBoundScan(const K& key, BlockInfo& info, ScanHint<K>& hint) {
    // 1. search the page to find the right child block (identical to lowerBound)
    int left = 0;
    int right = getCount();
    int count = right;
    if constexpr (kPageCap <= BINARY_SEARCH_THRESHOLD) { // LINEAR_SEARCH
         for (; left < right; ++left) {
            auto entry = entryAt(left);
            if (key <= entry.keys[entry.childPages - 1])
                break;
        }
    }
    else { // BINARY_SEARCH
        while (left < right) {
            int mid = left + (right - left) / 2;
            auto entry = entryAt(mid);
            if (key <= entry.keys[entry.childPages - 1])
                right = mid;
            else
                left = mid + 1;
        }
    }
    if (left >= count) {
        left = count - 1;
        info.rightmostBlock = true;
    }
    else
        info.nextBlockID = entries[left + 1].blockID;

    const int rootEntryIdx = left;

    // Capture every later sibling entry beyond the one key resolves to -- free (already
    // resident), lets scan()'s leaf continuation loop skip a metadata-probe read for any of
    // them it ends up needing.
    hint.knownFutureCount = 0;
    for (int i = rootEntryIdx + 1; i < count; ++i)
        hint.knownFutureEntries[hint.knownFutureCount++] = KnownBlock{entries[i].blockID, entries[i].childPages};

    // 2. search within the entry to find the right child page (identical to lowerBound)
    const auto& entry = entries[rootEntryIdx];
    left = 0;
    right = entry.childPages - 1;
    if constexpr (kMaxPages <= BINARY_SEARCH_THRESHOLD) { // LINEAR_SEARCH
        for (; left < right; ++left) {
            if (key <= entry.keys[left])
                break;
        }
    }
    else { // BINARY_SEARCH
        while (left < right) {
            int mid = left + (right - left) / 2;
            if (key <= entry.keys[mid])
                right = mid;
            else
                left = mid + 1;
        }
    }

    assert(left >= 0);
    info.pageIndex = left;
    info.totalPages = entry.childPages;
    info.blockID = entry.blockID;

    assert(info.pageIndex != -1);
    assert(info.blockID != 0);
}

template <typename K>
int RootNode<K>::lowerBoundRange(const K& startKey, const K& endKey, BlockInfo& info, RangeBound<K>& bound) {
    // 1. search the page to find the right child block for startKey (identical to lowerBound)
    int count = getCount();
    const int rawStartIdx = lowerBoundPage(startKey); // unclamped -- needed below
    int rootEntryIdx = rawStartIdx;
    if (rootEntryIdx >= count) {
        rootEntryIdx = count - 1;
        info.rightmostBlock = true;
    }
    else
        info.nextBlockID = entries[rootEntryIdx + 1].blockID;

    // Does endKey's own entry match startKey's? Root is always fully resident (one page), so this
    // costs nothing beyond a few in-memory comparisons -- no extra I/O. Quick check first (avoids
    // any search at all in the common case where the whole range stays put), then -- per the same
    // reasoning as InternalNode::scanRange -- only search the remainder of the page starting right
    // after startKey's own resolved index if that fails, since endKey >= startKey guarantees its
    // own entry index can't be smaller.
    bound.knownFutureCount = 0;
    bound.knownFutureComplete = false;
    if (rawStartIdx < count && endKey <= entries[rawStartIdx].getMaxKey()) {
        bound.endWithinSubtree = true;
    }
    else {
        bound.endWithinSubtree = false;
        const int searchStart = rawStartIdx + 1;
        const int idxEnd = (searchStart < count) ? lowerBoundPage(endKey, searchStart) : count;
        // Capture every entry known to be visible beyond startKey's own, regardless of whether
        // endKey's own entry was ALSO found: entries strictly before idxEnd (or before count, if
        // idxEnd wasn't found at all) are guaranteed fully-contained blocks either way.
        const int captureEnd = std::min(idxEnd, count);
        for (int i = searchStart; i < captureEnd; ++i)
            bound.knownFutureEntries[bound.knownFutureCount++] = KnownBlock{entries[i].blockID, entries[i].childPages};
        if (idxEnd < count) {
            // endKey's own entry IS visible on this same page -- the true end of the range is now
            // fully known. Resolve its exact ending child-page index right here, against its own
            // real fence keys (KnownBlock itself carries none to resolve it from later).
            const auto& endEntry = entries[idxEnd];
            int eLeft = 0, eRight = endEntry.childPages - 1;
            if constexpr (kMaxPages <= BINARY_SEARCH_THRESHOLD) { // LINEAR_SEARCH
                for (; eLeft < eRight; ++eLeft) {
                    if (endKey <= endEntry.keys[eLeft])
                        break;
                }
            }
            else { // BINARY_SEARCH
                while (eLeft < eRight) {
                    int mid = eLeft + (eRight - eLeft) / 2;
                    if (endKey <= endEntry.keys[mid])
                        eRight = mid;
                    else
                        eLeft = mid + 1;
                }
            }
            bound.endPageIndex = eLeft;
            bound.knownFutureEntries[bound.knownFutureCount++] = KnownBlock{endEntry.blockID, endEntry.childPages};
            bound.knownFutureComplete = true;
        }
        // else: entries[searchStart..count-1] (just captured above, if any) are still guaranteed
        // relevant, but the range's true end lies beyond this page -- scanRange()'s leaf
        // continuation loop discovers it incrementally once these are exhausted.
    }

    // 2. search within the entry to find startKey's own child page (identical to lowerBound)
    const auto& entry = entries[rootEntryIdx];
    int left = 0;
    int right = entry.childPages - 1;
    if constexpr (kMaxPages <= BINARY_SEARCH_THRESHOLD) { // LINEAR_SEARCH
        for (; left < right; ++left) {
            if (startKey <= entry.keys[left])
                break;
        }
    }
    else { // BINARY_SEARCH
        while (left < right) {
            int mid = left + (right - left) / 2;
            if (startKey <= entry.keys[mid])
                right = mid;
            else
                left = mid + 1;
        }
    }
    info.pageIndex = left;
    info.totalPages = entry.childPages;
    info.blockID = entry.blockID;

    assert(info.pageIndex != -1);
    assert(info.blockID != 0);

    // If resolved within this same entry, its own fence keys are searched again for endKey --
    // resolves the exact ending child-page index, no extra I/O. (The knownFutureEntries case
    // already resolved bound.endPageIndex eagerly above, against entries[idxEnd]'s own real fence
    // keys, since KnownBlock itself carries none to resolve it from later.)
    if (bound.endWithinSubtree) {
        int eLeft = 0, eRight = entry.childPages - 1;
        if constexpr (kMaxPages <= BINARY_SEARCH_THRESHOLD) { // LINEAR_SEARCH
            for (; eLeft < eRight; ++eLeft) {
                if (endKey <= entry.keys[eLeft])
                    break;
            }
        }
        else { // BINARY_SEARCH
            while (eLeft < eRight) {
                int mid = eLeft + (eRight - eLeft) / 2;
                if (endKey <= entry.keys[mid])
                    eRight = mid;
                else
                    eLeft = mid + 1;
            }
        }
        bound.endPageIndex = eLeft;
    }

    return rootEntryIdx;
}

template <typename K>
int RootNode<K>::lowerBoundPage(const K& key, int searchStart) const {
    int left = searchStart;
    int right = getCount();
    if constexpr (kPageCap <= BINARY_SEARCH_THRESHOLD) { // LINEAR_SEARCH
        for (; left < right; ++left) {
            if (key <= entries[left].getMaxKey())
                break;
        }
    }
    else { // BINARY_SEARCH
        while (left < right) {
            int mid = left + (right - left) / 2;
            auto upperKey = entries[mid].getMaxKey();
            if (key <= upperKey)
                right = mid;
            else
                left = mid + 1;
        }
    }
    return left;
}

template <typename K>
void RootNode<K>::updateAndInsert(const ChildEntry<K>& updateEntry, const ChildEntry<K>& insertEntry, int idx) {
    update(updateEntry, idx);
    insert(insertEntry, idx + 1);
}

template <typename K>
void RootNode<K>::update(const ChildEntry<K>& entry, int idx) {
    assert(idx >= 0 && idx < getCount()); // caller already located this entry during descent
    entries[idx] = entry; // only copies entry.childPages live keys, not the full kMaxPages
}

template <typename K>
void RootNode<K>::insert(const ChildEntry<K>& entry, int idx) {
    if (idx == -1)
        idx = lowerBoundPage(entry.getMaxKey());
    assert(idx < kPageCap);
    int count = getCount();
    memmove(entries + idx + 1, entries + idx, (count - idx) * sizeof(ChildEntry<K>));
    entries[idx] = entry; // only copies entry.childPages live keys, not the full kMaxPages
    setCount(count + 1);
}

template <typename K>
void RootNode<K>::buildFromSortedEntries(const ChildEntry<K>* _entries, size_t entryCount) {
    assert(entryCount <= kPageCap);
    memcpy(entries, _entries, entryCount * sizeof(ChildEntry<K>));
    setCount(entryCount);
    // sanityCheck();
}

template <typename K>
int RootNode<K>::collectData(ChildEntry<K>* buffer, const ChildEntry<K>& originalEntry, const ChildEntry<K>& newEntry, int targetIdx) const {
    // sanityCheck();
    // targetIdx is the slot found during descent (BlockInfo::entryIndex) -- no need to
    // re-search for originalEntry's position here.
    int idx = targetIdx;
    int count = getCount();
    assert(idx < count);
    memcpy(buffer, entries, idx * sizeof(ChildEntry<K>));
    // only copies each entry's live keys, not the full kMaxPages
    buffer[idx] = originalEntry;
    buffer[idx + 1] = newEntry;
    memcpy(buffer + idx + 2, entries + idx + 1, (count - idx - 1) * sizeof(ChildEntry<K>));
    // memcpy(buffer, entries, count * sizeof(ChildEntry<K>));
    // for (int i = 0; i <count + 1; i++) {
    //     assert(buffer[i].sanityCheck());
    // }
    return count + 1;
}

template <typename K>
void RootNode<K>::sanityCheck() const {
    int count = getCount();
    assert(count > 0);
    for (int i = 0; i < count; ++i) {
        const auto& entry = entries[i];
        assert(entry.blockID != 0);
        assert(entry.childPages > 0);
        assert(entry.keys[0] != 0);
        for (int j = 0; j < entry.childPages - 1; ++j)
            assert(entry.keys[j] <= entry.keys[j + 1]);
        if (i < count - 1) {
            for (int j = i + 1; j < count; ++j) {
                const auto& nextEntry = entries[j];
                assert(entry.keys[entry.childPages - 1] <= nextEntry.keys[0]);
            }
        }
    }
}

template <typename K>
void RootNode<K>::print(PageID blockID) const {
    std::cout << "RootNode (" << blockID << "): count=" << getCount() << "\n";
    for (int i = 0; i < getCount(); ++i) {
        const auto& entry = entries[i];
        std::cout << "  Entry " << i << ": blockID=" << entry.blockID
                  << ", childPages=" << static_cast<int>(entry.childPages) << ", keys=[";
        for (int j = 0; j < entry.childPages; ++j) {
            std::cout << entry.keys[j];
            if (j < entry.childPages - 1)
                std::cout << ", ";
        }
        std::cout << "]\n";
    }
}

template class RootNode<Key>;

} // namespace PocoTree