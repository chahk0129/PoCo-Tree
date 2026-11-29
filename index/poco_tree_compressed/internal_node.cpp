#include "index/poco_tree_compressed/internal_node.h"
#include <algorithm>

namespace PocoTreeCompressed {

template <typename K, typename CompressionCodec>
InternalNode<K, CompressionCodec>::InternalNode(int numPages)
    : Node(NodeType::INTERNAL, numPages) {
    firstPageCount = 0;
    firstPageKeySize = 0;
    for (int i = 0; i < numPages - 1; ++i) {
        restPages[i].type = NodeType::INTERNAL;
        restPages[i].count = 0;
        restPages[i].keySize = 0;
    }
}

template <typename K, typename CompressionCodec>
int InternalNode<K, CompressionCodec>::getCount() const {
    int total = firstPageCount;
    for (int pageIdx = 1; pageIdx < numPages; ++pageIdx)
        total += restPages[pageIdx - 1].count;
    return total;
}

template <typename K, typename CompressionCodec>
void InternalNode<K, CompressionCodec>::setCount(int newCount) {
    setNumPages(newCount);
}

// ---- page layout primitives ----
// count/keySize (small header scalars, read/written from many places) get their own named
// accessors, mirroring the original uncompressed design's getPageCount/pageCountAt split.
// pageKeyCountAt/getPageKeyCount are accessors too, but derived (keyEndOffsets[count-1], not a
// stored field -- see their own comment below). The raw blockID[]/key-end-offsets[]/
// compressed-key-blob regions are plain, count-derived offsets into the page's data area --
// computed inline with a couple of pointer additions wherever they're needed, rather than through
// a dedicated accessor per region.

template <typename K, typename CompressionCodec>
int InternalNode<K, CompressionCodec>::pageCountAt(const char* page, int pageIdx) {
    if (pageIdx == 0)
        return reinterpret_cast<const InternalNode*>(page)->firstPageCount;
    return reinterpret_cast<const Page*>(page)->count;
}

template <typename K, typename CompressionCodec>
void InternalNode<K, CompressionCodec>::setPageCount(char* page, int pageIdx, int newCount) {
    if (pageIdx == 0)
        reinterpret_cast<InternalNode*>(page)->firstPageCount = static_cast<uint16_t>(newCount);
    else
        reinterpret_cast<Page*>(page)->count = static_cast<uint16_t>(newCount);
}

template <typename K, typename CompressionCodec>
uint32_t InternalNode<K, CompressionCodec>::pageKeySizeAt(const char* page, int pageIdx) {
    if (pageIdx == 0)
        return reinterpret_cast<const InternalNode*>(page)->firstPageKeySize;
    return reinterpret_cast<const Page*>(page)->keySize;
}

template <typename K, typename CompressionCodec>
void InternalNode<K, CompressionCodec>::setPageKeySize(char* page, int pageIdx, uint32_t keySize) {
    if (pageIdx == 0)
        reinterpret_cast<InternalNode*>(page)->firstPageKeySize = static_cast<uint16_t>(keySize);
    else
        reinterpret_cast<Page*>(page)->keySize = static_cast<uint16_t>(keySize);
}

// Derived from keyEndOffsets[count-1] (the page's last entry's cumulative flat-key offset,
// already stored raw on-page) rather than a cached field -- see child_entry_codec.h's comment.
template <typename K, typename CompressionCodec>
uint32_t InternalNode<K, CompressionCodec>::pageKeyCountAt(const char* page, int pageIdx) {
    const int count = pageCountAt(page, pageIdx);
    if (count == 0)
        return 0;
    const char* base = (pageIdx == 0) ? reinterpret_cast<const InternalNode*>(page)->firstPageData
                                       : reinterpret_cast<const Page*>(page)->data;
    const auto* keyEndOffsets = reinterpret_cast<const int*>(base + count * sizeof(PageID));
    return static_cast<uint32_t>(keyEndOffsets[count - 1]);
}

template <typename K, typename CompressionCodec>
void InternalNode<K, CompressionCodec>::decodePageKeysAt(const char* page, int pageIdx, Buffer<K>* buffer) {
    const int count = pageCountAt(page, pageIdx);
    const char* base = (pageIdx == 0) ? reinterpret_cast<const InternalNode*>(page)->firstPageData
                                       : reinterpret_cast<const Page*>(page)->data;
    const auto* keyBytes = reinterpret_cast<const std::byte*>(base + count * sizeof(PageID) + count * sizeof(int));
    [[maybe_unused]] int result = CompressionCodec::decode(keyBytes, pageKeySizeAt(page, pageIdx), pageKeyCountAt(page, pageIdx), buffer->getDecompressedKeys());
    assert(result == 0 && "InternalNode::decodePageKeysAt: decode failed on persisted page state");
}

template <typename K, typename CompressionCodec>
Compression::SeekResult InternalNode<K, CompressionCodec>::seekPageKeyAt(const char* page, int pageIdx, const K& key) {
    const int count = pageCountAt(page, pageIdx);
    const char* base = (pageIdx == 0) ? reinterpret_cast<const InternalNode*>(page)->firstPageData
                                       : reinterpret_cast<const Page*>(page)->data;
    const auto* keyBytes = reinterpret_cast<const std::byte*>(base + count * sizeof(PageID) + count * sizeof(int));
    return CompressionCodec::seek(keyBytes, pageKeySizeAt(page, pageIdx), pageKeyCountAt(page, pageIdx), key);
}

// ---- private instance accessors (direct member access, mirroring the static ones above) ----

template <typename K, typename CompressionCodec>
int InternalNode<K, CompressionCodec>::getPageCount(int pageIdx) const {
    return (pageIdx == 0) ? firstPageCount : restPages[pageIdx - 1].count;
}

template <typename K, typename CompressionCodec>
void InternalNode<K, CompressionCodec>::setPageCount(int pageIdx, int newCount) {
    if (pageIdx == 0)
        firstPageCount = static_cast<uint16_t>(newCount);
    else
        restPages[pageIdx - 1].count = static_cast<uint16_t>(newCount);
}

template <typename K, typename CompressionCodec>
uint32_t InternalNode<K, CompressionCodec>::getPageKeySize(int pageIdx) const {
    return (pageIdx == 0) ? firstPageKeySize : restPages[pageIdx - 1].keySize;
}

template <typename K, typename CompressionCodec>
void InternalNode<K, CompressionCodec>::setPageKeySize(int pageIdx, uint32_t keySize) {
    if (pageIdx == 0)
        firstPageKeySize = static_cast<uint16_t>(keySize);
    else
        restPages[pageIdx - 1].keySize = static_cast<uint16_t>(keySize);
}

template <typename K, typename CompressionCodec>
uint32_t InternalNode<K, CompressionCodec>::getPageKeyCount(int pageIdx) const {
    const int count = getPageCount(pageIdx);
    if (count == 0)
        return 0;
    const char* base = (pageIdx == 0) ? firstPageData : restPages[pageIdx - 1].data;
    const auto* keyEndOffsets = reinterpret_cast<const int*>(base + count * sizeof(PageID));
    return static_cast<uint32_t>(keyEndOffsets[count - 1]);
}

// ---- binary search ----

template <typename K, typename CompressionCodec>
int InternalNode<K, CompressionCodec>::lowerBoundPage(const ChildEntry<K>* entries, int count, const K& key) {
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

template <typename K, typename CompressionCodec>
int InternalNode<K, CompressionCodec>::lowerBoundEntry(const K* keys, int count, const K& key) {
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

// entry i's max key is flatKeys[keyEndOffsets[i]-1] -- see ChildEntryPageCodec's comment.
template <typename K, typename CompressionCodec>
int InternalNode<K, CompressionCodec>::lowerBoundPageCum(const int* keyEndOffsets, const K* flatKeys, int count, const K& key) {
    int left = 0;
    int right = count;
    while (left < right) {
        int mid = left + (right - left) / 2;
        if (flatKeys[keyEndOffsets[mid] - 1] < key)
            left = mid + 1;
        else
            right = mid;
    }
    return left;
}

// ---- static, page-based lookup (hot path: raw blockID[]/key-end-offsets[] arrays plus one
// flat-key decode -- no ChildEntry materialization at all) ----

// Shared by scan/lowerBound: one seek over the page's whole flat key stream (spanning every
// entry) locates the flat lower-bound position directly -- no decode. keyEndOffsets (a small,
// uncompressed int[]) then maps that flat position back to (entryIdx, childIdx), same result as
// the old two-level binary search over the fully-decoded flatKeys array. See RootNode::lowerBound
// for the identical pattern one level up.
template <typename K, typename CompressionCodec>
static void resolveEntryAndChild(const int* keyEndOffsets, int count, int flatIdx, int& entryIdx, int& childIdx, int& entryChildPages) {
    entryIdx = static_cast<int>(std::upper_bound(keyEndOffsets, keyEndOffsets + count, flatIdx) - keyEndOffsets);
    if (entryIdx >= count)
        entryIdx = count - 1;
    const int start = (entryIdx == 0) ? 0 : keyEndOffsets[entryIdx - 1];
    entryChildPages = keyEndOffsets[entryIdx] - start;
    childIdx = flatIdx - start;
    if (childIdx >= entryChildPages)
        childIdx = entryChildPages - 1;
    if (childIdx < 0)
        childIdx = 0;
}

template <typename K, typename CompressionCodec>
void InternalNode<K, CompressionCodec>::scan(char* page, const K& key, BlockInfo& info, Buffer<K>* buffer, ScanHint<K>& hint) {
    const int pageIdx = info.pageIndex;
    const int count = pageCountAt(page, pageIdx);
    assert(count > 0);
    (void)buffer;
    Compression::SeekResult r = seekPageKeyAt(page, pageIdx, key);
    int flatIdx = static_cast<int>(r.index);
    const int totalFlat = static_cast<int>(pageKeyCountAt(page, pageIdx));
    if (flatIdx >= totalFlat)
        flatIdx = totalFlat - 1;
    char* base = (pageIdx == 0) ? reinterpret_cast<InternalNode*>(page)->firstPageData
                                 : reinterpret_cast<Page*>(page)->data;
    const auto* blockIDs = reinterpret_cast<const PageID*>(base);
    const auto* keyEndOffsets = reinterpret_cast<const int*>(base + count * sizeof(PageID));

    int entryIdx, childIdx, entryChildPages;
    resolveEntryAndChild<K, CompressionCodec>(keyEndOffsets, count, flatIdx, entryIdx, childIdx, entryChildPages);
    // blockIDs[]/keyEndOffsets[] are tightly packed to exactly `count` real entries (no unused
    // slots, unlike a fixed-capacity array) -- entryIdx+1 is only a real, resident entry on this
    // page when entryIdx isn't already the last one. Checking "exceeds every key on this page"
    // instead (the old condition) is a different, narrower question: a key can legitimately
    // resolve to entryIdx == count-1 (the last entry) without exceeding the page's total key
    // range at all, and that case still has no entryIdx+1 here -- the old condition missed it and
    // read one PageID past the real array, into the start of keyEndOffsets[] reinterpreted as a
    // bogus block ID.
    if (entryIdx + 1 < count) {
        info.rightmostBlock = false;
        info.nextBlockID = blockIDs[entryIdx + 1];
    } else {
        info.nextBlockID = 0; // no next entry resident on this page; may exist on a right sibling page
    }

    // Capture every later sibling entry beyond this one -- free (already loaded), and lets
    // scan()'s leaf continuation loop skip a metadata-probe read for any of them it ends up
    // needing. Cleared and refreshed at every level, so only the LAST (leaf-adjacent) level's
    // own finding survives to be used -- see ScanHint<K>'s own comment.
    hint.knownFutureCount = 0;
    for (int i = entryIdx + 1; i < count; ++i)
        hint.knownFutureEntries[hint.knownFutureCount++] = KnownBlock{blockIDs[i], keyEndOffsets[i] - keyEndOffsets[i - 1]};

    info.pageIndex = childIdx;
    info.totalPages = entryChildPages;
    info.blockID = blockIDs[entryIdx];
    assert(info.blockID != 0);
    assert(info.pageIndex != -1);
}

template <typename K, typename CompressionCodec>
void InternalNode<K, CompressionCodec>::scanRange(char* page, const K& startKey, const K& endKey, BlockInfo& info, RangeBound<K>& bound, Buffer<K>* buffer) {
    const int pageIdx = info.pageIndex;
    const int count = pageCountAt(page, pageIdx);
    assert(count > 0);
    (void)buffer;
    char* base = (pageIdx == 0) ? reinterpret_cast<InternalNode*>(page)->firstPageData
                                 : reinterpret_cast<Page*>(page)->data;
    const auto* blockIDs = reinterpret_cast<const PageID*>(base);
    const auto* keyEndOffsets = reinterpret_cast<const int*>(base + count * sizeof(PageID));
    const int totalFlat = static_cast<int>(pageKeyCountAt(page, pageIdx));

    Compression::SeekResult sr = seekPageKeyAt(page, pageIdx, startKey);
    int startFlat = static_cast<int>(sr.index);
    if (startFlat >= totalFlat)
        startFlat = totalFlat - 1;

    int startEntryIdx, startChildIdx, startEntryChildPages;
    resolveEntryAndChild<K, CompressionCodec>(keyEndOffsets, count, startFlat, startEntryIdx, startChildIdx, startEntryChildPages);

    // Same reasoning as scan()'s own identical block (see its comment): entryIdx+1 is only a
    // real, resident entry on this page when entryIdx isn't already the last one.
    if (startEntryIdx + 1 < count) {
        info.rightmostBlock = false;
        info.nextBlockID = blockIDs[startEntryIdx + 1];
    } else {
        info.nextBlockID = 0;
    }

    bound.knownFutureCount = 0;
    bound.knownFutureComplete = false;

    if (bound.endWithinSubtree) {
        Compression::SeekResult er = seekPageKeyAt(page, pageIdx, endKey);
        int endFlat = static_cast<int>(er.index);
        const bool endExceedsAll = endFlat >= totalFlat;
        int endEntryIdx = endExceedsAll ? count
            : static_cast<int>(std::upper_bound(keyEndOffsets, keyEndOffsets + count, endFlat) - keyEndOffsets);
        if (!endExceedsAll && endEntryIdx >= count)
            endEntryIdx = count - 1;

        if (endEntryIdx == startEntryIdx) {
            // bound.endWithinSubtree stays true
        } else {
            bound.endWithinSubtree = false;
            const int captureEnd = std::min(endEntryIdx, count);
            for (int i = startEntryIdx + 1; i < captureEnd; ++i)
                bound.knownFutureEntries[bound.knownFutureCount++] = KnownBlock{blockIDs[i], keyEndOffsets[i] - keyEndOffsets[i - 1]};
            if (endEntryIdx < count) {
                const int eStart = (endEntryIdx == 0) ? 0 : keyEndOffsets[endEntryIdx - 1];
                const int eChildPages = keyEndOffsets[endEntryIdx] - eStart;
                int eChildIdx = endFlat - eStart;
                if (eChildIdx >= eChildPages) eChildIdx = eChildPages - 1;
                if (eChildIdx < 0) eChildIdx = 0;
                bound.endPageIndex = eChildIdx;
                bound.knownFutureEntries[bound.knownFutureCount++] = KnownBlock{blockIDs[endEntryIdx], eChildPages};
                bound.knownFutureComplete = true;
            }
        }

        if (bound.endWithinSubtree) {
            const int start = (startEntryIdx == 0) ? 0 : keyEndOffsets[startEntryIdx - 1];
            int eChildIdx = endFlat - start;
            if (eChildIdx >= startEntryChildPages) eChildIdx = startEntryChildPages - 1;
            if (eChildIdx < 0) eChildIdx = 0;
            bound.endPageIndex = eChildIdx;
        }
    }
    // else: bound.endWithinSubtree was already false coming in -- an ancestor level already ruled
    // out this whole subtree, so skip the endKey seek entirely rather than pay for a search
    // proven to fail.

    info.pageIndex = startChildIdx;
    info.totalPages = startEntryChildPages;
    info.blockID = blockIDs[startEntryIdx];
    assert(info.blockID != 0);
    assert(info.pageIndex != -1);
}

template <typename K, typename CompressionCodec>
int InternalNode<K, CompressionCodec>::lowerBound(char* page, const K& key, BlockInfo& info, Buffer<K>* buffer) {
    const int pageIdx = info.pageIndex;
    const int count = pageCountAt(page, pageIdx);
    assert(count > 0);
    (void)buffer;
    Compression::SeekResult r = seekPageKeyAt(page, pageIdx, key);
    int flatIdx = static_cast<int>(r.index);
    const int totalFlat = static_cast<int>(pageKeyCountAt(page, pageIdx));
    if (flatIdx >= totalFlat)
        flatIdx = totalFlat - 1;
    char* base = (pageIdx == 0) ? reinterpret_cast<InternalNode*>(page)->firstPageData
                                 : reinterpret_cast<Page*>(page)->data;
    const auto* blockIDs = reinterpret_cast<const PageID*>(base);
    const auto* keyEndOffsets = reinterpret_cast<const int*>(base + count * sizeof(PageID));

    int entryIdx, childIdx, entryChildPages;
    resolveEntryAndChild<K, CompressionCodec>(keyEndOffsets, count, flatIdx, entryIdx, childIdx, entryChildPages);

    info.pageIndex = childIdx;
    info.totalPages = entryChildPages;
    info.blockID = blockIDs[entryIdx];
    assert(info.blockID != 0);
    assert(info.pageIndex != -1);
    return entryIdx;
}

template <typename K, typename CompressionCodec>
int InternalNode<K, CompressionCodec>::lowerBoundPage(Buffer<K>* buffer, const K& key) const {
    int left = 0;
    int right = numPages;
    while (left < right) {
        int mid = left + (right - left) / 2;
        if (getPageCount(mid) == 0) {
            right = mid;
            continue;
        }
        if (getPageMaxKey(buffer, mid) < key)
            left = mid + 1;
        else
            right = mid;
    }
    if (left >= getCount())
        return getCount() - 1;
    return left;
}

template <typename K, typename CompressionCodec>
int InternalNode<K, CompressionCodec>::lowerBoundEntry(Buffer<K>* buffer, const K& key, int pageIdx) const {
    assert(pageIdx < numPages);
    decodePageKeysAt(reinterpret_cast<const char*>(this), pageIdx, buffer);
    const auto& flatKeys = buffer->getDecompressedKeys();
    const int count = static_cast<int>(flatKeys.size());
    const int left = lowerBoundEntry(flatKeys.data(), count, key);
    if (left >= count)
        return count - 1;
    return left;
}

// ---- speculative page mutation ----

template <typename K, typename CompressionCodec>
int InternalNode<K, CompressionCodec>::update(char* page, const ChildEntry<K>& entry, int pageIdx, int entryIdx, Buffer<K>* buffer) {
    const int count = pageCountAt(page, pageIdx);
    assert(count > 0);
    char* base = (pageIdx == 0) ? reinterpret_cast<InternalNode*>(page)->firstPageData
                                 : reinterpret_cast<Page*>(page)->data;
    const auto* oldKeyEndOffsets = reinterpret_cast<const int*>(base + count * sizeof(PageID));
    const auto* keysPtr = reinterpret_cast<const std::byte*>(base + count * sizeof(PageID) + count * sizeof(int));
    const int oldTotal = static_cast<int>(pageKeyCountAt(page, pageIdx));
    const uint32_t oldKeySize = pageKeySizeAt(page, pageIdx);

    // entryIdx is the slot found during descent (BlockInfo::entryIndex) -- no seek needed to
    // relocate it (same mapping lowerBound/scan compute during descent, just not discarded here).
    const int targetIdx = entryIdx;
    assert(targetIdx >= 0 && targetIdx < count);

    const int start = (targetIdx == 0) ? 0 : oldKeyEndOffsets[targetIdx - 1];
    const int end = oldKeyEndOffsets[targetIdx];
    const int newRunLen = entry.childPages;
    const int delta = newRunLen - (end - start);

    // Splice the run at [start, end) without materializing anything outside it: resume the
    // encoder's state for the untouched prefix [0, start) from its existing bytes (a token walk,
    // not a per-element one), append the new run's raw values, then append the untouched suffix
    // [end, oldTotal) -- decoded via decodeFrom, which skips [0, end) the same cheap way instead of
    // decoding the whole page just to reach it. Position-independent: cost is O(prefix tokens) +
    // O(suffix elements) regardless of where in the page the target entry falls, never worse than
    // the old full-decode-then-full-encode approach (equal only in the worst case of an
    // incompressible page) and often much better.
    auto& compressed = buffer->getCompressedKeys();
    if constexpr (CompressionCodec::kRandomAccess) {
        // Exact size first (O(1)), then one splice: the untouched keys' packed bits are copied
        // as-is instead of being decoded and re-appended one by one.
        if (static_cast<size_t>(count) * kEntryMetaBytes +
                CompressionCodec::spliceSize(keysPtr, oldKeySize, oldTotal, start, end, entry.keys, newRunLen) > pageDataBudget(pageIdx))
            return -1; // page left byte-for-byte untouched
        CompressionCodec::splice(keysPtr, oldKeySize, oldTotal, start, end, entry.keys, newRunLen, compressed);
    } else {
        typename CompressionCodec::IncrementalEncoder enc(compressed);
        enc.resumeFrom(keysPtr, oldKeySize, start);
        for (int j = 0; j < newRunLen; ++j)
            enc.append(entry.keys[j]);
        auto& suffix = buffer->getDecompressedKeys(); // reused scratch -- holds only the suffix here
        CompressionCodec::decodeFrom(keysPtr, oldKeySize, oldTotal, end, suffix);
        for (auto v : suffix)
            enc.append(v);

        if (static_cast<size_t>(count) * kEntryMetaBytes + enc.byteSize() > pageDataBudget(pageIdx))
            return -1; // page left byte-for-byte untouched -- only Buffer scratch was mutated
    }

    // count doesn't change here, so blockID[]'s and keyEndOffsets[]'s own base offsets (which
    // depend only on count) never move -- only this one entry's key run within the flat array
    // needs splicing, unlike insert() below.
    auto* blockIDs = reinterpret_cast<PageID*>(base);
    auto* keyEndOffsets = reinterpret_cast<int*>(base + count * sizeof(PageID));
    blockIDs[targetIdx] = entry.blockID;
    for (int i = targetIdx; i < count; ++i)
        keyEndOffsets[i] += delta;
    memcpy(base + count * sizeof(PageID) + count * sizeof(int), compressed.data(), compressed.size());
    setPageKeySize(page, pageIdx, static_cast<uint32_t>(compressed.size()));
    return targetIdx;
}

template <typename K, typename CompressionCodec>
bool InternalNode<K, CompressionCodec>::insert(char* page, const ChildEntry<K>& entry, int pageIdx, int entryIdx, Buffer<K>* buffer) {
    const int count = pageCountAt(page, pageIdx);
    char* base = (pageIdx == 0) ? reinterpret_cast<InternalNode*>(page)->firstPageData
                                 : reinterpret_cast<Page*>(page)->data;
    const auto* oldBlockIDs = reinterpret_cast<const PageID*>(base);
    const auto* oldKeyEndOffsets = reinterpret_cast<const int*>(base + count * sizeof(PageID));
    const auto* keysPtr = reinterpret_cast<const std::byte*>(base + count * sizeof(PageID) + count * sizeof(int));
    const int oldTotal = static_cast<int>(pageKeyCountAt(page, pageIdx));
    const uint32_t oldKeySize = pageKeySizeAt(page, pageIdx);

    if (entryIdx == -1) {
        // Same flat-key-seek + keyEndOffsets mapping as update() above -- no decode needed to
        // find the insertion point either. A seek result of oldTotal (key exceeds every existing
        // entry) correctly maps to entryIdx == count via upper_bound, without any extra clamping:
        // the "append a brand new last entry" case falls straight out of the general splice below.
        Compression::SeekResult r = CompressionCodec::seek(keysPtr, oldKeySize, oldTotal, entry.getMinKey());
        entryIdx = static_cast<int>(std::upper_bound(oldKeyEndOffsets, oldKeyEndOffsets + count, static_cast<int>(r.index)) - oldKeyEndOffsets);
    }
    assert(entryIdx >= 0 && entryIdx <= count);

    const int insertPos = (entryIdx == 0) ? 0 : oldKeyEndOffsets[entryIdx - 1];
    const int newRunLen = entry.childPages;

    // Same position-independent splice as update(): resume the prefix [0, insertPos), append the
    // new entry's raw values, then append the untouched suffix [insertPos, oldTotal) via
    // decodeFrom. When insertPos == oldTotal (appending the new last entry) decodeFrom naturally
    // returns an empty suffix, so the tail-append case falls out of this same path for free.
    auto& compressed = buffer->getCompressedKeys();
    const int newCount = count + 1;
    if constexpr (CompressionCodec::kRandomAccess) {
        // See update()'s identical branch.
        if (static_cast<size_t>(newCount) * kEntryMetaBytes +
                CompressionCodec::spliceSize(keysPtr, oldKeySize, oldTotal, insertPos, insertPos, entry.keys, newRunLen) > pageDataBudget(pageIdx))
            return false; // page left byte-for-byte untouched
        CompressionCodec::splice(keysPtr, oldKeySize, oldTotal, insertPos, insertPos, entry.keys, newRunLen, compressed);
    } else {
        typename CompressionCodec::IncrementalEncoder enc(compressed);
        enc.resumeFrom(keysPtr, oldKeySize, insertPos);
        for (int j = 0; j < newRunLen; ++j)
            enc.append(entry.keys[j]);
        auto& suffix = buffer->getDecompressedKeys();
        CompressionCodec::decodeFrom(keysPtr, oldKeySize, oldTotal, insertPos, suffix);
        for (auto v : suffix)
            enc.append(v);

        if (static_cast<size_t>(newCount) * kEntryMetaBytes + enc.byteSize() > pageDataBudget(pageIdx))
            return false; // page left byte-for-byte untouched -- only Buffer scratch was mutated
    }

    // Commit: blockID[]/keyEndOffsets[] both grow by one slot, which shifts keyEndOffsets[]'s own
    // base offset (and the key blob's) since they're packed compactly by count -- build the new
    // arrays in small stack scratch first (bounded by kPageMaxCap, same VLA pattern
    // balanceLeafNode already uses), reading from the OLD page positions (captured above, before
    // any page mutation), then write both regions to their NEW positions in one pass each. This
    // sidesteps in-place relocation entirely.
    PageID newBlockIDs[kPageMaxCap];
    int newKeyEndOffsets[kPageMaxCap];
    memcpy(newBlockIDs, oldBlockIDs, static_cast<size_t>(entryIdx) * sizeof(PageID));
    newBlockIDs[entryIdx] = entry.blockID;
    memcpy(newBlockIDs + entryIdx + 1, oldBlockIDs + entryIdx, static_cast<size_t>(count - entryIdx) * sizeof(PageID));

    memcpy(newKeyEndOffsets, oldKeyEndOffsets, static_cast<size_t>(entryIdx) * sizeof(int));
    newKeyEndOffsets[entryIdx] = insertPos + newRunLen;
    for (int i = entryIdx + 1; i < newCount; ++i)
        newKeyEndOffsets[i] = oldKeyEndOffsets[i - 1] + newRunLen;

    setPageCount(page, pageIdx, newCount); // must happen first: the new offsets below are by-count
    memcpy(base, newBlockIDs, static_cast<size_t>(newCount) * sizeof(PageID));
    memcpy(base + newCount * sizeof(PageID), newKeyEndOffsets, static_cast<size_t>(newCount) * sizeof(int));
    memcpy(base + newCount * sizeof(PageID) + newCount * sizeof(int), compressed.data(), compressed.size());
    setPageKeySize(page, pageIdx, static_cast<uint32_t>(compressed.size()));
    return true;
}

// Fused, atomic version of update()+insert() for when both target the same page -- always true
// for split-driven parent updates, since the new sibling entry always lands right after the
// just-updated original entry. Decodes the page once and applies both splices to the same flat
// key array before a single encode/verify/write, instead of update() and insert() each doing
// their own decode-encode-write pass on the same page (which would also let update() commit while
// insert() subsequently fails -- a state balanceInternalNode isn't designed to recover from, since
// it expects an untouched page to re-collect from). Returns true if committed (both fit), false if
// not (page left byte-for-byte untouched).
template <typename K, typename CompressionCodec>
bool InternalNode<K, CompressionCodec>::updateAndInsert(char* page, const ChildEntry<K>& updateEntry, const ChildEntry<K>& insertEntry, int pageIdx, int entryIdx, Buffer<K>* buffer) {
    const int count = pageCountAt(page, pageIdx);
    assert(count > 0);
    char* base = (pageIdx == 0) ? reinterpret_cast<InternalNode*>(page)->firstPageData
                                 : reinterpret_cast<Page*>(page)->data;
    const auto* oldBlockIDs = reinterpret_cast<const PageID*>(base);
    const auto* oldKeyEndOffsets = reinterpret_cast<const int*>(base + count * sizeof(PageID));
    const auto* keysPtr = reinterpret_cast<const std::byte*>(base + count * sizeof(PageID) + count * sizeof(int));
    const int oldTotal = static_cast<int>(pageKeyCountAt(page, pageIdx));
    const uint32_t oldKeySize = pageKeySizeAt(page, pageIdx);

    // entryIdx is the update target's slot, found during descent (BlockInfo::entryIndex) -- no
    // seek needed to relocate it.
    const int targetIdx = entryIdx;
    assert(targetIdx >= 0 && targetIdx < count);
    const int uStart = (targetIdx == 0) ? 0 : oldKeyEndOffsets[targetIdx - 1];
    const int uEnd = oldKeyEndOffsets[targetIdx];
    const int uNewRunLen = updateEntry.childPages;
    const int uDelta = uNewRunLen - (uEnd - uStart);
    const int iNewRunLen = insertEntry.childPages;
    const int insertPos = uStart + uNewRunLen; // boundary between the update-run and the insert-run

    // Same position-independent splice as update()/insert(): resume the prefix [0, uStart), append
    // the update run then the insert run back-to-back, then append the untouched suffix
    // [uEnd, oldTotal) via decodeFrom -- one shared decode call covers both splices at once, since
    // the insert always lands immediately after the update.
    auto& compressed = buffer->getCompressedKeys();
    const int newCount = count + 1;
    if constexpr (CompressionCodec::kRandomAccess) {
        // Both runs are adjacent, so they're one splice of [uStart, uEnd) -- gathered into one
        // small contiguous array first (<= 2 * kMaxPages keys). See update()'s identical branch.
        K runs[2 * kMaxPages];
        memcpy(runs, updateEntry.keys, static_cast<size_t>(uNewRunLen) * sizeof(K));
        memcpy(runs + uNewRunLen, insertEntry.keys, static_cast<size_t>(iNewRunLen) * sizeof(K));
        const size_t m = static_cast<size_t>(uNewRunLen + iNewRunLen);
        if (static_cast<size_t>(newCount) * kEntryMetaBytes +
                CompressionCodec::spliceSize(keysPtr, oldKeySize, oldTotal, uStart, uEnd, runs, m) > pageDataBudget(pageIdx))
            return false; // page left byte-for-byte untouched
        CompressionCodec::splice(keysPtr, oldKeySize, oldTotal, uStart, uEnd, runs, m, compressed);
    } else {
        typename CompressionCodec::IncrementalEncoder enc(compressed);
        enc.resumeFrom(keysPtr, oldKeySize, uStart);
        for (int j = 0; j < uNewRunLen; ++j)
            enc.append(updateEntry.keys[j]);
        for (int j = 0; j < iNewRunLen; ++j)
            enc.append(insertEntry.keys[j]);
        auto& suffix = buffer->getDecompressedKeys();
        CompressionCodec::decodeFrom(keysPtr, oldKeySize, oldTotal, uEnd, suffix);
        for (auto v : suffix)
            enc.append(v);

        if (static_cast<size_t>(newCount) * kEntryMetaBytes + enc.byteSize() > pageDataBudget(pageIdx))
            return false; // page left byte-for-byte untouched -- only Buffer scratch was mutated
    }

    // commit: same "build fresh blockID[]/keyEndOffsets[] in stack scratch, write once" approach
    // as insert() -- both arrays' base offsets shift since count grows.
    PageID newBlockIDs[kPageMaxCap];
    int newKeyEndOffsets[kPageMaxCap];
    const int insertEntryIdx = targetIdx + 1;
    memcpy(newBlockIDs, oldBlockIDs, static_cast<size_t>(targetIdx) * sizeof(PageID));
    newBlockIDs[targetIdx] = updateEntry.blockID;
    newBlockIDs[insertEntryIdx] = insertEntry.blockID;
    memcpy(newBlockIDs + insertEntryIdx + 1, oldBlockIDs + targetIdx + 1, static_cast<size_t>(count - targetIdx - 1) * sizeof(PageID));

    memcpy(newKeyEndOffsets, oldKeyEndOffsets, static_cast<size_t>(targetIdx) * sizeof(int));
    newKeyEndOffsets[targetIdx] = insertPos;
    newKeyEndOffsets[insertEntryIdx] = insertPos + iNewRunLen;
    for (int i = insertEntryIdx + 1; i < newCount; ++i)
        newKeyEndOffsets[i] = oldKeyEndOffsets[i - 1] + uDelta + iNewRunLen;

    setPageCount(page, pageIdx, newCount);
    memcpy(base, newBlockIDs, static_cast<size_t>(newCount) * sizeof(PageID));
    memcpy(base + newCount * sizeof(PageID), newKeyEndOffsets, static_cast<size_t>(newCount) * sizeof(int));
    memcpy(base + newCount * sizeof(PageID) + newCount * sizeof(int), compressed.data(), compressed.size());
    setPageKeySize(page, pageIdx, static_cast<uint32_t>(compressed.size()));
    return true;
}

// Unused by the hot insert path (tree.cpp's insertInternal/updateInternal call the static
// overloads directly, passing the entryIdx already known from descent) -- kept as a self-contained
// convenience wrapper, so it still finds its own target entry via a seek here rather than taking
// one as a parameter.
template <typename K, typename CompressionCodec>
void InternalNode<K, CompressionCodec>::updateAndInsert(Buffer<K>* buffer, const ChildEntry<K>& updateEntry, const ChildEntry<K>& insertEntry) {
    const int pageIdx = lowerBoundPage(buffer, updateEntry.getMaxKey());
    const int count = getPageCount(pageIdx);
    const char* base = (pageIdx == 0) ? firstPageData : restPages[pageIdx - 1].data;
    const auto* keyEndOffsets = reinterpret_cast<const int*>(base + count * sizeof(PageID));
    Compression::SeekResult r = seekPageKeyAt(reinterpret_cast<const char*>(this), pageIdx, updateEntry.getMaxKey());
    const int entryIdx = static_cast<int>(std::upper_bound(keyEndOffsets, keyEndOffsets + count, static_cast<int>(r.index)) - keyEndOffsets);
    updateAndInsert(reinterpret_cast<char*>(this), updateEntry, insertEntry, pageIdx, entryIdx, buffer);
}

// Unused by the hot insert path (see updateAndInsert's identical comment above).
template <typename K, typename CompressionCodec>
std::pair<int, int> InternalNode<K, CompressionCodec>::update(Buffer<K>* buffer, const ChildEntry<K>& entry) {
    const int pageIdx = lowerBoundPage(buffer, entry.getMaxKey());
    const int count = getPageCount(pageIdx);
    const char* base = (pageIdx == 0) ? firstPageData : restPages[pageIdx - 1].data;
    const auto* keyEndOffsets = reinterpret_cast<const int*>(base + count * sizeof(PageID));
    Compression::SeekResult r = seekPageKeyAt(reinterpret_cast<const char*>(this), pageIdx, entry.getMaxKey());
    const int entryIdx = static_cast<int>(std::upper_bound(keyEndOffsets, keyEndOffsets + count, static_cast<int>(r.index)) - keyEndOffsets);
    const int result = update(reinterpret_cast<char*>(this), entry, pageIdx, entryIdx, buffer);
    return {pageIdx, result};
}

template <typename K, typename CompressionCodec>
bool InternalNode<K, CompressionCodec>::insert(Buffer<K>* buffer, const ChildEntry<K>& entry, int pageIdx, int entryIdx) {
    if (pageIdx == -1) {
        assert(entryIdx == -1);
        pageIdx = lowerBoundPage(buffer, entry.getMaxKey());
        // entryIdx stays -1; the static insert() below looks it up itself (via getMinKey(), its
        // own preserved convention) as part of its single decode -- no separate lookup here.
    }
    return insert(reinterpret_cast<char*>(this), entry, pageIdx, entryIdx, buffer);
}

// ---- grow/redistribute/split support ----

template <typename K, typename CompressionCodec>
void InternalNode<K, CompressionCodec>::decodePageEntries(Buffer<K>* buffer, int pageIdx, ChildEntry<K>* out) const {
    const int count = getPageCount(pageIdx);
    if (count == 0)
        return;
    const char* base = (pageIdx == 0) ? firstPageData : restPages[pageIdx - 1].data;
    const auto* blockIDs = reinterpret_cast<const PageID*>(base);
    const auto* keyEndOffsets = reinterpret_cast<const int*>(base + count * sizeof(PageID));
    const auto* keyBytes = reinterpret_cast<const std::byte*>(base + count * sizeof(PageID) + count * sizeof(int));
    // First decode of this page's persisted entries -- fail loudly rather than silently continue
    // with garbage ChildEntry records. collectData() (this function's only caller) runs during
    // grow/split/redistribute, the equivalent risk path to btree_compressed's delete-triggered
    // rebalance where the analogous bug was found; ChildEntryPageCodec::decode already correctly
    // propagates the underlying codec's failure, this was just never checked.
    (void)buffer; // no longer needed as decode scratch -- decode() now scatters straight into `out`
    [[maybe_unused]] int result = ChildEntryPageCodec<K, CompressionCodec>::decode(blockIDs, keyEndOffsets, count, keyBytes,
                                                      getPageKeySize(pageIdx), getPageKeyCount(pageIdx), out);
    assert(result == 0 && "InternalNode::decodePageEntries: decode failed on persisted page state");
}

template <typename K, typename CompressionCodec>
void InternalNode<K, CompressionCodec>::collectData(Buffer<K>* buffer, NodeStat& stat, ChildEntry<K>* out, const ChildEntry<K>& originalEntry, const ChildEntry<K>* newEntry, int targetPageIdx, int targetEntryIdx) {
    // targetPageIdx/targetEntryIdx are the slot found during descent (BlockInfo::pageIndex/
    // entryIndex) -- every page still needs full decode to build the flat output, but no per-page
    // key comparison or in-page search is needed to find the splice point any more.
    bool spliced = false;
    int count = 0;
    stat.numPages = numPages;
    for (int pageIdx = 0; pageIdx < numPages; ++pageIdx) {
        int pageCount = getPageCount(pageIdx);
        if (pageCount > 0) {
            decodePageEntries(buffer, pageIdx, out + count);
            if (pageIdx == targetPageIdx) {
                spliced = true;
                stat.overFlowPage = pageIdx; // BALANCE_ADAPTIVE's hotspot: the page receiving the update
                assert(targetEntryIdx >= 0 && targetEntryIdx < pageCount);
                const int shift = newEntry ? 1 : 0;
                if (shift)
                    memmove(out + count + targetEntryIdx + 2, out + count + targetEntryIdx + 1,
                            static_cast<size_t>(pageCount - targetEntryIdx - 1) * sizeof(ChildEntry<K>));
                out[count + targetEntryIdx] = originalEntry;
                if (newEntry)
                    out[count + targetEntryIdx + 1] = *newEntry;
                pageCount += shift;
            }
        }
        count += pageCount;
        stat.page[pageIdx] = pageCount;
    }
    assert(spliced);
    stat.totalEntries = count;
}

template <typename K, typename CompressionCodec>
int InternalNode<K, CompressionCodec>::collectData(Buffer<K>* buffer, ChildEntry<K>* out) {
    int count = 0;
    for (int pageIdx = 0; pageIdx < numPages; ++pageIdx) {
        const int pageCount = getPageCount(pageIdx);
        if (pageCount > 0) {
            decodePageEntries(buffer, pageIdx, out + count);
            count += pageCount;
        }
    }
    return count;
}

// Encodes entries[0..accepted) onto pageIdx, backing `accepted` off by one entry at a time until
// the exact encoded size fits the page's byte budget (mirrors LeafNode's buildFromSortedEntries),
// then commits blockID[]/key-end-offsets[]/compressed keys in one pass. Only Buffer scratch is
// touched during the search; the page itself is written once, after `accepted` settles. Shared by
// all three buildFromSortedEntries overloads below, which differ only in how the starting
// `accepted` target is computed. Returns the final accepted count and, if fenceKeyOut is given,
// writes that page's last (max) key through it.
template <typename K, typename CompressionCodec>
int InternalNode<K, CompressionCodec>::buildPage(Buffer<K>* buffer, int pageIdx, const ChildEntry<K>* entries, int accepted, K* fenceKeyOut) {
    const size_t budget = pageDataBudget(pageIdx);

    // Incremental forward walk over whole entries (the atomic accept/reject unit here, since each
    // entry's blockID/keyEndOffset bookkeeping can't be split mid-entry): append an entry's keys,
    // check the fit, and if it overflows, undo exactly that entry's keys (one undoLast() per key --
    // undoLast() is a real stack, so undoing several in a row is exact) and stop. O(total flat
    // keys in `accepted`) overall, replacing the previous binary search's O(that * log(accepted))
    // from re-encoding a growing flattened prefix at every probe. Backed by buffer's reusable
    // compressed-key scratch vector, not a fresh allocation, to avoid a malloc/free per call.
    typename CompressionCodec::IncrementalEncoder enc(buffer->getCompressedKeys());
    int fitted = 0;
    for (int i = 0; i < accepted; ++i) {
        const int cp = entries[i].childPages;
        for (int j = 0; j < cp; ++j)
            enc.append(entries[i].keys[j]);
        const size_t used = static_cast<size_t>(fitted + 1) * kEntryMetaBytes + enc.byteSize();
        if (used > budget * kLoadFactor) {
            for (int j = 0; j < cp; ++j)
                enc.undoLast();
            break;
        }
        ++fitted;
    }
    assert(fitted > 0 && "a single entry must always fit in a page's byte budget");
    accepted = fitted;
    setPageCount(pageIdx, accepted);

    char* base = (pageIdx == 0) ? firstPageData : restPages[pageIdx - 1].data;
    auto* blockIDs = reinterpret_cast<PageID*>(base);
    auto* keyEndOffsets = reinterpret_cast<int*>(base + accepted * sizeof(PageID));
    size_t cum = 0;
    for (int i = 0; i < accepted; ++i) {
        blockIDs[i] = entries[i].blockID;
        cum += static_cast<size_t>(entries[i].childPages);
        keyEndOffsets[i] = static_cast<int>(cum);
    }
    memcpy(base + accepted * sizeof(PageID) + accepted * sizeof(int), enc.bytes().data(), enc.byteSize());
    setPageKeySize(pageIdx, static_cast<uint32_t>(enc.byteSize()));
    if (fenceKeyOut)
        *fenceKeyOut = entries[accepted - 1].getMaxKey();
    return accepted;
}

// Redistribute in place: `this` already holds the current on-disk content of every page (it was
// read from disk before the caller decided to redistribute), so a page whose position in the
// sorted sequence didn't move AND whose count didn't change needs no work at all -- same
// "unchanged" test poco_tree's uncompressed redistributeInPlace uses. Unlike that uncompressed
// version, a changed page's rebuild can't just memcpy -- it has to go through buildPage's real
// encode-and-verify, which can back off if this data's compression ratio doesn't cooperate; on
// that (expected to be rare) case, bail out to the caller rather than trying to recover in place.
// Exception: oldStat.page[] already includes the pending update's +1 at oldStat.overFlowPage (see
// collectData), so that one page's *physical* count is one less than oldStat reports.
template <typename K, typename CompressionCodec>
bool InternalNode<K, CompressionCodec>::redistributeInPlace(Buffer<K>* buffer, const ChildEntry<K>* entries, ChildEntry<K>& parentEntry,
                                                              const NodeStat& oldStat, NodeStat& newStat,
                                                              int& firstChangedPage, int& lastChangedPage) {
    parentEntry.childPages = numPages;
    int targetPageIdx = oldStat.overFlowPage;
    assert(targetPageIdx >= 0 && targetPageIdx < numPages);
    firstChangedPage = -1;
    lastChangedPage = -1;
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

        if (unchanged) {
            // entries[] is the post-insert array: a page after the target sits +shift further in.
            parentEntry.keys[pageIdx] = entries[oldPos + oldCnt - 1 + shift].getMaxKey();
        } else {
            if (firstChangedPage == -1) firstChangedPage = pageIdx;
            lastChangedPage = pageIdx;
            K fenceKey;
            int accepted = buildPage(buffer, pageIdx, entries + newPos, newCnt, &fenceKey);
            if (accepted != newCnt)
                return false; // unexpected backoff -- caller falls back to rebuild-from-scratch
            parentEntry.keys[pageIdx] = fenceKey;
        }

        oldPos += oldCnt;
        newPos += newCnt;
    }
    assert(newPos == newStat.totalEntries);
    return true;
}

template <typename K, typename CompressionCodec>
void InternalNode<K, CompressionCodec>::getByteUsage(size_t& used, size_t& budget) const {
    used = 0; budget = 0;
    const int nPages = getNumPages();
    for (int pageIdx = 0; pageIdx < nPages; ++pageIdx) {
        used += static_cast<size_t>(getPageCount(pageIdx)) * kEntryMetaBytes + getPageKeySize(pageIdx);
        budget += pageDataBudget(pageIdx);
    }
}

template <typename K, typename CompressionCodec>
double InternalNode<K, CompressionCodec>::currentLoadFactor() const {
    size_t used, budget;
    getByteUsage(used, budget);
    return budget > 0 ? static_cast<double>(used) / budget : 0.0;
}

// execution plan is already given by stat. Forward carry alone can leave the LAST page with a
// shortfall and nowhere to carry it into (kFirstPageMaxCap/kPageMaxCap bound what COULD fit
// assuming near-zero compressed bytes, not what WILL fit for this data's real compression ratio)
// -- silently dropping the tail of the array. The backward top-off pass below recovers that: see
// LeafNode::buildFromSortedEntries's identical comment for the full rationale.
template <typename K, typename CompressionCodec>
bool InternalNode<K, CompressionCodec>::buildFromSortedEntries(Buffer<K>* buffer, const ChildEntry<K>* entries, ChildEntry<K>& parentEntry, const NodeStat& stat) {
    int pageStart[kMaxPages];
    int pageAccepted[kMaxPages];
    int entryIdx = 0;
    int carry = 0;
    int pagesUsed = 0;
    for (int pageIdx = 0; pageIdx < numPages; ++pageIdx) {
        // Fewer entries than pages allocated (e.g. a full-split fallback's kMaxPages, for a
        // dataset that doesn't actually need that many) -- stop here rather than building an
        // empty trailing page; numPages shrinks to however many pages actually got used, same as
        // bulkLoad's own pessimistic-then-reduce pattern.
        const int remaining = stat.totalEntries - entryIdx;
        if (remaining <= 0)
            break;
        if (pageIdx > 0) restPages[pageIdx - 1].type = NodeType::INTERNAL;
        const int target = std::min(stat.page[pageIdx] + carry, remaining);
        const int accepted = buildPage(buffer, pageIdx, entries + entryIdx, target, &parentEntry.keys[pageIdx]);
        pageStart[pageIdx] = entryIdx;
        pageAccepted[pageIdx] = accepted;
        entryIdx += accepted;
        carry = target - accepted;
        pagesUsed = pageIdx + 1;
    }

    // Recovery: re-run the SAME formula the main pass above uses (min(hint + carry, remaining))
    // as one continuous sweep over [recoveryStart, pagesUsed), seeded with the discovered
    // shortfall as the STARTING carry instead of 0 -- see LeafNode::buildFromSortedEntries's
    // identical comment for the full rationale (including why a per-page "donor with carry reset
    // to 0" version and a ceil-based version were both tried and rejected first).
    int shortfall = stat.totalEntries - entryIdx;
    for (int recoveryStart = pagesUsed - 2; shortfall > 0 && recoveryStart >= 0; --recoveryStart) {
        const int shortfallBefore = shortfall;
        int idx = pageStart[recoveryStart];
        int carry2 = shortfall;
        int sweepPagesUsed = recoveryStart;
        for (int p = recoveryStart; p < pagesUsed; ++p) {
            const int remaining = stat.totalEntries - idx;
            if (remaining <= 0)
                break; // this sweep resolved everything using fewer pages than before
            const int target = std::min(stat.page[p] + carry2, remaining);
            const int accepted = buildPage(buffer, p, entries + idx, target, &parentEntry.keys[p]);
            pageStart[p] = idx;
            pageAccepted[p] = accepted;
            idx += accepted;
            carry2 = target - accepted;
            sweepPagesUsed = p + 1;
        }
        shortfall = stat.totalEntries - idx; // 0 if resolved; otherwise widen the range one more page back
        if (shortfall == 0)
            pagesUsed = sweepPagesUsed;
        else if (shortfall >= shortfallBefore)
            break; // widening further back made no improvement -- see LeafNode's identical
                    // comment; bail out now instead of exhausting every remaining widen attempt,
                    // turning this recovery path's worst case from O(numPages^2) down to O(numPages).
    }
    if (shortfall != 0)
        return false;

    setNumPages(pagesUsed);
    parentEntry.childPages = pagesUsed;
    return true;
}

template <typename K, typename CompressionCodec>
int InternalNode<K, CompressionCodec>::buildGreedy(Buffer<K>* buffer, const ChildEntry<K>* entries, int totalCandidates, ChildEntry<K>& parentEntry) {
    int entryIdx = 0;
    int pagesUsed = 0;
    for (int pageIdx = 0; pageIdx < static_cast<int>(numPages) && entryIdx < totalCandidates; ++pageIdx) {
        if (pageIdx > 0)
            restPages[pageIdx - 1].type = NodeType::INTERNAL;
        const int remaining = totalCandidates - entryIdx;
        const int accepted = buildPage(buffer, pageIdx, entries + entryIdx, remaining, &parentEntry.keys[pageIdx]);
        assert(accepted > 0 && "buildPage must always place at least one entry -- a single entry always fits a page's byte budget");
        entryIdx += accepted;
        pagesUsed = pageIdx + 1;
    }
    setNumPages(pagesUsed);
    parentEntry.childPages = pagesUsed;
    return entryIdx;
}

// used when root grows (count is guaranteed to fit; buildPage's verify loop is defensive parity
// with the other overloads rather than a load-bearing safeguard here). Same backward top-off
// safety net as the stat-driven overload above, in case that guarantee doesn't hold for some
// dataset's real compression ratio.
template <typename K, typename CompressionCodec>
bool InternalNode<K, CompressionCodec>::buildFromSortedEntries(Buffer<K>* buffer, const ChildEntry<K>* entries, int count, ChildEntry<K>& parentEntry) {
    const int nPages = getNumPages();
    int pageStart[kMaxPages];
    int pageAccepted[kMaxPages];
    int numRemainingEntries = count;
    int entryIdx = 0;
    parentEntry.childPages = nPages;
    for (int pageIdx = 0; pageIdx < nPages; ++pageIdx) {
        if (pageIdx > 0) restPages[pageIdx - 1].type = NodeType::INTERNAL;
        const int slotLeft = nPages - pageIdx;
        const int target = std::min((numRemainingEntries + slotLeft - 1) / slotLeft, numRemainingEntries); // ceil
        const int accepted = buildPage(buffer, pageIdx, entries + entryIdx, target, &parentEntry.keys[pageIdx]);
        pageStart[pageIdx] = entryIdx;
        pageAccepted[pageIdx] = accepted;
        entryIdx += accepted;
        numRemainingEntries -= accepted;
    }

    // Recovery: even this overload's own ceil-per-remaining-slot recompute can leave the very
    // last page stuck (slotLeft==1 there means "take everything left," bounded by its own real
    // capacity) if a whole region compresses worse than assumed. Re-run the same ceil formula as
    // one continuous sweep over [recoveryStart, nPages), but with the discovered shortfall added
    // on top of the normal ceil share as a seeded "carry" -- exactly like the stat-driven
    // overload's min(hint + carry, remaining), just with ceil(remaining/slotsLeft) standing in
    // for the static hint. If an earlier page in the sweep can't absorb its full boosted target,
    // the unmet part carries forward via `carry2` to the next page, same as normal carry
    // semantics -- not reset per page, which was the bug in an earlier version of this fix (see
    // LeafNode::buildFromSortedEntries's identical comment for the full rationale).
    for (int recoveryStart = nPages - 2; numRemainingEntries > 0 && recoveryStart >= 0; --recoveryStart) {
        int idx = pageStart[recoveryStart];
        int carry2 = numRemainingEntries;
        int slotsLeft = nPages - recoveryStart;
        for (int p = recoveryStart; p < nPages; ++p) {
            const int remaining = count - idx;
            const int target = std::min((remaining + slotsLeft - 1) / slotsLeft + carry2, remaining); // ceil + seeded carry
            const int accepted = buildPage(buffer, p, entries + idx, target, &parentEntry.keys[p]);
            pageStart[p] = idx;
            pageAccepted[p] = accepted;
            idx += accepted;
            carry2 = target - accepted;
            --slotsLeft;
        }
        numRemainingEntries = count - idx; // 0 if resolved; otherwise widen the range one more page back
    }
    return numRemainingEntries == 0;
}

template <typename K, typename CompressionCodec>
PageID InternalNode<K, CompressionCodec>::getChild(int index) const {
    int remaining = index;
    if (remaining < firstPageCount)
        return reinterpret_cast<const PageID*>(firstPageData)[remaining];
    remaining -= firstPageCount;
    for (int pageIdx = 1; pageIdx < numPages; ++pageIdx) {
        const int cnt = getPageCount(pageIdx);
        if (remaining < cnt)
            return reinterpret_cast<const PageID*>(restPages[pageIdx - 1].data)[remaining];
        remaining -= cnt;
    }
    assert(false);
    return reinterpret_cast<const PageID*>(firstPageData)[0];
}

template <typename K, typename CompressionCodec>
K InternalNode<K, CompressionCodec>::getPageMaxKey(Buffer<K>* buffer, int pageIdx) const {
    (void)buffer;
    const char* page = reinterpret_cast<const char*>(this);
    const int count = pageCountAt(page, pageIdx);
    const char* base = (pageIdx == 0) ? reinterpret_cast<const InternalNode*>(page)->firstPageData
                                       : reinterpret_cast<const Page*>(page)->data;
    const auto* keyBytes = reinterpret_cast<const std::byte*>(base + count * sizeof(PageID) + count * sizeof(int));
    return CompressionCodec::last(keyBytes, pageKeySizeAt(page, pageIdx), pageKeyCountAt(page, pageIdx));
}

template <typename K, typename CompressionCodec>
void InternalNode<K, CompressionCodec>::sanityCheck(Buffer<K>* buffer) const {
    ChildEntry<K> pageEntries[kPageMaxCap];
    K prevPageMaxKey{};
    bool havePrev = false;
    for (int pageIdx = 0; pageIdx < numPages; ++pageIdx) {
        const int pageCnt = getPageCount(pageIdx);
        assert(pageCnt > 0);
        decodePageEntries(buffer, pageIdx, pageEntries);
        for (int entryIdx = 0; entryIdx < pageCnt - 1; ++entryIdx) {
            assert(pageEntries[entryIdx].childPages > 0);
            assert(pageEntries[entryIdx].getMaxKey() < pageEntries[entryIdx + 1].getMaxKey());
        }
        assert(pageEntries[pageCnt - 1].childPages > 0);
        const K thisPageMaxKey = pageEntries[pageCnt - 1].getMaxKey();
        if (havePrev)
            assert(prevPageMaxKey < thisPageMaxKey);
        prevPageMaxKey = thisPageMaxKey;
        havePrev = true;
    }
}

template <typename K, typename CompressionCodec>
void InternalNode<K, CompressionCodec>::print(Buffer<K>* buffer, PageID blockID) const {
    std::cout << "InternalNode (" << blockID << "): numPages=" << numPages << "\n";
    ChildEntry<K> pageEntries[kPageMaxCap];
    for (int pageIdx = 0; pageIdx < numPages; ++pageIdx) {
        const int pageCnt = getPageCount(pageIdx);
        decodePageEntries(buffer, pageIdx, pageEntries);
        std::cout << "  Page " << pageIdx << ": count=" << pageCnt << ", entries=[";
        for (int entryIdx = 0; entryIdx < pageCnt; ++entryIdx) {
            std::cout << "{childID=" << pageEntries[entryIdx].blockID
                << ", childPages=" << pageEntries[entryIdx].childPages
                << ", keys=[";
            for (int keyIdx = 0; keyIdx < pageEntries[entryIdx].childPages; ++keyIdx) {
                std::cout << pageEntries[entryIdx].keys[keyIdx];
                if (keyIdx < pageEntries[entryIdx].childPages - 1)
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
// Whole-class layout check: catches an implicit-padding regression (e.g. a missed `packed` after
// touching Node/NodeType's sizes) that no per-field static_assert here would catch otherwise.
static_assert(sizeof(InternalNode<Key>) == kBlockSize);
} // namespace PocoTreeCompressed
