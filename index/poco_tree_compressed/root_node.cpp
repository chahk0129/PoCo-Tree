#include "index/poco_tree_compressed/root_node.h"
#include <algorithm>

namespace PocoTreeCompressed {

template <typename K, typename CompressionCodec>
RootNode<K, CompressionCodec>::RootNode(PageID childID, int numPages)
    : Node(NodeType::ROOT, 1) { // Node::numPages is real page-span here (always 1), not count
    count = static_cast<uint16_t>(numPages);
    keySize = 0;
    reinterpret_cast<PageID*>(data)[0] = childID;
    // Matches a gap already present in the original: this single entry's key-end-offset/key value
    // are never populated here either. Unused by any live path -- tree.cpp's real init() is dead
    // code, and bulkLoad always default-constructs a RootNode and immediately calls
    // buildFromSortedEntries, which fully overwrites this state.
}

template <typename K, typename CompressionCodec>
RootNode<K, CompressionCodec>::RootNode(Buffer<K>* buffer, const ChildEntry<K>& left, const ChildEntry<K>& right)
    : Node(NodeType::ROOT, 1) { // Node::numPages is real page-span here (always 1), not count
    const ChildEntry<K> both[2] = {left, right};
    [[maybe_unused]] const bool fit = buildFromSortedEntries(buffer, both, 2);
    assert(fit); // two entries should never fail to fit a whole page
}

template <typename K, typename CompressionCodec>
int RootNode<K, CompressionCodec>::lowerBound(Buffer<K>* buffer, const K& key, BlockInfo& info) const {
    const int count = getCount();
    assert(count > 0);
    const auto* blockIDs = reinterpret_cast<const PageID*>(data);
    const auto* keyEndOffsets = reinterpret_cast<const int*>(data + count * sizeof(PageID));
    const auto* keyBytes = reinterpret_cast<const std::byte*>(data + count * sizeof(PageID) + count * sizeof(int));
    const uint32_t keyCount = static_cast<uint32_t>(keyEndOffsets[count - 1]);

    // flatKeys (every entry's fence keys, concatenated) is one globally-ascending sequence, so a
    // single seek over the whole thing gives the flat lower-bound position directly -- no decode
    // at all. keyEndOffsets is a small, uncompressed int[], so mapping that flat position back to
    // (entryIdx, childIdx) is a cheap binary search with no compression involved. Same result as
    // the old two-level binary search over the fully-decoded flatKeys array (buffer unused now).
    (void)buffer;
    Compression::SeekResult r = CompressionCodec::seek(keyBytes, keySize, keyCount, key);
    int flatIdx = static_cast<int>(r.index);
    if (flatIdx >= static_cast<int>(keyCount))
        flatIdx = static_cast<int>(keyCount) - 1;

    int entryIdx = static_cast<int>(std::upper_bound(keyEndOffsets, keyEndOffsets + count, flatIdx) - keyEndOffsets);
    if (entryIdx >= count)
        entryIdx = count - 1;

    const int start = (entryIdx == 0) ? 0 : keyEndOffsets[entryIdx - 1];
    const int entryChildPages = keyEndOffsets[entryIdx] - start;
    int childIdx = flatIdx - start;
    if (childIdx >= entryChildPages)
        childIdx = entryChildPages - 1;
    if (childIdx < 0)
        childIdx = 0;

    info.pageIndex = childIdx;
    info.totalPages = entryChildPages;
    info.blockID = blockIDs[entryIdx];
    assert(info.blockID != 0);
    assert(info.pageIndex != -1);
    return entryIdx;
}

template <typename K, typename CompressionCodec>
void RootNode<K, CompressionCodec>::lowerBoundScan(Buffer<K>* buffer, const K& key, BlockInfo& info, ScanHint<K>& hint) const {
    const int count = getCount();
    assert(count > 0);
    const auto* blockIDs = reinterpret_cast<const PageID*>(data);
    const auto* keyEndOffsets = reinterpret_cast<const int*>(data + count * sizeof(PageID));
    const auto* keyBytes = reinterpret_cast<const std::byte*>(data + count * sizeof(PageID) + count * sizeof(int));
    const uint32_t keyCount = static_cast<uint32_t>(keyEndOffsets[count - 1]);
    (void)buffer;

    Compression::SeekResult r = CompressionCodec::seek(keyBytes, keySize, keyCount, key);
    int flatIdx = static_cast<int>(r.index);
    if (flatIdx >= static_cast<int>(keyCount))
        flatIdx = static_cast<int>(keyCount) - 1;

    int entryIdx = static_cast<int>(std::upper_bound(keyEndOffsets, keyEndOffsets + count, flatIdx) - keyEndOffsets);
    if (entryIdx >= count)
        entryIdx = count - 1;

    // Capture every later sibling entry beyond the one key resolves to -- free (already
    // resident), lets scan()'s leaf continuation loop skip a metadata-probe read for any of
    // them it ends up needing.
    hint.knownFutureCount = 0;
    for (int i = entryIdx + 1; i < count; ++i)
        hint.knownFutureEntries[hint.knownFutureCount++] = KnownBlock{blockIDs[i], keyEndOffsets[i] - keyEndOffsets[i - 1]};

    const int start = (entryIdx == 0) ? 0 : keyEndOffsets[entryIdx - 1];
    const int entryChildPages = keyEndOffsets[entryIdx] - start;
    int childIdx = flatIdx - start;
    if (childIdx >= entryChildPages)
        childIdx = entryChildPages - 1;
    if (childIdx < 0)
        childIdx = 0;

    info.pageIndex = childIdx;
    info.totalPages = entryChildPages;
    info.blockID = blockIDs[entryIdx];
    assert(info.blockID != 0);
    assert(info.pageIndex != -1);
}

template <typename K, typename CompressionCodec>
void RootNode<K, CompressionCodec>::lowerBoundRange(Buffer<K>* buffer, const K& startKey, const K& endKey, BlockInfo& info, RangeBound<K>& bound) const {
    const int count = getCount();
    assert(count > 0);
    const auto* blockIDs = reinterpret_cast<const PageID*>(data);
    const auto* keyEndOffsets = reinterpret_cast<const int*>(data + count * sizeof(PageID));
    const auto* keyBytes = reinterpret_cast<const std::byte*>(data + count * sizeof(PageID) + count * sizeof(int));
    const uint32_t keyCount = static_cast<uint32_t>(keyEndOffsets[count - 1]);
    (void)buffer;

    // startKey resolution (identical to lowerBound).
    Compression::SeekResult sr = CompressionCodec::seek(keyBytes, keySize, keyCount, startKey);
    int startFlat = static_cast<int>(sr.index);
    if (startFlat >= static_cast<int>(keyCount))
        startFlat = static_cast<int>(keyCount) - 1;
    int startEntryIdx = static_cast<int>(std::upper_bound(keyEndOffsets, keyEndOffsets + count, startFlat) - keyEndOffsets);
    if (startEntryIdx >= count)
        startEntryIdx = count - 1;

    // endKey resolution: an independent seek (cheap, O(log runs) -- see RangeBound<K>'s own
    // comment for why this doesn't need to resume from startKey's own result the way an
    // uncompressed array search does).
    Compression::SeekResult er = CompressionCodec::seek(keyBytes, keySize, keyCount, endKey);
    int endFlat = static_cast<int>(er.index);
    const bool endExceedsAll = endFlat >= static_cast<int>(keyCount);
    int endEntryIdx = endExceedsAll ? count
        : static_cast<int>(std::upper_bound(keyEndOffsets, keyEndOffsets + count, endFlat) - keyEndOffsets);
    if (!endExceedsAll && endEntryIdx >= count)
        endEntryIdx = count - 1;

    bound.knownFutureCount = 0;
    bound.knownFutureComplete = false;
    if (endEntryIdx == startEntryIdx) {
        bound.endWithinSubtree = true;
    } else {
        bound.endWithinSubtree = false;
        const int captureEnd = std::min(endEntryIdx, count);
        for (int i = startEntryIdx + 1; i < captureEnd; ++i)
            bound.knownFutureEntries[bound.knownFutureCount++] = KnownBlock{blockIDs[i], keyEndOffsets[i] - keyEndOffsets[i - 1]};
        if (endEntryIdx < count) {
            // endKey's own entry IS visible on this same page -- resolve its exact ending
            // child-page index right here, against its own real flat position.
            const int eStart = (endEntryIdx == 0) ? 0 : keyEndOffsets[endEntryIdx - 1];
            const int eChildPages = keyEndOffsets[endEntryIdx] - eStart;
            int eChildIdx = endFlat - eStart;
            if (eChildIdx >= eChildPages) eChildIdx = eChildPages - 1;
            if (eChildIdx < 0) eChildIdx = 0;
            bound.endPageIndex = eChildIdx;
            bound.knownFutureEntries[bound.knownFutureCount++] = KnownBlock{blockIDs[endEntryIdx], eChildPages};
            bound.knownFutureComplete = true;
        }
        // else: entries[startEntryIdx+1..count-1] (just captured above, if any) are still
        // guaranteed relevant, but the range's true end lies beyond this page -- scan()'s leaf
        // continuation loop discovers it incrementally once these are exhausted.
    }

    // Resolve startKey's own child page (identical to lowerBound).
    const int start = (startEntryIdx == 0) ? 0 : keyEndOffsets[startEntryIdx - 1];
    const int entryChildPages = keyEndOffsets[startEntryIdx] - start;
    int childIdx = startFlat - start;
    if (childIdx >= entryChildPages) childIdx = entryChildPages - 1;
    if (childIdx < 0) childIdx = 0;
    info.pageIndex = childIdx;
    info.totalPages = entryChildPages;
    info.blockID = blockIDs[startEntryIdx];
    assert(info.blockID != 0);
    assert(info.pageIndex != -1);

    // If resolved within this same entry, its own flat position (already computed above)
    // directly gives the ending child-page index -- no extra seek needed. (The knownFutureEntries
    // case already resolved bound.endPageIndex eagerly above.)
    if (bound.endWithinSubtree) {
        int eChildIdx = endFlat - start;
        if (eChildIdx >= entryChildPages) eChildIdx = entryChildPages - 1;
        if (eChildIdx < 0) eChildIdx = 0;
        bound.endPageIndex = eChildIdx;
    }
}

template <typename K, typename CompressionCodec>
PageID RootNode<K, CompressionCodec>::getChild(int index) const {
    return reinterpret_cast<const PageID*>(data)[index];
}

template <typename K, typename CompressionCodec>
int RootNode<K, CompressionCodec>::getNumPages(int index) const {
    const int count = getCount();
    const auto* keyEndOffsets = reinterpret_cast<const int*>(data + count * sizeof(PageID));
    const int start = (index == 0) ? 0 : keyEndOffsets[index - 1];
    return keyEndOffsets[index] - start;
}

template <typename K, typename CompressionCodec>
K RootNode<K, CompressionCodec>::getChildPageKey(Buffer<K>* buffer, int index, int pageIdx) const {
    const int count = getCount();
    const auto* keyEndOffsets = reinterpret_cast<const int*>(data + count * sizeof(PageID));
    const auto* keyBytes = reinterpret_cast<const std::byte*>(data + count * sizeof(PageID) + count * sizeof(int));
    const uint32_t keyCount = static_cast<uint32_t>(keyEndOffsets[count - 1]);
    const int start = (index == 0) ? 0 : keyEndOffsets[index - 1];
    if constexpr (CompressionCodec::kRandomAccess) {
        (void)buffer;
        return CompressionCodec::at(keyBytes, keySize, keyCount, static_cast<size_t>(start + pageIdx));
    } else {
        [[maybe_unused]] int result = CompressionCodec::decode(keyBytes, keySize, keyCount, buffer->getDecompressedKeys());
        assert(result == 0 && "RootNode::getChildPageKey: decode failed on persisted page state");
        return buffer->getDecompressedKeys()[start + pageIdx];
    }
}

template <typename K, typename CompressionCodec>
int RootNode<K, CompressionCodec>::update(Buffer<K>* buffer, const ChildEntry<K>& entry, int idx) {
    const int count = getCount();
    assert(count > 0);
    const auto* keyEndOffsets = reinterpret_cast<const int*>(data + count * sizeof(PageID));
    const auto* keysPtr = reinterpret_cast<const std::byte*>(data + count * sizeof(PageID) + count * sizeof(int));
    const int oldTotal = keyEndOffsets[count - 1];

    // idx is the slot found during descent (BlockInfo::entryIndex) -- no seek needed to relocate
    // it (same mapping lowerBound() above computes during descent, just not discarded here).
    const int targetIdx = idx;
    assert(targetIdx >= 0 && targetIdx < count);

    const int start = (targetIdx == 0) ? 0 : keyEndOffsets[targetIdx - 1];
    const int end = keyEndOffsets[targetIdx];
    const int newRunLen = entry.childPages;
    const int delta = newRunLen - (end - start);

    // Splice the run at [start, end) without materializing anything outside it -- see
    // InternalNode::update's identical comment for why this is position-independent: resume the
    // prefix [0, start), append the new run, then append the untouched suffix [end, oldTotal) via
    // decodeFrom, which skips [0, end) the same cheap way instead of decoding the whole page.
    auto& compressed = buffer->getCompressedKeys();
    if constexpr (CompressionCodec::kRandomAccess) {
        // See InternalNode::update's identical branch: exact size first, then one splice.
        if (static_cast<size_t>(count) * kEntryMetaBytes +
                CompressionCodec::spliceSize(keysPtr, keySize, oldTotal, start, end, entry.keys, newRunLen) > kDataBytes)
            return -1; // page left byte-for-byte untouched
        CompressionCodec::splice(keysPtr, keySize, oldTotal, start, end, entry.keys, newRunLen, compressed);
    } else {
        typename CompressionCodec::IncrementalEncoder enc(compressed);
        enc.resumeFrom(keysPtr, keySize, start);
        for (int j = 0; j < newRunLen; ++j)
            enc.append(entry.keys[j]);
        auto& suffix = buffer->getDecompressedKeys(); // reused scratch -- holds only the suffix here
        CompressionCodec::decodeFrom(keysPtr, keySize, oldTotal, end, suffix);
        for (auto v : suffix)
            enc.append(v);

        if (static_cast<size_t>(count) * kEntryMetaBytes + enc.byteSize() > kDataBytes)
            return -1; // page left byte-for-byte untouched -- only Buffer scratch was mutated
    }

    // count doesn't change here, so blockID[]'s/keyEndOffsets[]'s own base offsets (which depend
    // only on count) never move -- only this one entry's key run within the flat array needs
    // splicing, unlike insert() below.
    auto* blockIDs = reinterpret_cast<PageID*>(data);
    auto* mutableKeyEndOffsets = reinterpret_cast<int*>(data + count * sizeof(PageID));
    blockIDs[targetIdx] = entry.blockID;
    for (int i = targetIdx; i < count; ++i)
        mutableKeyEndOffsets[i] += delta;
    memcpy(data + count * sizeof(PageID) + count * sizeof(int), compressed.data(), compressed.size());
    keySize = static_cast<uint16_t>(compressed.size());
    return targetIdx;
}

template <typename K, typename CompressionCodec>
bool RootNode<K, CompressionCodec>::insert(Buffer<K>* buffer, const ChildEntry<K>& entry, int idx) {
    const int count = getCount();
    const auto* oldBlockIDs = reinterpret_cast<const PageID*>(data);
    const auto* keyEndOffsets = reinterpret_cast<const int*>(data + count * sizeof(PageID));
    const auto* keysPtr = reinterpret_cast<const std::byte*>(data + count * sizeof(PageID) + count * sizeof(int));
    const int oldTotal = (count > 0) ? keyEndOffsets[count - 1] : 0;

    if (idx == -1) {
        // Same flat-key-seek + keyEndOffsets mapping as update() above -- no decode needed to find
        // the insertion point either. A seek result of oldTotal (key exceeds every existing entry)
        // correctly maps to idx == count via upper_bound, without extra clamping: the "append a
        // brand new last entry" case falls straight out of the general splice below.
        Compression::SeekResult r = CompressionCodec::seek(keysPtr, keySize, oldTotal, entry.getMaxKey());
        idx = static_cast<int>(std::upper_bound(keyEndOffsets, keyEndOffsets + count, static_cast<int>(r.index)) - keyEndOffsets);
    }
    assert(idx >= 0 && idx <= count);

    const int insertPos = (idx == 0) ? 0 : keyEndOffsets[idx - 1];
    const int newRunLen = entry.childPages;

    // Same position-independent splice as update(): resume the prefix [0, insertPos), append the
    // new entry's raw values, then append the untouched suffix [insertPos, oldTotal) via
    // decodeFrom. When insertPos == oldTotal (appending the new last entry) decodeFrom naturally
    // returns an empty suffix, so the tail-append case falls out of this same path for free.
    auto& compressed = buffer->getCompressedKeys();
    const int newCount = count + 1;
    if constexpr (CompressionCodec::kRandomAccess) {
        // See InternalNode::update's identical branch.
        if (static_cast<size_t>(newCount) * kEntryMetaBytes +
                CompressionCodec::spliceSize(keysPtr, keySize, oldTotal, insertPos, insertPos, entry.keys, newRunLen) > kDataBytes)
            return false; // page left byte-for-byte untouched
        CompressionCodec::splice(keysPtr, keySize, oldTotal, insertPos, insertPos, entry.keys, newRunLen, compressed);
    } else {
        typename CompressionCodec::IncrementalEncoder enc(compressed);
        enc.resumeFrom(keysPtr, keySize, insertPos);
        for (int j = 0; j < newRunLen; ++j)
            enc.append(entry.keys[j]);
        auto& suffix = buffer->getDecompressedKeys();
        CompressionCodec::decodeFrom(keysPtr, keySize, oldTotal, insertPos, suffix);
        for (auto v : suffix)
            enc.append(v);

        if (static_cast<size_t>(newCount) * kEntryMetaBytes + enc.byteSize() > kDataBytes)
            return false; // page left byte-for-byte untouched -- only Buffer scratch was mutated
    }

    // Commit: same "build new blockID[]/keyEndOffsets[] in stack scratch, then write both regions
    // to their new (count-shifted) positions" approach as InternalNode::insert -- see its comment.
    PageID newBlockIDs[kMaxCap];
    int newKeyEndOffsets[kMaxCap];
    memcpy(newBlockIDs, oldBlockIDs, static_cast<size_t>(idx) * sizeof(PageID));
    newBlockIDs[idx] = entry.blockID;
    memcpy(newBlockIDs + idx + 1, oldBlockIDs + idx, static_cast<size_t>(count - idx) * sizeof(PageID));

    memcpy(newKeyEndOffsets, keyEndOffsets, static_cast<size_t>(idx) * sizeof(int));
    newKeyEndOffsets[idx] = insertPos + newRunLen;
    for (int i = idx + 1; i < newCount; ++i)
        newKeyEndOffsets[i] = keyEndOffsets[i - 1] + newRunLen;

    setCount(newCount); // must happen first: the new offsets below are by-count
    memcpy(data, newBlockIDs, static_cast<size_t>(newCount) * sizeof(PageID));
    memcpy(data + newCount * sizeof(PageID), newKeyEndOffsets, static_cast<size_t>(newCount) * sizeof(int));
    memcpy(data + newCount * sizeof(PageID) + newCount * sizeof(int), compressed.data(), compressed.size());
    keySize = static_cast<uint16_t>(compressed.size());
    return true;
}

// Fused, atomic update()+insert() -- see InternalNode::updateAndInsert's comment for why: one
// decode/encode/write instead of two, and no window where the update half commits while the
// insert half fails.
template <typename K, typename CompressionCodec>
bool RootNode<K, CompressionCodec>::updateAndInsert(Buffer<K>* buffer, const ChildEntry<K>& updateEntry, const ChildEntry<K>& insertEntry, int idx) {
    const int count = getCount();
    assert(count > 0);
    const auto* oldBlockIDs = reinterpret_cast<const PageID*>(data);
    const auto* oldKeyEndOffsets = reinterpret_cast<const int*>(data + count * sizeof(PageID));
    const auto* keysPtr = reinterpret_cast<const std::byte*>(data + count * sizeof(PageID) + count * sizeof(int));
    const int oldTotal = oldKeyEndOffsets[count - 1];

    // idx is the update target's slot, found during descent (BlockInfo::entryIndex) -- no seek
    // needed to relocate it.
    const int targetIdx = idx;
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
        // See InternalNode::updateAndInsert's identical branch: both runs as one splice.
        K runs[2 * kMaxPages];
        memcpy(runs, updateEntry.keys, static_cast<size_t>(uNewRunLen) * sizeof(K));
        memcpy(runs + uNewRunLen, insertEntry.keys, static_cast<size_t>(iNewRunLen) * sizeof(K));
        const size_t m = static_cast<size_t>(uNewRunLen + iNewRunLen);
        if (static_cast<size_t>(newCount) * kEntryMetaBytes +
                CompressionCodec::spliceSize(keysPtr, keySize, oldTotal, uStart, uEnd, runs, m) > kDataBytes)
            return false; // page left byte-for-byte untouched
        CompressionCodec::splice(keysPtr, keySize, oldTotal, uStart, uEnd, runs, m, compressed);
    } else {
        typename CompressionCodec::IncrementalEncoder enc(compressed);
        enc.resumeFrom(keysPtr, keySize, uStart);
        for (int j = 0; j < uNewRunLen; ++j)
            enc.append(updateEntry.keys[j]);
        for (int j = 0; j < iNewRunLen; ++j)
            enc.append(insertEntry.keys[j]);
        auto& suffix = buffer->getDecompressedKeys();
        CompressionCodec::decodeFrom(keysPtr, keySize, oldTotal, uEnd, suffix);
        for (auto v : suffix)
            enc.append(v);

        if (static_cast<size_t>(newCount) * kEntryMetaBytes + enc.byteSize() > kDataBytes)
            return false; // page left byte-for-byte untouched -- only Buffer scratch was mutated
    }

    PageID newBlockIDs[kMaxCap];
    int newKeyEndOffsets[kMaxCap];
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

    setCount(newCount);
    memcpy(data, newBlockIDs, static_cast<size_t>(newCount) * sizeof(PageID));
    memcpy(data + newCount * sizeof(PageID), newKeyEndOffsets, static_cast<size_t>(newCount) * sizeof(int));
    memcpy(data + newCount * sizeof(PageID) + newCount * sizeof(int), compressed.data(), compressed.size());
    keySize = static_cast<uint16_t>(compressed.size());
    return true;
}

template <typename K, typename CompressionCodec>
bool RootNode<K, CompressionCodec>::buildFromSortedEntries(Buffer<K>* buffer, const ChildEntry<K>* entries, size_t entryCount) {
    // entryCount can be as large as kMaxCap, a SAFE UPPER BOUND that assumes compressed key bytes
    // could be near-zero -- not a guarantee for any particular dataset. So this needs the same
    // hint-then-verify backoff as Leaf/InternalNode's buildPage: flatten the full candidate once,
    // verify the exact encoded size, and only commit to real page bytes once confirmed ALL of
    // entryCount fits. Unlike a multi-page node, there's no sibling page to carry an overflow into
    // here -- if it doesn't all fit, the page is left byte-for-byte untouched and this returns
    // false, letting the caller (bulkLoad) build another internal level first and retry with fewer,
    // larger-fanout entries instead.
    assert(entryCount <= kMaxCap);
    auto& keys = buffer->getDecompressedKeys();
    auto& compressed = buffer->getCompressedKeys();

    keys.resize(entryCount * kMaxPages);
    size_t pos = 0;
    for (size_t i = 0; i < entryCount; ++i) {
        memcpy(keys.data() + pos, entries[i].keys, static_cast<size_t>(entries[i].childPages) * sizeof(K));
        pos += static_cast<size_t>(entries[i].childPages);
    }
    CompressionCodec::encode(keys.data(), pos, compressed);
    if (entryCount * kEntryMetaBytes + compressed.size() > kDataBytes)
        return false; // page left byte-for-byte untouched -- only Buffer scratch was mutated

    auto* blockIDs = reinterpret_cast<PageID*>(data);
    auto* keyEndOffsets = reinterpret_cast<int*>(data + entryCount * sizeof(PageID));
    size_t cum = 0;
    for (size_t i = 0; i < entryCount; ++i) {
        blockIDs[i] = entries[i].blockID;
        cum += static_cast<size_t>(entries[i].childPages);
        keyEndOffsets[i] = static_cast<int>(cum);
    }
    memcpy(data + entryCount * sizeof(PageID) + entryCount * sizeof(int), compressed.data(), compressed.size());
    keySize = static_cast<uint16_t>(compressed.size());
    setCount(static_cast<int>(entryCount));
    return true;
}

template <typename K, typename CompressionCodec>
int RootNode<K, CompressionCodec>::collectData(Buffer<K>* buffer, ChildEntry<K>* out, const ChildEntry<K>& originalEntry, const ChildEntry<K>* newEntry, int targetIdx) const {
    const int count = getCount();
    const auto* blockIDs = reinterpret_cast<const PageID*>(data);
    const auto* keyEndOffsets = reinterpret_cast<const int*>(data + count * sizeof(PageID));
    const auto* keyBytes = reinterpret_cast<const std::byte*>(data + count * sizeof(PageID) + count * sizeof(int));
    const uint32_t keyCount = (count > 0) ? static_cast<uint32_t>(keyEndOffsets[count - 1]) : 0;
    (void)buffer; // no longer needed as decode scratch -- decode() now scatters straight into `out`
    [[maybe_unused]] int result = ChildEntryPageCodec<K, CompressionCodec>::decode(blockIDs, keyEndOffsets, count, keyBytes, keySize, keyCount, out);
    assert(result == 0 && "RootNode::collectData: decode failed on persisted page state");

    // targetIdx is the slot found during descent (BlockInfo::entryIndex) -- no need to re-search
    // for originalEntry's position here.
    const int idx = targetIdx;
    assert(idx >= 0 && idx < count);
    // newEntry == nullptr means "replace in place, no count change" (an update-only overflow
    // escalating to a split, mirroring InternalNode::collectData's identical nullable-newEntry
    // convention); non-null means "insert a new child" (a split's originalEntry+newEntry pair).
    const int shift = newEntry ? 1 : 0;
    if (shift)
        memmove(out + idx + 2, out + idx + 1, static_cast<size_t>(count - idx - 1) * sizeof(ChildEntry<K>));
    out[idx] = originalEntry;
    if (newEntry)
        out[idx + 1] = *newEntry;
    return count + shift;
}

template <typename K, typename CompressionCodec>
void RootNode<K, CompressionCodec>::sanityCheck(Buffer<K>* buffer) const {
    const int count = getCount();
    assert(count > 0);
    ChildEntry<K> entries[kMaxCap];
    const auto* blockIDs = reinterpret_cast<const PageID*>(data);
    const auto* keyEndOffsets = reinterpret_cast<const int*>(data + count * sizeof(PageID));
    const auto* keyBytes = reinterpret_cast<const std::byte*>(data + count * sizeof(PageID) + count * sizeof(int));
    const uint32_t keyCount = static_cast<uint32_t>(keyEndOffsets[count - 1]);
    (void)buffer; // no longer needed as decode scratch -- decode() now scatters straight into `entries`
    [[maybe_unused]] int result = ChildEntryPageCodec<K, CompressionCodec>::decode(blockIDs, keyEndOffsets, count, keyBytes, keySize, keyCount, entries);
    assert(result == 0 && "RootNode::sanityCheck: decode failed on persisted page state");
    for (int i = 0; i < count; ++i) {
        assert(entries[i].blockID != 0);
        assert(entries[i].childPages > 0);
        for (int j = 0; j < entries[i].childPages - 1; ++j)
            assert(entries[i].keys[j] <= entries[i].keys[j + 1]);
        if (i < count - 1)
            assert(entries[i].getMaxKey() <= entries[i + 1].keys[0]);
    }
}

template <typename K, typename CompressionCodec>
void RootNode<K, CompressionCodec>::print(Buffer<K>* buffer, PageID blockID) const {
    const int count = getCount();
    std::cout << "RootNode (" << blockID << "): count=" << count << "\n";
    if (count == 0)
        return;
    ChildEntry<K> entries[kMaxCap];
    const auto* blockIDs = reinterpret_cast<const PageID*>(data);
    const auto* keyEndOffsets = reinterpret_cast<const int*>(data + count * sizeof(PageID));
    const auto* keyBytes = reinterpret_cast<const std::byte*>(data + count * sizeof(PageID) + count * sizeof(int));
    const uint32_t keyCount = static_cast<uint32_t>(keyEndOffsets[count - 1]);
    (void)buffer; // no longer needed as decode scratch -- decode() now scatters straight into `entries`
    [[maybe_unused]] int result = ChildEntryPageCodec<K, CompressionCodec>::decode(blockIDs, keyEndOffsets, count, keyBytes, keySize, keyCount, entries);
    assert(result == 0 && "RootNode::print: decode failed on persisted page state");
    for (int i = 0; i < count; ++i) {
        std::cout << "  Entry " << i << ": blockID=" << entries[i].blockID
                  << ", childPages=" << entries[i].childPages << ", keys=[";
        for (int j = 0; j < entries[i].childPages; ++j) {
            std::cout << entries[i].keys[j];
            if (j < entries[i].childPages - 1) std::cout << ", ";
        }
        std::cout << "]\n";
    }
}

template class RootNode<Key>;
// Whole-class layout check -- see InternalNode's identical comment.
static_assert(sizeof(RootNode<Key>) == kPageSize);

} // namespace PocoTreeCompressed
