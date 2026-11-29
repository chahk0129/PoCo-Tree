#include "index/poco_tree_compressed/leaf_node.h"
#include "index/poco_tree_compressed/internal_node.h"

#include <algorithm>

namespace PocoTreeCompressed {

template <typename K, typename V, typename CompressionCodec>
LeafNode<K, V, CompressionCodec>::LeafNode(int numPages, PageID next)
    : Node(NodeType::LEAF, numPages), next(next), firstPageCount(0), firstPageKeySize(0) {
    for (int i = 0; i < numPages - 1; ++i) {
        restPages[i].type = NodeType::LEAF;
        restPages[i].count = 0;
        restPages[i].keySize = 0;
    }
}

template <typename K, typename V, typename CompressionCodec>
int LeafNode<K, V, CompressionCodec>::getCount() const {
    int total = firstPageCount;
    for (int pageIdx = 1; pageIdx < numPages; ++pageIdx)
        total += getPageCount(pageIdx);
    return total;
}

template <typename K, typename V, typename CompressionCodec>
int LeafNode<K, V, CompressionCodec>::pageCountAt(const char* page, int pageIdx) {
    if (pageIdx == 0)
        return reinterpret_cast<const LeafNode*>(page)->firstPageCount;
    else
        return reinterpret_cast<const Page*>(page)->count;
}

template <typename K, typename V, typename CompressionCodec>
uint32_t LeafNode<K, V, CompressionCodec>::pageKeySizeAt(const char* page, int pageIdx) {
    if (pageIdx == 0)
        return reinterpret_cast<const LeafNode*>(page)->firstPageKeySize;
    else
        return reinterpret_cast<const Page*>(page)->keySize;
}

template <typename K, typename V, typename CompressionCodec>
void LeafNode<K, V, CompressionCodec>::setPageCount(char* page, int pageIdx, int newCount) {
    if (pageIdx == 0)
        reinterpret_cast<LeafNode*>(page)->firstPageCount = static_cast<uint16_t>(newCount);
    else
        reinterpret_cast<Page*>(page)->count = static_cast<uint16_t>(newCount);
}

template <typename K, typename V, typename CompressionCodec>
void LeafNode<K, V, CompressionCodec>::setPageKeySize(char* page, int pageIdx, uint32_t keySize) {
    if (pageIdx == 0)
        reinterpret_cast<LeafNode*>(page)->firstPageKeySize = static_cast<uint16_t>(keySize);
    else
        reinterpret_cast<Page*>(page)->keySize = static_cast<uint16_t>(keySize);
}

template <typename K, typename V, typename CompressionCodec>
V* LeafNode<K, V, CompressionCodec>::pageValuesAt(char* page, int pageIdx) {
    if (pageIdx == 0)
        return reinterpret_cast<V*>(reinterpret_cast<LeafNode*>(page)->firstPageData);
    else
        return reinterpret_cast<V*>(reinterpret_cast<Page*>(page)->data);
}

template <typename K, typename V, typename CompressionCodec>
const V* LeafNode<K, V, CompressionCodec>::pageValuesAt(const char* page, int pageIdx) {
    if (pageIdx == 0)
        return reinterpret_cast<const V*>(reinterpret_cast<const LeafNode*>(page)->firstPageData);
    else
        return reinterpret_cast<const V*>(reinterpret_cast<const Page*>(page)->data);
}

template <typename K, typename V, typename CompressionCodec>
void LeafNode<K, V, CompressionCodec>::decodePageKeysAt(const char* page, int pageIdx, Buffer<K>* buffer) {
    int count = pageCountAt(page, pageIdx);
    uint32_t keySize = pageKeySizeAt(page, pageIdx);
    const std::byte* keysPtr;
    if (pageIdx == 0)
        keysPtr = reinterpret_cast<const std::byte*>(reinterpret_cast<const LeafNode*>(page)->firstPageData + count * sizeof(V));
    else
        keysPtr = reinterpret_cast<const std::byte*>(reinterpret_cast<const Page*>(page)->data + count * sizeof(V));
    // First decode of this page's persisted key state -- fail loudly rather than silently
    // continue with an empty/wrong-sized array (see btree_compressed's analogous fix for the
    // corruption class this guards against).
    [[maybe_unused]] int result = CompressionCodec::decode(keysPtr, keySize, count, buffer->getDecompressedKeys());
    assert(result == 0 && "LeafNode::decodePageKeysAt: decode failed on persisted page state");
}

template <typename K, typename V, typename CompressionCodec>
Compression::SeekResult LeafNode<K, V, CompressionCodec>::seekPageKeyAt(const char* page, int pageIdx, const K& key) {
    int count = pageCountAt(page, pageIdx);
    uint32_t keySize = pageKeySizeAt(page, pageIdx);
    const std::byte* keysPtr;
    if (pageIdx == 0)
        keysPtr = reinterpret_cast<const std::byte*>(reinterpret_cast<const LeafNode*>(page)->firstPageData + count * sizeof(V));
    else
        keysPtr = reinterpret_cast<const std::byte*>(reinterpret_cast<const Page*>(page)->data + count * sizeof(V));
    return CompressionCodec::seek(keysPtr, keySize, count, key);
}

// static function for page-based access. Fully speculative -- see node.h's InsertResult comment
// for why this can't estimate fit ahead of time the way a fixed-capacity page could: the
// candidate is built and encoded entirely in buffer's scratch space first, and real page bytes
// (values, count, keySize, compressed keys) are only touched once the *exact* resulting size is
// confirmed to fit. On NEEDS_BALANCE, page is left byte-for-byte exactly as it was.
template <typename K, typename V, typename CompressionCodec>
InsertResult LeafNode<K, V, CompressionCodec>::insert(char* page, const K& key, const V& value, BlockInfo& info, Buffer<K>* buffer) {
    int pageIdx = info.pageIndex;
    int oldCount = pageCountAt(page, pageIdx);
    uint32_t oldKeySize = pageKeySizeAt(page, pageIdx);
    const std::byte* keysPtr;
    if (pageIdx == 0)
        keysPtr = reinterpret_cast<const std::byte*>(reinterpret_cast<const LeafNode*>(page)->firstPageData + oldCount * sizeof(V));
    else
        keysPtr = reinterpret_cast<const std::byte*>(reinterpret_cast<const Page*>(page)->data + oldCount * sizeof(V));

    if constexpr (CompressionCodec::kRandomAccess) {
        // No encoder state and no scratch: seek in the packed offsets, size the result exactly
        // (O(1)), and only then edit the page in place -- the key region moves up one value
        // (sizeof(V)) while the new key's slot opens inside it, so every untouched key is moved
        // as packed bits, never decoded. Tail appends take the same path.
        Compression::SeekResult r = CompressionCodec::seek(keysPtr, oldKeySize, oldCount, key);
        auto values = pageValuesAt(page, pageIdx);
        if (r.found) {
            values[r.index] = value;
            return InsertResult::UPDATED;
        }
        const int entryIdx = static_cast<int>(r.index);
        const int newCount = oldCount + 1;
        const size_t newKeySize = CompressionCodec::spliceSize(keysPtr, oldKeySize, oldCount, entryIdx, entryIdx, &key, 1);
        if (static_cast<size_t>(newCount) * sizeof(V) + newKeySize > pageDataBudget(pageIdx)) {
            info.entryIndex = entryIdx; // this attempt's already-found position -- see collectData
            return InsertResult::NEEDS_BALANCE; // page still byte-for-byte as it was
        }
        // Keys before values: the values shift below writes into the key region's old first bytes.
        auto keys = reinterpret_cast<std::byte*>(values + oldCount);
        const size_t capacity = pageDataBudget(pageIdx) - static_cast<size_t>(oldCount) * sizeof(V);
        if (CompressionCodec::insertShifted(keys, oldKeySize, oldCount, entryIdx, key, sizeof(V), capacity) == 0) {
            // Base or width changes (a new page minimum, or the range crossing a power of two):
            // every slot is rebased, so build it in scratch once.
            auto& compressed = buffer->getCompressedKeys();
            CompressionCodec::splice(keysPtr, oldKeySize, oldCount, entryIdx, entryIdx, &key, 1, compressed);
            memcpy(keys + sizeof(V), compressed.data(), compressed.size());
        }
        memmove(values + entryIdx + 1, values + entryIdx, (oldCount - entryIdx) * sizeof(V));
        values[entryIdx] = value;
        setPageCount(page, pageIdx, newCount);
        setPageKeySize(page, pageIdx, static_cast<uint32_t>(newKeySize));
        return InsertResult::INSERTED;
    }

    // Locate the key (or confirm it's an update) AND, in the same walk, park this encoder ready
    // to append if it turns out to land at the tail -- see seekOrResume()'s comment for why doing
    // this as seek() then a separate resumeFrom() would just be the same walk paid for twice.
    typename CompressionCodec::IncrementalEncoder enc(buffer->getCompressedKeys());
    Compression::SeekResult r = enc.seekOrResume(keysPtr, oldKeySize, oldCount, key);
    auto values = pageValuesAt(page, pageIdx);
    if (r.found) {
        values[r.index] = value;
        return InsertResult::UPDATED;
    }

    if (static_cast<int>(r.index) == oldCount) {
        enc.append(key);
        const int newCount = oldCount + 1;
        const size_t used = static_cast<size_t>(newCount) * sizeof(V) + enc.byteSize();
        if (used > pageDataBudget(pageIdx)) {
            info.entryIndex = oldCount; // this attempt's already-found position -- see collectData
            return InsertResult::NEEDS_BALANCE; // page still byte-for-byte as it was
        }

        values[oldCount] = value; // pure append -- no shift needed
        char* base = (pageIdx == 0) ? reinterpret_cast<LeafNode*>(page)->firstPageData
                                     : reinterpret_cast<Page*>(page)->data;
        auto newKeysPtr = reinterpret_cast<std::byte*>(base + newCount * sizeof(V));
        memcpy(newKeysPtr, enc.bytes().data(), enc.byteSize());
        setPageCount(page, pageIdx, newCount);
        setPageKeySize(page, pageIdx, static_cast<uint32_t>(enc.byteSize()));
        return InsertResult::INSERTED;
    }

    // Middle insert: resume the prefix's encoder state (a token walk, not a per-element one --
    // seekOrResume() above didn't populate it, since it only fully resumes on reaching the true
    // tail), append the new key, then append the untouched suffix [entryIdx, oldCount) via
    // decodeFrom -- the same position-independent splice InternalNode/RootNode's update/insert use
    // (see their comments), made correct here by the same resumeFrom fix: an arbitrary insertion
    // point can land mid-run just as an entry boundary can there.
    int entryIdx = static_cast<int>(r.index);
    enc.resumeFrom(keysPtr, oldKeySize, entryIdx);
    enc.append(key);
    auto& suffix = buffer->getDecompressedKeys(); // reused scratch -- holds only the suffix here
    CompressionCodec::decodeFrom(keysPtr, oldKeySize, oldCount, entryIdx, suffix);
    for (auto v : suffix)
        enc.append(v);

    int newCount = oldCount + 1;
    size_t used = static_cast<size_t>(newCount) * sizeof(V) + enc.byteSize();
    if (used > pageDataBudget(pageIdx)) {
        info.entryIndex = entryIdx; // this attempt's already-found position -- see collectData
        return InsertResult::NEEDS_BALANCE; // page still byte-for-byte as it was
    }

    // Fits: now, and only now, commit to the real page.
    memmove(values + entryIdx + 1, values + entryIdx, (oldCount - entryIdx) * sizeof(V));
    values[entryIdx] = value;
    char* base = (pageIdx == 0) ? reinterpret_cast<LeafNode*>(page)->firstPageData
                                 : reinterpret_cast<Page*>(page)->data;
    auto keysPtrOut = reinterpret_cast<std::byte*>(base + newCount * sizeof(V));
    memcpy(keysPtrOut, enc.bytes().data(), enc.byteSize());
    setPageCount(page, pageIdx, newCount);
    setPageKeySize(page, pageIdx, static_cast<uint32_t>(enc.byteSize()));
    return InsertResult::INSERTED;
}

template <typename K, typename V, typename CompressionCodec>
bool LeafNode<K, V, CompressionCodec>::search(char* page, const K& key, V& value, BlockInfo& info, Buffer<K>* buffer) {
    int count = pageCountAt(page, info.pageIndex);
    if (count == 0) return false;
    Compression::SeekResult r = seekPageKeyAt(page, info.pageIndex, key);
    if (r.found) {
        value = pageValuesAt(page, info.pageIndex)[r.index];
        return true;
    }
    return false;
}

template <typename K, typename V, typename CompressionCodec>
int LeafNode<K, V, CompressionCodec>::scan(char* page, const K& key, std::vector<V>& values, int numValues, int numPagesLoaded, BlockInfo& info, Buffer<K>* buffer) {
    int countValues = 0;
    bool completed = false;
    for (int i = 0; i < numPagesLoaded; ++i) {
        char* ptr = page + i * kPageSize;
        int pageIndex = info.pageIndex + i;
        int count = pageCountAt(ptr, pageIndex);
        if (count == 0) continue;

        // Only the starting index is needed here -- scan reads out pageValues[idx..], never
        // the keys themselves -- so seek (no decode at all) fully replaces decode+lower_bound.
        Compression::SeekResult r = seekPageKeyAt(ptr, pageIndex, key);
        auto pageValues = pageValuesAt(ptr, pageIndex);

        for (int idx = static_cast<int>(r.index); idx < count; ++idx) {
            values.push_back(pageValues[idx]);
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

template <typename K, typename V, typename CompressionCodec>
int LeafNode<K, V, CompressionCodec>::scanRange(char* page, const K& startKey, const K& endKey, std::vector<V>& values, int numPagesLoaded, BlockInfo& info, bool& reachedEnd, Buffer<K>* buffer) {
    int countValues = 0;
    reachedEnd = false;
    (void)buffer;
    for (int i = 0; i < numPagesLoaded; ++i) {
        char* ptr = page + i * kPageSize;
        int pageIndex = info.pageIndex + i;
        int count = pageCountAt(ptr, pageIndex);
        if (count == 0) continue;

        // Only the starting index matters for i==0 (later loaded pages start fresh past
        // startKey already) -- same convention as scan() above.
        Compression::SeekResult startR = seekPageKeyAt(ptr, pageIndex, startKey);
        Compression::SeekResult endR;
        if constexpr (CompressionCodec::kRandomAccess) {
            // endKey >= startKey, so its position is at or after startR's -- search only there.
            const char* pageBase = (pageIndex == 0) ? reinterpret_cast<const LeafNode*>(ptr)->firstPageData
                                                    : reinterpret_cast<const Page*>(ptr)->data;
            endR = CompressionCodec::seekFrom(reinterpret_cast<const std::byte*>(pageBase + count * sizeof(V)),
                                              pageKeySizeAt(ptr, pageIndex), count, endKey, startR.index);
        } else {
            endR = seekPageKeyAt(ptr, pageIndex, endKey);
        }
        auto pageValues = pageValuesAt(ptr, pageIndex);

        int start = static_cast<int>(startR.index);
        // endR.index is the position of the first value >= endKey WITHIN THIS PAGE, or exactly
        // `count` if endKey exceeds every key on this page (seek()'s own contract) -- that
        // distinction matters here: endR.index == count must NOT be treated the same as finding
        // endKey's own entry at the very last slot, or every page would wrongly look like it
        // contains the range's end. endResolvedHere is false only in the genuine "exceeds this
        // page entirely" case, which must fall through to the next page instead of stopping.
        const bool endResolvedHere = static_cast<int>(endR.index) < count;
        // If that value equals endKey exactly, the (inclusive) range still wants it, so the
        // exclusive stop is one past it.
        int stop = static_cast<int>(endR.index) + (endR.found ? 1 : 0);
        int limit = std::min(stop, count);

        for (int idx = start; idx < limit; ++idx) {
            values.push_back(pageValues[idx]);
            countValues++;
        }
        if (endResolvedHere) {
            reachedEnd = true;
            break;
        }
    }
    return countValues;
}

template <typename K, typename V, typename CompressionCodec>
int LeafNode<K, V, CompressionCodec>::getPageCount(int pageIdx) const {
    if (pageIdx == 0)
        return firstPageCount;
    else
        return restPages[pageIdx - 1].count;
}

template <typename K, typename V, typename CompressionCodec>
void LeafNode<K, V, CompressionCodec>::setPageCount(int pageIdx, int newCount) {
    if (pageIdx == 0)
        firstPageCount = static_cast<uint16_t>(newCount);
    else
        restPages[pageIdx - 1].count = static_cast<uint16_t>(newCount);
}

template <typename K, typename V, typename CompressionCodec>
uint32_t LeafNode<K, V, CompressionCodec>::getPageKeySize(int pageIdx) const {
    if (pageIdx == 0)
        return firstPageKeySize;
    else
        return restPages[pageIdx - 1].keySize;
}

template <typename K, typename V, typename CompressionCodec>
void LeafNode<K, V, CompressionCodec>::setPageKeySize(int pageIdx, uint32_t keySize) {
    if (pageIdx == 0)
        firstPageKeySize = static_cast<uint16_t>(keySize);
    else
        restPages[pageIdx - 1].keySize = static_cast<uint16_t>(keySize);
}

template <typename K, typename V, typename CompressionCodec>
V* LeafNode<K, V, CompressionCodec>::getPageValues(int pageIdx) {
    if (pageIdx == 0)
        return reinterpret_cast<V*>(firstPageData);
    else
        return reinterpret_cast<V*>(restPages[pageIdx - 1].data);
}

template <typename K, typename V, typename CompressionCodec>
const V* LeafNode<K, V, CompressionCodec>::getPageValues(int pageIdx) const {
    if (pageIdx == 0)
        return reinterpret_cast<const V*>(firstPageData);
    else
        return reinterpret_cast<const V*>(restPages[pageIdx - 1].data);
}

template <typename K, typename V, typename CompressionCodec>
std::byte* LeafNode<K, V, CompressionCodec>::getPageKeyBytes(int pageIdx) {
    int count = getPageCount(pageIdx);
    if (pageIdx == 0)
        return reinterpret_cast<std::byte*>(firstPageData + count * sizeof(V));
    else
        return reinterpret_cast<std::byte*>(restPages[pageIdx - 1].data + count * sizeof(V));
}

template <typename K, typename V, typename CompressionCodec>
const std::byte* LeafNode<K, V, CompressionCodec>::getPageKeyBytes(int pageIdx) const {
    int count = getPageCount(pageIdx);
    if (pageIdx == 0)
        return reinterpret_cast<const std::byte*>(firstPageData + count * sizeof(V));
    else
        return reinterpret_cast<const std::byte*>(restPages[pageIdx - 1].data + count * sizeof(V));
}

template <typename K, typename V, typename CompressionCodec>
void LeafNode<K, V, CompressionCodec>::decodePageKeys(Buffer<K>* buffer, int pageIdx) const {
    int count = getPageCount(pageIdx);
    auto keysPtr = getPageKeyBytes(pageIdx);
    [[maybe_unused]] int result = CompressionCodec::decode(keysPtr, getPageKeySize(pageIdx), count, buffer->getDecompressedKeys());
    assert(result == 0 && "LeafNode::decodePageKeys: decode failed on persisted page state");
}

// Not currently called from tree.cpp (which always uses the static, page/BlockInfo-driven insert()
// above) -- kept for API parity with the uncompressed layout. Has no rebalance fallback of its own
// (unlike the static overload, there's no BTree-level caller to hand a NEEDS_BALANCE off to), so a
// caller getting NEEDS_BALANCE back from this overload has no way to actually grow the node -- it
// only means the page was left byte-for-byte untouched, never a partial commit.
template <typename K, typename V, typename CompressionCodec>
InsertResult LeafNode<K, V, CompressionCodec>::insert(Buffer<K>* buffer, const K& key, const V& value) {
    int pageIdx = lowerBoundPage(buffer, key);
    decodePageKeys(buffer, pageIdx);
    auto& keys = buffer->getDecompressedKeys();
    auto& compressed = buffer->getCompressedKeys();
    int oldCount = getPageCount(pageIdx);

    int entryIdx = static_cast<int>(std::lower_bound(keys.begin(), keys.end(), key) - keys.begin());
    if (entryIdx < oldCount && keys[entryIdx] == key) { // update existing key: value-only, always safe
        getPageValues(pageIdx)[entryIdx] = value;
        return InsertResult::UPDATED;
    }

    keys.insert(keys.begin() + entryIdx, key); // buffer's own scratch vector -- page untouched so far
    int newCount = oldCount + 1;
    CompressionCodec::encode(keys.data(), newCount, compressed);
    if (static_cast<size_t>(newCount) * sizeof(V) + compressed.size() > pageDataBudget(pageIdx))
        return InsertResult::NEEDS_BALANCE; // page left byte-for-byte as it was

    auto values = getPageValues(pageIdx);
    memmove(values + entryIdx + 1, values + entryIdx, (oldCount - entryIdx) * sizeof(V));
    values[entryIdx] = value;
    setPageCount(pageIdx, newCount);
    auto keysPtr = getPageKeyBytes(pageIdx); // uses the just-updated count
    memcpy(keysPtr, compressed.data(), compressed.size());
    setPageKeySize(pageIdx, static_cast<uint32_t>(compressed.size()));
    return InsertResult::INSERTED;
}

// static function for page-based access
template <typename K, typename V, typename CompressionCodec>
int LeafNode<K, V, CompressionCodec>::scan(Buffer<K>* buffer, const K& key, int num, std::vector<V>& results) const {
    int pageIdx = lowerBoundPage(buffer, key);
    int count = 0;
    bool first = true;
    while (pageIdx < getNumPages() && count < num) {
        decodePageKeys(buffer, pageIdx);
        auto& keys = buffer->getDecompressedKeys();
        auto values = getPageValues(pageIdx);
        int pageCnt = getPageCount(pageIdx);
        int startIdx = first ? static_cast<int>(std::lower_bound(keys.begin(), keys.end(), key) - keys.begin()) : 0;
        first = false;
        for (int idx = startIdx; idx < pageCnt && count < num; ++idx) {
            if (keys[idx] >= key) {
                results.push_back(values[idx]);
                ++count;
            }
        }
        ++pageIdx;
    }
    return count;
}

template <typename K, typename V, typename CompressionCodec>
int LeafNode<K, V, CompressionCodec>::lowerBoundPage(Buffer<K>* buffer, const K& key) const {
    int left = 0;
    int right = numPages;
    while (left < right) {
        int mid = left + (right - left) / 2;
        if (pageFenceKey(buffer, mid) < key)
            left = mid + 1;
        else
            right = mid;
    }
    if (left >= numPages)
        return numPages - 1;
    return left;
}

template <typename K, typename V, typename CompressionCodec>
int LeafNode<K, V, CompressionCodec>::lowerBoundEntry(Buffer<K>* buffer, const K& key, int pageIdx) const {
    decodePageKeys(buffer, pageIdx);
    auto& keys = buffer->getDecompressedKeys();
    return static_cast<int>(std::lower_bound(keys.begin(), keys.end(), key) - keys.begin());
}

template <typename K, typename V, typename CompressionCodec>
void LeafNode<K, V, CompressionCodec>::collectData(Buffer<K>* buffer, NodeStat& stat, K* keysOut, V* valuesOut, const K& key, const V& value, int targetPageID, int targetEntryIdx) const {
    int count = 0;
    int nPages = getNumPages();
    stat.numPages = nPages;
    for (int pageIdx = 0; pageIdx < nPages; ++pageIdx) {
        int pageCnt = getPageCount(pageIdx);
        auto values = getPageValues(pageIdx);
        decodePageKeys(buffer, pageIdx);
        auto& keys = buffer->getDecompressedKeys();

        if (pageIdx == targetPageID) {
            // Splice the new (key, value) into this page's decoded run. There is no fixed
            // per-page capacity to overflow-check here (fitting the result is entirely
            // buildFromSortedEntries's job, driven by real byte sizes), but overFlowPage still
            // records which page is receiving the insert -- BALANCE_ADAPTIVE's hotspot.
            stat.overFlowPage = targetPageID;
            // targetEntryIdx is the slot the failed speculative insert() attempt already found --
            // no need to re-search this page's just-decoded keys for it.
            int entryIdx = targetEntryIdx;
            memcpy(keysOut + count, keys.data(), entryIdx * sizeof(K));
            memcpy(valuesOut + count, values, entryIdx * sizeof(V));
            keysOut[count + entryIdx] = key;
            valuesOut[count + entryIdx] = value;
            memcpy(keysOut + count + entryIdx + 1, keys.data() + entryIdx, (pageCnt - entryIdx) * sizeof(K));
            memcpy(valuesOut + count + entryIdx + 1, values + entryIdx, (pageCnt - entryIdx) * sizeof(V));
            ++pageCnt;
        } else {
            memcpy(keysOut + count, keys.data(), pageCnt * sizeof(K));
            memcpy(valuesOut + count, values, pageCnt * sizeof(V));
        }
        count += pageCnt;
        stat.page[pageIdx] = pageCnt;
    }
    stat.totalEntries = count;
}

template <typename K, typename V, typename CompressionCodec>
int LeafNode<K, V, CompressionCodec>::collectData(Buffer<K>* buffer, K* keysOut, V* valuesOut) const {
    int count = 0;
    int nPages = getNumPages();
    for (int pageIdx = 0; pageIdx < nPages; ++pageIdx) {
        int pageCnt = getPageCount(pageIdx);
        decodePageKeys(buffer, pageIdx);
        auto& keys = buffer->getDecompressedKeys();
        auto values = getPageValues(pageIdx);
        memcpy(keysOut + count, keys.data(), pageCnt * sizeof(K));
        memcpy(valuesOut + count, values, pageCnt * sizeof(V));
        count += pageCnt;
    }
    return count;
}

// for grow/redistribute/split: pack `sortedKeys/sortedValues[0..stat.totalEntries)` across this
// node's pages, following stat.page[] as a per-page entry-count HINT. adjustPageStats (tree.cpp)
// computes that hint using kFirstPageMaxCap/kPageMaxCap as its ceiling, not the nominal
// kFirstPageCap/kPageCap -- that's what makes it valid to trust as a starting point here: it's
// guaranteed to be able to sum to stat.totalEntries regardless of compression ratio
// (count*sizeof(V) <= budget always holds), and bounding the ceiling per-page (rather than letting
// a page's target scale with the total remaining entry count) keeps the search range page-sized.
// It also carries the FAIR vs INVERSE_UTILIZATION balance policy's intended shape through from
// adjustPageStats, which a policy-agnostic "just take everything remaining" target would lose.
// The hint is still not trusted blindly, though: each page's hinted count is encoded once and only
// backed off (one entry at a time, carrying the leftover onto the next page) if it doesn't
// actually fit the page's real byte budget -- this keeps the common case O(entries) rather than
// the O(entries^2) mistake found during the btree_compressed review.
// Encodes up to `accepted` keys/values onto pageIdx, backing `accepted` off one entry at a time
// until the exact encoded size fits the page's byte budget, then commits. Only Buffer scratch is
// touched during the search; the page itself is written once, after `accepted` settles. Shared by
// the NodeStat-driven overload below and by bulkLoad's greedy, page-at-a-time block construction
// (tree.cpp), which calls this directly instead of through a pre-planned page-count list.
template <typename K, typename V, typename CompressionCodec>
int LeafNode<K, V, CompressionCodec>::buildPage(Buffer<K>* buffer, int pageIdx, const K* sortedKeys, const V* sortedValues, int accepted, K* fenceKeyOut) {
    const size_t budget = pageDataBudget(pageIdx);

    // Incremental forward walk: append candidates one at a time and stop the instant the byte
    // budget would be exceeded. Each append is O(1) amortized (see compression.h's
    // IncrementalRLEEncoder's comment), so this is O(accepted) total, vs. O(accepted*log(accepted))
    // for a binary search that re-encodes a growing prefix at every probe. Backed by buffer's reusable compressed-key scratch
    // vector, not a fresh allocation, to avoid a malloc/free per call (this runs once per page
    // build, not once per insert, but the same principle applies).
    if constexpr (CompressionCodec::kRandomAccess) {
        // The forward walk's appends are not O(1) here: FOR repacks the whole run every time its
        // range crosses a power of two (40% of bulk-load time when profiled). Its size is an O(1)
        // function of (first, last, n) instead, and monotone in n, so binary-search the largest
        // count that fits -- the same count the walk would stop at -- and encode once.
        int lo = 1, hi = accepted, fitted = 0;
        while (lo <= hi) {
            const int mid = lo + (hi - lo) / 2;
            const size_t used = static_cast<size_t>(mid) * sizeof(V) + CompressionCodec::sizeFor(sortedKeys[0], sortedKeys[mid - 1], mid);
            if (used > budget * kLoadFactor) hi = mid - 1; else { fitted = mid; lo = mid + 1; }
        }
        assert(fitted > 0 && "a single entry must always fit in a page's byte budget");
        accepted = fitted;
        auto& compressed = buffer->getCompressedKeys();
        CompressionCodec::encode(sortedKeys, accepted, compressed);
        setPageCount(pageIdx, accepted); // first: the key region starts after `accepted` values
        memcpy(getPageKeyBytes(pageIdx), compressed.data(), compressed.size());
        setPageKeySize(pageIdx, static_cast<uint32_t>(compressed.size()));
    } else {
        typename CompressionCodec::IncrementalEncoder enc(buffer->getCompressedKeys());
        int fitted = 0;
        for (int i = 0; i < accepted; ++i) {
            enc.append(sortedKeys[i]);
            const size_t used = static_cast<size_t>(fitted + 1) * sizeof(V) + enc.byteSize();
            if (used > budget * kLoadFactor) {
                enc.undoLast();
                break;
            }
            ++fitted;
        }
        assert(fitted > 0 && "a single entry must always fit in a page's byte budget");
        accepted = fitted;
        setPageCount(pageIdx, accepted);
        memcpy(getPageKeyBytes(pageIdx), enc.bytes().data(), enc.byteSize());
        setPageKeySize(pageIdx, static_cast<uint32_t>(enc.byteSize()));
    }

    auto values = getPageValues(pageIdx);
    memcpy(values, sortedValues, accepted * sizeof(V));

    if (fenceKeyOut)
        *fenceKeyOut = sortedKeys[accepted - 1];
    return accepted;
}

// Redistribute in place: `this` already holds the current on-disk content of every page (it was
// read from disk before the caller decided to redistribute), so a page whose position in the
// sorted sequence didn't move AND whose count didn't change needs no work at all -- same
// "unchanged" test poco_tree's uncompressed redistributeInPlace uses. Unlike that uncompressed
// version, a changed page's rebuild can't just memcpy -- it has to go through buildPage's real
// encode-and-verify, which can back off if this data's compression ratio doesn't cooperate; on
// that (expected to be rare) case, bail out to the caller rather than trying to recover in place.
// Exception: oldStat.page[] already includes the pending insert's +1 at oldStat.overFlowPage (see
// collectData), so that one page's *physical* count is one less than oldStat reports.
template <typename K, typename V, typename CompressionCodec>
bool LeafNode<K, V, CompressionCodec>::redistributeInPlace(Buffer<K>* buffer, const K* keys, const V* values, ChildEntry<K>& parentEntry,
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
        // keys/values[] already contain the pending insert, so every page after targetPageIdx is
        // shifted by +1 relative to the physical on-disk sequence (oldPos tracks physical
        // position; newPos tracks position in keys/values[]).
        int shift = (pageIdx > targetPageIdx) ? 1 : 0;
        bool sameStart = (oldPos + shift == newPos);
        bool unchanged = sameStart && (oldCnt == newCnt) && !isTarget;

        if (unchanged) {
            // keys[] is the post-insert array: a page after the target sits +shift further in.
            parentEntry.keys[pageIdx] = keys[oldPos + oldCnt - 1 + shift];
        } else {
            if (firstChangedPage == -1) firstChangedPage = pageIdx;
            lastChangedPage = pageIdx;
            K fenceKey;
            int accepted = buildPage(buffer, pageIdx, keys + newPos, values + newPos, newCnt, &fenceKey);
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

template <typename K, typename V, typename CompressionCodec>
void LeafNode<K, V, CompressionCodec>::getByteUsage(size_t& used, size_t& budget) const {
    used = 0; budget = 0;
    const int nPages = getNumPages();
    for (int pageIdx = 0; pageIdx < nPages; ++pageIdx) {
        used += static_cast<size_t>(getPageCount(pageIdx)) * sizeof(V) + getPageKeySize(pageIdx);
        budget += pageDataBudget(pageIdx);
    }
}

template <typename K, typename V, typename CompressionCodec>
double LeafNode<K, V, CompressionCodec>::currentLoadFactor() const {
    size_t used, budget;
    getByteUsage(used, budget);
    return budget > 0 ? static_cast<double>(used) / budget : 0.0;
}

// Rebalance path (grow/redistribute/split): the hint from adjustPageStats carries the
// FAIR-vs-INVERSE_UTILIZATION policy's intended per-page shape through, so it's used as the
// starting point rather than a policy-agnostic "just take everything remaining" target -- but it's
// still not trusted blindly: buildPage backs it off (one entry at a time, carrying the leftover
// onto the next page) if it doesn't actually fit.
//
// Forward carry alone isn't sufficient: kFirstPageMaxCap/kPageMaxCap bound how many entries could
// fit assuming near-zero compressed-key bytes, not how many WILL fit for any particular subrange --
// so it's possible for the LAST page to back off with nowhere further to carry into, silently
// dropping the tail of the array (always the largest keys, since that's what a page's own backoff
// drops). If that happens, a backward top-off pass recovers it: walk backward from the page that
// came up short, and try giving an earlier "donor" page all of the shortfall at once (one verify
// call, not one entry at a time). If the donor can absorb it, the pages AFTER the donor are
// re-run with the standard forward-hint-with-carry logic (starting fresh from the donor's new,
// larger boundary) rather than assumed to still fit at their old counts -- a shifted window can
// compress differently, so that suffix needs the same real verify-and-carry treatment the initial
// pass used, not a blind re-check. If that suffix redo itself comes up short again (a second page
// hitting an anomalous compression ratio), the search just continues further back with the new
// shortfall, same as the first attempt.
//
// If recovery still can't place everything even having widened all the way back to page 0, this
// data's aggregate real compression ratio genuinely doesn't fit within numPages pages -- returns
// false rather than asserting, so the caller can fall back to a strategy with more aggregate
// capacity (e.g. a full split instead of a modest grow) instead of losing entries.
template <typename K, typename V, typename CompressionCodec>
bool LeafNode<K, V, CompressionCodec>::buildFromSortedEntries(Buffer<K>* buffer, const K* sortedKeys, const V* sortedValues, ChildEntry<K>& parentEntry, const NodeStat& stat) {
    int pageStart[kMaxPages];
    int pageAccepted[kMaxPages];
    int entryIdx = 0;
    int carry = 0;
    int pagesUsed = 0;
    for (int pageIdx = 0; pageIdx < numPages; ++pageIdx) {
        // Fewer entries than pages allocated (this callable is sometimes handed a pessimistically
        // large numPages, e.g. a full-split fallback's kMaxPages, for a dataset that doesn't
        // actually need that many) -- stop here rather than asking buildPage to build an empty
        // trailing page (which it isn't built to do; every real page holds >=1 entry). numPages
        // is shrunk to however many pages actually got used, mirroring bulkLoad's own
        // pessimistic-then-reduce pattern.
        const int remaining = stat.totalEntries - entryIdx;
        if (remaining <= 0)
            break;
        if (pageIdx > 0)
            restPages[pageIdx - 1].type = NodeType::LEAF;

        const int target = std::min(stat.page[pageIdx] + carry, remaining);
        const int accepted = buildPage(buffer, pageIdx, sortedKeys + entryIdx, sortedValues + entryIdx, target, &parentEntry.keys[pageIdx]);
        pageStart[pageIdx] = entryIdx;
        pageAccepted[pageIdx] = accepted;
        entryIdx += accepted;
        carry = target - accepted;
        pagesUsed = pageIdx + 1;
    }

    // Recovery: re-run the SAME formula the main pass above uses (min(hint + carry, remaining))
    // as one continuous sweep over [recoveryStart, numPages), just seeded with the discovered
    // shortfall as the STARTING carry instead of 0. That formula already naturally shrinks a
    // later page's target once `remaining` drops below its static hint -- which is exactly what
    // happens once an earlier page in the sweep has taken more than its original share -- so
    // whichever page originally came up short gets asked for less this time, not the same amount
    // again. Crucially this is ONE sweep, not a per-page restart: if the first page in the range
    // can only absorb part of the seeded carry, the remainder flows forward via the same `carry`
    // variable to the next page, same as the main pass's own carry semantics -- an earlier,
    // buggy version recomputed each candidate "donor" independently with carry reset to 0,
    // which silently discarded whatever extra an earlier page in the range had already agreed to
    // take, undoing progress instead of accumulating it.
    //
    // (A different earlier attempt used ceil(remaining/slotsLeft) instead of hint+carry here:
    // that distributes evenly across every page in the range and never anticipates that the
    // constrained page needs LESS, so it kept re-deriving the same doomed target no matter how
    // far back the search widened.)
    //
    // If, after seeding the full shortfall this way, a residual remains (the shifted window that
    // page ends up with can compress differently than its original one), the search widens one
    // more page back and retries with the shortfall seeded from there instead.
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
            const int accepted = buildPage(buffer, p, sortedKeys + idx, sortedValues + idx, target, &parentEntry.keys[p]);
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
            break; // widening further back made no improvement -- the shortfall is intrinsic to
                    // the tail entries, not fixable by moving the window's start earlier
                    // (confirmed empirically); bail out now instead of exhausting every
                    // remaining widen attempt for a cost that can't succeed, turning this recovery
                    // path's worst case from O(numPages^2) buildPage calls down to O(numPages).
    }
    if (shortfall != 0)
        return false;

    setNumPages(pagesUsed);
    parentEntry.childPages = pagesUsed;
    return true;
}

template <typename K, typename V, typename CompressionCodec>
int LeafNode<K, V, CompressionCodec>::buildGreedy(Buffer<K>* buffer, const K* sortedKeys, const V* sortedValues, int totalCandidates, ChildEntry<K>& parentEntry) {
    int entryIdx = 0;
    int pagesUsed = 0;
    for (int pageIdx = 0; pageIdx < static_cast<int>(numPages) && entryIdx < totalCandidates; ++pageIdx) {
        if (pageIdx > 0)
            restPages[pageIdx - 1].type = NodeType::LEAF;
        const int remaining = totalCandidates - entryIdx;
        const int accepted = buildPage(buffer, pageIdx, sortedKeys + entryIdx, sortedValues + entryIdx, remaining, &parentEntry.keys[pageIdx]);
        assert(accepted > 0 && "buildPage must always place at least one entry -- a single entry always fits a page's byte budget");
        entryIdx += accepted;
        pagesUsed = pageIdx + 1;
    }
    setNumPages(pagesUsed);
    parentEntry.childPages = pagesUsed;
    return entryIdx;
}

template <typename K, typename V, typename CompressionCodec>
K LeafNode<K, V, CompressionCodec>::getPageMaxKey(Buffer<K>* buffer, int pageIdx) const {
    (void)buffer;
    const int count = getPageCount(pageIdx);
    const std::byte* keysPtr = getPageKeyBytes(pageIdx);
    return CompressionCodec::last(keysPtr, getPageKeySize(pageIdx), count);
}

template <typename K, typename V, typename CompressionCodec>
K LeafNode<K, V, CompressionCodec>::minKey(Buffer<K>* buffer) const {
    (void)buffer;
    return CompressionCodec::first(getPageKeyBytes(0), getPageKeySize(0));
}

template <typename K, typename V, typename CompressionCodec>
int LeafNode<K, V, CompressionCodec>::getPageFenceKeys(Buffer<K>* buffer, K* keysOut) const {
    int nPages = getNumPages();
    for (int pageIdx = 0; pageIdx < nPages; ++pageIdx)
        keysOut[pageIdx] = pageFenceKey(buffer, pageIdx);
    return nPages;
}

template <typename K, typename V, typename CompressionCodec>
void LeafNode<K, V, CompressionCodec>::sanityCheck(Buffer<K>* buffer) const {
    int nPages = getNumPages();
    K prevPageMaxKey{};
    bool havePrev = false;
    for (int pageIdx = 0; pageIdx < nPages; ++pageIdx) {
        decodePageKeys(buffer, pageIdx);
        auto& keys = buffer->getDecompressedKeys();
        int pageCnt = getPageCount(pageIdx);
        for (int i = 0; i + 1 < pageCnt; ++i)
            assert(keys[i] < keys[i + 1]);
        if (havePrev)
            assert(prevPageMaxKey < keys[0]);
        prevPageMaxKey = keys[pageCnt - 1];
        havePrev = true;
    }
}

template <typename K, typename V, typename CompressionCodec>
void LeafNode<K, V, CompressionCodec>::print(Buffer<K>* buffer, PageID blockID) const {
    int nPages = getNumPages();
    std::cout << "LeafNode (" << blockID << "): numPages=" << nPages << ", next=" << next << "\n";
    for (int pageIdx = 0; pageIdx < nPages; ++pageIdx) {
        decodePageKeys(buffer, pageIdx);
        auto& keys = buffer->getDecompressedKeys();
        int pageCnt = getPageCount(pageIdx);
        std::cout << "  Page " << pageIdx << ": count=" << pageCnt << ", keys=[";
        for (int i = 0; i < pageCnt; ++i) {
            std::cout << keys[i];
            if (i < pageCnt - 1)
                std::cout << ", ";
        }
        std::cout << "]\n";
    }
}

template class LeafNode<Key, Value>;
// Whole-class layout check -- see InternalNode's identical comment.
static_assert(sizeof(LeafNode<Key, Value>) == kBlockSize);
} // namespace PocoTreeCompressed
