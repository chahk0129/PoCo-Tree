#include "index/fiting_tree/tree.h"
#include "index/fiting_tree/segment.h"
#include "system/buffer_pool.h"
#include <algorithm>
#include <cstring>
#include <iostream>
#include <vector>

namespace FITingTree {

static_assert(kPageSize % sizeof(Item<Key, Value>) == 0, "Item<K,V> should divide kPageSize evenly");

template <typename K, typename V>
Tree<K, V>::Tree(std::string indexFile, bool truncate)
    : nav(indexFile + ".nav", truncate), sm(indexFile + ".data", truncate), pageTable() {}

// ---------------------------------------------------------------------------------------------
// Chunked page I/O -- identical in shape to index/pgm/tree.cpp's readItems/writeItems (see that
// file's comments); duplicated rather than shared because it operates on this file's own
// SegmentStore<K,V> rather than PGM's LevelMeta<K>, and the two modules' storage units are
// different enough (a segment's data vs. a whole LSM level) that a shared helper would need an
// awkward abstraction over "thing with a .chunks vector" for no real benefit at this scale.
// ---------------------------------------------------------------------------------------------

template <typename K, typename V>
void Tree<K, V>::readItems(const SegmentStore<K, V>& store, int64_t start, int64_t count, Item<K, V>* out) {
    if (count <= 0)
        return;
    constexpr int64_t itemsPerChunk = static_cast<int64_t>(kItemsPerChunk<K, V>);
    int64_t remaining = count, pos = start;
    Item<K, V>* dst = out;
    while (remaining > 0) {
        int64_t chunkIdx = pos / itemsPerChunk;
        int64_t offsetInChunk = pos % itemsPerChunk;
        int64_t take = std::min(remaining, itemsPerChunk - offsetInChunk);

        size_t itemSize = sizeof(Item<K, V>);
        size_t byteOffset = static_cast<size_t>(offsetInChunk) * itemSize;
        size_t byteEnd = static_cast<size_t>(offsetInChunk + take) * itemSize;
        size_t pageStart = byteOffset / kPageSize;
        size_t numPages = (byteEnd - 1) / kPageSize - pageStart + 1;

        std::vector<char> buf(numPages * kPageSize);
        read(buf.data(), store.chunks[chunkIdx], static_cast<int>(pageStart), numPages * kPageSize);
        size_t innerOffset = byteOffset - pageStart * kPageSize;
        std::memcpy(dst, buf.data() + innerOffset, static_cast<size_t>(take) * itemSize);

        dst += take;
        pos += take;
        remaining -= take;
    }
}

template <typename K, typename V>
void Tree<K, V>::writeItems(const SegmentStore<K, V>& store, int64_t start, int64_t count, const Item<K, V>* in) {
    if (count <= 0)
        return;
    constexpr int64_t itemsPerChunk = static_cast<int64_t>(kItemsPerChunk<K, V>);
    int64_t remaining = count, pos = start;
    const Item<K, V>* src = in;
    while (remaining > 0) {
        int64_t chunkIdx = pos / itemsPerChunk;
        int64_t offsetInChunk = pos % itemsPerChunk;
        int64_t take = std::min(remaining, itemsPerChunk - offsetInChunk);

        size_t itemSize = sizeof(Item<K, V>);
        size_t byteOffset = static_cast<size_t>(offsetInChunk) * itemSize;
        size_t byteEnd = static_cast<size_t>(offsetInChunk + take) * itemSize;
        size_t pageStart = byteOffset / kPageSize;
        size_t numPages = (byteEnd - 1) / kPageSize - pageStart + 1;

        std::vector<char> buf(numPages * kPageSize);
        read(buf.data(), store.chunks[chunkIdx], static_cast<int>(pageStart), numPages * kPageSize);
        size_t innerOffset = byteOffset - pageStart * kPageSize;
        std::memcpy(buf.data() + innerOffset, src, static_cast<size_t>(take) * itemSize);
        write(buf.data(), store.chunks[chunkIdx], static_cast<int>(pageStart), numPages * kPageSize);

        src += take;
        pos += take;
        remaining -= take;
    }
}

// ---------------------------------------------------------------------------------------------
// Segment construction / teardown
// ---------------------------------------------------------------------------------------------

template <typename K, typename V>
void Tree<K, V>::buildSegmentStore(const Segment<K>& seg, const K* keys, const V* values,
                                     std::vector<std::pair<K, SegmentPointer>>& navEntries) {
    SegmentStore<K, V> store;
    store.itemCount = seg.count();
    store.bufferCount = 0;
    store.live = true;
    store.key = seg.key;
    store.slope = seg.slope;
    store.intercept = seg.intercept;

    int64_t capacity = store.capacity(); // real items + reserved local-insert buffer
    constexpr int64_t itemsPerChunk = static_cast<int64_t>(kItemsPerChunk<K, V>);
    int64_t numChunks = (capacity + itemsPerChunk - 1) / itemsPerChunk;
    store.chunks.resize(static_cast<size_t>(numChunks));
    for (int64_t c = 0; c < numChunks; c++) {
        int64_t chunkStart = c * itemsPerChunk;
        int64_t chunkCapacity = std::min(itemsPerChunk, capacity - chunkStart);
        int chunkPages = static_cast<int>((chunkCapacity * sizeof(Item<K, V>) + kPageSize - 1) / kPageSize);
        PageID id = alloc(static_cast<size_t>(chunkPages) * kPageSize);
        store.chunks[c] = id;
        store.dataPageCount += chunkPages;
    }

    // Write only the real [0, itemCount) items now -- the reserved buffer region past itemCount
    // is left uninitialized (never read until bufferCount > 0 makes some of it valid, which
    // insertIntoSegment maintains).
    if (store.itemCount > 0) {
        std::vector<Item<K, V>> items(static_cast<size_t>(store.itemCount));
        for (int32_t i = 0; i < store.itemCount; i++) {
            items[i].key = keys[i];
            items[i].value = values[i];
        }
        writeItems(store, 0, store.itemCount, items.data());
    }

    SegmentPointer ptr;
    ptr.key = seg.key;
    ptr.slope = seg.slope;
    ptr.intercept = seg.intercept;
    ptr.blockID = static_cast<PageID>(segments.size());
    ptr.itemCount = store.itemCount;
    navEntries.emplace_back(seg.key, ptr);

    segments.push_back(std::move(store));
}

template <typename K, typename V>
void Tree<K, V>::freeSegment(SegmentStore<K, V>& store) {
    for (PageID id : store.chunks) {
        free(getOffset(id));
        pageTable.unset(id);
    }
    store.chunks.clear();
    store.itemCount = 0;
    store.bufferCount = 0;
    store.dataPageCount = 0;
    store.live = false;
}

// ---------------------------------------------------------------------------------------------
// bulkLoad
// ---------------------------------------------------------------------------------------------

template <typename K, typename V>
void Tree<K, V>::bulkLoad(std::vector<std::pair<K, V>>& data) {
    segments.clear();
    if (data.empty())
        return;

    std::vector<K> keys(data.size());
    std::vector<V> values(data.size());
    for (size_t i = 0; i < data.size(); i++) {
        keys[i] = data[i].first;
        values[i] = data[i].second;
    }

    auto segs = buildSegments<K>(keys.begin(), keys.end(), kEpsilon);
    std::vector<std::pair<K, SegmentPointer>> navEntries;
    navEntries.reserve(segs.size());
    segments.reserve(segs.size());
    for (auto& seg : segs)
        buildSegmentStore(seg, keys.data() + seg.start, values.data() + seg.start, navEntries);

    nav.bulkLoad(navEntries);
}

// ---------------------------------------------------------------------------------------------
// find / scan
// ---------------------------------------------------------------------------------------------

template <typename K, typename V>
int32_t Tree<K, V>::lowerBoundInStore(const SegmentStore<K, V>& store, const K& key, int32_t lo, int32_t hi,
                                        bool* exactMatch, V* valueOut) {
    lo = std::max<int32_t>(lo, 0);
    hi = std::min<int32_t>(hi, store.itemCount); // real items only (the insert buffer is read separately)
    if (exactMatch)
        *exactMatch = false;
    if (lo >= hi)
        return hi;

    std::vector<Item<K, V>> window(static_cast<size_t>(hi - lo));
    readItems(store, lo, hi - lo, window.data());

    int32_t left = 0, right = static_cast<int32_t>(window.size());
    while (left < right) {
        int32_t mid = left + (right - left) / 2;
        if (window[mid].key < key)
            left = mid + 1;
        else
            right = mid;
    }
    if (left < static_cast<int32_t>(window.size()) && window[left].key == key) {
        if (exactMatch)
            *exactMatch = true;
        if (valueOut)
            *valueOut = window[left].value;
    }
    return lo + left;
}

template <typename K, typename V>
void Tree<K, V>::readBuffer(const SegmentStore<K, V>& store, std::vector<Item<K, V>>& out) {
    out.resize(static_cast<size_t>(store.bufferCount));
    if (store.bufferCount > 0)
        readItems(store, store.itemCount, store.bufferCount, out.data());
}

template <typename K, typename V>
bool Tree<K, V>::find(const K& key, V& value) {
    SegmentPointer ptr;
    if (!nav.findFloor(key, ptr))
        return false; // key is smaller than every segment's first key
    auto& store = segments[ptr.blockID];
    if (!store.live)
        return false;

    if (store.itemCount > 0) {
        int64_t pos = static_cast<int64_t>(ptr.slope * (key - ptr.key)) + ptr.intercept;
        int32_t lo = static_cast<int32_t>(std::max<int64_t>(pos - static_cast<int64_t>(kEpsilon), 0));
        int32_t hi = static_cast<int32_t>(std::min<int64_t>(pos + static_cast<int64_t>(kEpsilon) + 2, store.itemCount));
        bool exact = false;
        lowerBoundInStoreCached(store, key, lo, hi, &exact, &value);
        if (exact)
            return true;
    }

    if (store.bufferCount > 0) {
        std::vector<Item<K, V>> buf;
        readBufferCached(store, buf);
        int32_t left = 0, right = static_cast<int32_t>(buf.size());
        while (left < right) {
            int32_t mid = left + (right - left) / 2;
            if (buf[mid].key < key)
                left = mid + 1;
            else
                right = mid;
        }
        if (left < static_cast<int32_t>(buf.size()) && buf[left].key == key) {
            value = buf[left].value;
            return true;
        }
    }
    return false;
}

template <typename K, typename V>
int32_t Tree<K, V>::gatherFromSegment(const SegmentStore<K, V>& store, const K& key, bool useEpsilonWindow,
                                        int32_t want, std::vector<V>& results) {
    if (!store.live || want <= 0)
        return 0;

    int32_t lo = 0, hi = store.itemCount;
    if (useEpsilonWindow && store.itemCount > 0) {
        int64_t pos = static_cast<int64_t>(store.slope * (key - store.key)) + store.intercept;
        lo = static_cast<int32_t>(std::max<int64_t>(pos - static_cast<int64_t>(kEpsilon), 0));
        hi = static_cast<int32_t>(std::min<int64_t>(pos + static_cast<int64_t>(kEpsilon) + 2, store.itemCount));
    }
    int32_t realStart = store.itemCount > 0 ? lowerBoundInStoreCached(store, key, lo, hi, nullptr, nullptr) : 0;
    int32_t realTake = std::max<int32_t>(0, std::min<int32_t>(want, store.itemCount - realStart));
    std::vector<Item<K, V>> realItems(static_cast<size_t>(realTake));
    if (realTake > 0)
        readItemsCached(store, realStart, realTake, realItems.data());

    std::vector<Item<K, V>> buf;
    readBufferCached(store, buf);
    int32_t bufStart = 0;
    {
        int32_t left = 0, right = static_cast<int32_t>(buf.size());
        while (left < right) {
            int32_t mid = left + (right - left) / 2;
            if (buf[mid].key < key)
                left = mid + 1;
            else
                right = mid;
        }
        bufStart = left;
    }

    int32_t produced = 0;
    size_t ri = 0, bi = static_cast<size_t>(bufStart);
    while (produced < want && (ri < realItems.size() || bi < buf.size())) {
        if (ri >= realItems.size()) {
            results.push_back(buf[bi].value);
            bi++;
        } else if (bi >= buf.size()) {
            results.push_back(realItems[ri].value);
            ri++;
        } else if (realItems[ri].key <= buf[bi].key) {
            results.push_back(realItems[ri].value);
            ri++;
        } else {
            results.push_back(buf[bi].value);
            bi++;
        }
        produced++;
    }
    return produced;
}

template <typename K, typename V>
int Tree<K, V>::scan(const K& key, int num, std::vector<V>& results) {
    results.clear();
    if (num <= 0)
        return 0;

    SegmentPointer ptr;
    bool haveSegment = nav.findFloor(key, ptr);
    if (!haveSegment) {
        // key is before the very first segment -- start from the first segment that exists at
        // all instead (nav.scan finds the first key >= target, i.e. the very first segment).
        std::vector<SegmentPointer> first;
        if (nav.scan(key, 1, first) == 0)
            return 0; // tree is empty
        ptr = first[0];
    }

    // Only the FIRST segment's real-items search should be narrowed around the epsilon-
    // predicted position for `key` -- every subsequent segment is visited purely to keep
    // enumerating output past where the previous one ran out (see gatherFromSegment's comment
    // in tree.h for why plain lower_bound is still correct there without narrowing).
    bool isFirstSegment = true;
    while (static_cast<int>(results.size()) < num) {
        auto& store = segments[ptr.blockID];
        gatherFromSegment(store, key, isFirstSegment, num - static_cast<int32_t>(results.size()), results);
        isFirstSegment = false;
        if (static_cast<int>(results.size()) >= num)
            break;

        std::vector<SegmentPointer> next;
        if (nav.scan(ptr.key, 2, next) < 2)
            break; // no more segments
        ptr = next[1];
    }
    return static_cast<int>(results.size());
}

template <typename K, typename V>
bool Tree<K, V>::insertIntoSegment(int32_t segIdx, const K& key, const V& value, const NavCursor& navCursor) {
    // 1. Exact match among real items (epsilon window) -- update in place.
    {
        auto& store = segments[segIdx];
        if (store.itemCount > 0) {
            int64_t pos = static_cast<int64_t>(store.slope * (key - store.key)) + store.intercept;
            int32_t lo = static_cast<int32_t>(std::max<int64_t>(pos - static_cast<int64_t>(kEpsilon), 0));
            int32_t hi =
                static_cast<int32_t>(std::min<int64_t>(pos + static_cast<int64_t>(kEpsilon) + 2, store.itemCount));
            bool exact = false;
            V unused;
            int32_t realPos = lowerBoundInStore(store, key, lo, hi, &exact, &unused);
            if (exact) {
                Item<K, V> item{key, value};
                writeItems(store, realPos, 1, &item);
                return true;
            }
        }
    }

    // 2. Exact match in the local-insert buffer -- update in place.
    std::vector<Item<K, V>> buf;
    readBuffer(segments[segIdx], buf);
    int32_t bufPos = 0;
    for (; bufPos < static_cast<int32_t>(buf.size()); bufPos++) {
        if (buf[bufPos].key == key) {
            buf[bufPos].value = value;
            writeItems(segments[segIdx], segments[segIdx].itemCount + bufPos, 1, &buf[bufPos]);
            return true;
        }
        if (buf[bufPos].key > key)
            break;
    }

    // 3. Genuinely new key -- positional insert into the buffer if there's still room.
    if (segments[segIdx].bufferCount < kSegmentBufferCapacity) {
        buf.insert(buf.begin() + bufPos, Item<K, V>{key, value});
        auto& store = segments[segIdx];
        int32_t writeCount = static_cast<int32_t>(buf.size()) - bufPos;
        writeItems(store, store.itemCount + bufPos, writeCount, buf.data() + bufPos);
        store.bufferCount++;
        return true;
    }

    // 4. Buffer full -- re-segment: merge real items + buffer + the new entry into one sorted
    // run, rebuild via buildSegments, and replace this segment's single `nav` entry with the
    // (possibly several) new ones. `segIdx` is re-looked-up fresh at every step from here on --
    // buildSegmentStore below appends to `segments`, which can reallocate and would dangle any
    // reference taken before that (see tree.h's insertIntoSegment comment).
    buf.insert(buf.begin() + bufPos, Item<K, V>{key, value});

    int32_t oldItemCount = segments[segIdx].itemCount;
    std::vector<Item<K, V>> real(static_cast<size_t>(oldItemCount));
    if (oldItemCount > 0)
        readItems(segments[segIdx], 0, oldItemCount, real.data());

    std::vector<K> mergedKeys;
    std::vector<V> mergedValues;
    mergedKeys.reserve(real.size() + buf.size());
    mergedValues.reserve(real.size() + buf.size());
    size_t ri = 0, bi = 0;
    while (ri < real.size() && bi < buf.size()) {
        if (real[ri].key < buf[bi].key) {
            mergedKeys.push_back(real[ri].key);
            mergedValues.push_back(real[ri].value);
            ri++;
        } else {
            mergedKeys.push_back(buf[bi].key);
            mergedValues.push_back(buf[bi].value);
            bi++;
        }
    }
    while (ri < real.size()) {
        mergedKeys.push_back(real[ri].key);
        mergedValues.push_back(real[ri].value);
        ri++;
    }
    while (bi < buf.size()) {
        mergedKeys.push_back(buf[bi].key);
        mergedValues.push_back(buf[bi].value);
        bi++;
    }

    auto newSegs = buildSegments<K>(mergedKeys.begin(), mergedKeys.end(), kEpsilon);
    std::vector<std::pair<K, SegmentPointer>> navEntries;
    navEntries.reserve(newSegs.size());
    for (auto& seg : newSegs)
        buildSegmentStore(seg, mergedKeys.data() + seg.start, mergedValues.data() + seg.start, navEntries);

    freeSegment(segments[segIdx]);

    // No nav.remove() here -- navEntries[0].first always equals the freed segment's own former
    // key (re-segmentation always starts from its same real-items+buffer data, whose minimum is
    // that key), so it overwrites the existing nav entry in place via `navCursor` (the slot
    // Tree::insert()'s own nav.findFloor() call already located for this exact key) instead of a
    // second nav.insert() descent. Matches the reference's own approach exactly
    // (fiting_tree_memory.h's insert_key_leaf_disk: it.set_value(...) on the existing iterator for
    // the first new segment, insert() only for any additional ones).
    nav.updateAt(navCursor, navEntries[0].second);
    for (size_t i = 1; i < navEntries.size(); i++)
        nav.insert(navEntries[i].first, navEntries[i].second);

    return true;
}

template <typename K, typename V>
bool Tree<K, V>::insert(const K& key, const V& value) {
    SegmentPointer ptr;
    NavCursor navCursor;
    if (!nav.findFloor(key, ptr, &navCursor)) {
        // key is smaller than every existing segment (or the tree is empty entirely) -- create
        // a fresh singleton segment for it rather than replicating the reference's special-
        // cased "left buffer" mechanism for this same edge case.
        Segment<K> seg(key, /*slope=*/1.0f, /*intercept=*/0, /*start=*/0, /*end=*/0);
        std::vector<std::pair<K, SegmentPointer>> navEntries;
        buildSegmentStore(seg, &key, &value, navEntries);
        nav.insert(navEntries[0].first, navEntries[0].second);
        return true;
    }
    return insertIntoSegment(static_cast<int32_t>(ptr.blockID), key, value, navCursor);
}

template <typename K, typename V>
bool Tree<K, V>::remove(const K& key) {
    // Not supported (as in index/pgm's remove()) -- the reference has no real delete support
    // either.
    assert(false && "FITingTree::Tree::remove is not implemented");
    return false;
}

// ---------------------------------------------------------------------------------------------
// Stats
// ---------------------------------------------------------------------------------------------

template <typename K, typename V>
int Tree<K, V>::height() {
    return nav.height(); // the navigating B-tree's real height -- a more direct fit here than
                          // index/pgm's "number of LSM levels" proxy, since FITing-tree's
                          // navigator genuinely is a height-bearing tree.
}

template <typename K, typename V>
uint64_t Tree<K, V>::footprint() {
    uint64_t leafBytes = 0;
    for (auto& store : segments)
        if (store.live)
            leafBytes += static_cast<uint64_t>(store.dataPageCount) * kPageSize;
    return leafBytes + nav.footprint();
}

template <typename K, typename V>
FootprintBreakdown Tree<K, V>::footprintBreakdown() {
    uint64_t leafBytes = 0, metaBytes = 0;
    for (auto& store : segments) {
        if (!store.live)
            continue;
        leafBytes += static_cast<uint64_t>(store.dataPageCount) * kPageSize;
        // In-memory SegmentStore (chunk directory + counts + model copy) -- same rule as
        // index/pgm's LevelMeta: the B-trees keep the equivalent routing info in on-disk pages.
        metaBytes += sizeof(SegmentStore<K, V>) + store.chunks.size() * sizeof(PageID);
    }
    // The entire navigator (its internal AND leaf pages) holds only segment descriptors/routing
    // metadata, never real per-key application data -- so all of it counts as "non-leaf" here,
    // unlike index/btree's own footprintBreakdown() where its leaves ARE the real data.
    // Charged as if persisted, rounded up to whole pages like every other component.
    uint64_t nonLeaf = nav.footprint() + (metaBytes + kPageSize - 1) / kPageSize * kPageSize;
    return FootprintBreakdown{leafBytes, nonLeaf};
}

template <typename K, typename V>
double Tree<K, V>::utilization() {
    double usedBytes = 0, totalBytes = 0;
    for (auto& store : segments) {
        if (!store.live)
            continue;
        usedBytes += static_cast<double>(store.itemCount) * sizeof(Item<K, V>);
        totalBytes += static_cast<double>(store.dataPageCount) * kPageSize;
    }
    return totalBytes == 0 ? 0.0 : usedBytes / totalBytes;
}

template <typename K, typename V>
void Tree<K, V>::print() {
    std::cout << "[FITingTree] segments=" << segments.size() << " navHeight=" << nav.height() << std::endl;
    for (size_t i = 0; i < segments.size(); i++) {
        auto& s = segments[i];
        if (!s.live)
            continue;
        std::cout << "  segment " << i << ": itemCount=" << s.itemCount << " bufferCount=" << s.bufferCount
                  << " dataPages=" << s.dataPageCount << std::endl;
    }
}

template <typename K, typename V>
FileManager::IOStats Tree<K, V>::ioStats() const {
    auto a = nav.ioStats();
    auto b = sm.getIOStats();
    FileManager::IOStats combined;
    combined.readOps = a.readOps + b.readOps;
    combined.writeOps = a.writeOps + b.writeOps;
    combined.readBytes = a.readBytes + b.readBytes;
    combined.writeBytes = a.writeBytes + b.writeBytes;
    for (auto& [size, cnt] : a.readSizeHistogram) combined.readSizeHistogram[size] += cnt;
    for (auto& [size, cnt] : b.readSizeHistogram) combined.readSizeHistogram[size] += cnt;
    for (auto& [size, cnt] : a.writeSizeHistogram) combined.writeSizeHistogram[size] += cnt;
    for (auto& [size, cnt] : b.writeSizeHistogram) combined.writeSizeHistogram[size] += cnt;
    return combined;
}

template <typename K, typename V>
void Tree<K, V>::resetIOStats() {
    nav.resetIOStats();
    sm.resetIOStats();
}

// ---------------------------------------------------------------------------------------------
// Low-level I/O helpers for segment storage -- same shape as every other index here.
// ---------------------------------------------------------------------------------------------

template <typename K, typename V>
Offset Tree<K, V>::getOffset(PageID blockID) {
    return pageTable.get(blockID);
}

template <typename K, typename V>
PageID Tree<K, V>::alloc(size_t size, PageID blockID) {
    if (blockID == static_cast<PageID>(-1))
        blockID = pageTable.getNextPageID();
    Offset offset = pageTable.set(blockID, sm.alloc(size));
    if (offset > 0)
        free(offset);
    return blockID;
}

template <typename K, typename V>
void Tree<K, V>::free(Offset offset) {
    sm.free(offset);
}

template <typename K, typename V>
void Tree<K, V>::read(char* buffer, PageID blockID, int pageIdx, size_t size) {
    if (cacheValid && cacheBlockID == blockID && cachePageIdx == pageIdx && cacheSize == size) {
        std::memcpy(buffer, cacheData.data(), size);
        return;
    }
    sm.read(buffer, getOffset(blockID) + pageIdx * kPageSize, size);
    cacheValid = true;
    cacheBlockID = blockID;
    cachePageIdx = pageIdx;
    cacheSize = size;
    cacheData.assign(buffer, buffer + size);
}

template <typename K, typename V>
void Tree<K, V>::write(char* ptr, PageID blockID, int pageIdx, size_t size) {
    sm.write(ptr, getOffset(blockID) + pageIdx * kPageSize, size);
    cacheValid = false; // unconditional invalidation -- see tree.h's cacheValid comment
}

// Buffer-pool-backed byte-range read used only from readItemsCached(). fileId=1: this module's own `sm` (segment data) and
// `nav`'s separate `sm` (StxBTree::BTree, its own file) are two independent FileManagers that
// can both allocate from byte offset 0 -- without a distinct fileId a segment-data page and a
// nav page at the same byte offset would collide in g_bufferPool's single pool (see
// system/buffer_pool.h's class comment; ALEX uses fileId=1 for the same reason).
// nav's own cachedRead (index/stx_btree/tree.cpp) keeps the implicit default fileId=0.
//
// Probes every covered page first (no I/O), copying each hit's overlap out immediately -- safe
// since no put() runs until the second pass, after every peek()-returned pointer from this pass
// has already been consumed. Then: a majority miss does one full batched read over the whole
// span; a minority miss reads only the gaps, one read per contiguous run of missed pages. The
// coalescing matters for performance: gatherFromSegment()'s real-items read can span up to `want`
// (the scan's requested count, potentially large) items, and one read per page would be far
// slower (lipp's cachedReadRange coalesces for the same reason).
template <typename K, typename V>
void Tree<K, V>::cachedReadStoreRange(char* dst, PageID blockID, size_t byteOffset, size_t len) {
    if (!g_bufferPool->enabled()) {
        // Routed through read() (not sm.read()), same memoization-preserving reasoning as pgm's
        // own cachedReadIndexRange/cachedReadDataRange disabled path.
        size_t pageStart = byteOffset / kPageSize;
        size_t numPages = (byteOffset + len - 1) / kPageSize - pageStart + 1;
        std::vector<char> buf(numPages * kPageSize);
        read(buf.data(), blockID, static_cast<int>(pageStart), numPages * kPageSize);
        std::memcpy(dst, buf.data() + (byteOffset - pageStart * kPageSize), len);
        return;
    }

    const size_t pageStart = byteOffset / kPageSize;
    const size_t pageEnd = (byteOffset + len - 1) / kPageSize;
    const size_t numPages = pageEnd - pageStart + 1;
    const Offset base = getOffset(blockID);

    if (numPages == 1) {
        const Offset pageOffset = base + static_cast<Offset>(pageStart) * kPageSize;
        if (const char* cached = g_bufferPool->peek(pageOffset, /*fileId=*/1)) {
            std::memcpy(dst, cached + (byteOffset - pageStart * kPageSize), len);
            return;
        }
        char pageBuf[kPageSize];
        read(pageBuf, blockID, static_cast<int>(pageStart), kPageSize);
        g_bufferPool->put(pageOffset, pageBuf, /*fileId=*/1);
        std::memcpy(dst, pageBuf + (byteOffset - pageStart * kPageSize), len);
        return;
    }

    bool miss[numPages];
    size_t missCount = 0;
    for (size_t idx = 0; idx < numPages; idx++) {
        const size_t pageByteStart = (pageStart + idx) * kPageSize;
        const size_t copyStart = std::max(byteOffset, pageByteStart);
        const size_t copyEnd = std::min(byteOffset + len, pageByteStart + kPageSize);
        const Offset pageOffset = base + static_cast<Offset>(pageStart + idx) * kPageSize;
        if (const char* cached = g_bufferPool->peek(pageOffset, /*fileId=*/1)) {
            std::memcpy(dst + (copyStart - byteOffset), cached + (copyStart - pageByteStart), copyEnd - copyStart);
            miss[idx] = false;
        } else {
            miss[idx] = true;
            ++missCount;
        }
    }
    if (missCount == 0)
        return;

    if (missCount > numPages / 2) {
        std::vector<char> buf(numPages * kPageSize);
        read(buf.data(), blockID, static_cast<int>(pageStart), numPages * kPageSize);
        for (size_t idx = 0; idx < numPages; idx++) {
            const size_t pageByteStart = (pageStart + idx) * kPageSize;
            const size_t copyStart = std::max(byteOffset, pageByteStart);
            const size_t copyEnd = std::min(byteOffset + len, pageByteStart + kPageSize);
            const Offset pageOffset = base + static_cast<Offset>(pageStart + idx) * kPageSize;
            char* pagePtr = buf.data() + idx * kPageSize;
            std::memcpy(dst + (copyStart - byteOffset), pagePtr + (copyStart - pageByteStart), copyEnd - copyStart);
            g_bufferPool->put(pageOffset, pagePtr, /*fileId=*/1);
        }
        return;
    }

    size_t idx = 0;
    while (idx < numPages) {
        if (!miss[idx]) {
            idx++;
            continue;
        }
        const size_t runStart = idx;
        while (idx < numPages && miss[idx])
            idx++;
        const size_t runLen = idx - runStart;
        std::vector<char> buf(runLen * kPageSize);
        read(buf.data(), blockID, static_cast<int>(pageStart + runStart), runLen * kPageSize);
        for (size_t j = 0; j < runLen; j++) {
            const size_t pageByteStart = (pageStart + runStart + j) * kPageSize;
            const size_t copyStart = std::max(byteOffset, pageByteStart);
            const size_t copyEnd = std::min(byteOffset + len, pageByteStart + kPageSize);
            const Offset pageOffset = base + static_cast<Offset>(pageStart + runStart + j) * kPageSize;
            char* pagePtr = buf.data() + j * kPageSize;
            std::memcpy(dst + (copyStart - byteOffset), pagePtr + (copyStart - pageByteStart), copyEnd - copyStart);
            g_bufferPool->put(pageOffset, pagePtr, /*fileId=*/1);
        }
    }
}

template <typename K, typename V>
void Tree<K, V>::readItemsCached(const SegmentStore<K, V>& store, int64_t start, int64_t count, Item<K, V>* out) {
    if (count <= 0)
        return;
    constexpr int64_t itemsPerChunk = static_cast<int64_t>(kItemsPerChunk<K, V>);
    int64_t remaining = count, pos = start;
    Item<K, V>* dst = out;
    while (remaining > 0) {
        int64_t chunkIdx = pos / itemsPerChunk;
        int64_t offsetInChunk = pos % itemsPerChunk;
        int64_t take = std::min(remaining, itemsPerChunk - offsetInChunk);

        size_t itemSize = sizeof(Item<K, V>);
        size_t byteOffset = static_cast<size_t>(offsetInChunk) * itemSize;

        cachedReadStoreRange(reinterpret_cast<char*>(dst), store.chunks[chunkIdx], byteOffset,
                              static_cast<size_t>(take) * itemSize);

        dst += take;
        pos += take;
        remaining -= take;
    }
}

template <typename K, typename V>
int32_t Tree<K, V>::lowerBoundInStoreCached(const SegmentStore<K, V>& store, const K& key, int32_t lo, int32_t hi,
                                              bool* exactMatch, V* valueOut) {
    lo = std::max<int32_t>(lo, 0);
    hi = std::min<int32_t>(hi, store.itemCount);
    if (exactMatch)
        *exactMatch = false;
    if (lo >= hi)
        return hi;

    std::vector<Item<K, V>> window(static_cast<size_t>(hi - lo));
    readItemsCached(store, lo, hi - lo, window.data());

    int32_t left = 0, right = static_cast<int32_t>(window.size());
    while (left < right) {
        int32_t mid = left + (right - left) / 2;
        if (window[mid].key < key)
            left = mid + 1;
        else
            right = mid;
    }
    if (left < static_cast<int32_t>(window.size()) && window[left].key == key) {
        if (exactMatch)
            *exactMatch = true;
        if (valueOut)
            *valueOut = window[left].value;
    }
    return lo + left;
}

template <typename K, typename V>
void Tree<K, V>::readBufferCached(const SegmentStore<K, V>& store, std::vector<Item<K, V>>& out) {
    out.resize(static_cast<size_t>(store.bufferCount));
    if (store.bufferCount > 0)
        readItemsCached(store, store.itemCount, store.bufferCount, out.data());
}

template class Tree<Key, Value>;

} // namespace FITingTree
