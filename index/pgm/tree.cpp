#include "index/pgm/tree.h"
#include "index/pgm/segment.h"
#include "system/buffer_pool.h"
#include <algorithm>
#include <cstring>
#include <iostream>
#include <vector>

namespace PGM {

// This port assumes Item<K,V> and Segment<K> both divide kPageSize evenly, so a chunk's chosen
// page count always covers a whole number of items/segments with no cross-page waste except
// possibly on a chunk's own last page -- true for this repo's fixed Key=Value=uint64_t
// instantiation (16-byte Item, 16-byte packed Segment, 4096-byte kPageSize). readItems/
// writeItems would still be *correct* even if this didn't hold (they read/write whole contiguous
// page ranges regardless of item/segment alignment), just wasteful; itemAt/segmentAt's in-place
// access relies on it (no item/segment straddles a page).
static_assert(kPageSize % sizeof(Item<Key, Value>) == 0, "Item<K,V> should divide kPageSize evenly");
static_assert(kPageSize % sizeof(Segment<Key>) == 0, "Segment<K> should divide kPageSize evenly");

template <typename K, typename V>
Tree<K, V>::Tree(std::string indexFile, bool truncate) : sm(indexFile, truncate), pageTable() {}

template <typename K, typename V>
int64_t Tree<K, V>::levelCapacity(int i) const {
    if (i == 0)
        return kBufferCapacity;
    int64_t cap = 1;
    for (int j = 0; j < i + kMinLevel; j++)
        cap *= kBase;
    return cap;
}

// ---------------------------------------------------------------------------------------------
// Chunked page I/O -- see level.h's kChunkPages comment for why a level's array is split into
// multiple <=kMaxPages-page allocations instead of one big one.
// ---------------------------------------------------------------------------------------------

template <typename K, typename V>
void Tree<K, V>::readItems(const LevelMeta<K>& lvl, int64_t start, int64_t count, Item<K, V>* out) {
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
        read(buf.data(), lvl.dataChunks[chunkIdx], static_cast<int>(pageStart), numPages * kPageSize);
        size_t innerOffset = byteOffset - pageStart * kPageSize;
        std::memcpy(dst, buf.data() + innerOffset, static_cast<size_t>(take) * itemSize);

        dst += take;
        pos += take;
        remaining -= take;
    }
}

template <typename K, typename V>
void Tree<K, V>::writeItems(const LevelMeta<K>& lvl, int64_t start, int64_t count, const Item<K, V>* in) {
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

        // Read-modify-write: `take` items may not cover every byte of the pages they live on
        // (a page holds many items), so the surrounding bytes on those pages must round-trip.
        std::vector<char> buf(numPages * kPageSize);
        read(buf.data(), lvl.dataChunks[chunkIdx], static_cast<int>(pageStart), numPages * kPageSize);
        size_t innerOffset = byteOffset - pageStart * kPageSize;
        std::memcpy(buf.data() + innerOffset, src, static_cast<size_t>(take) * itemSize);
        write(buf.data(), lvl.dataChunks[chunkIdx], static_cast<int>(pageStart), numPages * kPageSize);

        src += take;
        pos += take;
        remaining -= take;
    }
}

// In-place page access for searches/scans, as upstream's read_block_or_not: the page holding a
// probe is read once into the cursor's own page buffer (or, with the buffer pool on, used directly
// from its frame) and items/segments are then examined where they sit -- nothing is copied out of
// the page. A cursor remembers only its last page, like upstream's per-call last_block. Returned
// pointers stay valid until the cursor's next fetch of a different page.
template <typename K, typename V>
const char* Tree<K, V>::pageAt(PageCursor& cur, PageID blockID, size_t pageIdx) {
    const Offset off = getOffset(blockID) + static_cast<Offset>(pageIdx) * kPageSize;
    if (cur.valid && cur.offset == off)
        return cur.page;
    if (g_bufferPool->enabled()) {
        if (const char* frame = g_bufferPool->peek(off)) {
            cur.set(off, frame);
            return frame;
        }
        sm.read(cur.buf, off, kPageSize);
        g_bufferPool->put(off, cur.buf);
    } else {
        sm.read(cur.buf, off, kPageSize);
    }
    cur.set(off, cur.buf);
    return cur.buf;
}

template <typename K, typename V>
const Item<K, V>* Tree<K, V>::itemAt(PageCursor& cur, const LevelMeta<K>& lvl, int64_t pos) {
    constexpr int64_t itemsPerChunk = static_cast<int64_t>(kItemsPerChunk<K, V>);
    constexpr int64_t itemsPerPage = static_cast<int64_t>(kItemsPerPage<K, V>);
    const int64_t inChunk = pos % itemsPerChunk;
    const char* page = pageAt(cur, lvl.dataChunks[pos / itemsPerChunk], static_cast<size_t>(inChunk / itemsPerPage));
    return reinterpret_cast<const Item<K, V>*>(page) + inChunk % itemsPerPage;
}

template <typename K, typename V>
const Segment<K>* Tree<K, V>::segmentAt(PageCursor& cur, const LevelMeta<K>& lvl, int64_t idx) {
    constexpr int64_t segsPerChunk = static_cast<int64_t>(kSegmentsPerChunk<K>);
    constexpr int64_t segsPerPage = static_cast<int64_t>(kSegmentsPerPage<K>);
    // Segment idx sits one page after the index's header page (see buildLevel), as upstream's
    // item_block_offset (block = idx / SegmentCountPerBlock + 1).
    const int64_t slot = idx + segsPerPage;
    const int64_t inChunk = slot % segsPerChunk;
    const char* page = pageAt(cur, lvl.indexChunks[slot / segsPerChunk], static_cast<size_t>(inChunk / segsPerPage));
    return reinterpret_cast<const Segment<K>*>(page) + inChunk % segsPerPage;
}

// ---------------------------------------------------------------------------------------------
// Level construction / teardown
// ---------------------------------------------------------------------------------------------

template <typename K, typename V>
void Tree<K, V>::buildLevel(LevelMeta<K>& lvl, const K* keys, const V* values, int64_t count, bool indexed) {
    lvl = LevelMeta<K>{};
    if (count <= 0)
        return;

    lvl.itemCount = count;
    lvl.firstKey = keys[0];

    // Data chunks: pack and write count items across ceil(count / itemsPerChunk) chunks, each
    // its own alloc() call (always <= kMaxPages pages).
    constexpr int64_t itemsPerChunk = static_cast<int64_t>(kItemsPerChunk<K, V>);
    int64_t numDataChunks = (count + itemsPerChunk - 1) / itemsPerChunk;
    lvl.dataChunks.resize(static_cast<size_t>(numDataChunks));
    for (int64_t c = 0; c < numDataChunks; c++) {
        int64_t chunkStart = c * itemsPerChunk;
        int64_t chunkCount = std::min(itemsPerChunk, count - chunkStart);
        int chunkPages = static_cast<int>((chunkCount * sizeof(Item<K, V>) + kPageSize - 1) / kPageSize);
        PageID id = alloc(static_cast<size_t>(chunkPages) * kPageSize);
        lvl.dataChunks[c] = id;
        lvl.dataPageCount += chunkPages;

        std::vector<char> buf(static_cast<size_t>(chunkPages) * kPageSize, 0);
        auto* items = reinterpret_cast<Item<K, V>*>(buf.data());
        for (int64_t i = 0; i < chunkCount; i++) {
            items[i].key = keys[chunkStart + i];
            items[i].value = values[chunkStart + i];
        }
        write(buf.data(), id, 0, buf.size());
    }

    if (!indexed)
        return; // below kMinIndexLevel: searched by binary search over the data (lowerBoundOnDisk)

    // Recursive PGM segment index over the same keys (all index levels concatenated, bottom
    // first), laid out as upstream's index file (PGMIndex::write_file): a header page (first key,
    // n, offsets count, segment count, then each index level's start offset), followed by the
    // segments from the next page on. The header is written for fidelity and counted in the
    // footprint; searches use the in-memory copy in LevelMeta, as upstream uses its in-memory
    // levels_offsets.
    auto segments = buildRecursiveSegments<K>(keys, keys + count, kEpsilon, kEpsilonRecursive,
                                              lvl.indexLevelOffsets);
    lvl.segmentCount = static_cast<int64_t>(segments.size());
    constexpr int64_t headerSlots = static_cast<int64_t>(kSegmentsPerPage<K>); // one page
    const int64_t totalSlots = headerSlots + lvl.segmentCount;
    std::vector<char> image(static_cast<size_t>(totalSlots) * sizeof(Segment<K>), 0);
    {
        char* h = image.data();
        const uint64_t header[] = {static_cast<uint64_t>(count),
                                   static_cast<uint64_t>(lvl.indexLevelOffsets.size()),
                                   static_cast<uint64_t>(lvl.segmentCount)};
        if (sizeof(K) + sizeof(header) + lvl.indexLevelOffsets.size() * sizeof(int64_t) > kPageSize)
            throw std::runtime_error("PGM index header does not fit in one page");
        std::memcpy(h, &lvl.firstKey, sizeof(K));
        std::memcpy(h + sizeof(K), header, sizeof(header));
        std::memcpy(h + sizeof(K) + sizeof(header), lvl.indexLevelOffsets.data(),
                    lvl.indexLevelOffsets.size() * sizeof(int64_t));
        std::memcpy(image.data() + headerSlots * sizeof(Segment<K>), segments.data(),
                    segments.size() * sizeof(Segment<K>));
    }
    constexpr int64_t segmentsPerChunk = static_cast<int64_t>(kSegmentsPerChunk<K>);
    int64_t numIndexChunks = (totalSlots + segmentsPerChunk - 1) / segmentsPerChunk;
    lvl.indexChunks.resize(static_cast<size_t>(numIndexChunks));
    for (int64_t c = 0; c < numIndexChunks; c++) {
        int64_t chunkStart = c * segmentsPerChunk;
        int64_t chunkCount = std::min(segmentsPerChunk, totalSlots - chunkStart);
        int chunkPages = static_cast<int>((chunkCount * sizeof(Segment<K>) + kPageSize - 1) / kPageSize);
        PageID id = alloc(static_cast<size_t>(chunkPages) * kPageSize);
        lvl.indexChunks[c] = id;
        lvl.indexPageCount += chunkPages;

        std::vector<char> buf(static_cast<size_t>(chunkPages) * kPageSize, 0);
        std::memcpy(buf.data(), image.data() + chunkStart * sizeof(Segment<K>),
                    static_cast<size_t>(chunkCount) * sizeof(Segment<K>));
        write(buf.data(), id, 0, buf.size());
    }
}

template <typename K, typename V>
void Tree<K, V>::freeLevel(LevelMeta<K>& lvl) {
    for (PageID id : lvl.dataChunks) {
        free(getOffset(id));
        pageTable.unset(id);
    }
    for (PageID id : lvl.indexChunks) {
        free(getOffset(id));
        pageTable.unset(id);
    }
    lvl = LevelMeta<K>{};
}

// ---------------------------------------------------------------------------------------------
// bulkLoad -- places all data directly into the smallest level i>=1 whose capacity fits it
// (mirroring DynamicPGMIndex's own constructor, which does the same rather than trickling
// through the buffer), leaving the buffer and any smaller levels empty.
// ---------------------------------------------------------------------------------------------

template <typename K, typename V>
void Tree<K, V>::bulkLoad(std::vector<std::pair<K, V>>& data) {
    levels.clear();
    levels.emplace_back(); // levels[0] = buffer, left empty/unallocated until the first insert()
    if (data.empty())
        return;

    int64_t n = static_cast<int64_t>(data.size());
    int L = 1;
    while (levelCapacity(L) < n)
        L++;
    levels.resize(static_cast<size_t>(L) + 1); // levels[1..L-1] stay empty

    std::vector<K> keys(data.size());
    std::vector<V> values(data.size());
    for (size_t i = 0; i < data.size(); i++) {
        keys[i] = data[i].first;
        values[i] = data[i].second;
    }
    buildLevel(levels[L], keys.data(), values.data(), n, L >= kMinIndexLevel);
}

// ---------------------------------------------------------------------------------------------
// insert / the LSM cascade
// ---------------------------------------------------------------------------------------------

template <typename K, typename V>
void Tree<K, V>::ensureBufferAllocated() {
    if (levels.empty())
        levels.emplace_back();
    auto& buf = levels[0];
    if (!buf.dataChunks.empty())
        return; // already allocated (either fresh from the tree's construction or re-armed
                // after the previous buffer was cleared by a cascade)

    int64_t bufBytes = kBufferCapacity * static_cast<int64_t>(sizeof(Item<K, V>));
    int chunkPages = static_cast<int>((bufBytes + kPageSize - 1) / kPageSize);
    PageID id = alloc(static_cast<size_t>(chunkPages) * kPageSize);
    buf.dataChunks = {id};
    buf.dataPageCount = chunkPages;
    buf.itemCount = 0;
    // buf.segmentCount stays 0 -- the buffer is never indexed (see LevelMeta::hasIndex).
}

template <typename K, typename V>
void Tree<K, V>::insertIntoBuffer(int64_t pos, const K& key, const V& value) {
    auto& buf = levels[0];
    int64_t tailCount = buf.itemCount - pos;
    std::vector<Item<K, V>> tail(static_cast<size_t>(tailCount));
    if (tailCount > 0)
        readItems(buf, pos, tailCount, tail.data());

    Item<K, V> newItem{key, value};
    writeItems(buf, pos, 1, &newItem);
    if (tailCount > 0)
        writeItems(buf, pos + 1, tailCount, tail.data());

    buf.itemCount++;
}

template <typename K, typename V>
void Tree<K, V>::mergeCascade(const K& newKey, const V& newValue, int64_t insertionPoint) {
    // Find the first level j>=1 with enough free capacity to absorb the buffer plus every level
    // between it and j (mirrors insert_on_disk_internal's own scan).
    int64_t required = kBufferCapacity + 1;
    int j = 1;
    for (; j < static_cast<int>(levels.size()); j++) {
        int64_t freeSpace = levelCapacity(j) - levels[j].itemCount;
        if (required <= freeSpace)
            break;
        required += levels[j].itemCount;
    }
    bool needNewLevel = (j == static_cast<int>(levels.size()));
    if (needNewLevel)
        levels.emplace_back();

    // Seed the merge accumulator with the buffer's contents plus the new item at its correct
    // sorted position.
    auto& buf = levels[0];
    std::vector<Item<K, V>> bufItems(static_cast<size_t>(buf.itemCount));
    readItems(buf, 0, buf.itemCount, bufItems.data());

    std::vector<K> mergedKeys;
    std::vector<V> mergedValues;
    mergedKeys.reserve(bufItems.size() + 1);
    mergedValues.reserve(bufItems.size() + 1);
    for (int64_t i = 0; i < insertionPoint; i++) {
        mergedKeys.push_back(bufItems[i].key);
        mergedValues.push_back(bufItems[i].value);
    }
    mergedKeys.push_back(newKey);
    mergedValues.push_back(newValue);
    for (int64_t i = insertionPoint; i < static_cast<int64_t>(bufItems.size()); i++) {
        mergedKeys.push_back(bufItems[i].key);
        mergedValues.push_back(bufItems[i].value);
    }

    // Fold in levels[1..j] one at a time (2-way merge each time, matching upstream's own
    // sequential pairwise_merge_on_disk rather than a k-way LoserTree merge: LoserTree is only
    // used by upstream's full-traversal Iterator, not by insert).
    for (int lvl = 1; lvl <= j; lvl++) {
        if (levels[lvl].itemCount == 0)
            continue;

        std::vector<Item<K, V>> lvlItems(static_cast<size_t>(levels[lvl].itemCount));
        readItems(levels[lvl], 0, levels[lvl].itemCount, lvlItems.data());

        std::vector<K> outKeys;
        std::vector<V> outValues;
        outKeys.reserve(mergedKeys.size() + lvlItems.size());
        outValues.reserve(mergedKeys.size() + lvlItems.size());
        size_t a = 0, b = 0;
        while (a < mergedKeys.size() && b < lvlItems.size()) {
            if (mergedKeys[a] < lvlItems[b].key) {
                outKeys.push_back(mergedKeys[a]);
                outValues.push_back(mergedValues[a]);
                a++;
            } else if (lvlItems[b].key < mergedKeys[a]) {
                outKeys.push_back(lvlItems[b].key);
                outValues.push_back(lvlItems[b].value);
                b++;
            } else {
                // Same key in both -- `merged` (accumulated from the buffer downward) is always
                // the fresher copy, so it wins the tie and lvlItems[b]'s stale copy is dropped.
                outKeys.push_back(mergedKeys[a]);
                outValues.push_back(mergedValues[a]);
                a++;
                b++;
            }
        }
        while (a < mergedKeys.size()) {
            outKeys.push_back(mergedKeys[a]);
            outValues.push_back(mergedValues[a]);
            a++;
        }
        while (b < lvlItems.size()) {
            outKeys.push_back(lvlItems[b].key);
            outValues.push_back(lvlItems[b].value);
            b++;
        }
        mergedKeys.swap(outKeys);
        mergedValues.swap(outValues);

        if (lvl < j)
            freeLevel(levels[lvl]); // fully absorbed into the accumulator, not needed again
    }

    freeLevel(levels[0]);  // buffer drained
    freeLevel(levels[j]);  // target level's old (now-merged) contents superseded
    buildLevel(levels[j], mergedKeys.data(), mergedValues.data(), static_cast<int64_t>(mergedKeys.size()),
               j >= kMinIndexLevel);
}

template <typename K, typename V>
bool Tree<K, V>::insert(const K& key, const V& value) {
    ensureBufferAllocated();
    auto& buf = levels[0];

    bool exact = false;
    V unused;
    int64_t pos = lowerBoundOnDisk(buf, key, 0, buf.itemCount, &exact, &unused);
    if (exact) {
        Item<K, V> item{key, value};
        writeItems(buf, pos, 1, &item);
        return true;
    }

    if (buf.itemCount < kBufferCapacity) {
        insertIntoBuffer(pos, key, value);
        return true;
    }

    mergeCascade(key, value, pos);
    return true;
}

template <typename K, typename V>
bool Tree<K, V>::remove(const K& key) {
    // Not supported -- assert loudly
    // rather than silently returning true like poco_tree/poco_tree_compressed's stub, so a
    // caller that actually depends on delete working fails fast instead of getting a false
    // success. Upstream itself has no real on-disk delete either (erase() is an in-memory-only
    // tombstone insert, no erase_on_disk).
    assert(false && "PGM::Tree::remove is not implemented");
    return false;
}

// ---------------------------------------------------------------------------------------------
// find / scan
// ---------------------------------------------------------------------------------------------

template <typename K, typename V>
void Tree<K, V>::searchRange(const LevelMeta<K>& lvl, const K& key, int64_t& lo, int64_t& hi) {
    if (lvl.empty() || !lvl.hasIndex()) {
        lo = 0;
        hi = lvl.itemCount;
        return;
    }

    // Clamp to firstKey before searching, matching upstream's `auto k = std::max(first_key,
    // key)` -- keeps every prediction at or after each index level's first segment.
    K k = std::max(lvl.firstKey, key);

    // Descend the recursive index top-down, as upstream segment_for_key: start at the top
    // level's single segment; at each lower level l, predict a position from the segment above
    // (clamped by its successor's intercept), back off by kEpsilonRecursive + 1 and scan right to
    // the last segment with key <= k. Segments are examined in place one at a time through a
    // PageCursor, which remembers its last page (and, with the buffer pool on, takes pages from
    // the pool), so re-reads of the same page cost no I/O, as upstream's read_block_or_not.
    const auto& off = lvl.indexLevelOffsets;
    const int height = static_cast<int>(off.size()) - 1;
    PageCursor cur;
    // Position predicted by segment idx for k, clamped by its successor's intercept (as upstream's
    // predict_pos; the successor may sit on the next page).
    auto predict = [&](int64_t idx) {
        int64_t p = static_cast<int64_t>((*segmentAt(cur, lvl, idx))(k));
        return std::min<int64_t>(p, segmentAt(cur, lvl, idx + 1)->intercept);
    };
    int64_t segIdx = off[height - 1]; // top level: a single segment (plus its sentinel)
    for (int l = height - 2; l >= 0; l--) {
        int64_t p = predict(segIdx);
        int64_t back = static_cast<int64_t>(kEpsilonRecursive) + 1;
        int64_t idx = off[l] + (p > back ? p - back : 0);
        const int64_t lastReal = off[l + 1] - 2; // sentinel excluded
        while (idx < lastReal && segmentAt(cur, lvl, idx + 1)->key <= k)
            idx++;
        segIdx = idx;
    }
    int64_t pos = predict(segIdx);

    lo = pos >= static_cast<int64_t>(kEpsilon) ? pos - static_cast<int64_t>(kEpsilon) : 0;
    hi = std::min<int64_t>(pos + static_cast<int64_t>(kEpsilon) + 2, lvl.itemCount);
}

// Binary search over an unindexed level's data within [lo, hi), as upstream's lower_bound_bl_disk:
// probes one item at a time, reading a probe's page only when it differs from the last page read
// (read_block_or_not's last_block), so no range is copied out beyond the pages actually probed.
template <typename K, typename V>
int64_t Tree<K, V>::lowerBoundOnDisk(const LevelMeta<K>& lvl, const K& key, int64_t lo, int64_t hi,
                                     bool* exactMatch, V* valueOut) {
    lo = std::max<int64_t>(lo, 0);
    hi = std::min<int64_t>(hi, lvl.itemCount);
    if (exactMatch)
        *exactMatch = false;
    if (lo >= hi)
        return hi;

    PageCursor cur;
    auto at = [&](int64_t pos) -> const Item<K, V>& { return *itemAt(cur, lvl, pos); };

    int64_t left = lo, right = hi;
    while (left < right) {
        int64_t mid = left + (right - left) / 2;
        if (at(mid).key < key)
            left = mid + 1;
        else
            right = mid;
    }
    if (left < hi && at(left).key == key) {
        if (exactMatch)
            *exactMatch = true;
        if (valueOut)
            *valueOut = at(left).value;
    }
    return left;
}

template <typename K, typename V>
bool Tree<K, V>::find(const K& key, V& value) {
    // Ascending level order: levels[0] (buffer) is always freshest, and by construction (see
    // mergeCascade) a key present in a lower-numbered level always shadows the same key in a
    // higher-numbered one. First match wins.
    for (size_t i = 0; i < levels.size(); i++) {
        auto& lvl = levels[i];
        if (lvl.empty())
            continue;
        bool exact = false;
        int64_t lo = 0, hi = lvl.itemCount;
        if (lvl.hasIndex())
            searchRange(lvl, key, lo, hi);
        lowerBoundOnDisk(lvl, key, lo, hi, &exact, &value);
        if (exact)
            return true;
    }
    return false;
}

template <typename K, typename V>
int Tree<K, V>::scan(const K& key, int num, std::vector<V>& results) {
    results.clear();
    if (num <= 0 || levels.empty())
        return 0;

    // Mirrors the reference's DynamicPGMIndex::range_on_disk: levels from smallest (freshest) to
    // largest, each streamed one page at a time from its start position and 2-way merged into the
    // running output of the levels before it (`prev`), stopping the level as soon as the merged
    // output holds `num` items. Unlike the reference, the leftover `prev` items appended after a
    // level stops are capped at `num` too (its unbounded append can overrun the output arrays).
    const size_t cap = static_cast<size_t>(num);
    constexpr int64_t itemsPerPage = static_cast<int64_t>(kItemsPerPage<K, V>);
    std::vector<Item<K, V>> prev, out;
    prev.reserve(cap);
    out.reserve(cap);
    for (size_t i = 0; i < levels.size(); i++) {
        auto& lvl = levels[i];
        if (lvl.empty())
            continue;

        // Start position: indexed levels start at the model's lower bound (prediction - epsilon)
        // and drop keys < `key` while streaming, as the reference does; the unindexed buffer is
        // binary-searched, as the reference does for its unindexed levels.
        int64_t r;
        if (lvl.hasIndex()) {
            int64_t hi;
            searchRange(lvl, key, r, hi);
        } else {
            r = lowerBoundOnDisk(lvl, key, 0, lvl.itemCount, nullptr, nullptr);
        }

        PageCursor cur;
        out.clear();
        size_t l = 0; // next unmerged item of prev
        while (r < lvl.itemCount && out.size() < cap) {
            int64_t pageEnd = std::min<int64_t>((r / itemsPerPage + 1) * itemsPerPage, lvl.itemCount);
            int64_t n = pageEnd - r;
            const Item<K, V>* page = itemAt(cur, lvl, r); // items r..pageEnd-1, in place
            for (int64_t j = 0; j < n && out.size() < cap; j++) {
                const K k = page[j].key;
                if (k < key)
                    continue;
                while (l < prev.size() && prev[l].key < k && out.size() < cap)
                    out.push_back(prev[l++]);
                if (out.size() >= cap)
                    break;
                if (l < prev.size() && prev[l].key == k)
                    out.push_back(prev[l++]); // same key in a fresher level wins
                else
                    out.push_back(page[j]);
            }
            r = pageEnd;
        }
        while (l < prev.size() && out.size() < cap)
            out.push_back(prev[l++]);
        prev.swap(out);
    }

    results.reserve(prev.size());
    for (auto& it : prev)
        results.push_back(it.value);
    return static_cast<int>(results.size());
}

// ---------------------------------------------------------------------------------------------
// Stats
// ---------------------------------------------------------------------------------------------

template <typename K, typename V>
int Tree<K, V>::height() {
    return static_cast<int>(levels.size()); // not a B-tree height -- number of active LSM tiers
}

template <typename K, typename V>
uint64_t Tree<K, V>::footprint() {
    uint64_t total = 0;
    for (auto& lvl : levels)
        total += static_cast<uint64_t>(lvl.dataPageCount + lvl.indexPageCount) * kPageSize;
    return total;
}

template <typename K, typename V>
FootprintBreakdown Tree<K, V>::footprintBreakdown() {
    // In-memory level metadata -- the B-trees keep the equivalent routing/count info in on-disk
    // node pages, so charge it here too: the levels vector itself (header + every allocated
    // LevelMeta slot, capacity included) and each level's heap arrays (chunk directories and
    // index level offsets) at their allocated capacity.
    uint64_t leaf = 0, nonLeaf = 0;
    uint64_t metaBytes = sizeof(levels) + levels.capacity() * sizeof(LevelMeta<K>);
    for (auto& lvl : levels) {
        leaf += static_cast<uint64_t>(lvl.dataPageCount) * kPageSize;
        nonLeaf += static_cast<uint64_t>(lvl.indexPageCount) * kPageSize;
        metaBytes += (lvl.dataChunks.capacity() + lvl.indexChunks.capacity()) * sizeof(PageID) +
                     lvl.indexLevelOffsets.capacity() * sizeof(int64_t);
    }
    // Charged as if persisted, rounded up to whole pages like every other component.
    nonLeaf += (metaBytes + kPageSize - 1) / kPageSize * kPageSize;
    return FootprintBreakdown{leaf, nonLeaf};
}

template <typename K, typename V>
double Tree<K, V>::utilization() {
    double usedBytes = 0, totalDataBytes = 0;
    for (auto& lvl : levels) {
        usedBytes += static_cast<double>(lvl.itemCount) * sizeof(Item<K, V>);
        totalDataBytes += static_cast<double>(lvl.dataPageCount) * kPageSize;
    }
    return totalDataBytes == 0 ? 0.0 : usedBytes / totalDataBytes;
}

template <typename K, typename V>
void Tree<K, V>::print() {
    std::cout << "[PGM] levels=" << levels.size() << std::endl;
    for (size_t i = 0; i < levels.size(); i++) {
        auto& lvl = levels[i];
        std::cout << "  level " << i << ": itemCount=" << lvl.itemCount
                  << " segmentCount=" << lvl.segmentCount << " dataPages=" << lvl.dataPageCount
                  << " indexPages=" << lvl.indexPageCount << std::endl;
    }
}

// ---------------------------------------------------------------------------------------------
// Low-level I/O helpers -- same shape as every other index here (e.g. poco_tree/tree.cpp).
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

template class Tree<Key, Value>;

} // namespace PGM
