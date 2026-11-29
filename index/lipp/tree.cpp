#include "index/lipp/tree.h"
#include "system/buffer_pool.h"

#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstring>
#include <iostream>
#include <limits>

namespace LIPP {

template <typename K, typename V>
Tree<K, V>::Tree(std::string indexFile, bool truncate) : root(0), sm(indexFile, truncate) {
    std::vector<std::pair<K, V>> empty;
    bulkLoad(empty); // establishes a valid (empty, 1-slot) root -- see bulkLoad's empty-data case
}

// -------------------------------------------------------------------------------------------
// On-disk node I/O
// -------------------------------------------------------------------------------------------

template <typename K, typename V>
typename Tree<K, V>::NodeHandle Tree<K, V>::readNode(Offset addr) const {
    NodeHandle nh;
    nh.addr = addr;
    nh.blockAddr = addr / kPageSize * kPageSize;
    nh.hasBlock = true;
    sm.read(nh.block, nh.blockAddr, kPageSize);
    std::memcpy(&nh.header, nh.block + (addr - nh.blockAddr), sizeof(NodeHeader));
    nh.layout = NodeLayout<K, V>::place(addr, nh.header.numItems);
    return nh;
}

// Probes every covered page first (no I/O), copying each hit's overlap out immediately -- safe
// since no put() runs until the second pass below, after every peek()-returned pointer from this
// pass has already been consumed (put()'s eviction path can destroy a pool entry a still-held
// peek() pointer references). Then, for whatever's missing: a majority miss does one full batched read over the
// whole span (re-fetching the minority of hits is cheaper than paying for multiple syscalls); a
// minority miss reads only the gaps, one read per contiguous run of missed pages. Used by
// readNodeCached(), readItemCached() and readItemsRangeCached(), whose spans are about one page.
// Not used for large multi-block spans (e.g. readItemsRange()'s, up to kSpanBlocks=256 pages):
// there, per-page peek()/put() bookkeeping costs more than one big read once the OS page cache
// is warm (scan() throughput measured below the cache-disabled baseline even at ~100% hit rate).
template <typename K, typename V>
void Tree<K, V>::cachedReadRange(char* dst, Offset offset, size_t len) const {
    if (!g_bufferPool->enabled()) {
        sm.read(dst, offset, len); // one direct read, no page-splitting -- keeps a disabled run's
                                    // I/O shape identical to the pre-buffer-pool baseline
        return;
    }
    const size_t pageStart = static_cast<size_t>(offset / kPageSize);
    const size_t pageEnd = static_cast<size_t>((offset + len - 1) / kPageSize);
    const size_t numPages = pageEnd - pageStart + 1;

    if (numPages == 1) { // common case (readNodeCached's header, readItemCached's one item):
                          // no vector allocation needed, identical shape to the original.
        const Offset pageOffset = static_cast<Offset>(pageStart) * kPageSize;
        if (const char* cached = g_bufferPool->peek(pageOffset)) {
            std::memcpy(dst, cached + (offset - pageOffset), len);
            return;
        }
        char pageBuf[kPageSize];
        sm.read(pageBuf, pageOffset, kPageSize);
        g_bufferPool->put(pageOffset, pageBuf);
        std::memcpy(dst, pageBuf + (offset - pageOffset), len);
        return;
    }

    bool miss[numPages]; // stack VLA, not std::vector<bool> -- avoids a heap allocation (and
                         // std::vector<bool>'s bit-packing overhead) on every multi-page call,
                         // hit or miss; this runs for every readItemsRangeCached span, which can
                         // number in the millions over a run
    size_t missCount = 0;
    for (size_t idx = 0; idx < numPages; idx++) {
        const Offset pageOffset = static_cast<Offset>(pageStart + idx) * kPageSize;
        const uint64_t copyStart = std::max<uint64_t>(offset, pageOffset);
        const uint64_t copyEnd = std::min<uint64_t>(offset + len, pageOffset + kPageSize);
        if (const char* cached = g_bufferPool->peek(pageOffset)) {
            std::memcpy(dst + (copyStart - offset), cached + (copyStart - pageOffset), copyEnd - copyStart);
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
        sm.read(buf.data(), static_cast<Offset>(pageStart) * kPageSize, numPages * kPageSize);
        for (size_t idx = 0; idx < numPages; idx++) {
            const Offset pageOffset = static_cast<Offset>(pageStart + idx) * kPageSize;
            const uint64_t copyStart = std::max<uint64_t>(offset, pageOffset);
            const uint64_t copyEnd = std::min<uint64_t>(offset + len, pageOffset + kPageSize);
            char* pagePtr = buf.data() + idx * kPageSize;
            std::memcpy(dst + (copyStart - offset), pagePtr + (copyStart - pageOffset), copyEnd - copyStart);
            g_bufferPool->put(pageOffset, pagePtr);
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
        sm.read(buf.data(), static_cast<Offset>(pageStart + runStart) * kPageSize, runLen * kPageSize);
        for (size_t j = 0; j < runLen; j++) {
            const Offset pageOffset = static_cast<Offset>(pageStart + runStart + j) * kPageSize;
            const uint64_t copyStart = std::max<uint64_t>(offset, pageOffset);
            const uint64_t copyEnd = std::min<uint64_t>(offset + len, pageOffset + kPageSize);
            char* pagePtr = buf.data() + j * kPageSize;
            std::memcpy(dst + (copyStart - offset), pagePtr + (copyStart - pageOffset), copyEnd - copyStart);
            g_bufferPool->put(pageOffset, pagePtr);
        }
    }
}

template <typename K, typename V>
typename Tree<K, V>::NodeHandle Tree<K, V>::readNodeCached(Offset addr) const {
    if (!g_bufferPool->enabled())
        return readNode(addr); // one raw block read, identical to the pre-buffer-pool path
    NodeHandle nh;
    nh.addr = addr;
    nh.blockAddr = addr / kPageSize * kPageSize;
    nh.hasBlock = false; // only the header comes from the cache; items are always read raw
    cachedReadRange(reinterpret_cast<char*>(&nh.header), addr, sizeof(NodeHeader));
    nh.layout = NodeLayout<K, V>::place(addr, nh.header.numItems);
    return nh;
}

template <typename K, typename V>
void Tree<K, V>::writeHeaderFields(Offset addr, const NodeHeader& header) const {
    NodeHeader h = header; // FileManager::write wants a non-const char*; it never mutates buf
    sm.write(reinterpret_cast<char*>(&h), addr, sizeof(NodeHeader));
}

template <typename K, typename V>
Item<K, V> Tree<K, V>::readItem(const NodeHandle& nh, int64_t pos) const {
    const uint64_t itemAddr = NodeLayout<K, V>::itemAddr(nh.layout, pos);
    Item<K, V> item;
    if (nh.hasBlock && itemAddr >= nh.blockAddr && itemAddr + kItemSize<K, V> <= nh.blockAddr + kPageSize) {
        std::memcpy(&item, nh.block + (itemAddr - nh.blockAddr), kItemSize<K, V>);
        return item;
    }
    alignas(kPageSize) char block[kPageSize];
    const uint64_t blockAddr = itemAddr / kPageSize * kPageSize;
    sm.read(block, blockAddr, kPageSize);
    std::memcpy(&item, block + (itemAddr - blockAddr), kItemSize<K, V>);
    return item;
}

// find()-only twin of readItem() above, going through the buffer pool. Always
// called with a readNodeCached()-built handle (hasBlock == false), so there's no "already in
// nh.block" shortcut to preserve -- goes straight through cachedReadRange() unconditionally.
//
// With the buffer pool disabled, this still costs one small, precise cachedReadRange() read
// (~kItemSize bytes) rather than readItem()'s whole-kPageSize-block fallback for items outside
// the header's embedded block -- about half the read() bytes for find(). Only the read size
// differs, not correctness.
template <typename K, typename V>
Item<K, V> Tree<K, V>::readItemCached(const NodeHandle& nh, int64_t pos) const {
    const uint64_t itemAddr = NodeLayout<K, V>::itemAddr(nh.layout, pos);
    Item<K, V> item;
    cachedReadRange(reinterpret_cast<char*>(&item), itemAddr, kItemSize<K, V>);
    return item;
}

template <typename K, typename V>
void Tree<K, V>::writeItem(const NodeHandle& nh, int64_t pos, const Item<K, V>& item) const {
    Item<K, V> it = item;
    sm.write(reinterpret_cast<char*>(&it), NodeLayout<K, V>::itemAddr(nh.layout, pos), kItemSize<K, V>);
}

template <typename K, typename V>
std::vector<Item<K, V>> Tree<K, V>::readAllItems(const NodeHandle& nh) const {
    return readItemsRange(nh, 0, nh.header.numItems);
}

template <typename K, typename V>
std::vector<Item<K, V>> Tree<K, V>::readItemsRange(const NodeHandle& nh, int64_t start, int64_t count) const {
    constexpr uint64_t IT = kItemSize<K, V>;
    constexpr int64_t perBlock = kItemsPerBlock<K, V>;
    std::vector<Item<K, V>> items(static_cast<size_t>(count));
    const NodeLayout<K, V>& l = nh.layout;
    int64_t done = 0;

    // Items [0, c1) live in the header's own block: already in nh.block when the handle has it,
    // else one raw read of just that run.
    if (start < l.c1) {
        const int64_t n = std::min<int64_t>(count, l.c1 - start);
        const uint64_t runAddr = l.itemsStart + static_cast<uint64_t>(start) * IT;
        if (nh.hasBlock)
            std::memcpy(items.data(), nh.block + (runAddr - nh.blockAddr), static_cast<size_t>(n) * IT);
        else
            sm.read(reinterpret_cast<char*>(items.data()), runAddr, static_cast<size_t>(n) * IT);
        done = n;
    }

    // The rest sit in consecutive full blocks: read them in bounded multi-block spans.
    constexpr int64_t kSpanBlocks = 256;
    std::vector<char> span;
    while (done < count) {
        const int64_t r0 = start + done - l.c1;                // index past the header block
        const int64_t blockIdx = r0 / perBlock;
        const int64_t inSpan = std::min<int64_t>(count - done, kSpanBlocks * perBlock - r0 % perBlock);
        const int64_t rLast = r0 + inSpan - 1;
        const uint64_t spanAddr = NodeLayout<K, V>::itemAddr(l, l.c1 + blockIdx * perBlock);
        const uint64_t spanBytes = static_cast<uint64_t>(rLast / perBlock - blockIdx) * kPageSize +
                                   static_cast<uint64_t>(rLast % perBlock + 1) * IT;
        span.resize(spanBytes);
        sm.read(span.data(), spanAddr, spanBytes);
        for (int64_t r = r0; r <= rLast; r++) {
            const uint64_t off = static_cast<uint64_t>(r / perBlock - blockIdx) * kPageSize +
                                 static_cast<uint64_t>(r % perBlock) * IT;
            std::memcpy(&items[static_cast<size_t>(done++)], span.data() + off, IT);
        }
    }
    return items;
}

// scanFrom()-only twin of readItemsRange() above. Identical shape, both sm.read() calls swapped
// for cachedReadRange(). Since kScanBatchItems is one block, a call here is bounded to roughly
// single-page granularity, where per-page caching pays off (see cachedReadRange's comment).
// Always called with a readNodeCached()-built
// handle (hasBlock == false), so -- same reasoning as readItemCached() -- there's no "already in
// nh.block" shortcut to preserve for the [0, c1) run either.
template <typename K, typename V>
std::vector<Item<K, V>> Tree<K, V>::readItemsRangeCached(const NodeHandle& nh, int64_t start, int64_t count) const {
    constexpr uint64_t IT = kItemSize<K, V>;
    constexpr int64_t perBlock = kItemsPerBlock<K, V>;
    std::vector<Item<K, V>> items(static_cast<size_t>(count));
    const NodeLayout<K, V>& l = nh.layout;
    int64_t done = 0;

    if (start < l.c1) {
        const int64_t n = std::min<int64_t>(count, l.c1 - start);
        const uint64_t runAddr = l.itemsStart + static_cast<uint64_t>(start) * IT;
        cachedReadRange(reinterpret_cast<char*>(items.data()), runAddr, static_cast<size_t>(n) * IT);
        done = n;
    }

    constexpr int64_t kSpanBlocks = 256;
    std::vector<char> span;
    while (done < count) {
        const int64_t r0 = start + done - l.c1;
        const int64_t blockIdx = r0 / perBlock;
        const int64_t inSpan = std::min<int64_t>(count - done, kSpanBlocks * perBlock - r0 % perBlock);
        const int64_t rLast = r0 + inSpan - 1;
        const uint64_t spanAddr = NodeLayout<K, V>::itemAddr(l, l.c1 + blockIdx * perBlock);
        const uint64_t spanBytes = static_cast<uint64_t>(rLast / perBlock - blockIdx) * kPageSize +
                                   static_cast<uint64_t>(rLast % perBlock + 1) * IT;
        span.resize(spanBytes);
        cachedReadRange(span.data(), spanAddr, spanBytes);
        for (int64_t r = r0; r <= rLast; r++) {
            const uint64_t off = static_cast<uint64_t>(r / perBlock - blockIdx) * kPageSize +
                                 static_cast<uint64_t>(r % perBlock) * IT;
            std::memcpy(&items[static_cast<size_t>(done++)], span.data() + off, IT);
        }
    }
    return items;
}

// -------------------------------------------------------------------------------------------
// Space management
// -------------------------------------------------------------------------------------------

template <typename K, typename V>
void Tree<K, V>::freeNode(Offset addr, int64_t numItems) {
    space.release(addr, NodeLayout<K, V>::place(addr, numItems).end);
}

// -------------------------------------------------------------------------------------------
// predict_pos -- ported from storage_management.h exactly, including its "compute the
// slope*key product in long double, but compare/clamp on a double" quirk. The
// std::numeric_limits<int64_t>::max()/2 guard mirrors the reference's own
// std::numeric_limits<int>::max()/2 guard, widened for this port's int64_t position type --
// same intent (avoid UB narrowing an out-of-range double into the position type).
// -------------------------------------------------------------------------------------------

template <typename K, typename V>
int64_t Tree<K, V>::predictPos(const NodeHeader& header, const K& key) {
    double v = header.slope * static_cast<long double>(key) + header.intercept;
    int64_t pos;
    if (v > static_cast<double>(std::numeric_limits<int64_t>::max()) / 2.0)
        pos = header.numItems - 1;
    else if (v < 0)
        pos = 0;
    else
        pos = std::min<int64_t>(header.numItems - 1, static_cast<int64_t>(v));
    return pos;
}

// -------------------------------------------------------------------------------------------
// FMCD node construction
// -------------------------------------------------------------------------------------------

template <typename K, typename V>
std::unique_ptr<typename Tree<K, V>::PendingNode>
Tree<K, V>::buildNodeTwo(K key1, V value1, K key2, V value2) const {
    if (key1 > key2) {
        std::swap(key1, key2);
        std::swap(value1, value2);
    }
    auto node = std::make_unique<PendingNode>();
    NodeHeader& h = node->header;
    h.numItems = 8;
    h.size = 2;
    h.buildSize = 2;
    h.numInserts = 0;
    h.numInsertToData = 0;
    h.fixed = 0;

    // Reference's own build_node_two: anchors at slots num_items/3 and num_items*2/3, with the
    // integer division truncation ported exactly (8/3 == 2, 8*2/3 == 5).
    const long double mid1Key = static_cast<long double>(key1);
    const long double mid2Key = static_cast<long double>(key2);
    const double mid1Target = static_cast<double>(8 / 3);
    const double mid2Target = static_cast<double>(8 * 2 / 3);
    h.slope = static_cast<double>((mid2Target - mid1Target) / (mid2Key - mid1Key));
    h.intercept = mid1Target - static_cast<long double>(h.slope) * mid1Key;

    node->items.resize(8); // value-initialized -> all tag == EMPTY (0)
    int64_t pos1 = predictPos(h, key1);
    node->items[static_cast<size_t>(pos1)].tag = ItemTag::DATA;
    node->items[static_cast<size_t>(pos1)].data.key = key1;
    node->items[static_cast<size_t>(pos1)].data.value = value1;
    int64_t pos2 = predictPos(h, key2);
    node->items[static_cast<size_t>(pos2)].tag = ItemTag::DATA;
    node->items[static_cast<size_t>(pos2)].data.key = key2;
    node->items[static_cast<size_t>(pos2)].data.value = value2;
    return node;
}

// Minimal 0- or 1-key node, used for an empty tree and for a subtree that a rebuild finds
// empty/singleton after collection (not reachable from the reference's own bulk_load_disk,
// which is never called with size < 2 -- ported as this port's own explicit edge-case fix for
// bulk_load_disk's unguarded keys[size-2] read for size == 1).
template <typename K, typename V>
std::unique_ptr<typename Tree<K, V>::PendingNode> Tree<K, V>::makeTrivialNode() {
    auto node = std::make_unique<PendingNode>();
    node->header.numItems = 1;
    node->header.size = 0;
    node->header.buildSize = 0;
    node->header.numInserts = 0;
    node->header.numInsertToData = 0;
    node->header.slope = 0.0;
    node->header.intercept = 0.0L;
    node->header.fixed = 0;
    node->items.resize(1);
    return node;
}

template <typename K, typename V>
std::unique_ptr<typename Tree<K, V>::PendingNode>
Tree<K, V>::buildNode(const K* keys, const V* values, int64_t size) const {
    if (size == 2)
        return buildNodeTwo(keys[0], values[0], keys[1], values[1]);

    auto node = std::make_unique<PendingNode>();
    NodeHeader& h = node->header;
    h.size = size;
    h.buildSize = size;
    h.numInserts = 0;
    h.numInsertToData = 0;
    h.fixed = (size > 1'000'000) ? 1 : 0;

    // compute_gap_count, ported exactly.
    const int64_t gapCount = (size >= 1'000'000) ? 1 : (size >= 100'000) ? 2 : 5;
    const int64_t L = size * (gapCount + 1);

    // FMCD displacement search, ported exactly (including Ut's own "long double math, double
    // storage" truncation).
    auto computeUt = [&](int64_t d) -> double {
        long double num = static_cast<long double>(keys[size - 1 - d]) - static_cast<long double>(keys[d]);
        long double denom = static_cast<long double>(L - 2);
        return static_cast<double>(num / denom + 1e-6L);
    };
    int64_t D = 1;
    double ut = computeUt(D);
    int64_t i = 0;
    while (i < size - 1 - D) {
        while (i + D < size && static_cast<double>(keys[i + D] - keys[i]) >= ut)
            i++;
        if (i + D >= size)
            break;
        D++;
        if (D * 3 > size)
            break;
        ut = computeUt(D);
    }

    if (D * 3 <= size) {
        h.slope = 1.0 / ut;
        h.intercept = (static_cast<long double>(L) -
                       static_cast<long double>(h.slope) *
                           (static_cast<long double>(keys[size - 1 - D]) + static_cast<long double>(keys[D]))) /
                      2.0L;
        h.numItems = L;
    } else {
        const int64_t mid1Pos = (size - 1) / 3;
        const int64_t mid2Pos = (size - 1) * 2 / 3;
        const long double mid1Key =
            (static_cast<long double>(keys[mid1Pos]) + static_cast<long double>(keys[mid1Pos + 1])) / 2.0L;
        const long double mid2Key =
            (static_cast<long double>(keys[mid2Pos]) + static_cast<long double>(keys[mid2Pos + 1])) / 2.0L;
        h.numItems = size * (gapCount + 1);
        const double mid1Target = static_cast<double>(mid1Pos * (gapCount + 1) + (gapCount + 1) / 2);
        const double mid2Target = static_cast<double>(mid2Pos * (gapCount + 1) + (gapCount + 1) / 2);
        h.slope = static_cast<double>((mid2Target - mid1Target) / (mid2Key - mid1Key));
        h.intercept = mid1Target - static_cast<long double>(h.slope) * mid1Key;
    }

    node->items.resize(static_cast<size_t>(h.numItems)); // value-initialized -> all EMPTY

    // Partition keys by predicted slot: a singleton run becomes DATA; a multi-key run (a model
    // collision) becomes CHILD, recursively FMCD-built over just that sub-range.
    int64_t itemI = predictPos(h, keys[0]);
    int64_t offset = 0;
    while (offset < size) {
        int64_t next = offset + 1;
        int64_t nextI = -1;
        while (next < size) {
            nextI = predictPos(h, keys[next]);
            if (nextI == itemI)
                next++;
            else
                break;
        }
        if (next == offset + 1) {
            Item<K, V>& item = node->items[static_cast<size_t>(itemI)];
            item.tag = ItemTag::DATA;
            item.data.key = keys[offset];
            item.data.value = values[offset];
        } else {
            node->items[static_cast<size_t>(itemI)].tag = ItemTag::CHILD;
            auto child = buildNode(keys + offset, values + offset, next - offset);
            node->children.emplace_back(itemI, std::move(child));
        }
        if (next >= size)
            break;
        itemI = nextI;
        offset = next;
    }

    return node;
}

template <typename K, typename V>
uint64_t Tree<K, V>::subtreeRawBytes(const PendingNode& node) {
    uint64_t bytes = kNodeHeaderSize + static_cast<uint64_t>(node.header.numItems) * kItemSize<K, V>;
    for (const auto& entry : node.children)
        bytes += subtreeRawBytes(*entry.second);
    return bytes;
}

template <typename K, typename V>
uint64_t Tree<K, V>::subtreeEnd(const PendingNode& node, uint64_t cursor) {
    cursor = NodeLayout<K, V>::place(cursor, node.header.numItems).end;
    for (const auto& entry : node.children)
        cursor = subtreeEnd(*entry.second, cursor);
    return cursor;
}

template <typename K, typename V>
uint64_t Tree<K, V>::assignAddresses(PendingNode& node, uint64_t cursor) {
    const NodeLayout<K, V> l = NodeLayout<K, V>::place(cursor, node.header.numItems);
    node.addr = l.addr;
    cursor = l.end;
    for (auto& entry : node.children) {
        cursor = assignAddresses(*entry.second, cursor);
        Item<K, V>& slot = node.items[static_cast<size_t>(entry.first)];
        slot.tag = ItemTag::CHILD;
        slot.child = entry.second->addr;
    }
    return cursor;
}

template <typename K, typename V>
Offset Tree<K, V>::writeSubtree(PendingNode& root) {
    const Offset start = space.reserve(subtreeRawBytes(root), [&root](uint64_t s) { return subtreeEnd(root, s); });
    assignAddresses(root, start);

    // Stream the subtree's bytes out in large sequential writes; the gaps NodeLayout leaves
    // (header-to-items pad, block tails, skipped block remainders) are zero-filled so each flush
    // is one contiguous write.
    constexpr size_t kFlushBytes = 8u << 20;
    std::vector<char> buf;
    buf.reserve(kFlushBytes + kPageSize);
    uint64_t bufStart = 0;
    auto flush = [&]() {
        if (!buf.empty())
            sm.write(buf.data(), bufStart, buf.size());
        bufStart += buf.size();
        buf.clear();
    };
    auto emit = [&](uint64_t addr, const void* data, size_t len) {
        if (buf.empty())
            bufStart = addr;
        else if (addr > bufStart + buf.size())
            buf.resize(static_cast<size_t>(addr - bufStart), 0);
        const char* p = static_cast<const char*>(data);
        buf.insert(buf.end(), p, p + len);
        if (buf.size() >= kFlushBytes)
            flush();
    };

    // Preorder, the same order assignAddresses walked, so addresses only ever grow.
    std::vector<PendingNode*> stack{&root};
    while (!stack.empty()) {
        PendingNode* node = stack.back();
        stack.pop_back();
        const int64_t numItems = node->header.numItems;
        const NodeLayout<K, V> l = NodeLayout<K, V>::place(node->addr, numItems);
        emit(l.addr, &node->header, sizeof(NodeHeader));
        int64_t pos = std::min<int64_t>(l.c1, numItems);
        if (pos > 0)
            emit(l.itemsStart, node->items.data(), static_cast<size_t>(pos) * kItemSize<K, V>);
        while (pos < numItems) { // one run per full block
            const int64_t run = std::min<int64_t>(kItemsPerBlock<K, V>, numItems - pos);
            emit(NodeLayout<K, V>::itemAddr(l, pos), node->items.data() + pos, static_cast<size_t>(run) * kItemSize<K, V>);
            pos += run;
        }
        for (auto it = node->children.rbegin(); it != node->children.rend(); ++it)
            stack.push_back(it->second.get());
    }
    flush();
    return root.addr;
}

// -------------------------------------------------------------------------------------------
// bulkLoad / find / remove
// -------------------------------------------------------------------------------------------

template <typename K, typename V>
void Tree<K, V>::bulkLoad(std::vector<std::pair<K, V>>& data) {
    std::unique_ptr<PendingNode> pending;
    if (data.empty()) {
        pending = makeTrivialNode();
    } else if (data.size() == 1) {
        pending = makeTrivialNode();
        pending->header.size = 1;
        pending->header.buildSize = 1;
        pending->items[0].tag = ItemTag::DATA;
        pending->items[0].data.key = data[0].first;
        pending->items[0].data.value = data[0].second;
    } else {
        std::vector<K> keys(data.size());
        std::vector<V> values(data.size());
        for (size_t i = 0; i < data.size(); i++) {
            keys[i] = data[i].first;
            values[i] = data[i].second;
        }
        pending = buildNode(keys.data(), values.data(), static_cast<int64_t>(data.size()));
    }
    space.reset(); // a bulk load replaces the whole tree: start the file over
    root = writeSubtree(*pending);
}

template <typename K, typename V>
bool Tree<K, V>::find(const K& key, V& value) const {
    Offset addr = root;
    for (;;) {
        NodeHandle nh = readNodeCached(addr);
        int64_t pos = predictPos(nh.header, key);
        Item<K, V> item = readItemCached(nh, pos);
        if (item.tag == ItemTag::EMPTY)
            return false;
        if (item.tag == ItemTag::DATA) {
            if (item.data.key == key) {
                value = item.data.value;
                return true;
            }
            return false;
        }
        addr = item.child;
    }
}

template <typename K, typename V>
bool Tree<K, V>::remove(const K& key) const {
    (void)key;
    assert(false && "LIPP::Tree::remove is not implemented -- matches every other learned-index "
                     "port's own explicit non-goal here (no real deletion support)");
    return false;
}

// -------------------------------------------------------------------------------------------
// insert -- ported from insertv2's control flow (descend recording the path, place directly on
// an EMPTY slot or spin off a build_node_two on a DATA collision, bump every path node's
// size/numInserts/numInsertToData, then rebuild the first node on the path whose accumulated
// counts cross the threshold). Includes an upsert fix (a real reference bug: literal
// duplicate-key inserts were never detected there) -- no revert bookkeeping is needed for it
// since the existence check happens before any header field is ever mutated.
// -------------------------------------------------------------------------------------------

template <typename K, typename V>
bool Tree<K, V>::insert(const K& key, const V& value) {
    std::vector<PathEntry> path;
    Offset addr = root;
    int insertToData = 0;

    for (;;) {
        NodeHandle nh = readNode(addr);
        int64_t pos = predictPos(nh.header, key);
        Item<K, V> item = readItem(nh, pos);
        path.push_back(PathEntry{addr, nh.header, pos});

        if (item.tag == ItemTag::EMPTY) {
            item.tag = ItemTag::DATA;
            item.data.key = key;
            item.data.value = value;
            writeItem(nh, pos, item);
            insertToData = 0;
            break;
        } else if (item.tag == ItemTag::DATA) {
            if (item.data.key == key) {
                // Upsert: no new key anywhere in the tree, so no path bookkeeping is touched at
                // all -- just overwrite the value in place.
                item.data.value = value;
                writeItem(nh, pos, item);
                return false;
            }
            auto twoNode = buildNodeTwo(item.data.key, item.data.value, key, value);
            Offset newAddr = writeSubtree(*twoNode);
            Item<K, V> childItem{};
            childItem.tag = ItemTag::CHILD;
            childItem.child = newAddr;
            writeItem(nh, pos, childItem);
            insertToData = 1;
            break;
        } else {
            addr = item.child;
        }
    }

    for (auto& p : path) {
        p.header.size += 1;
        p.header.numInserts += 1;
        p.header.numInsertToData += insertToData;
        writeHeaderFields(p.addr, p.header);
    }

    // Rebuild-trigger scan, root-to-leaf, first qualifying node wins (matches insertv2 exactly).
    for (size_t idx = 0; idx < path.size(); idx++) {
        const NodeHeader& h = path[idx].header;
        bool needRebuild = !h.fixed && h.size >= h.buildSize * 4 && h.size >= 64 &&
                            h.numInsertToData * 10 >= h.numInserts;
        if (needRebuild) {
            rebuildSubtree(path, idx);
            break;
        }
    }
    return true;
}

template <typename K, typename V>
void Tree<K, V>::collectAndFree(Offset addr, std::vector<K>& keys, std::vector<V>& values) {
    NodeHandle nh = readNode(addr);
    std::vector<Item<K, V>> items = readAllItems(nh);
    for (const auto& item : items) {
        if (item.tag == ItemTag::DATA) {
            keys.push_back(item.data.key);
            values.push_back(item.data.value);
        } else if (item.tag == ItemTag::CHILD) {
            collectAndFree(item.child, keys, values);
        }
    }
    freeNode(addr, nh.header.numItems);
}

template <typename K, typename V>
void Tree<K, V>::rebuildSubtree(std::vector<PathEntry>& path, size_t i) {
    Offset addr = path[i].addr;
    std::vector<K> keys;
    std::vector<V> values;
    keys.reserve(static_cast<size_t>(std::max<int64_t>(path[i].header.size, 0)));
    values.reserve(static_cast<size_t>(std::max<int64_t>(path[i].header.size, 0)));
    collectAndFree(addr, keys, values);

    std::unique_ptr<PendingNode> pending;
    if (keys.empty()) {
        pending = makeTrivialNode();
    } else if (keys.size() == 1) {
        pending = makeTrivialNode();
        pending->header.size = 1;
        pending->header.buildSize = 1;
        pending->items[0].tag = ItemTag::DATA;
        pending->items[0].data.key = keys[0];
        pending->items[0].data.value = values[0];
    } else {
        pending = buildNode(keys.data(), values.data(), static_cast<int64_t>(keys.size()));
    }
    Offset newAddr = writeSubtree(*pending);

    if (i == 0) {
        root = newAddr;
    } else {
        NodeHandle parent = readNode(path[i - 1].addr);
        Item<K, V> childItem{};
        childItem.tag = ItemTag::CHILD;
        childItem.child = newAddr;
        writeItem(parent, path[i - 1].pos, childItem);
    }
}

// -------------------------------------------------------------------------------------------
// scan -- ported from range_core_len's recursive descend-then-sweep shape. The reference's own
// range_core_len reads exactly one block at a time (read_block() once per loop iteration,
// advancing to the next block only once the current one is exhausted and more results are still
// needed) -- no larger pre-fetch at all. A larger fixed pre-fetch (e.g. 32 blocks) over-reads
// badly: a small-`num` scan landing near the front of a node with hundreds of thousands of slots
// would read ~75x more data than scanRange=100 needs.
// -------------------------------------------------------------------------------------------

template <typename K, typename V>
void Tree<K, V>::scanFrom(Offset addr, const K& key, bool sat, int num, std::vector<V>& results) const {
    if (static_cast<int>(results.size()) >= num)
        return;
    NodeHandle nh = readNodeCached(addr);
    constexpr int64_t kScanBatchItems = kItemsPerBlock<K, V>; // one block per batch, matching the
                                                               // reference's own range_core_len

    int64_t start = 0;
    if (!sat) {
        int64_t lowerPos = predictPos(nh.header, key);
        Item<K, V> it = readItemCached(nh, lowerPos);
        if (it.tag == ItemTag::CHILD) {
            scanFrom(it.child, key, false, num, results);
        } else if (it.tag == ItemTag::DATA && it.data.key >= key) {
            results.push_back(it.data.value);
        }
        if (static_cast<int>(results.size()) >= num)
            return;
        start = lowerPos + 1;
    }

    int64_t i = start;
    while (i < nh.header.numItems) {
        int64_t batch = std::min<int64_t>(kScanBatchItems, nh.header.numItems - i);
        std::vector<Item<K, V>> items = readItemsRangeCached(nh, i, batch);
        for (const auto& item : items) {
            if (item.tag == ItemTag::DATA) {
                results.push_back(item.data.value);
            } else if (item.tag == ItemTag::CHILD) {
                scanFrom(item.child, key, true, num, results);
            }
            if (static_cast<int>(results.size()) >= num)
                return;
        }
        i += batch;
    }
}

template <typename K, typename V>
int Tree<K, V>::scan(const K& key, int num, std::vector<V>& results) const {
    results.clear();
    if (num <= 0)
        return 0;
    results.reserve(static_cast<size_t>(num));
    scanFrom(root, key, false, num, results);
    return static_cast<int>(results.size());
}

// -------------------------------------------------------------------------------------------
// Tree walk -- shared by footprint/footprintBreakdown/height/utilization/print. This port's own
// leaf/non-leaf classification, per slot: CHILD slots are "non-leaf", DATA/EMPTY slots "leaf".
// -------------------------------------------------------------------------------------------

template <typename K, typename V>
void Tree<K, V>::walkTree(Offset addr, int depth, WalkStats& stats) const {
    NodeHandle nh = readNode(addr);
    stats.maxDepth = std::max(stats.maxDepth, depth);
    stats.numItemSlots += nh.header.numItems;

    const uint64_t nodeBytes = nh.layout.end - addr; // the node's packed extent, incl. its own pad/block tails

    std::vector<Item<K, V>> items = readAllItems(nh);
    int64_t childSlots = 0;
    for (const auto& item : items) {
        if (item.tag == ItemTag::DATA) {
            stats.numKeys += 1;
        } else if (item.tag == ItemTag::CHILD) {
            childSlots += 1;
            walkTree(item.child, depth + 1, stats);
        }
    }
    // LIPP keeps data in every node, so classify per slot rather than per node: CHILD slots are
    // non-leaf, DATA and EMPTY slots (data, or room for it) are leaf. The node's own overhead
    // (header, pad, block tails) goes to whichever kind holds the majority of its slots.
    const int64_t numItems = nh.header.numItems;
    const uint64_t childBytes = static_cast<uint64_t>(childSlots) * kItemSize<K, V>;
    const uint64_t dataBytes = static_cast<uint64_t>(numItems - childSlots) * kItemSize<K, V>;
    const uint64_t overhead = nodeBytes - childBytes - dataBytes;
    stats.nonLeafBytes += childBytes;
    stats.leafBytes += dataBytes;
    if (2 * childSlots > numItems)
        stats.nonLeafBytes += overhead;
    else
        stats.leafBytes += overhead;
}

template <typename K, typename V>
int Tree<K, V>::height() const {
    WalkStats stats;
    walkTree(root, 1, stats);
    return stats.maxDepth;
}

template <typename K, typename V>
uint64_t Tree<K, V>::footprint() const {
    WalkStats stats;
    walkTree(root, 1, stats);
    return stats.leafBytes + stats.nonLeafBytes;
}

template <typename K, typename V>
FootprintBreakdown Tree<K, V>::footprintBreakdown() const {
    WalkStats stats;
    walkTree(root, 1, stats);
    return FootprintBreakdown{stats.leafBytes, stats.nonLeafBytes};
}

template <typename K, typename V>
double Tree<K, V>::utilization() const {
    WalkStats stats;
    walkTree(root, 1, stats);
    if (stats.numItemSlots == 0)
        return 0.0;
    return static_cast<double>(stats.numKeys) / static_cast<double>(stats.numItemSlots);
}

template <typename K, typename V>
void Tree<K, V>::print() const {
    WalkStats stats;
    walkTree(root, 1, stats);
    std::cout << "LIPP: height=" << stats.maxDepth << " keys=" << stats.numKeys
              << " slots=" << stats.numItemSlots
              << " footprint=" << (stats.leafBytes + stats.nonLeafBytes) << " bytes" << std::endl;
}

template class Tree<Key, Value>;

} // namespace LIPP
