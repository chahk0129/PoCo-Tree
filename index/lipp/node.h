#pragma once

#include "system/global.h"
#include <algorithm>
#include <cstdint>
#include <vector>

namespace LIPP {

// One on-disk item slot within a node's item array -- ported from storage_management.h's ItemD.
// tag distinguishes an empty slot (never written), a pointer to a child node (a model collision
// was resolved one level deeper), or an actual (key,value) pair stored directly in this node's
// own array -- LIPP's core idea: most keys live directly in a model-indexed slot, not behind a
// separate leaf level.
enum class ItemTag : uint8_t { EMPTY = 0, CHILD = 1, DATA = 2 };

template <typename K, typename V>
struct Item {
    ItemTag tag;
    union {
        struct {
            K key;
            V value;
        } data;
        Offset child; // valid iff tag == CHILD: the child node's header address (see NodeHeader)
    };
} __attribute__((packed));

// Fixed-size on-disk node header. Ported from storage_management.h's NodeHeaderD, minus two
// fields confirmed dead in the reference (`is_two`, and the always-zero BUILD_LR_REMAIN-derived
// bookkeeping) and `empty_size2`, which NodeLayout derives from the node's address.
struct NodeHeader {
    uint8_t fixed;    // permanently exempt from rebuild once true (reference: size > 1e6 at build)
    int64_t size;             // # real keys in this node's whole subtree (reference: .size)
    int64_t buildSize;        // size as of this node's last (re)build (reference: .build_size)
    int64_t numInserts;       // # insert()s routed through this node since last (re)build
    int64_t numInsertToData;  // # of those that caused a conflict (new child) somewhere below
    int64_t numItems;         // L, the item array length (reference: .num_items)
    double slope;
    long double intercept; // long double, matching the reference's own field type exactly (needed
                            // for predict_pos precision at large key values)
} __attribute__((packed));

template <typename K, typename V>
constexpr size_t kItemSize = sizeof(Item<K, V>);

static constexpr uint64_t kNodeHeaderSize = sizeof(NodeHeader);

// Full blocks of a node's item array hold this many items each (the block's tail remainder,
// kPageSize % kItemSize bytes, is left unused so no item straddles a block boundary).
template <typename K, typename V>
constexpr int64_t kItemsPerBlock = static_cast<int64_t>(kPageSize / kItemSize<K, V>);

// On-disk placement of one node (storage_management.h's _write_node_internal). Nodes are packed
// back to back in kPageSize blocks:
//   1. if fewer than kNodeHeaderSize bytes remain in the cursor's block, skip to the next block,
//      so a header never straddles a block boundary;
//   2. header at the cursor, then `pad` bytes so the rest of that block is a whole number of
//      items, then the first c1 items fill it (c1 = 0 if the items start on a block boundary);
//   3. the remaining items go kItemsPerBlock per block in whole, block-aligned blocks (the last
//      one partial), and the cursor continues right after the last item.
// A lookup reads the header's block and, only if the predicted slot lies further, one more block.
template <typename K, typename V>
struct NodeLayout {
    uint64_t addr;       // header address (cursor after the step-1 skip)
    uint64_t itemsStart; // address of item 0
    int64_t c1;          // items that fit in the header's own block (cap of the block, not of numItems)
    uint64_t end;        // first byte after the node

    static NodeLayout place(uint64_t cursor, int64_t numItems) {
        constexpr uint64_t B = kPageSize;
        constexpr uint64_t IT = kItemSize<K, V>;
        NodeLayout l;
        if (B - cursor % B < kNodeHeaderSize)
            cursor += B - cursor % B;
        l.addr = cursor;
        uint64_t s = cursor + kNodeHeaderSize;
        if (s % B != 0)
            s += (B - s % B) % IT; // pad
        l.itemsStart = s;
        l.c1 = (s % B == 0) ? 0 : static_cast<int64_t>((B - s % B) / IT);
        const int64_t first = std::min<int64_t>(l.c1, numItems);
        const int64_t rest = numItems - first;
        uint64_t e = s + static_cast<uint64_t>(first) * IT;
        if (rest > 0) // e is block-aligned here: the first c1 items exactly fill the header's block
            e += static_cast<uint64_t>(rest / kItemsPerBlock<K, V>) * B + static_cast<uint64_t>(rest % kItemsPerBlock<K, V>) * IT;
        l.end = e;
        return l;
    }

    // Byte address of item `pos` (pos < numItems) of the node whose header is at `addr`.
    static uint64_t itemAddr(const NodeLayout& l, int64_t pos) {
        if (pos < l.c1)
            return l.itemsStart + static_cast<uint64_t>(pos) * kItemSize<K, V>;
        const uint64_t base = (l.itemsStart + kPageSize - 1) / kPageSize * kPageSize; // first full block
        const int64_t r = pos - l.c1;
        return base + static_cast<uint64_t>(r / kItemsPerBlock<K, V>) * kPageSize +
               static_cast<uint64_t>(r % kItemsPerBlock<K, V>) * kItemSize<K, V>;
    }
};

} // namespace LIPP
