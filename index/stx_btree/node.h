#pragma once
#include "system/global.h"

namespace StxBTree {

// Ported from a disk-based stx-btree reference implementation's utility.h + b_tree.h (the
// ALL_DISK-mode mechanism specifically -- that file also has a
// LEAF_DISK/ROOT_MEMORY hybrid mode that keeps routing in an actual in-memory stx::btree_multimap
// instead; not used here). Field names/layout kept as close to the source as the
// PageID/template conventions here allow -- no rebalancing/rotation/merge machinery, matching that
// module's own delete_key() (always returns true, no real deletion).

static constexpr char kInnerNodeType = 0;
static constexpr char kLeafNodeType = 1;

// Both headers have the identical field layout in the source too (InnerNodeHeader/LeaftNodeHeader
// are separate typedefs of the same four fields) -- kept as two distinct structs here for the
// same reason: they're conceptually different node kinds even though the bytes match.
struct InnerNodeHeader {
    char node_type;
    short item_count;
    PageID next_block_id;
    int level;
};

struct LeaftNodeHeader {
    char node_type;
    short item_count;
    PageID next_block_id;
    int level;
};

template <typename K>
struct InnerNodeIterm {
    K key;
    PageID block_id;
};

template <typename K, typename V>
struct LeafNodeIterm {
    K key;
    V value;
};

static constexpr int kAddNewEntry = 1;
static constexpr int kNoOperation = 2;

template <typename K>
struct BuildStatus {
    int status;
    InnerNodeIterm<K> ini;
    int level;
    int added_block;
};

} // namespace StxBTree
