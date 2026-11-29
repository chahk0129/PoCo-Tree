#pragma once

#include "index/poco_tree_compressed/common.h"
#include "system/manager.h"
#include "util/buffer.h"

namespace PocoTreeCompressed {

// Result of a single-page insert attempt on a compressed page. Unlike btree_compressed's
// NodeOperation::SPLIT (whose caller never re-receives the key/value -- split() just divides the
// already-mutated node), this design's rebalance path (balanceLeafNode -> collectData) explicitly
// re-splices the ORIGINAL key/value into the ORIGINAL, pre-insertion page. So a page-level insert
// here must be fully speculative: build the candidate in scratch space, check its *exact* encoded
// size, and only touch real page bytes if it fits. NEEDS_BALANCE means the page was left
// byte-for-byte untouched -- never a partial/estimated commit -- so the caller can safely hand the
// same key/value to balanceLeafNode without risking a duplicate insert.
enum class InsertResult {
    UPDATED,
    INSERTED,
    NEEDS_BALANCE,
};

class Node {
public:
    Node(NodeType type, int numPages=1)
        : type(type), numPages(static_cast<uint8_t>(numPages)) { }

    NodeType getType() const { return type; }
    int getNumPages() const { return numPages; }
    void setType(NodeType nodeType) { type = nodeType; }
    void setNumPages(int pages) { numPages = static_cast<uint8_t>(pages); }

protected:
    NodeType type;
    // uint8_t: real page-span (LeafNode/InternalNode's "how many pages this block spans", and
    // RootNode's own always-1) is bounded by kMaxPages (32). RootNode used to reuse this same
    // field for its much larger entry count (up to kMaxCap=510) via getCount()/setCount() -- it
    // now has its own dedicated `count` field for that (see root_node.h), so this field is free
    // to shrink to its true bound.
    uint8_t numPages;
} __attribute__((packed));

} // namespace PocoTreeCompressed
