#pragma once
#include "index/stx_btree/node.h"
#include "system/file.h"
#include "system/page_table.h"
#include <cstdint>
#include <string>
#include <tuple>

namespace StxBTree {

// Native disk-based stx-btree port (ALL_DISK mode only) -- see node.h's comment for the source. This is a faithful, structure-preserving port, not a redesign:
// function names (split_node/add_entry_in_node/_search_in_node/insert_key), the flat
// header+item-array node layout, and the exact split/insert bookkeeping (including the
// key/next_block_id "swap trick" that lets a single generic insert-with-shift routine handle both
// "correct an existing entry's now-stale key" and "insert the newly split-off sibling") all match
// the source as closely as this repo's PageID/template conventions allow. No rebalancing/rotation/
// merge -- remove() stays a stub, matching the source's own delete_key() (always returns true).
template <typename K, typename V>
class BTree {
public:
    BTree(std::string indexFile, bool truncate = true);

    // Identifies the exact leaf page + slot a key's entry was found at during find()/findFloor(),
    // so a caller that already knows the key exists can overwrite it via updateAt() -- one page
    // read + one page write -- instead of a second full root-to-leaf insert() descent for what is
    // really just a value update. Valid only until the next structural change to this tree (any
    // insert/split) -- callers must not hold one across such a change.
    struct Cursor {
        PageID blockID = 0;
        int slot = -1;
    };

    void bulkLoad(std::vector<std::pair<K, V>>& data);
    bool insert(const K& key, const V& value);
    bool remove(const K& key);
    bool find(const K& key, V& value);
    // Predecessor lookup: value of the largest stored key <= `key`. `cursorOut`, if non-null, is
    // populated with the exact leaf/slot the match was found at (see tree.cpp's sibling-backup
    // comment for why that isn't always the leaf the main descent landed on).
    bool findFloor(const K& key, V& value, Cursor* cursorOut = nullptr);
    // Overwrites the value at a slot previously located by findFloor() -- one page read + one
    // page write, no tree descent. Caller's responsibility: nothing else may have mutated this
    // tree (any insert/split) between locating `cursor` and calling this.
    void updateAt(const Cursor& cursor, const V& value);
    int scan(const K& key, int num, std::vector<V>& results);

    void print();
    int height();
    uint64_t footprint();
    FootprintBreakdown footprintBreakdown();
    double utilization();
    FileManager::IOStats ioStats() const { return sm.getIOStats(); }
    void resetIOStats() { sm.resetIOStats(); }

private:
    // Node-capacity constants, computed from this repo's kPageSize the way every other module
    // here does (the source instead computes MaxItemInInnerNode/MaxItemInLeafNode from a fixed
    // BlockSize=4096 macro and hardcoded KeyType/ValueType -- same formula, just re-derived per
    // K/V here since this module is templated on them rather than macro-fixed).
    static constexpr int kMaxItemInInnerNode = static_cast<int>((kPageSize - sizeof(InnerNodeHeader)) / sizeof(InnerNodeIterm<K>));
    static constexpr int kMaxItemInLeafNode = static_cast<int>((kPageSize - sizeof(LeaftNodeHeader)) / sizeof(LeafNodeIterm<K, V>));
    // As of stx-btree-0.9, below this many items a linear scan beats binary search -- see
    // _search_in_node's own comment in the source for the citation. Kept as the source's own
    // constant (40), not re-tuned for this repo's page size.
    static constexpr int kSearchThreshold = 40;

    void init(bool truncate);

    // Binary search (falling back to linear search below kSearchThreshold, matching the source
    // exactly -- including its own harmless redundancy: if the linear scan doesn't find an
    // early-exit position, it falls through into the binary search below instead of returning,
    // which still produces the correct answer, just a bit more work in that case). Returns the
    // last index i such that data[i].key < key (or -1 if none) -- i.e. one less than the position
    // the caller should insert at / route into.
    template <typename NodeIterm>
    int _search_in_node(NodeIterm* data, int item_count, const K& key) const;

    // Splits an already-full node (leaf or inner, selected via the NodeHeader/NodeIterm/
    // MaxItermCount template args) after splicing in `new_entry`. `POS`/`is_right_most_inner`
    // (inner-node calls only; always POS=-1, is_right_most_inner=false for leaf calls) identify
    // which existing entry `new_entry`'s key must be swapped with -- see tree.cpp for the full
    // bookkeeping. Returns the promoted (key, new right sibling's PageID) pair for the caller (the
    // parent, or insert() itself at the root) to register.
    template <typename NodeHeader, typename NodeIterm, int MaxItermCount>
    InnerNodeIterm<K> split_node(int POS, PageID block_id, char* block_to_split,
                                  NodeIterm* new_entry, bool is_right_most_inner = false);

    // Inserts `ini` into a not-yet-full node in place (no split). Same POS/is_right_most_inner
    // swap-trick as split_node, for the same reason (an inner-node insert may be "correcting" an
    // existing entry's key rather than a bare insert).
    template <typename NodeHeader, typename NodeIterm>
    void add_entry_in_node(int POS, PageID block_id, char* block_to_append,
                            NodeIterm* ini, bool is_right_most_inner = false);

    // Recursive descent + split-propagation: inserts `lni_item` into the subtree rooted at
    // `current_block_id`. next_block_id plays a dual role here (matching the source): for a
    // node's true rightmost child it's a real one-level-down pointer, but immediately after a
    // split it temporarily points sideways at the freshly split-off sibling instead (a right-link,
    // Blink-tree style) until the parent level's own insert/split fully registers that sibling as
    // an independent, separately-keyed entry -- insert_key's uniform "recurse into next_block_id"
    // handling covers both cases without needing to know which one it is.
    BuildStatus<K> insert_key(PageID current_block_id, LeafNodeIterm<K, V> lni_item);

    PageID alloc(size_t size);
    void free(PageID pageID);
    Offset getOffset(PageID pageID);
    void read(char* buffer, PageID pageID, size_t size = kPageSize);
    // Pointer-returning sibling of the above, mirroring every other module's own -- used by
    // scan()'s raw leaf-sibling-chain read once its local buffer becomes a reassigned pointer (see
    // cachedRead's own comment below). Reads into a g_manager scratch buffer, same source
    // cachedRead's own miss path uses.
    char* read(PageID pageID, size_t size = kPageSize);
    void write(char* buffer, PageID pageID, size_t size = kPageSize);
    // Single-page read used only from find()/findFloor()/scan()'s read-only traversal. Returns a
    // pointer directly into g_bufferPool's own storage on a hit (via BufferPool::peek() -- no
    // copy at all, safe here since this module's node headers need no more than natural 8-byte
    // alignment and BufferPool's heap-allocated entries are at least that aligned) or into a
    // g_manager scratch buffer on a miss, caching the page (any node type, leaf included). Not
    // used by updateAt()'s read/write, an insert-adjacent single-slot overwrite helper. NOTE this
    // module's node-type convention is the *opposite* of every other one here: kInnerNodeType ==
    // 0, kLeafNodeType == 1; see node.h.
    char* cachedRead(PageID pageID);

    PageID rootID;
    FileManager sm;
    PageTable pageTable;
};

} // namespace StxBTree
