#include "system/manager.h"
#include "index/stx_btree/tree.h"
#include "index/stx_btree/node.h"
#include "system/buffer_pool.h"
#include "util/buffer.h"
#include <limits>
#include <queue>
#include <unordered_set>
#include <vector>

namespace StxBTree {

template <typename K, typename V>
BTree<K, V>::BTree(std::string indexFile, bool truncate)
    : sm(indexFile, truncate), pageTable(), rootID(-1) {
    init(truncate);
}

template <typename K, typename V>
void BTree<K, V>::init(bool /*truncate*/) {
    rootID = alloc(kPageSize);
    alignas(kPageSize) char block[kPageSize];
    LeaftNodeHeader lnh;
    lnh.item_count = 0;
    lnh.node_type = kLeafNodeType;
    lnh.level = 1;
    lnh.next_block_id = 0;
    memcpy(block, &lnh, sizeof(LeaftNodeHeader));
    write(block, rootID);
}

// Ported from the source's own _search_in_node -- kept with the same fall-through quirk when
// item_count < kSearchThreshold: if the linear scan doesn't find an early-exit position, it falls
// into the binary search below instead of returning, redundant but harmless (same answer either
// way).
template <typename K, typename V>
template <typename NodeIterm>
int BTree<K, V>::_search_in_node(NodeIterm* data, int item_count, const K& key) const {
    if (item_count < kSearchThreshold) {
        for (int i = 0; i < item_count; i++) {
            if (data[i].key >= key)
                return i - 1;
        }
    }

    int l = 0;
    int r = item_count - 1;
    while (l <= r) {
        int mid = l + (r - l) / 2;
        if (data[mid].key < key)
            l = mid + 1;
        else
            r = mid - 1;
    }
    return l - 1;
}

template <typename K, typename V>
template <typename NodeHeader, typename NodeIterm, int MaxItermCount>
InnerNodeIterm<K> BTree<K, V>::split_node(int POS, PageID block_id, char* block_to_split,
                                            NodeIterm* new_entry, bool is_right_most_inner) {
    InnerNodeIterm<K> ini;
    NodeHeader inh_l;
    NodeHeader inh_r;
    memcpy(&inh_l, block_to_split, sizeof(NodeHeader));
    NodeIterm inis[MaxItermCount + 1];
    memcpy(inis, block_to_split + sizeof(NodeHeader), inh_l.item_count * sizeof(NodeIterm));
    K old_key;
    PageID old_right_most = inh_l.next_block_id;
    inh_r.next_block_id = old_right_most;
    if (POS > -1 && !is_right_most_inner) {
        old_key = inis[POS].key;
        inis[POS].key = reinterpret_cast<InnerNodeIterm<K>*>(new_entry)->key;
        reinterpret_cast<InnerNodeIterm<K>*>(new_entry)->key = old_key;
    } else if (is_right_most_inner) {
        inh_r.next_block_id = reinterpret_cast<InnerNodeIterm<K>*>(new_entry)->block_id;
        reinterpret_cast<InnerNodeIterm<K>*>(new_entry)->block_id = old_right_most;
    }
    int ins_pos = _search_in_node<NodeIterm>(inis, inh_l.item_count, new_entry->key) + 1;

    int pivot = MaxItermCount / 2;
    inh_l.item_count = pivot + 1;

    PageID right_id = alloc(kPageSize); // stands in for the source's not-yet-incremented metanode.block_count
    inh_l.next_block_id = right_id;
    for (int i = MaxItermCount - 1; i >= ins_pos; i--) {
        inis[i + 1] = inis[i];
    }
    inis[ins_pos] = *new_entry;
    K pivot_key = inis[pivot].key;

    memcpy(block_to_split, &inh_l, sizeof(NodeHeader));
    memcpy(block_to_split + sizeof(NodeHeader), inis, (pivot + 1) * sizeof(NodeIterm));
    write(block_to_split, block_id);

    alignas(kPageSize) char block_r[kPageSize];
    inh_r.node_type = inh_l.node_type;
    inh_r.item_count = MaxItermCount - pivot;
    inh_r.level = inh_l.level;
    memcpy(block_r + sizeof(NodeHeader), inis + pivot + 1, inh_r.item_count * sizeof(NodeIterm));
    memcpy(block_r, &inh_r, sizeof(NodeHeader));
    write(block_r, right_id);
    ini.block_id = right_id;
    ini.key = pivot_key;
    return ini;
}

template <typename K, typename V>
template <typename NodeHeader, typename NodeIterm>
void BTree<K, V>::add_entry_in_node(int POS, PageID block_id, char* block_to_append,
                                      NodeIterm* ini, bool is_right_most_inner) {
    NodeHeader inh;
    K old_key;

    memcpy(&inh, block_to_append, sizeof(NodeHeader));
    NodeIterm inis[inh.item_count + 1];
    memcpy(inis, block_to_append + sizeof(NodeHeader), sizeof(NodeIterm) * inh.item_count);
    if (POS > -1 && !is_right_most_inner) {
        old_key = inis[POS].key;
        inis[POS].key = reinterpret_cast<InnerNodeIterm<K>*>(ini)->key;
        reinterpret_cast<InnerNodeIterm<K>*>(ini)->key = old_key;
    } else if (is_right_most_inner) {
        PageID temp = inh.next_block_id;
        inh.next_block_id = reinterpret_cast<InnerNodeIterm<K>*>(ini)->block_id;
        reinterpret_cast<InnerNodeIterm<K>*>(ini)->block_id = temp;
        memcpy(block_to_append + sizeof(NodeHeader) + sizeof(NodeIterm) * inh.item_count,
               ini, sizeof(NodeIterm));
        inh.item_count += 1;
        memcpy(block_to_append, &inh, sizeof(NodeHeader));
        write(block_to_append, block_id);
        return;
    }
    int ins_pos = _search_in_node<NodeIterm>(inis, inh.item_count, ini->key) + 1;
    for (int i = inh.item_count - 1; i >= ins_pos; i--) {
        inis[i + 1] = inis[i];
    }
    inis[ins_pos] = *ini;
    inh.item_count += 1;
    memcpy(block_to_append + sizeof(NodeHeader), inis, sizeof(NodeIterm) * inh.item_count);
    memcpy(block_to_append, &inh, sizeof(NodeHeader));
    write(block_to_append, block_id);
}

template <typename K, typename V>
BuildStatus<K> BTree<K, V>::insert_key(PageID current_block_id, LeafNodeIterm<K, V> lni_item) {
    BuildStatus<K> bs;
    alignas(kPageSize) char block[kPageSize];
    read(block, current_block_id);
    bool is_inner = block[0] == kInnerNodeType;
    if (is_inner) {
        InnerNodeHeader* inh = reinterpret_cast<InnerNodeHeader*>(block);
        InnerNodeIterm<K>* inis = reinterpret_cast<InnerNodeIterm<K>*>(block + sizeof(InnerNodeHeader));
        int ins_pos = _search_in_node<InnerNodeIterm<K>>(inis, inh->item_count, lni_item.key);

        if (ins_pos == inh->item_count - 1)
            bs = insert_key(inh->next_block_id, lni_item);
        else
            bs = insert_key(inis[ins_pos + 1].block_id, lni_item);

        bool is_right_most_inner = ins_pos == inh->item_count - 1;
        int level = inh->level; // in case of block update
        if (bs.status == kAddNewEntry) {
            if (inh->item_count == kMaxItemInInnerNode) { // we need to split
                InnerNodeIterm<K> to_add_iterm = split_node<InnerNodeHeader, InnerNodeIterm<K>, kMaxItemInInnerNode>(
                    ins_pos + 1, current_block_id, block, &bs.ini, is_right_most_inner);
                bs.ini = to_add_iterm;
                bs.added_block += 1;
            } else { // we insert directly
                add_entry_in_node<InnerNodeHeader, InnerNodeIterm<K>>(
                    ins_pos + 1, current_block_id, block, &(bs.ini), is_right_most_inner);
                bs.status = kNoOperation;
            }
        }
        bs.level = level;
    } else {
        LeaftNodeHeader* lfn_l = reinterpret_cast<LeaftNodeHeader*>(block);
        int level = lfn_l->level;
        LeafNodeIterm<K, V>* lnis = reinterpret_cast<LeafNodeIterm<K, V>*>(block + sizeof(LeaftNodeHeader));
        int ins_pos = _search_in_node<LeafNodeIterm<K, V>>(lnis, lfn_l->item_count, lni_item.key) + 1;

        if (ins_pos < lfn_l->item_count && lnis[ins_pos].key == lni_item.key) {
            // Exact-match update-in-place: makes insert() a true upsert, matching this function's
            // own documented contract ("update-or-insert is not an error") instead of silently
            // appending a duplicate leaf entry alongside a stale one.
            lnis[ins_pos].value = lni_item.value;
            write(block, current_block_id);
            bs.status = kNoOperation;
            bs.added_block = 0;
            bs.level = level;
            return bs;
        }

        if (lfn_l->item_count == kMaxItemInLeafNode) {
            InnerNodeIterm<K> to_add_iterm =
                split_node<LeaftNodeHeader, LeafNodeIterm<K, V>, kMaxItemInLeafNode>(
                    -1, current_block_id, block, &lni_item);
            bs.ini = to_add_iterm;
            bs.status = kAddNewEntry;
            bs.added_block = 1;
        } else { // insert directly -- ins_pos already known above, so shift+insert inline instead
                 // of going through add_entry_in_node (which would just recompute the same
                 // position again via its own _search_in_node call).
            for (int i = lfn_l->item_count - 1; i >= ins_pos; i--)
                lnis[i + 1] = lnis[i];
            lnis[ins_pos] = lni_item;
            lfn_l->item_count += 1;
            write(block, current_block_id);
            bs.status = kNoOperation;
            bs.added_block = 0;
        }
        bs.level = level;
    }
    return bs;
}

template <typename K, typename V>
bool BTree<K, V>::insert(const K& key, const V& value) {
    LeafNodeIterm<K, V> lni{key, value};
    BuildStatus<K> bs = insert_key(rootID, lni);
    if (bs.status == kAddNewEntry) { // we need to create a new root node
        alignas(kPageSize) char block[kPageSize];
        InnerNodeHeader inh;
        inh.item_count = 1;
        // The last one of one level points to child node while others point to the sibling.
        inh.next_block_id = bs.ini.block_id;
        inh.node_type = kInnerNodeType;
        inh.level = bs.level + 1;
        memcpy(block, &inh, sizeof(InnerNodeHeader));
        bs.ini.block_id = rootID;
        memcpy(block + sizeof(InnerNodeHeader), &bs.ini, sizeof(InnerNodeIterm<K>));
        PageID newRootID = alloc(kPageSize);
        write(block, newRootID);
        rootID = newRootID;
    }
    return true; // matches every other index here: update-or-insert is not an error
}

template <typename K, typename V>
bool BTree<K, V>::remove(const K& /*key*/) {
    // Deliberately kept nonfunctional, matching the source's own delete_key() (unconditional
    // `return true;`, no real deletion). Asserts loudly instead so a caller that actually depends
    // on delete working fails fast.
    assert(false && "StxBTree::BTree::remove is not implemented");
    return false;
}

template <typename K, typename V>
bool BTree<K, V>::find(const K& key, V& value) {
    PageID pageID = rootID;
    char* block = cachedRead(pageID);

    while (block[0] == kInnerNodeType) {
        InnerNodeHeader* inh = reinterpret_cast<InnerNodeHeader*>(block);
        InnerNodeIterm<K>* inis = reinterpret_cast<InnerNodeIterm<K>*>(block + sizeof(InnerNodeHeader));
        int ins_pos = _search_in_node<InnerNodeIterm<K>>(inis, inh->item_count, key);
        pageID = (ins_pos == inh->item_count - 1) ? inh->next_block_id : inis[ins_pos + 1].block_id;
        block = cachedRead(pageID);
    }

    LeaftNodeHeader* lnh = reinterpret_cast<LeaftNodeHeader*>(block);
    LeafNodeIterm<K, V>* lnis = reinterpret_cast<LeafNodeIterm<K, V>*>(block + sizeof(LeaftNodeHeader));
    int pos = _search_in_node<LeafNodeIterm<K, V>>(lnis, lnh->item_count, key) + 1;
    if (pos < lnh->item_count && lnis[pos].key == key) {
        value = lnis[pos].value;
        return true;
    }
    return false;
}

template <typename K, typename V>
bool BTree<K, V>::findFloor(const K& key, V& value, Cursor* cursorOut) {
    // Same separator convention (each real entry's key is the max key of its own block_id's
    // subtree) as find()/insert_key -- descend the same way, tracking the path taken so a leaf
    // with nothing <= key can back up to the previous sibling's rightmost leaf.
    PageID pageID = rootID;
    char* block = cachedRead(pageID);

    std::vector<std::pair<PageID, int>> path; // (inner node's PageID, child index taken)
    while (block[0] == kInnerNodeType) {
        InnerNodeHeader* inh = reinterpret_cast<InnerNodeHeader*>(block);
        InnerNodeIterm<K>* inis = reinterpret_cast<InnerNodeIterm<K>*>(block + sizeof(InnerNodeHeader));
        int ins_pos = _search_in_node<InnerNodeIterm<K>>(inis, inh->item_count, key);
        int childIdx = ins_pos + 1;
        path.push_back({pageID, childIdx});
        pageID = (childIdx == inh->item_count) ? inh->next_block_id : inis[childIdx].block_id;
        block = cachedRead(pageID);
    }

    auto floorInLeaf = [&](char* leafBlock, const K& queryKey, PageID leafID) -> bool {
        LeaftNodeHeader* lnh = reinterpret_cast<LeaftNodeHeader*>(leafBlock);
        LeafNodeIterm<K, V>* lnis = reinterpret_cast<LeafNodeIterm<K, V>*>(leafBlock + sizeof(LeaftNodeHeader));
        int pos = _search_in_node<LeafNodeIterm<K, V>>(lnis, lnh->item_count, queryKey) + 1;
        if (pos < lnh->item_count && lnis[pos].key == queryKey) {
            value = lnis[pos].value;
            if (cursorOut) *cursorOut = Cursor{leafID, pos};
            return true;
        }
        if (pos == 0)
            return false; // every stored key here is already > `queryKey`
        value = lnis[pos - 1].value;
        if (cursorOut) *cursorOut = Cursor{leafID, pos - 1};
        return true;
    };
    if (floorInLeaf(block, key, pageID))
        return true;

    for (auto it = path.rbegin(); it != path.rend(); ++it) {
        auto [ancestorID, childIdx] = *it;
        if (childIdx == 0)
            continue; // took the leftmost child at this level -- no earlier sibling to try
        char* ancestorBlock = cachedRead(ancestorID);
        InnerNodeIterm<K>* inis = reinterpret_cast<InnerNodeIterm<K>*>(ancestorBlock + sizeof(InnerNodeHeader));
        // The separator is the max key of that sibling subtree: descend to it normally. (An inner
        // node's next_block_id is not always its rightmost child -- after a split it can be the
        // right sibling -- so following it can walk off into the wrong subtree.)
        const K subtreeMax = inis[childIdx - 1].key;
        pageID = inis[childIdx - 1].block_id;
        block = cachedRead(pageID);
        while (block[0] == kInnerNodeType) {
            InnerNodeHeader* inh = reinterpret_cast<InnerNodeHeader*>(block);
            InnerNodeIterm<K>* cinis = reinterpret_cast<InnerNodeIterm<K>*>(block + sizeof(InnerNodeHeader));
            int c = _search_in_node<InnerNodeIterm<K>>(cinis, inh->item_count, subtreeMax) + 1;
            pageID = (c == inh->item_count) ? inh->next_block_id : cinis[c].block_id;
            block = cachedRead(pageID);
        }
        return floorInLeaf(block, subtreeMax, pageID);
    }
    return false;
}

template <typename K, typename V>
void BTree<K, V>::updateAt(const Cursor& cursor, const V& value) {
    alignas(kPageSize) char block[kPageSize];
    read(block, cursor.blockID);
    LeafNodeIterm<K, V>* lnis = reinterpret_cast<LeafNodeIterm<K, V>*>(block + sizeof(LeaftNodeHeader));
    lnis[cursor.slot].value = value;
    write(block, cursor.blockID);
}

template <typename K, typename V>
int BTree<K, V>::scan(const K& key, int num, std::vector<V>& results) {
    if (num <= 0)
        return 0;
    PageID pageID = rootID;
    char* block = cachedRead(pageID);

    while (block[0] == kInnerNodeType) {
        InnerNodeHeader* inh = reinterpret_cast<InnerNodeHeader*>(block);
        InnerNodeIterm<K>* inis = reinterpret_cast<InnerNodeIterm<K>*>(block + sizeof(InnerNodeHeader));
        int ins_pos = _search_in_node<InnerNodeIterm<K>>(inis, inh->item_count, key);
        pageID = (ins_pos == inh->item_count - 1) ? inh->next_block_id : inis[ins_pos + 1].block_id;
        block = cachedRead(pageID);
    }

    int count = 0;
    while (pageID && count < num) {
        LeaftNodeHeader* lnh = reinterpret_cast<LeaftNodeHeader*>(block);
        LeafNodeIterm<K, V>* lnis = reinterpret_cast<LeafNodeIterm<K, V>*>(block + sizeof(LeaftNodeHeader));
        int pos = _search_in_node<LeafNodeIterm<K, V>>(lnis, lnh->item_count, key) + 1;
        for (; pos < lnh->item_count && count < num; ++pos) {
            results.push_back(lnis[pos].value);
            ++count;
        }
        if (count >= num)
            break;
        pageID = lnh->next_block_id;
        if (pageID == 0)
            break;
        block = cachedRead(pageID); // leaf-sibling chain (leaf pages are cacheable too)
    }
    return count;
}

template <typename K, typename V>
void BTree<K, V>::bulkLoad(std::vector<std::pair<K, V>>& data) {
    if (data.empty())
        return;

    // Ported from the source's own bulk_load (ALL_DISK variant) -- build leaves left to right,
    // then repeatedly build one level of inner nodes over the previous level's summaries, until
    // only one node remains (the new root).
    int INSERT_SIZE_LEAF = static_cast<int>(kMaxItemInLeafNode * kLoadFactor);
    long item_count = static_cast<long>(data.size());
    long _c = item_count / INSERT_SIZE_LEAF;
    long _m = item_count % INSERT_SIZE_LEAF;
    long leaf_node_count = _m == 0 ? _c : _c + 1;
    long valid_item_count = leaf_node_count;
    std::vector<InnerNodeIterm<K>> inis(leaf_node_count);

    for (long i = 0; i < leaf_node_count; i++) {
        LeaftNodeHeader lnh;
        alignas(kPageSize) char block[kPageSize];
        lnh.item_count = static_cast<short>((_m > 0 && i == leaf_node_count - 1) ? _m : INSERT_SIZE_LEAF);
        lnh.level = 1;
        lnh.node_type = kLeafNodeType;
        PageID leafID = alloc(kPageSize);
        lnh.next_block_id = (i + 1 < leaf_node_count) ? leafID + 1 : 0; // corrected below once next leaf's real ID is known
        memcpy(block, &lnh, sizeof(LeaftNodeHeader));
        auto* lnis = reinterpret_cast<LeafNodeIterm<K, V>*>(block + sizeof(LeaftNodeHeader));
        for (int j = 0; j < lnh.item_count; ++j) {
            lnis[j].key = data[i * INSERT_SIZE_LEAF + j].first;
            lnis[j].value = data[i * INSERT_SIZE_LEAF + j].second;
        }
        write(block, leafID);
        inis[i].block_id = leafID;
        inis[i].key = data[i * INSERT_SIZE_LEAF + lnh.item_count - 1].first;
    }

    // alloc() hands out sequential PageIDs (matching the source's own sequential block_count
    // counter), so leafID+1 above already points at the correctly-assigned next leaf -- fix up
    // the very last leaf's next_block_id (no next leaf) which was left as a placeholder.
    {
        alignas(kPageSize) char block[kPageSize];
        read(block, inis[leaf_node_count - 1].block_id);
        auto* lnh = reinterpret_cast<LeaftNodeHeader*>(block);
        lnh->next_block_id = 0;
        write(block, inis[leaf_node_count - 1].block_id);
    }

    if (leaf_node_count == 1) {
        rootID = inis[0].block_id;
        return;
    }

    int next_level = 2;
    int INSERT_SIZE_INNER = static_cast<int>(kMaxItemInInnerNode * kLoadFactor);
    while (valid_item_count > 1) {
        // the last child block becomes the next_block_id of the last inner node built this round
        _c = (valid_item_count - 1) / INSERT_SIZE_INNER;
        _m = (valid_item_count - 1) % INSERT_SIZE_INNER;
        long node_count = _m == 0 ? _c : _c + 1;
        std::vector<InnerNodeIterm<K>> nextInis(node_count);

        for (long i = 0; i < node_count; i++) {
            InnerNodeHeader inh;
            inh.item_count = static_cast<short>((_m > 0 && i == node_count - 1) ? _m : INSERT_SIZE_INNER);
            inh.level = next_level;
            inh.node_type = kInnerNodeType;

            alignas(kPageSize) char block[kPageSize];
            auto* childInis = reinterpret_cast<InnerNodeIterm<K>*>(block + sizeof(InnerNodeHeader));
            memcpy(childInis, inis.data() + i * INSERT_SIZE_INNER, sizeof(InnerNodeIterm<K>) * inh.item_count);

            inh.next_block_id = (i == node_count - 1)
                ? inis[valid_item_count - 1].block_id // true rightmost child, one level down
                : 0; // filled in once the next inner node's PageID is known (below)
            memcpy(block, &inh, sizeof(InnerNodeHeader));
            PageID nodeID = alloc(kPageSize);
            write(block, nodeID);
            nextInis[i].block_id = nodeID;
            nextInis[i].key = inis[i * INSERT_SIZE_INNER + inh.item_count - 1].key;
        }
        // Same sequential-PageID reasoning as the leaf level: fix up every non-last node's
        // next_block_id now that its right sibling's real PageID is known.
        for (long i = 0; i + 1 < node_count; i++) {
            alignas(kPageSize) char block[kPageSize];
            read(block, nextInis[i].block_id);
            auto* inh = reinterpret_cast<InnerNodeHeader*>(block);
            inh->next_block_id = nextInis[i + 1].block_id;
            write(block, nextInis[i].block_id);
        }

        inis.swap(nextInis);
        valid_item_count = node_count;
        next_level += 1;
    }
    rootID = inis[0].block_id;
}

template <typename K, typename V>
void BTree<K, V>::print() {
    if (rootID == static_cast<PageID>(-1))
        return;
    std::queue<PageID> pending;
    pending.push(rootID);
    alignas(kPageSize) char block[kPageSize];

    int level = 0;
    while (!pending.empty()) {
        std::queue<PageID> temp;
        std::cout << "-------------------------Level " << level << "-------------------------\n";
        do {
            auto pageID = pending.front();
            pending.pop();
            read(block, pageID);
            if (block[0] == kInnerNodeType) {
                auto* inh = reinterpret_cast<InnerNodeHeader*>(block);
                auto* inis = reinterpret_cast<InnerNodeIterm<K>*>(block + sizeof(InnerNodeHeader));
                std::cout << "Inner (count=" << inh->item_count << ")\n  keys [";
                for (int i = 0; i < inh->item_count; ++i) {
                    std::cout << inis[i].key << " ";
                    temp.push(inis[i].block_id);
                }
                std::cout << "]" << std::endl;
                temp.push(inh->next_block_id);
            } else {
                auto* lnh = reinterpret_cast<LeaftNodeHeader*>(block);
                auto* lnis = reinterpret_cast<LeafNodeIterm<K, V>*>(block + sizeof(LeaftNodeHeader));
                std::cout << "Leaf (count=" << lnh->item_count << ", next=" << lnh->next_block_id << ")\n  keys [";
                for (int i = 0; i < lnh->item_count; ++i)
                    std::cout << lnis[i].key << " ";
                std::cout << "]" << std::endl;
            }
        } while (!pending.empty());
        pending.swap(temp);
        ++level;
    }
}

template <typename K, typename V>
FootprintBreakdown BTree<K, V>::footprintBreakdown() {
    FootprintBreakdown result{0, 0};
    if (rootID == static_cast<PageID>(-1))
        return result;
    std::vector<PageID> pending{rootID};
    std::unordered_set<PageID> visited;
    alignas(kPageSize) char block[kPageSize];

    while (!pending.empty()) {
        const PageID pageID = pending.back();
        pending.pop_back();
        if (!visited.insert(pageID).second)
            continue;

        read(block, pageID);
        if (block[0] != kInnerNodeType) {
            result.leafBytes += kPageSize;
            continue;
        }

        result.nonLeafBytes += kPageSize;
        auto* inh = reinterpret_cast<InnerNodeHeader*>(block);
        auto* inis = reinterpret_cast<InnerNodeIterm<K>*>(block + sizeof(InnerNodeHeader));
        for (int i = 0; i < inh->item_count; ++i)
            pending.push_back(inis[i].block_id);
        pending.push_back(inh->next_block_id);
    }
    return result;
}

template <typename K, typename V>
uint64_t BTree<K, V>::footprint() {
    const auto breakdown = footprintBreakdown();
    return breakdown.leafBytes + breakdown.nonLeafBytes;
}

template <typename K, typename V>
int BTree<K, V>::height() {
    if (rootID == static_cast<PageID>(-1))
        return 0;
    int levels = 0;
    PageID pageID = rootID;
    alignas(kPageSize) char block[kPageSize];

    while (pageID != 0) {
        ++levels;
        read(block, pageID);
        if (block[0] != kInnerNodeType)
            break;
        auto* inh = reinterpret_cast<InnerNodeHeader*>(block);
        auto* inis = reinterpret_cast<InnerNodeIterm<K>*>(block + sizeof(InnerNodeHeader));
        pageID = inh->item_count > 0 ? inis[0].block_id : inh->next_block_id;
    }
    return levels;
}

template <typename K, typename V>
double BTree<K, V>::utilization() {
    alignas(kPageSize) char block[kPageSize];

    uint64_t globalTotalEntries = 0;
    uint64_t globalUsedEntries = 0;
    std::queue<PageID> pending;
    pending.push(rootID);

    while (!pending.empty()) {
        std::queue<PageID> temp;
        do {
            PageID pageID = pending.front();
            pending.pop();
            read(block, pageID);
            if (block[0] == kInnerNodeType) {
                auto* inh = reinterpret_cast<InnerNodeHeader*>(block);
                auto* inis = reinterpret_cast<InnerNodeIterm<K>*>(block + sizeof(InnerNodeHeader));
                globalTotalEntries += kMaxItemInInnerNode;
                globalUsedEntries += inh->item_count;
                for (int i = 0; i < inh->item_count; ++i)
                    temp.push(inis[i].block_id);
                temp.push(inh->next_block_id);
            } else {
                auto* lnh = reinterpret_cast<LeaftNodeHeader*>(block);
                globalTotalEntries += kMaxItemInLeafNode;
                globalUsedEntries += lnh->item_count;
            }
        } while (!pending.empty());
        pending = std::move(temp);
    }

    return static_cast<double>(globalUsedEntries) / globalTotalEntries;
}

template <typename K, typename V>
void BTree<K, V>::write(char* buffer, PageID pageID, size_t size) {
    sm.write(buffer, getOffset(pageID), size);
}

template <typename K, typename V>
void BTree<K, V>::read(char* buffer, PageID pageID, size_t size) {
    sm.read(buffer, getOffset(pageID), size);
}

template <typename K, typename V>
char* BTree<K, V>::read(PageID pageID, size_t size) {
    auto* buffer = g_manager->getNextBuffer();
    auto* dst = buffer->getData();
    sm.read(dst, getOffset(pageID), size);
    return dst;
}

template <typename K, typename V>
char* BTree<K, V>::cachedRead(PageID pageID) {
    const Offset offset = getOffset(pageID);
    if (!g_bufferPool->enabled()) {
        // No peek()/put() bookkeeping at all when disabled -- see index/btree/tree.cpp's
        // cachedRead for why. Still draws from the read ring, not the insert ring.
        auto* dst = g_bufferPool->getNextReadBuffer()->getData();
        sm.read(dst, offset, kPageSize);
        return dst;
    }
    if (const char* cached = g_bufferPool->peek(offset))
        return const_cast<char*>(cached);
    auto* dst = g_bufferPool->getNextReadBuffer()->getData();
    sm.read(dst, offset, kPageSize);
    g_bufferPool->put(offset, dst); // every node type is cache-eligible, leaf included
    return dst;
}

template <typename K, typename V>
PageID BTree<K, V>::alloc(size_t size) {
    const PageID pageID = pageTable.getNextPageID();
    pageTable.set(pageID, sm.alloc(size));
    return pageID;
}

template <typename K, typename V>
void BTree<K, V>::free(PageID pageID) {
    const auto offset = pageTable.get(pageID);
    pageTable.unset(pageID);
    sm.free(offset);
}

template <typename K, typename V>
Offset BTree<K, V>::getOffset(PageID pageID) {
    return pageTable.get(pageID);
}

template class BTree<Key, Value>;
template class BTree<Key, SegmentPointer>;

} // namespace StxBTree
