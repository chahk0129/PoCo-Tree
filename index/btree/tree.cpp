#include "system/manager.h"
#include "index/btree/tree.h"
#include "index/btree/node.h"
#include "index/btree/internal_node.h"
#include "index/btree/leaf_node.h"
#include "system/buffer_pool.h"
#include "util/buffer.h"

#include <queue>
#include <unordered_set>
#include <vector>

namespace BPlusTree {

thread_local std::vector<std::tuple<PageID, int, char*>> insertPath;
thread_local std::vector<std::tuple<PageID, int, char*>> deletePath;

template <typename K, typename V>
BTree<K, V>::BTree(std::string indexFile, bool truncate)
    : sm(indexFile, truncate), pageTable(), rootID(-1) {
    init(truncate);
}

template <typename K, typename V>
void BTree<K, V>::init(bool /*truncate*/) {
    rootID = alloc(kPageSize);
    auto buffer = g_manager->getBuffer(0)->getData();
    auto rootNode = new (buffer) LeafNode<K, V>();
    write(rootNode, rootID);
}

template <typename K, typename V>
void BTree<K, V>::bulkLoad(std::vector<std::pair<K, V>>& data) {
    if (data.empty()) return;
    alignas(kPageSize) char page[kPageSize];

    const uint32_t leafCap = static_cast<uint32_t>(LeafNode<K, V>::kCardinality) * kLoadFactor;
    const size_t numLeaves = (data.size() + leafCap - 1) / leafCap;

    std::vector<PageID> leafIDs;
    leafIDs.reserve(numLeaves);
    for (size_t i = 0; i < numLeaves; ++i)
        leafIDs.push_back(alloc(kPageSize));

    std::vector<std::pair<K, PageID>> entries;
    entries.reserve(numLeaves);

    for (size_t leafIdx = 0; leafIdx < numLeaves; ++leafIdx) {
        const size_t start = leafIdx * static_cast<size_t>(leafCap);
        const size_t end = std::min(start + static_cast<size_t>(leafCap), data.size());

        const PageID nextID = (leafIdx + 1 < numLeaves) ? leafIDs[leafIdx + 1] : 0;
        auto leaf = new (page) LeafNode<K, V>(0, nextID);
        leaf->bulkLoad(data.data() + start, static_cast<int>(end - start));
        write(page, leafIDs[leafIdx]);
        entries.push_back({data[end - 1].first, leafIDs[leafIdx]});
    }

    const uint32_t internalCap = static_cast<uint32_t>(InternalNode<K>::kCardinality - 1) * kLoadFactor;
    while (entries.size() > 1) {
        const size_t numInternal = (entries.size() + internalCap - 1) / internalCap;
        std::vector<PageID> internalIDs;
        internalIDs.reserve(numInternal);
        for (size_t i = 0; i < numInternal; ++i)
            internalIDs.push_back(alloc(kPageSize));

        std::vector<std::pair<K, PageID>> temp;
        temp.reserve(numInternal);

        for (size_t internalIdx = 0; internalIdx < numInternal; ++internalIdx) {
            const size_t start = internalIdx * static_cast<size_t>(internalCap);
            const size_t end = std::min(start + static_cast<size_t>(internalCap), entries.size());

            auto internal = new (page) InternalNode<K>(0);
            internal->bulkLoad(entries.data() + start, static_cast<int>(end - start));
            write(page, internalIDs[internalIdx]);
            temp.push_back({entries[end - 1].first, internalIDs[internalIdx]});
        }

        entries.swap(temp);
    }

    rootID = entries[0].second;
}

template <typename K, typename V>
bool BTree<K, V>::insert(const K& key, const V& value) {
    insertPath.clear();
    PageID pageID = rootID;
    Node<K>* node = read(pageID);

    while (node->getType() == NodeType::INTERNAL) {
        auto internal = static_cast<InternalNode<K>*>(node);
        const int pos = internal->lowerBound(key);
        insertPath.push_back({pageID, pos, reinterpret_cast<char*>(internal)});
        pageID = internal->getChild(pos);
        node = read(pageID);
    }

    auto leaf = static_cast<LeafNode<K, V>*>(node);
    if (leaf->isFull())
        return splitLeafAndInsert(leaf, pageID, key, value);
    else {
        // LeafNode::insert already implements upsert correctly: false means the key already
        // existed and its value was updated in place (count unchanged), not an error -- it's
        // only ever a bug if a genuinely new key failed to make room, which can't happen here
        // (leaf isn't full).
        const bool inserted = leaf->insert(key, value);
        write(leaf, pageID);
        return inserted;
    }
}

template <typename K, typename V>
bool BTree<K, V>::splitLeafAndInsert(LeafNode<K, V>* left, PageID leftID, const K& key, const V& value) {
    K splitKey;
    auto buffer = g_manager->getSiblingBuffer()->getData();
    const PageID rightID = alloc(kPageSize);
    auto right = left->split(splitKey, buffer);
    left->setNext(rightID);
#ifdef SMO_STATS
    ++smo.leafSplit; // moved = the right half, before the new key is inserted
    smo.leafSplitVol.add(right->getCount(), right->getCount() * sizeof(typename LeafNode<K, V>::KeyValueType), 2);
#endif

    const bool inserted = (key <= splitKey) ? left->insert(key, value) : right->insert(key, value);
    write(right, rightID);
    write(left, leftID);

    if (!insertPath.empty()) {
        auto [parentID, childIdx, parentPtr] = insertPath.back();
        insertPath.pop_back();

        auto parent = reinterpret_cast<InternalNode<K>*>(parentPtr);
        if (!parent->isFull()) {
            parent->insert(splitKey, rightID);
            write(parent, parentID);
        }
        else
            splitInternalAndInsert(parent, parentID, splitKey, rightID);
    } 
    else
        makeRoot(splitKey, leftID, rightID);

    return inserted;
}

template <typename K, typename V>
bool BTree<K, V>::splitInternalAndInsert(InternalNode<K>* left, PageID leftID, const K& sepKey, PageID rightChildID) {
    K splitKey;
    auto buffer = g_manager->getSiblingBuffer()->getData();
    const PageID rightID = alloc(kPageSize);
    auto right = left->split(splitKey, buffer);
#ifdef SMO_STATS
    ++smo.internalSplit; // moved = the right node's count + 1 child slots (separator promoted)
    smo.internalSplitVol.add(right->getCount() + 1,
                             (right->getCount() + 1) * sizeof(typename InternalNode<K>::KeyValueType), 2);
#endif

    const bool inserted = (sepKey <= splitKey) ? left->insert(sepKey, rightChildID) : right->insert(sepKey, rightChildID);
    write(right, rightID);
    write(left, leftID);

    if (!insertPath.empty()) {
        auto [parentID, childIdx, parentPtr] = insertPath.back();
        insertPath.pop_back();

        auto parent = reinterpret_cast<InternalNode<K>*>(parentPtr);
        if (!parent->isFull()) {
            parent->insert(splitKey, rightID);
            write(parent, parentID);
        } 
        else
            splitInternalAndInsert(parent, parentID, splitKey, rightID);
    } 
    else
        makeRoot(splitKey, leftID, rightID);

    return inserted;
}

template <typename K, typename V>
void BTree<K, V>::makeRoot(const K& sepKey, PageID leftID, PageID rightID) {
    alignas(kPageSize) char page[kPageSize];
    const PageID newRootID = alloc(kPageSize);
    auto root = new (page) InternalNode<K>(sepKey, leftID, rightID);
    write(root, newRootID);
#ifdef SMO_STATS
    ++smo.rootSplit;
    smo.rootSplitVol.add(0, 0, 1);
#endif
    rootID = newRootID;
}

template <typename K, typename V>
bool BTree<K, V>::remove(const K& key) {
    deletePath.clear();
    PageID pageID = rootID;
    Node<K>* node = read(pageID);

    while (node->getType() == NodeType::INTERNAL) {
        auto internal = static_cast<InternalNode<K>*>(node);
        const int pos = internal->lowerBound(key);
        deletePath.push_back({pageID, pos, reinterpret_cast<char*>(internal)});
        pageID = internal->getChild(pos);
        node = read(pageID);
    }

    auto leaf = static_cast<LeafNode<K, V>*>(node);
    const bool removed = leaf->remove(key);
    if (!removed) return false; // such key does not exist

    if (pageID == rootID) { // leaf is root
        write(leaf, pageID);
        return true;
    }

    if (leaf->isUnderUtilized()) // need rebalancing
        rebalanceLeaf(leaf, pageID);
    else
        write(leaf, pageID);

    shrinkRootIfNeeded();
    return true;
}

template <typename K, typename V>
void BTree<K, V>::rebalanceLeaf(LeafNode<K, V>* node, PageID nodeID) {
    if (deletePath.empty()) {
        write(node, nodeID);
        return;
    }

    auto [parentID, childIdx, parentPtr] = deletePath.back();
    deletePath.pop_back();
    auto parent = reinterpret_cast<InternalNode<K>*>(parentPtr);

    const int parentKeys = parent->getCount();
    const bool hasRight = (childIdx < parentKeys);
    const bool hasLeft = (childIdx > 0);
    if (!hasRight && !hasLeft) {
        write(node, nodeID);
        return;
    }

    const int sepIndex = hasRight ? childIdx : (childIdx - 1);
    const PageID siblingID = hasRight ? parent->getChild(childIdx + 1) : parent->getChild(childIdx - 1);

    auto siblingBuffer = g_manager->getSiblingBuffer()->getData();
    read(siblingBuffer, siblingID);
    auto siblingNode = reinterpret_cast<LeafNode<K, V>*>(siblingBuffer);

    LeafNode<K, V>* L = nullptr;
    LeafNode<K, V>* R = nullptr;
    PageID LID = 0, RID = 0;
    if (hasRight) { L = node; LID = nodeID; R = siblingNode; RID = siblingID; }
    else { L = siblingNode; LID = siblingID; R = node; RID = nodeID; }

    const int total = L->getCount() + R->getCount();
    const K oldSep = parent->sepKeyAt(sepIndex);
    if (total <= static_cast<int>(LeafNode<K, V>::kCardinality)) { // merge
        L->merge(R);
        write(L, LID);

        parent->removeSepAndRightChild(sepIndex);
        if (parentID == rootID) {
            if (parent->getCount() == 0) { // decrease tree height
                rootID = parent->getChild(0);
                free(parentID);
            } 
            else
                write(parent, parentID);
        } 
        else if (parent->isUnderUtilized())
            rebalanceInternal(parent, parentID);
        else
            write(parent, parentID);
        free(RID);
    } 
    else { // redistribute
        if (!L->redistribute(R)) {
            write(node, nodeID);
            return;
        }
        write(L, LID);
        write(R, RID);

        const K newSep = L->maxKey();
        if (newSep != oldSep)
            parent->setSepKeyAt(sepIndex, newSep);
        write(parent, parentID);
    }
}

template <typename K, typename V>
void BTree<K, V>::rebalanceInternal(InternalNode<K>* node, PageID nodeID) {
    if (deletePath.empty()) {
        write(node, nodeID);
        return;
    }

    auto [parentID, childIdx, parentPtr] = deletePath.back();
    deletePath.pop_back();
    auto parent = reinterpret_cast<InternalNode<K>*>(parentPtr);

    const int parentKeys = parent->getCount();
    const bool hasRight = (childIdx < parentKeys);
    const bool hasLeft = (childIdx > 0);
    if (!hasRight && !hasLeft) {
        write(node, nodeID);
        return;
    }

    const int sepIndex = hasRight ? childIdx : (childIdx - 1);
    const PageID siblingID = hasRight ? parent->getChild(childIdx + 1) : parent->getChild(childIdx - 1);

    auto siblingBuffer = g_manager->getSiblingBuffer()->getData();
    read(siblingBuffer, siblingID);
    auto siblingNode = reinterpret_cast<InternalNode<K>*>(siblingBuffer);

    InternalNode<K>* L = nullptr;
    InternalNode<K>* R = nullptr;
    PageID LID = 0, RID = 0;
    K sep = parent->sepKeyAt(sepIndex);
    if (hasRight) { L = node; LID = nodeID; R = siblingNode; RID = siblingID; }
    else { L = siblingNode; LID = siblingID; R = node; RID = nodeID; }

    const int total = L->getCount() + R->getCount();
    if (total + 1 <= static_cast<int>(InternalNode<K>::kCardinality - 1)) { // merge
        L->merge(R, sep);
        write(L, LID);

        parent->removeSepAndRightChild(sepIndex);
        if (parentID == rootID) {
            if (parent->getCount() == 0) {
                rootID = parent->getChild(0);
                free(parentID);
            } 
            else
                write(parent, parentID);
        } 
        else if (parent->isUnderUtilized())
            rebalanceInternal(parent, parentID);
        else
            write(parent, parentID);
        free(RID);
    } 
    else { // redistribute
        K newSep = sep;
        if (!L->redistribute(R, newSep)) {
            write(node, nodeID);
            return;
        }
        write(L, LID);
        write(R, RID);

        if (newSep != sep)
            parent->setSepKeyAt(sepIndex, newSep);
        write(parent, parentID);
    }
}

template <typename K, typename V>
void BTree<K, V>::shrinkRootIfNeeded() {
    if (rootID == static_cast<PageID>(-1)) return;
    while (true) {
        alignas(kPageSize) char page[kPageSize];
        read(page, rootID);
        auto* node = reinterpret_cast<Node<K>*>(page);
        if (node->getType() != NodeType::INTERNAL) return;
        auto* internal = reinterpret_cast<InternalNode<K>*>(page);
        if (internal->getCount() != 0) return;
        const PageID newRootID = internal->getChild(0);
        free(rootID);
        rootID = newRootID;
    }
}

template <typename K, typename V>
bool BTree<K, V>::find(const K& key, V& value) {
    PageID pageID = rootID;
    Node<K>* node = cachedRead(pageID);

    while (node->getType() == NodeType::INTERNAL) {
        auto internal = static_cast<InternalNode<K>*>(node);
        const int pos = internal->lowerBound(key);
        pageID = internal->getChild(pos);
        node = cachedRead(pageID);
    }

    auto leaf = reinterpret_cast<LeafNode<K, V>*>(node);
    return leaf->find(key, value);
}

template <typename K, typename V>
bool BTree<K, V>::findFloor(const K& key, V& value) {
    // This tree's internal separators are each child's own maxKey (see maxKey()/split()'s use
    // of it), not the more common "min key of right child" convention -- lowerBound(key) routes
    // to the leftmost child whose own maxKey is >= key, which is correct for exact-match/insert
    // but is the child *after* the gap for a key that falls strictly between two leaves' data
    // (nothing routes you to the left leaf in that case). So a floor query needs a real
    // predecessor algorithm: descend normally, and if the leaf we land on has nothing <= key
    // (key falls in that gap), back up to the nearest ancestor where we didn't take the
    // leftmost child, step to the previous sibling, and take *its* maximum entry (found by
    // descending via rightmost children to its rightmost leaf).
    PageID pageID = rootID;
    Node<K>* node = cachedRead(pageID);

    std::vector<std::pair<PageID, int>> path; // (internal node's pageID, child index taken)
    while (node->getType() == NodeType::INTERNAL) {
        auto internal = static_cast<InternalNode<K>*>(node);
        const int pos = internal->lowerBound(key);
        path.push_back({pageID, pos});
        pageID = internal->getChild(pos);
        node = cachedRead(pageID);
    }

    auto leaf = reinterpret_cast<LeafNode<K, V>*>(node);
    if (leaf->findFloor(key, value))
        return true;

    for (auto it = path.rbegin(); it != path.rend(); ++it) {
        auto [ancestorID, childIdx] = *it;
        if (childIdx == 0)
            continue; // took the leftmost child at this level -- no earlier sibling to try
        auto internal = reinterpret_cast<InternalNode<K>*>(cachedRead(ancestorID));
        pageID = internal->getChild(childIdx - 1);
        node = cachedRead(pageID);
        while (node->getType() == NodeType::INTERNAL) {
            auto in2 = static_cast<InternalNode<K>*>(node);
            pageID = in2->getChild(in2->getCount()); // rightmost child of this subtree
            node = cachedRead(pageID);
        }
        auto rightmostLeaf = reinterpret_cast<LeafNode<K, V>*>(node);
        // A max-key sentinel query on this leaf is guaranteed to match its own last entry.
        return rightmostLeaf->findFloor(std::numeric_limits<K>::max(), value);
    }
    return false; // key is smaller than every key currently in the tree
}

template <typename K, typename V>
int BTree<K, V>::scan(const K& key, int num, std::vector<V>& results) {
    if (num <= 0) return 0;
    PageID pageID = rootID;
    Node<K>* node = cachedRead(pageID);

    while (node->getType() == NodeType::INTERNAL) {
        auto internal = static_cast<InternalNode<K>*>(node);
        const int pos = internal->lowerBound(key);
        pageID = internal->getChild(pos);
        node = cachedRead(pageID);
    }

    auto leaf = reinterpret_cast<LeafNode<K, V>*>(node);

    int count = 0;
    while (pageID && count < num) { // leaf-sibling chain (leaf pages are cacheable too)
        const int cnt = leaf->scan(key, num - count, results);
        count += cnt;
        if (count >= num) break;
        pageID = leaf->getNext();
        if (pageID == 0) break;
        leaf = reinterpret_cast<LeafNode<K, V>*>(cachedRead(pageID));
    }
    return count;
}

template <typename K, typename V>
void BTree<K, V>::print() {
    if (rootID == -1) return;
    std::queue<PageID> pending;
    pending.push(rootID);
    alignas(kPageSize) char page[kPageSize];

    int level = 0;
    while (!pending.empty()) {
        std::queue<PageID> temp;
        std::cout << "-------------------------Level " << level << "-------------------------\n";
        do {
            auto pageID = pending.front();
            pending.pop();
            read(page, pageID);
            auto type = *reinterpret_cast<NodeType*>(page);
            if (type == NodeType::INTERNAL) {
                const auto* internal = reinterpret_cast<const InternalNode<K>*>(page);
                internal->print();
                for (int childIdx = 0; childIdx <= internal->getCount(); ++childIdx)
                    temp.push(internal->getChild(childIdx));
            } else {
                const auto* leaf = reinterpret_cast<const LeafNode<K, V>*>(page);
                leaf->print();
            }
        } while (!pending.empty());
        pending.swap(temp);
        ++level;
    }
}

template <typename K, typename V>
FootprintBreakdown BTree<K, V>::footprintBreakdown() {
    FootprintBreakdown result{0, 0};
    if (rootID == -1) return result;
    std::vector<PageID> pending{rootID};
    std::unordered_set<PageID> visited;
    alignas(kPageSize) char page[kPageSize];

    while (!pending.empty()) {
        const PageID pageID = pending.back();
        pending.pop_back();
        if (!visited.insert(pageID).second) continue;

        read(page, pageID);
        const auto* node = reinterpret_cast<const Node<K>*>(page);
        if (node->getType() != NodeType::INTERNAL) {
            result.leafBytes += kPageSize;
            continue;
        }

        result.nonLeafBytes += kPageSize;
        const auto* internal = reinterpret_cast<const InternalNode<K>*>(page);
        for (int childIdx = 0; childIdx <= internal->getCount(); ++childIdx)
            pending.push_back(internal->getChild(childIdx));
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
    if (rootID == -1) return 0;
    int levels = 0;
    PageID pageID = rootID;
    alignas(kPageSize) char page[kPageSize];

    while (pageID != 0) {
        ++levels;
        read(page, pageID);
        const auto* node = reinterpret_cast<const Node<K>*>(page);
        if (node->getType() == NodeType::LEAF) break;
        const auto* internal = reinterpret_cast<const InternalNode<K>*>(page);
        pageID = internal->getChild(0);
    }
    return levels;
}

template <typename K, typename V>
double BTree<K, V>::utilization() {
    alignas(kPageSize) char page[kPageSize];

    uint64_t globalTotalEntries = 0;
    uint64_t globalUsedEntries = 0;
    std::queue<PageID> pending;
    pending.push(rootID);

    while (!pending.empty()) {
        std::queue<PageID> temp;
        do {
            PageID pageID = pending.front();
            pending.pop();
            read(page, pageID);
            const auto type = *reinterpret_cast<NodeType*>(page);
            if (type == NodeType::INTERNAL) {
                auto* internal = reinterpret_cast<const InternalNode<K>*>(page);
                const int count = internal->getCount();
                globalTotalEntries += InternalNode<K>::kCardinality;
                globalUsedEntries += count;
                for (int childIdx = 0; childIdx <= count; ++childIdx)
                    temp.push(internal->getChild(childIdx));
            } else {
                auto* leaf = reinterpret_cast<const LeafNode<K, V>*>(page);
                const int count = leaf->getCount();
                globalTotalEntries += LeafNode<K, V>::kCardinality;
                globalUsedEntries += count;
            }
        } while (!pending.empty());
        pending = std::move(temp);
    }

    return static_cast<double>(globalUsedEntries) / globalTotalEntries;
}

template <typename K, typename V>
void BTree<K, V>::write(Node<K>* node, PageID pageID, size_t size) {
    sm.write(reinterpret_cast<char*>(node), getOffset(pageID), size);
}

template <typename K, typename V>
void BTree<K, V>::write(char* buffer, PageID pageID, size_t size) {
    sm.write(buffer, getOffset(pageID), size);
}

template <typename K, typename V>
Node<K>* BTree<K, V>::read(PageID pageID, size_t size) {
    auto buffer = g_manager->getNextBuffer();
    auto ptr = buffer->getData();
    sm.read(ptr, getOffset(pageID), size);
    return reinterpret_cast<Node<K>*>(ptr);
}

template <typename K, typename V>
void BTree<K, V>::read(char* buffer, PageID pageID, size_t size) {
    sm.read(buffer, getOffset(pageID), size);
}

template <typename K, typename V>
Node<K>* BTree<K, V>::cachedRead(PageID pageID) {
    const Offset offset = getOffset(pageID);
    if (!g_bufferPool->enabled()) {
        // No peek()/put() bookkeeping at all when disabled (that bookkeeping cost a measured
        // 5-10% per read even with caching off). Still draws from the read ring, not the insert
        // ring, to keep the two uses separate (see system/buffer_pool.h).
        auto* dst = g_bufferPool->getNextReadBuffer()->getData();
        sm.read(dst, offset, kPageSize);
        return reinterpret_cast<Node<K>*>(dst);
    }
    if (const char* cached = g_bufferPool->peek(offset))
        return reinterpret_cast<Node<K>*>(const_cast<char*>(cached));
    auto* dst = g_bufferPool->getNextReadBuffer()->getData();
    sm.read(dst, offset, kPageSize);
    g_bufferPool->put(offset, dst); // every node type is cache-eligible, leaf included
    return reinterpret_cast<Node<K>*>(dst);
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

template <typename K, typename V>
std::vector<LevelKeyStats> BTree<K, V>::keyStats() {
    // Same level-by-level BFS as utilization(); every node is one page. An internal node with
    // getCount() keys has getCount() + 1 children.
    std::vector<LevelKeyStats> levels;
    if (rootID == static_cast<PageID>(-1)) return levels;
    alignas(kPageSize) char page[kPageSize];
    std::queue<PageID> pending;
    pending.push(rootID);

    while (!pending.empty()) {
        LevelKeyStats level{false, 0, 0, 0};
        std::queue<PageID> temp;
        do {
            PageID pageID = pending.front();
            pending.pop();
            read(page, pageID);
            const auto type = *reinterpret_cast<NodeType*>(page);
            level.nodes++;
            level.pages++;
            if (type == NodeType::INTERNAL) {
                auto* internal = reinterpret_cast<const InternalNode<K>*>(page);
                const int count = internal->getCount();
                level.entries += count + 1;
                for (int childIdx = 0; childIdx <= count; ++childIdx)
                    temp.push(internal->getChild(childIdx));
            } else {
                auto* leaf = reinterpret_cast<const LeafNode<K, V>*>(page);
                level.leaf = true;
                level.entries += leaf->getCount();
            }
        } while (!pending.empty());
        levels.push_back(level);
        pending = std::move(temp);
    }
    return levels;
}

template class BTree<Key, Value>;
// Key -> segment instantiation (see system/global.h's SegmentPointer). index/fiting_tree uses
// index/stx_btree's instantiation as its navigator; this one is kept so BTree can serve too.
template class BTree<Key, SegmentPointer>;

} // namespace BPlusTree
