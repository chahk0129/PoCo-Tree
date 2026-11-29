#include "system/manager.h"
#include "index/btree_compressed/tree.h"
#include "index/btree_compressed/node.h"
#include "index/btree_compressed/internal_node.h"
#include "index/btree_compressed/leaf_node.h"
#include "util/buffer.h"

#include <queue>
#include <unordered_set>
#include <vector>

namespace BPlusTreeCompressed {

thread_local std::vector<std::tuple<PageID, int, char*>> insertPath;
thread_local std::vector<std::tuple<PageID, int, char*>> deletePath;

namespace {
// Internal nodes have no fixed cardinality (variable-length compressed keys), so
// "underutilized" has to be computed from the node's actual persisted byte size.
template <typename K, typename CompressionCodec>
bool internalUnderUtilized(InternalNode<K, CompressionCodec>* node) {
    using IN = InternalNode<K, CompressionCodec>;
    const size_t size = IN::kHeaderSize + node->getKeySize()
                       + static_cast<size_t>(node->getCount() + 1) * sizeof(PageID);
    return node->isUnderUtilized(size);
}
} // namespace

template <typename K, typename V, typename CompressionCodec>
BTree<K, V, CompressionCodec>::BTree(std::string indexFile, bool truncate)
    : sm(indexFile, truncate), pageTable(), rootID(-1) {
    init(truncate);
}

template <typename K, typename V, typename CompressionCodec>
void BTree<K, V, CompressionCodec>::init(bool /*truncate*/) {
    rootID = alloc(kPageSize);
    auto buffer = g_manager->getBuffer(0);
    auto rootNode = new (buffer->getData()) LeafNode<K, V, CompressionCodec>();
    write(rootNode, rootID);
}

template <typename K, typename V, typename CompressionCodec>
void BTree<K, V, CompressionCodec>::bulkLoad(std::vector<std::pair<K, V>>& data) {
    if (data.empty()) return;

    std::vector<K> keys; keys.reserve(data.size());
    std::vector<V> values; values.reserve(data.size());
    for (size_t i = 0; i < data.size(); ++i) {
        keys.push_back(data[i].first);
        values.push_back(data[i].second);
    }

    std::vector<K> childKeys;
    std::vector<PageID> childIDs;
    size_t offset = 0;
    while (offset < keys.size()) {
        K maxKey;
        auto buffer = g_manager->getNextBuffer();
        const PageID leafID = alloc(kPageSize);
        auto leaf = new (buffer->getData()) LeafNode<K, V, CompressionCodec>(0, 0);
        int num = leaf->bulkLoad(buffer, keys.data() + offset, values.data() + offset,
                                  static_cast<int>(keys.size() - offset), maxKey);
        offset += num;
        write(buffer->getData(), leafID, kPageSize);
        childKeys.push_back(maxKey);
        childIDs.push_back(leafID);
    }

    // Wire up leaf-level next pointers now that every leaf's PageID is known.
    for (size_t i = 0; i + 1 < childIDs.size(); ++i) {
        alignas(kPageSize) char page[kPageSize];
        read(page, childIDs[i]);
        auto leaf = reinterpret_cast<LeafNode<K, V, CompressionCodec>*>(page);
        leaf->setNext(childIDs[i + 1]);
        write(page, childIDs[i]);
    }

    while (childKeys.size() > 1) {
        std::vector<K> tempKeys;
        std::vector<PageID> tempIDs;
        offset = 0;
        while (offset < childKeys.size()) {
            K maxKey;
            auto buffer = g_manager->getNextBuffer();
            const PageID internalID = alloc(kPageSize);
            auto internal = new (buffer->getData()) InternalNode<K, CompressionCodec>(0);
            int num = internal->bulkLoad(buffer, childKeys.data() + offset, childIDs.data() + offset,
                                          static_cast<int>(childKeys.size() - offset), maxKey);
            offset += num;
            write(buffer->getData(), internalID, kPageSize);
            tempKeys.push_back(maxKey);
            tempIDs.push_back(internalID);
        }
        childKeys.swap(tempKeys);
        childIDs.swap(tempIDs);
    }

    rootID = childIDs[0];
}

template <typename K, typename V, typename CompressionCodec>
bool BTree<K, V, CompressionCodec>::insert(const K& key, const V& value) {
    insertPath.clear();
    PageID pageID = rootID;
    // Descent only needs to compute a lower-bound position at each internal hop -- readNoDecode
    // + lowerBoundSeek does that without decoding anything. Every buffer stashed in insertPath is
    // therefore NOT yet decoded; if a split later cascades up to one of them, whoever pops it back
    // off must decompressKeys() it first (see splitLeafAndInsert/splitInternalAndInsert).
    auto buffer = readNoDecode(pageID);
    auto node = reinterpret_cast<Node<K>*>(buffer->getData());

    while (node->getType() == NodeType::INTERNAL) {
        auto internal = static_cast<InternalNode<K, CompressionCodec>*>(node);
        const int pos = internal->lowerBoundSeek(key);
        insertPath.push_back({pageID, pos, reinterpret_cast<char*>(buffer)});
        pageID = internal->getChild(pos);
        buffer = readNoDecode(pageID);
        node = reinterpret_cast<Node<K>*>(buffer->getData());
    }

    // leaf->insert() now handles its own decode internally (seek/resume for the common update and
    // tail-append cases, a real decode only for a middle insertion point or an about-to-split tail
    // append) -- no need to unconditionally decode the whole page here first.
    auto leaf = static_cast<LeafNode<K, V, CompressionCodec>*>(node);
    NodeOperation op = leaf->insert(buffer, key, value);
    if (op == NodeOperation::INSERT) {
        write(leaf, pageID);
        return true;
    } else if (op == NodeOperation::UPDATE) {
        write(leaf, pageID);
        return false;
    } else {
        assert(op == NodeOperation::SPLIT);
        splitLeafAndInsert(buffer, leaf, pageID);
        return true;
    }
}

// `left` already holds the newly-inserted key/value (LeafNode::insert mutates first and
// only then reports SPLIT once it detects overflow) -- this just divides the already-grown
// node and propagates the promoted separator upward.
template <typename K, typename V, typename CompressionCodec>
void BTree<K, V, CompressionCodec>::splitLeafAndInsert(Buffer<K>* buffer, LeafNode<K, V, CompressionCodec>* left, PageID leftID) {
    K splitKey;
    auto siblingBuffer = g_manager->getSiblingBuffer();
    const PageID rightID = alloc(kPageSize);
    auto right = left->split(buffer, splitKey, siblingBuffer);
    left->setNext(rightID);
    write(right, rightID);
    write(left, leftID);

    if (!insertPath.empty()) {
        auto [parentID, childIdx, parentPtr] = insertPath.back();
        insertPath.pop_back();

        auto parentBuffer = reinterpret_cast<Buffer<K>*>(parentPtr);
        auto parent = reinterpret_cast<InternalNode<K, CompressionCodec>*>(parentBuffer->getData());
        // Descent left this buffer undecoded (readNoDecode) -- insert() now handles its own
        // decode internally (seek/resume for the common tail-append case, a real decode only for
        // a middle insertion point or an about-to-split tail append), so no need to unconditionally
        // decode the whole page here first.
        NodeOperation ret = parent->insert(parentBuffer, splitKey, rightID);
        if (ret == NodeOperation::INSERT)
            write(parent, parentID);
        else {
            assert(ret == NodeOperation::SPLIT);
            splitInternalAndInsert(parentBuffer, parent, parentID);
        }
    } else
        makeRoot(splitKey, leftID, rightID);
}

// Same story as splitLeafAndInsert: `left` already holds the separator/child that
// overflowed it.
template <typename K, typename V, typename CompressionCodec>
void BTree<K, V, CompressionCodec>::splitInternalAndInsert(Buffer<K>* buffer, InternalNode<K, CompressionCodec>* left, PageID leftID) {
    K splitKey;
    auto siblingBuffer = g_manager->getSiblingBuffer();
    const PageID rightID = alloc(kPageSize);
    auto right = left->split(buffer, splitKey, siblingBuffer);
    write(right, rightID);
    write(left, leftID);

    if (!insertPath.empty()) {
        auto [parentID, childIdx, parentPtr] = insertPath.back();
        insertPath.pop_back();

        auto parentBuffer = reinterpret_cast<Buffer<K>*>(parentPtr);
        auto parent = reinterpret_cast<InternalNode<K, CompressionCodec>*>(parentBuffer->getData());
        // Descent left this buffer undecoded (readNoDecode) -- insert() now handles its own
        // decode internally (seek/resume for the common tail-append case, a real decode only for
        // a middle insertion point or an about-to-split tail append), so no need to unconditionally
        // decode the whole page here first.
        NodeOperation ret = parent->insert(parentBuffer, splitKey, rightID);
        if (ret == NodeOperation::INSERT)
            write(parent, parentID);
        else {
            assert(ret == NodeOperation::SPLIT);
            splitInternalAndInsert(parentBuffer, parent, parentID);
        }
    } else
        makeRoot(splitKey, leftID, rightID);
}

template <typename K, typename V, typename CompressionCodec>
void BTree<K, V, CompressionCodec>::makeRoot(const K& sepKey, PageID leftID, PageID rightID) {
    auto buffer = g_manager->getBuffer(0);
    const PageID newRootID = alloc(kPageSize);
    auto root = new (buffer->getData()) InternalNode<K, CompressionCodec>(leftID, rightID);
    root->compressKey(buffer, sepKey);
    write(root, newRootID);
    rootID = newRootID;
}

template <typename K, typename V, typename CompressionCodec>
bool BTree<K, V, CompressionCodec>::remove(const K& key) {
    // Disabled -- assert loudly rather than silently
    // returning true like poco_tree/poco_tree_compressed's stub, so a caller that actually
    // depends on delete working fails fast instead of getting a false success. Matches PGM::Tree::
    // remove's identical pattern/rationale. Unlike PGM (which never had delete), this module's
    // delete/rebalance path (rebalanceLeaf/rebalanceInternal/LeafNode::remove/merge/redistribute/
    // InternalNode::removeSepAndRightChild/merge/redistribute/setSepKeyAt) IS implemented but has a
    // confirmed data-corruption bug (compression_codec.h's decode() failing on an InternalNode
    // separator array after setSepKeyAt's splice-and-re-encode, root cause not yet found) --
    // disabled here rather than left reachable and silently wrong.
    assert(false && "BPlusTreeCompressed::BTree::remove is disabled: known data-corruption bug, not yet fixed");
    return false;
}

template <typename K, typename V, typename CompressionCodec>
void BTree<K, V, CompressionCodec>::rebalanceLeaf(Buffer<K>* buffer, LeafNode<K, V, CompressionCodec>* node, PageID nodeID) {
    if (deletePath.empty()) {
        write(node, nodeID);
        return;
    }

    auto [parentID, childIdx, parentPtr] = deletePath.back();
    deletePath.pop_back();
    auto parentBuffer = reinterpret_cast<Buffer<K>*>(parentPtr);
    auto parent = reinterpret_cast<InternalNode<K, CompressionCodec>*>(parentBuffer->getData());

    const int parentKeys = parent->getCount();
    const bool hasRight = (childIdx < parentKeys);
    const bool hasLeft = (childIdx > 0);
    if (!hasRight && !hasLeft) {
        write(node, nodeID);
        return;
    }

    const int sepIndex = hasRight ? childIdx : (childIdx - 1);
    const PageID siblingID = hasRight ? parent->getChild(childIdx + 1) : parent->getChild(childIdx - 1);

    auto siblingBuffer = g_manager->getSiblingBuffer();
    read(siblingBuffer->getData(), siblingID);
    auto siblingNode = reinterpret_cast<LeafNode<K, V, CompressionCodec>*>(siblingBuffer->getData());
    siblingNode->decompressKeys(siblingBuffer);

    LeafNode<K, V, CompressionCodec>* L;
    LeafNode<K, V, CompressionCodec>* R;
    Buffer<K>* LBuf; Buffer<K>* RBuf;
    PageID LID, RID;
    if (hasRight) { L = node; LBuf = buffer; LID = nodeID; R = siblingNode; RBuf = siblingBuffer; RID = siblingID; }
    else { L = siblingNode; LBuf = siblingBuffer; LID = siblingID; R = node; RBuf = buffer; RID = nodeID; }

    if (L->merge(LBuf, R, RBuf)) {
        write(L, LID);
        parent->removeSepAndRightChild(parentBuffer, sepIndex);
        free(RID);

        if (parentID == rootID) {
            if (parent->getCount() == 0) { // decrease tree height
                rootID = parent->getChild(0);
                free(parentID);
            } else
                write(parent, parentID);
        } else if (internalUnderUtilized(parent))
            rebalanceInternal(parentBuffer, parent, parentID);
        else
            write(parent, parentID);
    } else { // redistribute
        if (!L->redistribute(LBuf, R, RBuf)) {
            write(node, nodeID);
            return;
        }
        write(L, LID);
        write(R, RID);

        const K newSep = L->maxKey(LBuf);
        parent->setSepKeyAt(parentBuffer, sepIndex, newSep);
        write(parent, parentID);
    }
}

template <typename K, typename V, typename CompressionCodec>
void BTree<K, V, CompressionCodec>::rebalanceInternal(Buffer<K>* buffer, InternalNode<K, CompressionCodec>* node, PageID nodeID) {
    if (deletePath.empty()) {
        write(node, nodeID);
        return;
    }

    auto [parentID, childIdx, parentPtr] = deletePath.back();
    deletePath.pop_back();
    auto parentBuffer = reinterpret_cast<Buffer<K>*>(parentPtr);
    auto parent = reinterpret_cast<InternalNode<K, CompressionCodec>*>(parentBuffer->getData());

    const int parentKeys = parent->getCount();
    const bool hasRight = (childIdx < parentKeys);
    const bool hasLeft = (childIdx > 0);
    if (!hasRight && !hasLeft) {
        write(node, nodeID);
        return;
    }

    const int sepIndex = hasRight ? childIdx : (childIdx - 1);
    const PageID siblingID = hasRight ? parent->getChild(childIdx + 1) : parent->getChild(childIdx - 1);

    auto siblingBuffer = g_manager->getSiblingBuffer();
    read(siblingBuffer->getData(), siblingID);
    auto siblingNode = reinterpret_cast<InternalNode<K, CompressionCodec>*>(siblingBuffer->getData());
    siblingNode->decompressKeys(siblingBuffer);

    InternalNode<K, CompressionCodec>* L;
    InternalNode<K, CompressionCodec>* R;
    Buffer<K>* LBuf; Buffer<K>* RBuf;
    PageID LID, RID;
    K sep = parent->sepKeyAt(parentBuffer, sepIndex);
    if (hasRight) { L = node; LBuf = buffer; LID = nodeID; R = siblingNode; RBuf = siblingBuffer; RID = siblingID; }
    else { L = siblingNode; LBuf = siblingBuffer; LID = siblingID; R = node; RBuf = buffer; RID = nodeID; }

    if (L->merge(LBuf, R, RBuf, sep)) {
        write(L, LID);
        parent->removeSepAndRightChild(parentBuffer, sepIndex);
        free(RID);

        if (parentID == rootID) {
            if (parent->getCount() == 0) {
                rootID = parent->getChild(0);
                free(parentID);
            } else
                write(parent, parentID);
        } else if (internalUnderUtilized(parent))
            rebalanceInternal(parentBuffer, parent, parentID);
        else
            write(parent, parentID);
    } else { // redistribute
        K newSep = sep;
        if (!L->redistribute(LBuf, R, RBuf, newSep)) {
            write(node, nodeID);
            return;
        }
        write(L, LID);
        write(R, RID);
        parent->setSepKeyAt(parentBuffer, sepIndex, newSep);
        write(parent, parentID);
    }
}

template <typename K, typename V, typename CompressionCodec>
void BTree<K, V, CompressionCodec>::shrinkRootIfNeeded() {
    if (rootID == static_cast<PageID>(-1)) return;
    while (true) {
        alignas(kPageSize) char page[kPageSize];
        read(page, rootID);
        auto* node = reinterpret_cast<Node<K>*>(page);
        if (node->getType() != NodeType::INTERNAL) return;
        auto* internal = reinterpret_cast<InternalNode<K, CompressionCodec>*>(page);
        if (internal->getCount() != 0) return;
        const PageID newRootID = internal->getChild(0);
        free(rootID);
        rootID = newRootID;
    }
}

template <typename K, typename V, typename CompressionCodec>
bool BTree<K, V, CompressionCodec>::find(const K& key, V& value) {
    PageID pageID = rootID;
    auto buffer = readNoDecode(pageID);
    auto node = reinterpret_cast<Node<K>*>(buffer->getData());

    while (node->getType() == NodeType::INTERNAL) {
        auto internal = static_cast<InternalNode<K, CompressionCodec>*>(node);
        const int pos = internal->lowerBoundSeek(key);
        pageID = internal->getChild(pos);
        buffer = readNoDecode(pageID);
        node = reinterpret_cast<Node<K>*>(buffer->getData());
    }

    auto leaf = static_cast<LeafNode<K, V, CompressionCodec>*>(node);
    return leaf->findFast(key, value) == NodeOperation::FIND;
}

template <typename K, typename V, typename CompressionCodec>
int BTree<K, V, CompressionCodec>::scan(const K& key, int num, std::vector<V>& results) {
    PageID pageID = rootID;
    auto buffer = readNoDecode(pageID);
    auto node = reinterpret_cast<Node<K>*>(buffer->getData());

    while (node->getType() == NodeType::INTERNAL) {
        auto internal = static_cast<InternalNode<K, CompressionCodec>*>(node);
        const int pos = internal->lowerBoundSeek(key);
        pageID = internal->getChild(pos);
        buffer = readNoDecode(pageID);
        node = reinterpret_cast<Node<K>*>(buffer->getData());
    }

    auto leaf = static_cast<LeafNode<K, V, CompressionCodec>*>(node);

    int count = 0;
    while (pageID && count < num) {
        const int cnt = leaf->scanFast(key, num - count, results);
        count += cnt;
        if (count >= num) break;
        pageID = leaf->getNext();
        if (pageID == 0) break;
        buffer = readNoDecode(pageID);
        leaf = reinterpret_cast<LeafNode<K, V, CompressionCodec>*>(buffer->getData());
    }
    return count;
}

template <typename K, typename V, typename CompressionCodec>
void BTree<K, V, CompressionCodec>::print() {
    if (rootID == static_cast<PageID>(-1)) return;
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
                const auto* internal = reinterpret_cast<const InternalNode<K, CompressionCodec>*>(page);
                internal->print();
                for (int childIdx = 0; childIdx <= internal->getCount(); ++childIdx)
                    temp.push(internal->getChild(childIdx));
            } else {
                const auto* leaf = reinterpret_cast<const LeafNode<K, V, CompressionCodec>*>(page);
                leaf->print();
            }
        } while (!pending.empty());
        pending.swap(temp);
        ++level;
    }
}

template <typename K, typename V, typename CompressionCodec>
FootprintBreakdown BTree<K, V, CompressionCodec>::footprintBreakdown() {
    FootprintBreakdown result{0, 0};
    if (rootID == static_cast<PageID>(-1)) return result;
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
        const auto* internal = reinterpret_cast<const InternalNode<K, CompressionCodec>*>(page);
        for (int childIdx = 0; childIdx <= internal->getCount(); ++childIdx)
            pending.push_back(internal->getChild(childIdx));
    }
    return result;
}

template <typename K, typename V, typename CompressionCodec>
uint64_t BTree<K, V, CompressionCodec>::footprint() {
    const auto breakdown = footprintBreakdown();
    return breakdown.leafBytes + breakdown.nonLeafBytes;
}

template <typename K, typename V, typename CompressionCodec>
int BTree<K, V, CompressionCodec>::height() {
    if (rootID == static_cast<PageID>(-1)) return 0;
    int levels = 0;
    PageID pageID = rootID;
    alignas(kPageSize) char page[kPageSize];

    while (pageID != 0) {
        ++levels;
        read(page, pageID);
        const auto* node = reinterpret_cast<const Node<K>*>(page);
        if (node->getType() == NodeType::LEAF) break;
        const auto* internal = reinterpret_cast<const InternalNode<K, CompressionCodec>*>(page);
        pageID = internal->getChild(0);
    }
    return levels;
}

template <typename K, typename V, typename CompressionCodec>
double BTree<K, V, CompressionCodec>::utilization() {
    if (rootID == static_cast<PageID>(-1)) return 0.0;
    alignas(kPageSize) char page[kPageSize];

    uint64_t globalTotalBytes = 0;
    uint64_t globalUsedBytes = 0;
    std::vector<double> utilizations;
    std::queue<PageID> pending;
    pending.push(rootID);

    while (!pending.empty()) {
        uint64_t totalBytes = 0;
        uint64_t usedBytes = 0;
        std::queue<PageID> temp;
        do {
            PageID pageID = pending.front();
            pending.pop();
            read(page, pageID);
            const auto type = *reinterpret_cast<NodeType*>(page);
            totalBytes += kPageSize;
            if (type == NodeType::INTERNAL) {
                auto* internal = reinterpret_cast<const InternalNode<K, CompressionCodec>*>(page);
                const int count = internal->getCount();
                usedBytes += InternalNode<K, CompressionCodec>::kHeaderSize + internal->getKeySize()
                           + static_cast<uint64_t>(count + 1) * sizeof(PageID);
                for (int childIdx = 0; childIdx <= count; ++childIdx)
                    temp.push(internal->getChild(childIdx));
            } else {
                auto* leaf = reinterpret_cast<const LeafNode<K, V, CompressionCodec>*>(page);
                const int count = leaf->getCount();
                usedBytes += LeafNode<K, V, CompressionCodec>::kHeaderSize + leaf->getKeySize()
                           + static_cast<uint64_t>(count) * sizeof(V);
            }
        } while (!pending.empty());
        globalTotalBytes += totalBytes;
        globalUsedBytes += usedBytes;
        utilizations.push_back(totalBytes ? static_cast<double>(usedBytes) / totalBytes : 0.0);
        pending = std::move(temp);
    }

    for (size_t i = 0; i < utilizations.size(); ++i)
        std::cout << "Level " << i << " Utilization: " << utilizations[i] * 100 << "%\n";
    return globalTotalBytes ? static_cast<double>(globalUsedBytes) / globalTotalBytes : 0.0;
}

// Diagnostic -- see tree.h. Mirrors utilization()'s BFS traversal, but instead of byte
// usage, tallies getCount() (the key count a single seek() call at that node actually walks) per
// level. Leaves are skipped -- leaves store real keys 1:1 in both this tree and
// poco_tree_compressed, so leaf-level seek() cost isn't part of the structural comparison this
// is measuring.
template <typename K, typename V, typename CompressionCodec>
void BTree<K, V, CompressionCodec>::printSeekKeyStats() {
    if (rootID == static_cast<PageID>(-1)) return;
    alignas(kPageSize) char page[kPageSize];
    std::vector<std::vector<int>> perLevelKeyCounts;
    std::queue<PageID> pending;
    pending.push(rootID);

    while (!pending.empty()) {
        std::queue<PageID> temp;
        std::vector<int> keyCounts;
        do {
            PageID pageID = pending.front();
            pending.pop();
            read(page, pageID);
            const auto type = *reinterpret_cast<NodeType*>(page);
            if (type == NodeType::INTERNAL) {
                auto* internal = reinterpret_cast<const InternalNode<K, CompressionCodec>*>(page);
                const int count = internal->getCount();
                keyCounts.push_back(count);
                for (int childIdx = 0; childIdx <= count; ++childIdx)
                    temp.push(internal->getChild(childIdx));
            }
            // LEAF: not tallied, see comment above.
        } while (!pending.empty());
        if (!keyCounts.empty())
            perLevelKeyCounts.push_back(std::move(keyCounts));
        pending = std::move(temp);
    }

    for (size_t lvl = 0; lvl < perLevelKeyCounts.size(); ++lvl) {
        auto& v = perLevelKeyCounts[lvl];
        int64_t sum = 0;
        int mn = v[0], mx = v[0];
        for (auto x : v) { sum += x; mn = std::min(mn, x); mx = std::max(mx, x); }
        std::cout << "  [seekKeyStats] Level " << lvl << ": pages=" << v.size()
                   << " minKeys=" << mn << " avgKeys=" << (double)sum / v.size()
                   << " maxKeys=" << mx << "\n";
    }
}

template <typename K, typename V, typename CompressionCodec>
void BTree<K, V, CompressionCodec>::write(Node<K>* node, PageID pageID, size_t size) {
    // Keys are already compressed in-place by the node's own insert/split/merge/
    // redistribute/bulkLoad methods before this is ever called.
    sm.write(reinterpret_cast<char*>(node), getOffset(pageID), size);
}

template <typename K, typename V, typename CompressionCodec>
Buffer<K>* BTree<K, V, CompressionCodec>::readNoDecode(PageID pageID, size_t size) {
    auto buffer = g_manager->getNextBuffer();
    sm.read(buffer->getData(), getOffset(pageID), size);
    return buffer;
}

template <typename K, typename V, typename CompressionCodec>
void BTree<K, V, CompressionCodec>::write(char* buffer, PageID pageID, size_t size) {
    sm.write(buffer, getOffset(pageID), size);
}

template <typename K, typename V, typename CompressionCodec>
Buffer<K>* BTree<K, V, CompressionCodec>::read(PageID pageID, size_t size) {
    auto buffer = g_manager->getNextBuffer();
    auto ptr = buffer->getData();
    sm.read(ptr, getOffset(pageID), size);
    auto node = reinterpret_cast<Node<K>*>(ptr);

    // Decompress keys into the buffer's scratch vector so callers can binary-search/read them.
    if (node->getType() == NodeType::LEAF) {
        auto leaf = reinterpret_cast<LeafNode<K, V, CompressionCodec>*>(ptr);
        leaf->decompressKeys(buffer);
    } else {
        auto internal = reinterpret_cast<InternalNode<K, CompressionCodec>*>(ptr);
        internal->decompressKeys(buffer);
    }

    return buffer;
}

template <typename K, typename V, typename CompressionCodec>
void BTree<K, V, CompressionCodec>::read(char* buffer, PageID pageID, size_t size) {
    sm.read(buffer, getOffset(pageID), size);
}

template <typename K, typename V, typename CompressionCodec>
PageID BTree<K, V, CompressionCodec>::alloc(size_t size) {
    const PageID pageID = pageTable.getNextPageID();
    pageTable.set(pageID, sm.alloc(size));
    return pageID;
}

template <typename K, typename V, typename CompressionCodec>
void BTree<K, V, CompressionCodec>::free(PageID pageID) {
    const auto offset = pageTable.get(pageID);
    pageTable.unset(pageID);
    sm.free(offset);
}

template <typename K, typename V, typename CompressionCodec>
Offset BTree<K, V, CompressionCodec>::getOffset(PageID pageID) {
    return pageTable.get(pageID);
}

template <typename K, typename V, typename CompressionCodec>
std::vector<LevelKeyStats> BTree<K, V, CompressionCodec>::keyStats() {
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
                auto* internal = reinterpret_cast<const InternalNode<K, CompressionCodec>*>(page);
                const int count = internal->getCount();
                level.entries += count + 1;
                for (int childIdx = 0; childIdx <= count; ++childIdx)
                    temp.push(internal->getChild(childIdx));
            } else {
                auto* leaf = reinterpret_cast<const LeafNode<K, V, CompressionCodec>*>(page);
                level.leaf = true;
                level.entries += leaf->getCount();
            }
        } while (!pending.empty());
        levels.push_back(level);
        pending = std::move(temp);
    }
    return levels;
}

template class BTree<Key, Value, CompressionType>;

} // namespace BPlusTreeCompressed
