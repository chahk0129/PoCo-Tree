#include "index/btree_compressed/leaf_node.h"
#include <algorithm>

namespace BPlusTreeCompressed {

template <typename K, typename V, typename CompressionCodec>
LeafNode<K, V, CompressionCodec>::LeafNode(int count, PageID next)
    : Node<K>(NodeType::LEAF, count), next(next) { }

template <typename K, typename V, typename CompressionCodec>
NodeOperation LeafNode<K, V, CompressionCodec>::insert(Buffer<K>* buffer, const K& key, const V& value) {
    auto& compressedKeys = buffer->getCompressedKeys();
    const int cnt = Node<K>::getCount();
    auto values = reinterpret_cast<V*>(data);

    if (cnt == 0) { // empty node -- nothing to seek/decode either way
        values[0] = value;
        CompressionCodec::encode(&key, 1, compressedKeys);
        auto keysPtr = reinterpret_cast<std::byte*>(data + sizeof(V));
        memcpy(keysPtr, compressedKeys.data(), compressedKeys.size());
        Node<K>::setKeySize(static_cast<uint32_t>(compressedKeys.size()));
        Node<K>::incrementCount();
        return NodeOperation::INSERT;
    }

    if constexpr (CompressionCodec::kRandomAccess) {
        // Seek in the packed offsets, size the result exactly (O(1)), then -- when it fits --
        // edit the page in place: the key region moves up one value (sizeof(V)) while the new
        // key's slot opens inside it, so no untouched key is decoded or copied through scratch.
        // Tail appends take the same path.
        auto keys = reinterpret_cast<std::byte*>(data + cnt * sizeof(V));
        const uint32_t keySize = Node<K>::getKeySize();
        Compression::SeekResult r = CompressionCodec::seek(keys, keySize, cnt, key);
        if (r.found) {
            values[r.index] = value;
            return NodeOperation::UPDATE;
        }
        const int pos = static_cast<int>(r.index);
        const size_t newKeySize = CompressionCodec::spliceSize(keys, keySize, cnt, pos, pos, &key, 1);
        const bool full = isFull(kHeaderSize + newKeySize + static_cast<size_t>(cnt + 1) * sizeof(V));
        // Keys before values: the values shift below writes into the key region's old first bytes.
        const size_t capacity = kPageSize - kHeaderSize - static_cast<size_t>(cnt) * sizeof(V);
        if (full || CompressionCodec::insertShifted(keys, keySize, cnt, pos, key, sizeof(V), capacity) == 0) {
            // Overflow (split() slices the overflowed encoding from compressedKeys), or the base or
            // width changes (every slot is rebased): build it in scratch once.
            CompressionCodec::splice(keys, keySize, cnt, pos, pos, &key, 1, compressedKeys);
            if (!full)
                memcpy(keys + sizeof(V), compressedKeys.data(), compressedKeys.size());
        }
        memmove(values + pos + 1, values + pos, (cnt - pos) * sizeof(V));
        values[pos] = value;
        Node<K>::setKeySize(static_cast<uint32_t>(newKeySize));
        Node<K>::incrementCount();
        return full ? NodeOperation::SPLIT : NodeOperation::INSERT;
    }

    // Locate the key (or confirm it's an update) AND, in the same walk, park an incremental
    // encoder ready to append if it lands at the tail -- see seekOrResume()'s comment. Covers
    // UPDATE with no re-encode at all, and a tail INSERT with no full decode/encode -- only a
    // middle insertion point falls back to the real decode/splice/encode path below.
    const auto* keysPtr = reinterpret_cast<const std::byte*>(data + cnt * sizeof(V));
    typename CompressionCodec::IncrementalEncoder enc(compressedKeys);
    Compression::SeekResult r = enc.seekOrResume(keysPtr, Node<K>::getKeySize(), cnt, key);

    if (r.found) {
        values[r.index] = value;
        return NodeOperation::UPDATE;
    }

    if (static_cast<int>(r.index) == cnt) {
        enc.append(key);
        const int newCount = cnt + 1;
        const size_t size = kHeaderSize + enc.byteSize() + static_cast<size_t>(newCount) * sizeof(V);
        values[cnt] = value; // pure append -- no shift needed
        Node<K>::setKeySize(static_cast<uint32_t>(enc.byteSize()));
        Node<K>::incrementCount();
        if (isFull(size)) {
            // split() needs the full decoded array -- decode it now, from the encoder's own
            // (already up to date) bytes, not the untouched-until-now page. This is the only
            // point a tail append ever pays for a full decode: right as it's about to split
            // anyway, not on every insert.
            CompressionCodec::decode(enc.bytes().data(), enc.byteSize(), newCount, buffer->getDecompressedKeys());
            return NodeOperation::SPLIT;
        }
        auto newKeysPtr = reinterpret_cast<std::byte*>(data + newCount * sizeof(V));
        memcpy(newKeysPtr, enc.bytes().data(), enc.byteSize());
        return NodeOperation::INSERT;
    }

    // Middle insert: falls back to full decode -> splice -> re-encode (unavoidable here).
    auto& decompressedKeys = buffer->getDecompressedKeys();
    CompressionCodec::decode(keysPtr, Node<K>::getKeySize(), cnt, decompressedKeys);
    const int pos = static_cast<int>(r.index);
    decompressedKeys.insert(decompressedKeys.begin() + pos, key);
    memmove(values + pos + 1, values + pos, (cnt - pos) * sizeof(V));
    values[pos] = value;

    CompressionCodec::encode(decompressedKeys.data(), cnt + 1, compressedKeys);
    int newKeySize = static_cast<int>(compressedKeys.size());
    Node<K>::setKeySize(static_cast<uint32_t>(newKeySize));
    Node<K>::incrementCount();
    size_t size = kHeaderSize + newKeySize + (cnt + 1) * sizeof(V);
    if (isFull(size)) // need to split; caller will re-derive layout from decompressedKeys
        return NodeOperation::SPLIT;
    auto keysPtrOut = reinterpret_cast<std::byte*>(data + (cnt + 1) * sizeof(V));
    memcpy(keysPtrOut, compressedKeys.data(), newKeySize);
    return NodeOperation::INSERT;
}

template <typename K, typename V, typename CompressionCodec>
NodeOperation LeafNode<K, V, CompressionCodec>::remove(Buffer<K>* buffer, const K& key) {
    const int cnt = Node<K>::getCount();
    auto& decompressedKeys = buffer->getDecompressedKeys();
    auto& compressedKeys = buffer->getCompressedKeys();

    auto values = reinterpret_cast<V*>(data);
    const int pos = lowerBound(decompressedKeys, key);
    if (pos < cnt && decompressedKeys[pos] == key) {
        memmove(values + pos, values + pos + 1, (cnt - pos - 1) * sizeof(V));
        decompressedKeys.erase(decompressedKeys.begin() + pos);

        CompressionCodec::encode(decompressedKeys.data(), cnt - 1, compressedKeys);
        int newKeySize = static_cast<int>(compressedKeys.size());
        auto keysPtr = reinterpret_cast<std::byte*>(data + (cnt - 1) * sizeof(V));
        memcpy(keysPtr, compressedKeys.data(), newKeySize);
        Node<K>::setKeySize(static_cast<uint32_t>(newKeySize));
        Node<K>::decrementCount();
        size_t size = kHeaderSize + newKeySize + (cnt - 1) * sizeof(V);
        if (isUnderUtilized(size)) // need to merge or redistribute
            return NodeOperation::REBALANCE;
        return NodeOperation::REMOVE;
    }
    return NodeOperation::NONE;
}

template <typename K, typename V, typename CompressionCodec>
NodeOperation LeafNode<K, V, CompressionCodec>::find(Buffer<K>* buffer, const K& key, V& value) const {
    const int cnt = Node<K>::getCount();
    auto& decompressedKeys = buffer->getDecompressedKeys();
    auto values = reinterpret_cast<const V*>(data);
    const int pos = lowerBound(decompressedKeys, key);
    if (pos < cnt && decompressedKeys[pos] == key) {
        value = values[pos];
        return NodeOperation::FIND;
    }
    return NodeOperation::NONE;
}

template <typename K, typename V, typename CompressionCodec>
NodeOperation LeafNode<K, V, CompressionCodec>::findFast(const K& key, V& value) const {
    const int cnt = Node<K>::getCount();
    if (cnt == 0) return NodeOperation::NONE;
    const auto* keysPtr = reinterpret_cast<const std::byte*>(data + cnt * sizeof(V));
    Compression::SeekResult r = CompressionCodec::seek(keysPtr, Node<K>::getKeySize(), cnt, key);
    if (!r.found) return NodeOperation::NONE;
    auto values = reinterpret_cast<const V*>(data);
    value = values[r.index];
    return NodeOperation::FIND;
}

template <typename K, typename V, typename CompressionCodec>
int LeafNode<K, V, CompressionCodec>::scanFast(const K& key, int num, std::vector<V>& results) const {
    const int cnt = Node<K>::getCount();
    if (cnt == 0) return 0;
    const auto* keysPtr = reinterpret_cast<const std::byte*>(data + cnt * sizeof(V));
    Compression::SeekResult r = CompressionCodec::seek(keysPtr, Node<K>::getKeySize(), cnt, key);
    auto values = reinterpret_cast<const V*>(data);
    int cur = 0;
    for (int pos = static_cast<int>(r.index); pos < cnt && cur < num; ++pos) {
        results.push_back(values[pos]);
        ++cur;
    }
    return cur;
}

template <typename K, typename V, typename CompressionCodec>
int LeafNode<K, V, CompressionCodec>::scan(Buffer<K>* buffer, const K& key, int num, std::vector<V>& results) const {
    const int cnt = Node<K>::getCount();
    auto& decompressedKeys = buffer->getDecompressedKeys();

    auto values = reinterpret_cast<const V*>(data);
    int pos = lowerBound(decompressedKeys, key);
    int cur = 0;
    for (; pos < cnt && cur < num; ++pos) {
        if (decompressedKeys[pos] >= key) {
            results.push_back(values[pos]);
            ++cur;
        }
    }
    return cur;
}

template <typename K, typename V, typename CompressionCodec>
int LeafNode<K, V, CompressionCodec>::lowerBound(const std::vector<K>& keys, const K& key) const {
    int left = 0, right = Node<K>::getCount();
    while (left < right) {
        const int mid = left + (right - left) / 2;
        if (keys[mid] < key) left = mid + 1;
        else right = mid;
    }
    return left;
}

template <typename K, typename V, typename CompressionCodec>
LeafNode<K, V, CompressionCodec>* LeafNode<K, V, CompressionCodec>::split(Buffer<K>* buffer, K& splitKey, Buffer<K>* siblingBuffer) {
    auto& decompressedKeys = buffer->getDecompressedKeys(); // already up to date from insert()
    auto& compressedKeys = buffer->getCompressedKeys();
    auto values = reinterpret_cast<V*>(data);

    auto& siblingKeys = siblingBuffer->getDecompressedKeys();
    auto& siblingCompressedKeys = siblingBuffer->getCompressedKeys();
    auto siblingData = siblingBuffer->getData();

    const int cnt = Node<K>::getCount();
    const int leftCnt = cnt / 2;
    const int rightCnt = cnt - leftCnt;

    if constexpr (CompressionCodec::kRandomAccess) {
        // compressedKeys holds the overflowed (cnt-key) encoding insert() just produced: slice it
        // into the two halves directly -- the left half is usually a plain byte truncation, the
        // right half one rebase pass -- instead of decoding it and re-encoding both halves.
        const std::byte* all = compressedKeys.data();
        const size_t allSize = compressedKeys.size();
        splitKey = CompressionCodec::at(all, allSize, cnt, leftCnt - 1);
        CompressionCodec::slice(all, allSize, cnt, leftCnt, cnt, siblingCompressedKeys);
        const int rightKeySize = static_cast<int>(siblingCompressedKeys.size());
        auto right = new (siblingData) LeafNode(rightCnt, next);
        memcpy(right->data, values + leftCnt, rightCnt * sizeof(V));
        memcpy(right->data + rightCnt * sizeof(V), siblingCompressedKeys.data(), rightKeySize);
        right->setKeySize(static_cast<uint32_t>(rightKeySize));

        // slice() must not write into its own source, so the left half goes through a local
        // vector (splits are rare next to inserts) that then becomes this buffer's scratch.
        std::vector<std::byte> left;
        CompressionCodec::slice(all, allSize, cnt, 0, leftCnt, left);
        memcpy(data + leftCnt * sizeof(V), left.data(), left.size());
        compressedKeys.swap(left);
        Node<K>::setKeySize(static_cast<uint32_t>(compressedKeys.size()));
        Node<K>::setCount(leftCnt);
        return right;
    }

    splitKey = decompressedKeys[leftCnt - 1];

    // Snapshot the right half's keys before this node's own vector is truncated below.
    siblingKeys.assign(decompressedKeys.begin() + leftCnt, decompressedKeys.begin() + cnt);
    CompressionCodec::encode(siblingKeys.data(), rightCnt, siblingCompressedKeys);
    int rightKeySize = static_cast<int>(siblingCompressedKeys.size());

    auto right = new (siblingData) LeafNode(rightCnt, next);
    memcpy(right->data, values + leftCnt, rightCnt * sizeof(V));
    memcpy(right->data + rightCnt * sizeof(V), siblingCompressedKeys.data(), rightKeySize);
    right->setKeySize(static_cast<uint32_t>(rightKeySize));

    decompressedKeys.resize(leftCnt);
    CompressionCodec::encode(decompressedKeys.data(), leftCnt, compressedKeys);
    int leftKeySize = static_cast<int>(compressedKeys.size());
    auto keysPtr = reinterpret_cast<std::byte*>(data + leftCnt * sizeof(V));
    memcpy(keysPtr, compressedKeys.data(), leftKeySize);

    Node<K>::setKeySize(static_cast<uint32_t>(leftKeySize));
    Node<K>::setCount(leftCnt);
    return right;
}

template <typename K, typename V, typename CompressionCodec>
bool LeafNode<K, V, CompressionCodec>::merge(Buffer<K>* buffer, LeafNode* rightSibling, Buffer<K>* siblingBuffer) {
    auto& leftKeys = buffer->getDecompressedKeys();
    auto& rightKeys = siblingBuffer->getDecompressedKeys();
    auto& compressed = buffer->getCompressedKeys();

    const int L = Node<K>::getCount();
    const int R = rightSibling->getCount();

    std::vector<K> combined;
    combined.reserve(L + R);
    combined.insert(combined.end(), leftKeys.begin(), leftKeys.begin() + L);
    combined.insert(combined.end(), rightKeys.begin(), rightKeys.begin() + R);
    CompressionCodec::encode(combined.data(), L + R, compressed);

    const size_t size = kHeaderSize + compressed.size() + static_cast<size_t>(L + R) * sizeof(V);
    if (size > kPageSize)
        return false; // wouldn't fit in a single page; caller should redistribute instead

    auto leftValues = reinterpret_cast<V*>(data);
    auto rightValues = reinterpret_cast<V*>(rightSibling->data);
    memcpy(leftValues + L, rightValues, R * sizeof(V));

    auto keysPtr = reinterpret_cast<std::byte*>(data + (L + R) * sizeof(V));
    memcpy(keysPtr, compressed.data(), compressed.size());

    leftKeys.swap(combined);
    Node<K>::setKeySize(static_cast<uint32_t>(compressed.size()));
    Node<K>::setCount(L + R);
    next = rightSibling->getNext();
    return true;
}

template <typename K, typename V, typename CompressionCodec>
bool LeafNode<K, V, CompressionCodec>::redistribute(Buffer<K>* buffer, LeafNode* rightSibling, Buffer<K>* siblingBuffer) {
    auto& leftKeys = buffer->getDecompressedKeys();
    auto& rightKeys = siblingBuffer->getDecompressedKeys();
    auto& leftCompressed = buffer->getCompressedKeys();
    auto& rightCompressed = siblingBuffer->getCompressedKeys();

    const int L = Node<K>::getCount();
    const int R = rightSibling->getCount();
    if (L == R) return false;

    auto leftValues = reinterpret_cast<V*>(data);
    auto rightValues = reinterpret_cast<V*>(rightSibling->data);

    std::vector<K> allKeys;
    allKeys.reserve(L + R);
    allKeys.insert(allKeys.end(), leftKeys.begin(), leftKeys.begin() + L);
    allKeys.insert(allKeys.end(), rightKeys.begin(), rightKeys.begin() + R);

    std::vector<V> allValues(L + R);
    memcpy(allValues.data(), leftValues, L * sizeof(V));
    memcpy(allValues.data() + L, rightValues, R * sizeof(V));

    const int total = L + R;
    const int newLeft = total / 2;
    const int newRight = total - newLeft;

    memcpy(leftValues, allValues.data(), newLeft * sizeof(V));
    memcpy(rightValues, allValues.data() + newLeft, newRight * sizeof(V));

    leftKeys.assign(allKeys.begin(), allKeys.begin() + newLeft);
    rightKeys.assign(allKeys.begin() + newLeft, allKeys.end());

    CompressionCodec::encode(leftKeys.data(), newLeft, leftCompressed);
    CompressionCodec::encode(rightKeys.data(), newRight, rightCompressed);

    auto leftKeysPtr = reinterpret_cast<std::byte*>(data + newLeft * sizeof(V));
    memcpy(leftKeysPtr, leftCompressed.data(), leftCompressed.size());
    auto rightKeysPtr = reinterpret_cast<std::byte*>(rightSibling->data + newRight * sizeof(V));
    memcpy(rightKeysPtr, rightCompressed.data(), rightCompressed.size());

    Node<K>::setKeySize(static_cast<uint32_t>(leftCompressed.size()));
    Node<K>::setCount(newLeft);
    rightSibling->setKeySize(static_cast<uint32_t>(rightCompressed.size()));
    rightSibling->setCount(newRight);
    return true;
}

template <typename K, typename V, typename CompressionCodec>
K LeafNode<K, V, CompressionCodec>::maxKey(Buffer<K>* buffer) const {
    assert(Node<K>::getCount() > 0);
    return buffer->getDecompressedKeys()[Node<K>::getCount() - 1];
}

template <typename K, typename V, typename CompressionCodec>
int LeafNode<K, V, CompressionCodec>::bulkLoad(Buffer<K>* buffer, const K* keys, const V* values, int num, K& maxKey) {
    assert(num > 0);
    auto& decompressedKeys = buffer->getDecompressedKeys();
    auto& compressedKeys = buffer->getCompressedKeys();

    // Safe, compression-agnostic ceiling (count*sizeof(V) <= budget always holds regardless of
    // compression, since compressed key bytes can't be negative) -- bounds the search to a
    // realistic per-page size instead of `num`, which is the ENTIRE remaining dataset (often
    // orders of magnitude larger than what actually fits on one page). Confirmed empirically
    // (debug-build lldb probe, real timestamp data) that the resulting overshoot is large and
    // consistent (~35% of this ceiling, every page) -- so binary search is a clear win here, not
    // the regression a too-accurate hint would cause (see poco_tree_compressed's buildPage,
    // where the opposite was true and binary search was reverted).
    const int safeMaxCap = std::max(1, static_cast<int>((static_cast<double>(kPageSize) * kLoadFactor - kHeaderSize) / sizeof(V)));
    int lo = 1, hi = std::min(num, safeMaxCap), best = 0;

    // used(count) is monotonically non-decreasing in count -- the codec is forward, append-only
    // (same proof as poco_tree_compressed's LeafNode::buildPage), so binary search for the
    // largest feasible count is valid. Replaces a loop that grew one entry at a time, fully
    // re-encoding the accumulated prefix on every step -- unconditionally O(n^2), not just in an
    // overshoot case, since there was no hint to start from at all.
    while (lo <= hi) {
        int mid = lo + (hi - lo) / 2;
        size_t keyBytes;
        if constexpr (CompressionCodec::kRandomAccess) {
            keyBytes = CompressionCodec::sizeFor(keys[0], keys[mid - 1], mid); // exact, nothing encoded
        } else {
            decompressedKeys.assign(keys, keys + mid);
            CompressionCodec::encode(decompressedKeys.data(), mid, compressedKeys);
            keyBytes = compressedKeys.size();
        }
        size_t size = kHeaderSize + keyBytes + static_cast<size_t>(mid) * sizeof(V);
        if (!isFull(size) && static_cast<double>(size) / kPageSize <= kLoadFactor) { best = mid; lo = mid + 1; } else { hi = mid - 1; }
    }
    assert(best > 0 && "a single entry must always fit in a page's byte budget");
    int cnt = best;
    decompressedKeys.assign(keys, keys + cnt);
    CompressionCodec::encode(decompressedKeys.data(), cnt, compressedKeys); // final encode at the winning count

    auto nodeValues = reinterpret_cast<V*>(data);
    memcpy(nodeValues, values, cnt * sizeof(V));
    maxKey = decompressedKeys.back();
    int keySize = static_cast<int>(compressedKeys.size());
    auto keysPtr = reinterpret_cast<std::byte*>(data + cnt * sizeof(V));
    memcpy(keysPtr, compressedKeys.data(), keySize);
    Node<K>::setKeySize(static_cast<uint32_t>(keySize));
    Node<K>::setCount(cnt);
    return cnt;
}

template <typename K, typename V, typename CompressionCodec>
void LeafNode<K, V, CompressionCodec>::decompressKeys(Buffer<K>* buffer) {
    auto& decompressedKeys = buffer->getDecompressedKeys();
    int cnt = Node<K>::getCount();
    auto keysPtr = reinterpret_cast<const std::byte*>(data + cnt * sizeof(V));
    // First decode of this page's persisted key state -- fail loudly rather than silently
    // continue with an empty/wrong-sized array, which would otherwise surface as a confusing,
    // far-removed "key not found" much later.
    [[maybe_unused]] int result = CompressionCodec::decode(keysPtr, Node<K>::getKeySize(), cnt, decompressedKeys);
    assert(result == 0 && "LeafNode::decompressKeys: decode failed on persisted page state");
}

template <typename K, typename V, typename CompressionCodec>
void LeafNode<K, V, CompressionCodec>::compressKeys(Buffer<K>* buffer) {
    auto& decompressedKeys = buffer->getDecompressedKeys();
    auto& compressedKeys = buffer->getCompressedKeys();
    CompressionCodec::encode(decompressedKeys.data(), Node<K>::getCount(), compressedKeys);
}

template <typename K, typename V, typename CompressionCodec>
void LeafNode<K, V, CompressionCodec>::print() const {
    auto buffer = g_manager->getCurrentBuffer();
    auto& decompressedKeys = buffer->getDecompressedKeys();
    int cnt = Node<K>::getCount();
    auto keysPtr = reinterpret_cast<const std::byte*>(data + cnt * sizeof(V));
    CompressionCodec::decode(keysPtr, Node<K>::getKeySize(), cnt, decompressedKeys);
    std::cout << "Leaf (count=" << cnt << ", next=" << next << ")\n  keys [";
    for (int i = 0; i < cnt; ++i) std::cout << decompressedKeys[i] << " ";
    std::cout << "]" << std::endl;
}

template class LeafNode<Key, Value, CompressionType>;
} // namespace BPlusTreeCompressed
