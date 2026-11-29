#include "index/btree_compressed/internal_node.h"
#include <algorithm>

namespace BPlusTreeCompressed {

template <typename K, typename CompressionCodec>
InternalNode<K, CompressionCodec>::InternalNode(int count)
    : Node<K>(NodeType::INTERNAL, count) { }

template <typename K, typename CompressionCodec>
InternalNode<K, CompressionCodec>::InternalNode(PageID left, PageID right)
    : Node<K>(NodeType::INTERNAL, 1) {
    auto children = reinterpret_cast<PageID*>(data);
    children[0] = left;
    children[1] = right;
}

template <typename K, typename CompressionCodec>
NodeOperation InternalNode<K, CompressionCodec>::insert(Buffer<K>* buffer, const K& key, PageID child) {
    auto& compressedKeys = buffer->getCompressedKeys();
    const int cnt = Node<K>::getCount();
    auto children = reinterpret_cast<PageID*>(data);

    // Locate the separator's position without decoding first -- see LeafNode::insert's identical
    // reasoning. Separators are always distinct (promoted from real, unique inserted keys), so
    // `found` shouldn't occur in practice; treat it the same as !found (insert at that position)
    // either way, matching what the old lowerBound-only code did (it never special-cased an exact
    // match at all).
    const auto* keysPtr = reinterpret_cast<const std::byte*>(data + (cnt + 1) * sizeof(PageID));
    typename CompressionCodec::IncrementalEncoder enc(compressedKeys);
    Compression::SeekResult r = enc.seekOrResume(keysPtr, Node<K>::getKeySize(), cnt, key);
    const int pos = static_cast<int>(r.index);

    if (pos == cnt) {
        // Tail append (new rightmost separator -- the common case while the tree's rightmost
        // path keeps growing). children[cnt+1] is a previously-unused slot here, so this needs no
        // shift at all (the old memmove-then-immediately-overwrite for this exact case was a
        // no-op in disguise: it copied children[cnt] into children[cnt+1], which the very next
        // line then overwrote anyway).
        enc.append(key);
        children[cnt + 1] = child;
        const int newCount = cnt + 1;
        const size_t size = kHeaderSize + enc.byteSize() + static_cast<size_t>(newCount + 1) * sizeof(PageID);
        Node<K>::incrementCount();
        Node<K>::setKeySize(static_cast<uint32_t>(enc.byteSize()));
        if (isFull(size)) {
            // split() needs the full decoded array -- decode now, from the encoder's own bytes,
            // only at the point a split is actually about to happen (see LeafNode::insert). A
            // kRandomAccess codec splits straight from those bytes instead.
            if constexpr (!CompressionCodec::kRandomAccess)
                CompressionCodec::decode(enc.bytes().data(), enc.byteSize(), newCount, buffer->getDecompressedKeys());
            return NodeOperation::SPLIT;
        }
        auto newKeysPtr = reinterpret_cast<std::byte*>(data + (newCount + 1) * sizeof(PageID));
        memcpy(newKeysPtr, enc.bytes().data(), enc.byteSize());
        return NodeOperation::INSERT;
    }

    if constexpr (CompressionCodec::kRandomAccess) {
        // Middle insert without decoding -- see LeafNode::insert's identical branch. The splice
        // must precede the children memmove, which writes children[cnt+1] (the first bytes of the
        // old key region).
        CompressionCodec::splice(keysPtr, Node<K>::getKeySize(), cnt, pos, pos, &key, 1, compressedKeys);
        memmove(children + pos + 1, children + pos, (cnt - pos + 1) * sizeof(PageID));
        children[pos + 1] = child;
        const int newKeySize = static_cast<int>(compressedKeys.size());
        Node<K>::incrementCount();
        Node<K>::setKeySize(static_cast<uint32_t>(newKeySize));
        if (isFull(kHeaderSize + newKeySize + static_cast<size_t>(cnt + 2) * sizeof(PageID)))
            return NodeOperation::SPLIT; // split() works from compressedKeys
        memcpy(data + (cnt + 2) * sizeof(PageID), compressedKeys.data(), newKeySize);
        return NodeOperation::INSERT;
    }

    // Middle insertion point: falls back to full decode -> splice -> re-encode (unavoidable --
    // shifting existing children needs the real array regardless).
    auto& decompressedKeys = buffer->getDecompressedKeys();
    CompressionCodec::decode(keysPtr, Node<K>::getKeySize(), cnt, decompressedKeys);
    decompressedKeys.insert(decompressedKeys.begin() + pos, key);
    memmove(children + pos + 1, children + pos, (cnt - pos + 1) * sizeof(PageID));
    children[pos + 1] = child;

    CompressionCodec::encode(decompressedKeys.data(), cnt + 1, compressedKeys);
    int newKeySize = static_cast<int>(compressedKeys.size());
    Node<K>::incrementCount();
    Node<K>::setKeySize(static_cast<uint32_t>(newKeySize));

    // count is now cnt+1, so children number cnt+2.
    size_t size = kHeaderSize + newKeySize + static_cast<size_t>(cnt + 2) * sizeof(PageID);
    if (isFull(size)) // need to split; caller will re-derive layout from decompressedKeys
        return NodeOperation::SPLIT;

    auto keysPtrOut = reinterpret_cast<std::byte*>(data + (cnt + 2) * sizeof(PageID));
    memcpy(keysPtrOut, compressedKeys.data(), newKeySize);
    return NodeOperation::INSERT;
}

template <typename K, typename CompressionCodec>
InternalNode<K, CompressionCodec>* InternalNode<K, CompressionCodec>::split(Buffer<K>* buffer, K& splitKey, Buffer<K>* siblingBuffer) {
    auto& decompressedKeys = buffer->getDecompressedKeys(); // already up to date from insert()
    auto& compressedKeys = buffer->getCompressedKeys();
    auto children = reinterpret_cast<PageID*>(data);

    auto& siblingKeys = siblingBuffer->getDecompressedKeys();
    auto& siblingCompressedKeys = siblingBuffer->getCompressedKeys();
    auto siblingData = siblingBuffer->getData();

    const int cnt = Node<K>::getCount();
    const int rightCnt = cnt - cnt / 2;
    const int leftCnt = cnt - rightCnt - 1;

    if constexpr (CompressionCodec::kRandomAccess) {
        // Slice the overflowed encoding insert() left in compressedKeys -- see LeafNode::split.
        const std::byte* all = compressedKeys.data();
        const size_t allSize = compressedKeys.size();
        splitKey = CompressionCodec::at(all, allSize, cnt, leftCnt); // promoted; stored in neither child
        CompressionCodec::slice(all, allSize, cnt, leftCnt + 1, cnt, siblingCompressedKeys);
        const int rightKeySize = static_cast<int>(siblingCompressedKeys.size());
        auto right = new (siblingData) InternalNode(rightCnt);
        memcpy(right->data, children + leftCnt + 1, (rightCnt + 1) * sizeof(PageID));
        memcpy(right->data + (rightCnt + 1) * sizeof(PageID), siblingCompressedKeys.data(), rightKeySize);
        right->setKeySize(static_cast<uint32_t>(rightKeySize));

        std::vector<std::byte> left;
        CompressionCodec::slice(all, allSize, cnt, 0, leftCnt, left);
        memcpy(data + (leftCnt + 1) * sizeof(PageID), left.data(), left.size());
        compressedKeys.swap(left);
        Node<K>::setKeySize(static_cast<uint32_t>(compressedKeys.size()));
        Node<K>::setCount(leftCnt);
        return right;
    }

    splitKey = decompressedKeys[leftCnt]; // promoted to the parent; not stored in either child

    siblingKeys.assign(decompressedKeys.begin() + leftCnt + 1, decompressedKeys.begin() + cnt);
    CompressionCodec::encode(siblingKeys.data(), rightCnt, siblingCompressedKeys);
    int rightKeySize = static_cast<int>(siblingCompressedKeys.size());

    auto right = new (siblingData) InternalNode(rightCnt);
    memcpy(right->data, children + leftCnt + 1, (rightCnt + 1) * sizeof(PageID));
    memcpy(right->data + (rightCnt + 1) * sizeof(PageID), siblingCompressedKeys.data(), rightKeySize);
    right->setKeySize(static_cast<uint32_t>(rightKeySize));

    decompressedKeys.resize(leftCnt);
    CompressionCodec::encode(decompressedKeys.data(), leftCnt, compressedKeys);
    int leftKeySize = static_cast<int>(compressedKeys.size());
    auto keysPtr = reinterpret_cast<std::byte*>(data + (leftCnt + 1) * sizeof(PageID));
    memcpy(keysPtr, compressedKeys.data(), leftKeySize);

    Node<K>::setKeySize(static_cast<uint32_t>(leftKeySize));
    Node<K>::setCount(leftCnt);
    return right;
}

template <typename K, typename CompressionCodec>
bool InternalNode<K, CompressionCodec>::merge(Buffer<K>* buffer, InternalNode* rightSibling, Buffer<K>* siblingBuffer, const K& sepKey) {
    auto& leftKeys = buffer->getDecompressedKeys();
    auto& rightKeys = siblingBuffer->getDecompressedKeys();
    auto& compressed = buffer->getCompressedKeys();

    const int L = Node<K>::getCount();
    const int R = rightSibling->getCount();
    const int newCount = L + 1 + R;

    std::vector<K> combined;
    combined.reserve(newCount);
    combined.insert(combined.end(), leftKeys.begin(), leftKeys.begin() + L);
    combined.push_back(sepKey);
    combined.insert(combined.end(), rightKeys.begin(), rightKeys.begin() + R);
    CompressionCodec::encode(combined.data(), newCount, compressed);

    const size_t size = kHeaderSize + compressed.size() + static_cast<size_t>(newCount + 1) * sizeof(PageID);
    if (size > kPageSize)
        return false; // wouldn't fit in a single page; caller should redistribute instead

    auto leftChildren = reinterpret_cast<PageID*>(data);
    auto rightChildren = reinterpret_cast<PageID*>(rightSibling->data);
    memcpy(leftChildren + L + 1, rightChildren, (R + 1) * sizeof(PageID));

    auto keysPtr = reinterpret_cast<std::byte*>(data + (newCount + 1) * sizeof(PageID));
    memcpy(keysPtr, compressed.data(), compressed.size());

    leftKeys.swap(combined);
    Node<K>::setKeySize(static_cast<uint32_t>(compressed.size()));
    Node<K>::setCount(newCount);
    return true;
}

template <typename K, typename CompressionCodec>
bool InternalNode<K, CompressionCodec>::redistribute(Buffer<K>* buffer, InternalNode* rightSibling, Buffer<K>* siblingBuffer, K& sepKey) {
    auto& leftKeys = buffer->getDecompressedKeys();
    auto& rightKeys = siblingBuffer->getDecompressedKeys();
    auto& leftCompressed = buffer->getCompressedKeys();
    auto& rightCompressed = siblingBuffer->getCompressedKeys();

    const int L = Node<K>::getCount();
    const int R = rightSibling->getCount();
    if (L == R) return false;

    auto leftChildren = reinterpret_cast<PageID*>(data);
    auto rightChildren = reinterpret_cast<PageID*>(rightSibling->data);

    std::vector<K> allKeys;
    allKeys.reserve(L + 1 + R);
    allKeys.insert(allKeys.end(), leftKeys.begin(), leftKeys.begin() + L);
    allKeys.push_back(sepKey);
    allKeys.insert(allKeys.end(), rightKeys.begin(), rightKeys.begin() + R);

    std::vector<PageID> allChildren(L + R + 2);
    memcpy(allChildren.data(), leftChildren, (L + 1) * sizeof(PageID));
    memcpy(allChildren.data() + L + 1, rightChildren, (R + 1) * sizeof(PageID));

    const int totalKeys = L + 1 + R;
    const int newLeftCount = totalKeys / 2;
    const int newRightCount = totalKeys - newLeftCount - 1;

    sepKey = allKeys[newLeftCount]; // promoted back up to the parent

    leftKeys.assign(allKeys.begin(), allKeys.begin() + newLeftCount);
    rightKeys.assign(allKeys.begin() + newLeftCount + 1, allKeys.end());

    memcpy(leftChildren, allChildren.data(), (newLeftCount + 1) * sizeof(PageID));
    memcpy(rightChildren, allChildren.data() + newLeftCount + 1, (newRightCount + 1) * sizeof(PageID));

    CompressionCodec::encode(leftKeys.data(), newLeftCount, leftCompressed);
    CompressionCodec::encode(rightKeys.data(), newRightCount, rightCompressed);

    auto leftKeysPtr = reinterpret_cast<std::byte*>(data + (newLeftCount + 1) * sizeof(PageID));
    memcpy(leftKeysPtr, leftCompressed.data(), leftCompressed.size());
    auto rightKeysPtr = reinterpret_cast<std::byte*>(rightSibling->data + (newRightCount + 1) * sizeof(PageID));
    memcpy(rightKeysPtr, rightCompressed.data(), rightCompressed.size());

    Node<K>::setKeySize(static_cast<uint32_t>(leftCompressed.size()));
    Node<K>::setCount(newLeftCount);
    rightSibling->setKeySize(static_cast<uint32_t>(rightCompressed.size()));
    rightSibling->setCount(newRightCount);
    return true;
}

template <typename K, typename CompressionCodec>
K InternalNode<K, CompressionCodec>::sepKeyAt(Buffer<K>* buffer, int i) const {
    return buffer->getDecompressedKeys()[i];
}

template <typename K, typename CompressionCodec>
void InternalNode<K, CompressionCodec>::setSepKeyAt(Buffer<K>* buffer, int i, const K& key) {
    auto& keys = buffer->getDecompressedKeys();
    auto& compressed = buffer->getCompressedKeys();
    keys[i] = key;

    const int cnt = Node<K>::getCount();
    CompressionCodec::encode(keys.data(), cnt, compressed);
    auto keysPtr = reinterpret_cast<std::byte*>(data + (cnt + 1) * sizeof(PageID));
    memcpy(keysPtr, compressed.data(), compressed.size());
    Node<K>::setKeySize(static_cast<uint32_t>(compressed.size()));
}

template <typename K, typename CompressionCodec>
bool InternalNode<K, CompressionCodec>::removeSepAndRightChild(Buffer<K>* buffer, int sepIndex) {
    auto& keys = buffer->getDecompressedKeys();
    auto& compressed = buffer->getCompressedKeys();
    const int cnt = Node<K>::getCount();
    assert(sepIndex >= 0 && sepIndex < cnt);
    auto children = reinterpret_cast<PageID*>(data);

    // Drop separator[sepIndex] and the child to its right (children[sepIndex + 1]);
    // children[sepIndex] (the left child) is kept as-is.
    keys.erase(keys.begin() + sepIndex);
    memmove(children + sepIndex + 1, children + sepIndex + 2, (cnt - sepIndex - 1) * sizeof(PageID));

    CompressionCodec::encode(keys.data(), cnt - 1, compressed);
    auto keysPtr = reinterpret_cast<std::byte*>(data + cnt * sizeof(PageID)); // new children count == cnt
    memcpy(keysPtr, compressed.data(), compressed.size());
    Node<K>::setKeySize(static_cast<uint32_t>(compressed.size()));
    Node<K>::decrementCount();
    return true;
}

template <typename K, typename CompressionCodec>
int InternalNode<K, CompressionCodec>::lowerBound(const std::vector<K>& keys, const K& key) const {
    int left = 0, right = Node<K>::getCount();
    while (left < right) {
        const int mid = left + (right - left) / 2;
        if (key < keys[mid]) right = mid;
        else if (key > keys[mid]) left = mid + 1;
        else return mid;
    }
    return left;
}

template <typename K, typename CompressionCodec>
int InternalNode<K, CompressionCodec>::lowerBoundSeek(const K& key) const {
    const int cnt = Node<K>::getCount();
    if (cnt == 0) return 0;
    const auto* keysPtr = reinterpret_cast<const std::byte*>(data + (cnt + 1) * sizeof(PageID));
    return static_cast<int>(CompressionCodec::seek(keysPtr, Node<K>::getKeySize(), cnt, key).index);
}

template <typename K, typename CompressionCodec>
int InternalNode<K, CompressionCodec>::bulkLoad(Buffer<K>* buffer, const K* keys, const PageID* children, int num, K& maxKey) {
    assert(num > 0);
    auto& decompressedKeys = buffer->getDecompressedKeys();
    auto& compressedKeys = buffer->getCompressedKeys();

    // Safe, compression-agnostic ceiling -- same reasoning and empirical confirmation as
    // LeafNode::bulkLoad's identical fix. Bounds the search to a realistic per-page size instead
    // of `num` (the entire remaining dataset).
    const int safeMaxCap = std::max(1, static_cast<int>((static_cast<double>(kPageSize) * kLoadFactor - kHeaderSize) / sizeof(PageID)));
    int lo = 1, hi = std::min(num, safeMaxCap), best = 0;

    // used(count) is monotonically non-decreasing in count -- same proof/replacement as
    // LeafNode::bulkLoad. `mid` here means "mid keys tentatively accepted"; the size check uses
    // mid+1 children, matching the original's "encoding all cnt candidates is a safe, slightly
    // conservative estimate" reasoning (these codecs never shrink when more elements are
    // appended) -- preserved below.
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
        size_t size = kHeaderSize + keyBytes + static_cast<size_t>(mid + 1) * sizeof(PageID);
        if (!isFull(size) && static_cast<double>(size) / kPageSize <= kLoadFactor) { best = mid; lo = mid + 1; } else { hi = mid - 1; }
    }
    assert(best > 0 && "a single entry must always fit in a page's byte budget");
    int cnt = best;

    maxKey = keys[cnt - 1];
    const int keyCount = cnt - 1; // the last accepted key is only reported via maxKey, not stored
    decompressedKeys.assign(keys, keys + keyCount);
    CompressionCodec::encode(decompressedKeys.data(), keyCount, compressedKeys);
    int keySize = static_cast<int>(compressedKeys.size());

    auto dataPtr = reinterpret_cast<std::byte*>(data);
    memcpy(dataPtr, children, cnt * sizeof(PageID));
    dataPtr += cnt * sizeof(PageID);
    memcpy(dataPtr, compressedKeys.data(), keySize);
    Node<K>::setKeySize(static_cast<uint32_t>(keySize));
    Node<K>::setCount(keyCount);
    return cnt;
}

template <typename K, typename CompressionCodec>
void InternalNode<K, CompressionCodec>::decompressKeys(Buffer<K>* buffer) {
    auto& decompressedKeys = buffer->getDecompressedKeys();
    int cnt = Node<K>::getCount();
    auto keysPtr = reinterpret_cast<const std::byte*>(data + (cnt + 1) * sizeof(PageID));
    // First decode of this page's persisted separator-key state -- fail loudly rather than
    // silently continue with an empty/wrong-sized array (see LeafNode::decompressKeys's
    // identical comment; this is the specific site behind the delete-path corruption bug).
    [[maybe_unused]] int result = CompressionCodec::decode(keysPtr, Node<K>::getKeySize(), cnt, decompressedKeys);
    assert(result == 0 && "InternalNode::decompressKeys: decode failed on persisted page state");
}

template <typename K, typename CompressionCodec>
void InternalNode<K, CompressionCodec>::compressKeys(Buffer<K>* buffer) {
    auto& decompressedKeys = buffer->getDecompressedKeys();
    auto& compressedKeys = buffer->getCompressedKeys();
    CompressionCodec::encode(decompressedKeys.data(), Node<K>::getCount(), compressedKeys);
}

template <typename K, typename CompressionCodec>
void InternalNode<K, CompressionCodec>::compressKey(Buffer<K>* buffer, const K& key) {
    auto& compressedKeys = buffer->getCompressedKeys();
    CompressionCodec::encode(&key, 1, compressedKeys);
    int keySize = static_cast<int>(compressedKeys.size());
    auto keysPtr = reinterpret_cast<std::byte*>(data + (Node<K>::getCount() + 1) * sizeof(PageID));
    memcpy(keysPtr, compressedKeys.data(), keySize);
    Node<K>::setKeySize(static_cast<uint32_t>(keySize));
}

template <typename K, typename CompressionCodec>
void InternalNode<K, CompressionCodec>::print() const {
    auto buffer = g_manager->getCurrentBuffer();
    auto& decompressedKeys = buffer->getDecompressedKeys();
    auto keysPtr = reinterpret_cast<const std::byte*>(data + (Node<K>::getCount() + 1) * sizeof(PageID));
    CompressionCodec::decode(keysPtr, Node<K>::getKeySize(), Node<K>::getCount(), decompressedKeys);
    std::cout << "Internal (count=" << Node<K>::getCount() << ")\n  keys [";
    for (int i = 0; i < Node<K>::getCount(); ++i)
        std::cout << decompressedKeys[i] << " ";
    std::cout << "]" << std::endl;
}

template class InternalNode<Key, CompressionType>;
} // namespace BPlusTreeCompressed
