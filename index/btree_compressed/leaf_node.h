#pragma once
#include "index/btree_compressed/node.h"

namespace BPlusTreeCompressed {

// packed: Node<K>'s header is no longer a coincidentally 4-byte-aligned 12 bytes (now 5) --
// without packed here, the compiler would insert 3 bytes of padding before `next` (PageID, 4-byte
// aligned) to realign it, silently breaking kHeaderSize's assumption that `next` sits immediately
// after the base with no gap.
template <typename K, typename V, typename CompressionCodec = CompressionType>
class __attribute__((aligned(kPageSize), packed)) LeafNode : public Node<K> {
public:
    using KeyValueType = std::pair<K, V>;
    static constexpr size_t kHeaderSize = sizeof(Node<K>) + sizeof(PageID);

    LeafNode(int count = 0, PageID next = 0);

    PageID getNext() const { return next; }
    void setNext(PageID n) { next = n; }

    bool isFull(size_t size) const { return size > kPageSize; }
    bool isUnderUtilized(size_t size) const { return size < static_cast<size_t>(kPageSize / 2); }

    NodeOperation insert(Buffer<K>* buffer, const K& key, const V& value);
    NodeOperation remove(Buffer<K>* buffer, const K& key);
    NodeOperation find(Buffer<K>* buffer, const K& key, V& value) const;
    int scan(Buffer<K>* buffer, const K& key, int num, std::vector<V>& results) const;
    // No-decode point lookup/scan-start -- see compression.h's delta_of_delta_rle_u64_seek.
    // Needs no Buffer<K>* (no scratch decode vector involved at all): values are always raw, so
    // once seek locates the position, that's the whole answer.
    NodeOperation findFast(const K& key, V& value) const;
    int scanFast(const K& key, int num, std::vector<V>& results) const;

    LeafNode* split(Buffer<K>* buffer, K& splitKey, Buffer<K>* siblingBuffer);

    int lowerBound(const std::vector<K>& keys, const K& key) const;
    int bulkLoad(Buffer<K>* buffer, const K* keys, const V* values, int num, K& maxKey);

    // Merge/redistribute with right sibling (single-page nodes, no cross-page links here).
    // merge() returns false (leaving both nodes untouched) if the combined, re-encoded
    // node would not fit in a single page; caller should fall back to redistribute().
    bool merge(Buffer<K>* buffer, LeafNode* rightSibling, Buffer<K>* siblingBuffer);
    bool redistribute(Buffer<K>* buffer, LeafNode* rightSibling, Buffer<K>* siblingBuffer);
    K maxKey(Buffer<K>* buffer) const;

    void decompressKeys(Buffer<K>* buffer);
    void compressKeys(Buffer<K>* buffer);

    void print() const;
    
private:
    PageID next;
    char data[];
};

} // namespace BPlusTreeCompressed
