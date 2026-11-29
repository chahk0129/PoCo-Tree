#pragma once
#include "index/btree_compressed/node.h"

namespace BPlusTreeCompressed {

// packed: Node<K>'s header is no longer a coincidentally 4-byte-aligned 12 bytes (now 5), so this
// class needs explicit packing to keep kHeaderSize (== sizeof(Node<K>)) an accurate offset for
// `data` -- not strictly needed here (data[] is char, needing no alignment), but added for
// consistency/defensiveness against a future field being inserted between the base and data.
template <typename K, typename CompressionCodec = CompressionType>
class __attribute__((aligned(kPageSize), packed)) InternalNode : public Node<K> {
public:
    static constexpr size_t kHeaderSize = sizeof(Node<K>);

    InternalNode(int count = 0);
    InternalNode(PageID left, PageID right);

    bool isFull(size_t size) const { return size > kPageSize; }
    bool isUnderUtilized(size_t size) const { return size < kPageSize / 2; }

    PageID getChild(int index) const { 
        auto children = reinterpret_cast<const PageID*>(data);
        return children[index]; 
    }
    void setChild(int index, PageID child) { 
        auto children = reinterpret_cast<PageID*>(data);
        children[index] = child; 
    }

    NodeOperation insert(Buffer<K>* buffer, const K& key, PageID child);
    InternalNode* split(Buffer<K>* buffer, K& splitKey, Buffer<K>* siblingBuffer);
    int lowerBound(const std::vector<K>& keys, const K& key) const;
    // Child index for `key` without decoding this page -- see compression.h's
    // delta_of_delta_rle_u64_seek. Equivalent to lowerBound(decompressedKeys, key) but the caller
    // needs no prior decompressKeys() call.
    int lowerBoundSeek(const K& key) const;

    int bulkLoad(Buffer<K>* buffer, const K* keys, const PageID* children, int num, K& maxKey);
    void decompressKeys(Buffer<K>* buffer);
    void compressKeys(Buffer<K>* buffer);
    void compressKey(Buffer<K>* buffer, const K& key);

    // Merge/redistribute with right sibling, folding in the parent separator key
    // (matching InternalNode's convention elsewhere: no separator is stored per-node
    // between count-many keys and count+1-many children; the separator between two
    // siblings lives in the parent). merge() returns false (nodes untouched) if the
    // combined, re-encoded node would not fit in a single page.
    bool merge(Buffer<K>* buffer, InternalNode* rightSibling, Buffer<K>* siblingBuffer, const K& sepKey);
    bool redistribute(Buffer<K>* buffer, InternalNode* rightSibling, Buffer<K>* siblingBuffer, K& sepKey /*in/out*/);

    K sepKeyAt(Buffer<K>* buffer, int i) const;
    void setSepKeyAt(Buffer<K>* buffer, int i, const K& key);
    bool removeSepAndRightChild(Buffer<K>* buffer, int sepIndex);

    void print() const;

private:
    char data[];
};

} // namespace BPlusTreeCompressed
