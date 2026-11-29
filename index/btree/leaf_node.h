#pragma once
#include "index/btree/node.h"

namespace BPlusTree {

template <typename K, typename V>
class alignas(kPageSize) LeafNode : public Node<K> {
public:
    using KeyValueType = std::pair<K, V>;
    static constexpr size_t kHeaderSize = sizeof(Node<K>) + sizeof(PageID);
    static constexpr size_t kPadding =
        (alignof(KeyValueType) - (kHeaderSize % alignof(KeyValueType))) % alignof(KeyValueType);
    static constexpr size_t kCardinality =
        (kPageSize - kHeaderSize - kPadding) / sizeof(KeyValueType);

    LeafNode(int count = 0, PageID next = 0);

    PageID getNext() const { return next; }
    void setNext(PageID n) { next = n; }

    bool isFull() const { return Node<K>::getCount() == static_cast<int>(kCardinality); }
    bool isUnderUtilized() const { return Node<K>::getCount() < static_cast<int>(kCardinality / 2); }

    bool insert(const K& key, const V& value);
    bool remove(const K& key);
    bool find(const K& key, V& value) const;
    // Predecessor lookup: value of the largest stored key <= `key` in this leaf. Returns false
    // only if every stored key here is already > `key` -- by the same routing invariant find()
    // relies on (an internal-node descent via lowerBound always lands on the one leaf whose
    // range would contain `key`), that means no floor exists anywhere in the tree, not just in
    // this leaf.
    bool findFloor(const K& key, V& value) const;
    int scan(const K& key, int num, std::vector<V>& results) const;

    LeafNode* split(K& splitKey, char* buffer);
    void merge(LeafNode* rightSibling);
    bool redistribute(LeafNode* rightSibling);

    int lowerBound(const K& key) const;
    void bulkLoad(const std::pair<K, V>* entries, int num);

    K maxKey() const;
    void print() const;

private:
    PageID next;
    KeyValueType data[kCardinality];
};

} // namespace BPlusTree
