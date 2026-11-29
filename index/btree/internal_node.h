#pragma once
#include "index/btree/node.h"

namespace BPlusTree {

template <typename K>
class alignas(kPageSize) InternalNode : public Node<K> {
public:
    using KeyValueType = std::pair<K, PageID>;
    static constexpr size_t kCardinality = (kPageSize - sizeof(Node<K>)) / sizeof(KeyValueType);

    InternalNode(int count = 0);
    InternalNode(const K& sepKey, PageID left, PageID right);

    bool isFull() const { return Node<K>::getCount() == static_cast<int>(kCardinality - 1); }
    bool isUnderUtilized() const { return Node<K>::getCount() < static_cast<int>((kCardinality - 1) / 2); }

    PageID getChild(int index) const { return data[index].second; }
    void setChild(int index, PageID child) { data[index].second = child; }

    bool insert(const K& key, PageID child);
    bool removeSepAndRightChild(int sepIndex);

    InternalNode* split(K& splitKey, char* buffer);
    int lowerBound(const K& key) const;

    void bulkLoad(const std::pair<K, PageID>* entries, int num);

    // Merge / redistribute with right sibling (no right-link pointers here; caller chooses sibling).
    void merge(InternalNode* rightSibling, const K& sepKey);
    bool redistribute(InternalNode* rightSibling, K& sepKey /*in/out*/);

    K sepKeyAt(int i) const { return data[i].first; }
    void setSepKeyAt(int i, const K& k) { data[i].first = k; }
    K maxKey() const;
    void print() const;

private:
    KeyValueType data[kCardinality];
};

} // namespace BPlusTree
