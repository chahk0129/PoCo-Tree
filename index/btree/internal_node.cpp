#include "index/btree/internal_node.h"

namespace BPlusTree {

template <typename K>
InternalNode<K>::InternalNode(int count)
    : Node<K>(NodeType::INTERNAL, count) { }

template <typename K>
InternalNode<K>::InternalNode(const K& key, PageID left, PageID right)
    : Node<K>(NodeType::INTERNAL, 1) {
    data[0] = {key, left};
    data[1].second = right;
}

template <typename K>
bool InternalNode<K>::insert(const K& key, PageID child) {
    const int pos = lowerBound(key);
    const int cnt = Node<K>::getCount();
    assert(cnt < static_cast<int>(kCardinality - 1));
    memmove(data + pos + 1, data + pos, (cnt - pos + 1) * sizeof(KeyValueType));
    data[pos] = {key, child};
    std::swap(data[pos].second, data[pos + 1].second);
    Node<K>::incrementCount();
    return true;
}

template <typename K>
InternalNode<K>* InternalNode<K>::split(K& splitKey, char* buffer) {
    const int cnt = Node<K>::getCount();
    assert(cnt == static_cast<int>(kCardinality - 1));

    const int newRightKeys = cnt - cnt / 2; // includes promoted separator
    Node<K>::setCount(cnt - newRightKeys - 1);
    splitKey = data[Node<K>::getCount()].first;

    auto right = new (buffer) InternalNode(newRightKeys);
    memcpy(right->data, data + Node<K>::getCount() + 1, (newRightKeys + 1) * sizeof(KeyValueType));

    return right;
}

template <typename K>
int InternalNode<K>::lowerBound(const K& key) const {
    int left = 0, right = Node<K>::getCount();
    while (left < right) {
        const int mid = left + (right - left) / 2;
        if (key < data[mid].first) right = mid;
        else if (key > data[mid].first) left = mid + 1;
        else return mid;
    }
    return left;
}

template <typename K>
void InternalNode<K>::bulkLoad(const std::pair<K, PageID>* entries, int num) {
    assert(num < static_cast<int>(kCardinality));
    memcpy(data, entries, num * sizeof(KeyValueType));
    Node<K>::setCount(num - 1);
}

template <typename K>
K InternalNode<K>::maxKey() const {
    assert(Node<K>::getCount() > 0);
    return data[Node<K>::getCount() - 1].first;
}

template <typename K>
bool InternalNode<K>::removeSepAndRightChild(int sepIndex) {
    const int cnt = Node<K>::getCount();
    assert(sepIndex >= 0 && sepIndex < cnt);

    auto temp = data[sepIndex].second;
    memmove(data + sepIndex, data + sepIndex + 1, (cnt - sepIndex) * sizeof(KeyValueType));
    data[sepIndex].second = temp;

    Node<K>::decrementCount();
    return true;
}

template <typename K>
void InternalNode<K>::merge(InternalNode* rightSibling, const K& sepKey) {
    const int L = Node<K>::getCount();
    const int R = rightSibling->getCount();
    assert(L + 1 + R <= static_cast<int>(kCardinality - 1));

    data[L].first = sepKey;
    memcpy(data + (L + 1), rightSibling->data, (R + 1) * sizeof(KeyValueType));

    Node<K>::setCount(L + 1 + R);
}

template <typename K>
bool InternalNode<K>::redistribute(InternalNode* rightSibling, K& sepKey) {
    const int L = Node<K>::getCount();
    const int R = rightSibling->getCount();
    if (L == R) return false;

    const int total = L + R;
    const int targetLeft = total / 2;

    int leftCount = L;
    int rightCount = R;

    if (leftCount < targetLeft) {
        int move = targetLeft - leftCount;
        while (move-- > 0) {
            data[leftCount].first = sepKey;
            data[leftCount + 1].second = rightSibling->data[0].second;
            sepKey = rightSibling->data[0].first;
            memmove(rightSibling->data, rightSibling->data + 1, rightCount * sizeof(KeyValueType));
            ++leftCount;
            --rightCount;
        }
    } else {
        int move = leftCount - targetLeft;
        while (move-- > 0) {
            memmove(rightSibling->data + 1, rightSibling->data, (rightCount + 1) * sizeof(KeyValueType));
            rightSibling->data[0].first = sepKey;
            rightSibling->data[0].second = data[leftCount].second;
            sepKey = data[leftCount - 1].first;
            --leftCount;
            ++rightCount;
        }
    }

    Node<K>::setCount(leftCount);
    rightSibling->setCount(rightCount);
    return true;
}

template <typename K>
void InternalNode<K>::print() const {
    std::cout << "Internal (count=" << Node<K>::getCount() << ")\n  keys [";
    for (int i = 0; i < Node<K>::getCount(); ++i)
        std::cout << data[i].first << " ";
    std::cout << "]" << std::endl;
}

template class InternalNode<Key>;
} // namespace BPlusTree
