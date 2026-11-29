#include "index/btree/leaf_node.h"

namespace BPlusTree {

template <typename K, typename V>
LeafNode<K, V>::LeafNode(int count, PageID next)
    : Node<K>(NodeType::LEAF, count), next(next) { }

template <typename K, typename V>
bool LeafNode<K, V>::insert(const K& key, const V& value) {
    assert(!isFull());
    const int cnt = Node<K>::getCount();
    if (cnt > 0) {
        const int pos = lowerBound(key);
        if (pos < cnt && data[pos].first == key) {
            data[pos].second = value;
            return false;
        }
        memmove(data + pos + 1, data + pos, (cnt - pos) * sizeof(KeyValueType));
        data[pos] = {key, value};
    } else {
        data[0] = {key, value};
    }
    Node<K>::incrementCount();
    return true;
}

template <typename K, typename V>
bool LeafNode<K, V>::remove(const K& key) {
    const int pos = lowerBound(key);
    if (pos < Node<K>::getCount() && data[pos].first == key) {
        memmove(data + pos, data + pos + 1, (Node<K>::getCount() - pos - 1) * sizeof(KeyValueType));
        Node<K>::decrementCount();
        return true;
    }
    return false;
}

template <typename K, typename V>
bool LeafNode<K, V>::find(const K& key, V& value) const {
    const int pos = lowerBound(key);
    if (pos < Node<K>::getCount() && data[pos].first == key) {
        value = data[pos].second;
        return true;
    }
    return false;
}

template <typename K, typename V>
bool LeafNode<K, V>::findFloor(const K& key, V& value) const {
    const int pos = lowerBound(key);
    if (pos < Node<K>::getCount() && data[pos].first == key) {
        value = data[pos].second;
        return true;
    }
    if (pos == 0)
        return false; // every stored key here is already > `key`
    value = data[pos - 1].second;
    return true;
}

template <typename K, typename V>
int LeafNode<K, V>::scan(const K& key, int num, std::vector<V>& results) const {
    int pos = lowerBound(key);
    int cnt = 0;
    for (; pos < Node<K>::getCount() && cnt < num; ++pos) {
        if (data[pos].first >= key) {
            results.push_back(data[pos].second);
            ++cnt;
        }
    }
    return cnt;
}

template <typename K, typename V>
int LeafNode<K, V>::lowerBound(const K& key) const {
    int left = 0, right = Node<K>::getCount();
    while (left < right) {
        const int mid = left + (right - left) / 2;
        if (data[mid].first < key) left = mid + 1;
        else right = mid;
    }
    return left;
}

template <typename K, typename V>
LeafNode<K, V>* LeafNode<K, V>::split(K& splitKey, char* buffer) {
    const int cnt = Node<K>::getCount();
    assert(cnt == static_cast<int>(kCardinality));
    const int leftCnt = cnt / 2;
    const int rightCnt = cnt - leftCnt;

    auto right = new (buffer) LeafNode(rightCnt, next);
    memcpy(right->data, data + leftCnt, rightCnt * sizeof(KeyValueType));

    Node<K>::setCount(leftCnt);
    splitKey = data[leftCnt - 1].first;
    return right;
}

template <typename K, typename V>
void LeafNode<K, V>::merge(LeafNode* rightSibling) {
    const int L = Node<K>::getCount();
    const int R = rightSibling->getCount();
    assert(L + R <= static_cast<int>(kCardinality));
    memcpy(data + L, rightSibling->data, R * sizeof(KeyValueType));
    Node<K>::setCount(L + R);
    next = rightSibling->getNext();
}

template <typename K, typename V>
bool LeafNode<K, V>::redistribute(LeafNode* rightSibling) {
    const int leftCnt = Node<K>::getCount();
    const int rightCnt = rightSibling->getCount();
    if (leftCnt == rightCnt) return false;

    const int total = leftCnt + rightCnt;
    const int targetLeft = total / 2;

    if (leftCnt < targetLeft) {
        const int move = targetLeft - leftCnt;
        memcpy(data + leftCnt, rightSibling->data, move * sizeof(KeyValueType));
        memmove(rightSibling->data, rightSibling->data + move, (rightCnt - move) * sizeof(KeyValueType));
        Node<K>::setCount(leftCnt + move);
        rightSibling->setCount(rightCnt - move);
    } else {
        const int move = leftCnt - targetLeft;
        memmove(rightSibling->data + move, rightSibling->data, rightCnt * sizeof(KeyValueType));
        memcpy(rightSibling->data, data + (leftCnt - move), move * sizeof(KeyValueType));
        Node<K>::setCount(leftCnt - move);
        rightSibling->setCount(rightCnt + move);
    }

    return true;
}

template <typename K, typename V>
K LeafNode<K, V>::maxKey() const {
    assert(Node<K>::getCount() > 0);
    return data[Node<K>::getCount() - 1].first;
}

template <typename K, typename V>
void LeafNode<K, V>::bulkLoad(const std::pair<K, V>* entries, int num) {
    assert(num <= static_cast<int>(kCardinality));
    memcpy(data, entries, num * sizeof(KeyValueType));
    Node<K>::setCount(num);
}

template <typename K, typename V>
void LeafNode<K, V>::print() const {
    std::cout << "Leaf (count=" << Node<K>::getCount() << ", next=" << next << ")\n  keys [";
    for (int i = 0; i < Node<K>::getCount(); ++i) std::cout << data[i].first << " ";
    std::cout << "]" << std::endl;
}

template class LeafNode<Key, Value>;
template class LeafNode<Key, SegmentPointer>; // see index/btree/tree.cpp's matching instantiation
} // namespace BPlusTree
