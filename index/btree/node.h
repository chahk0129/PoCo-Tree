#pragma once
#include "system/global.h"

namespace BPlusTree {

enum class NodeType {
    LEAF = 0,
    INTERNAL = 1
};

template <typename K>
class Node {
public:
    Node(NodeType type, int count = 0)
        : type(type), count(count) { }

    NodeType getType() const      { return type; }
    int getCount() const          { return count; }
    void setCount(int newCount)   { count = newCount; }
    void incrementCount()         { ++count; }
    void decrementCount()         { --count; }

private:
    NodeType type;
    int count;
};

} // namespace BPlusTree
