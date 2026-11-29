#pragma once

#include "index/poco_tree/common.h"

namespace PocoTree {

class Node {
public:
    Node(NodeType type, int numPages=1)
        : type(type), numPages(numPages) { }

    NodeType getType() const { return type; }
    int getNumPages() const { return numPages; }
    void setType(NodeType nodeType) { type = nodeType; }
    void setNumPages(int pages) { numPages = pages; }

protected:
    NodeType type;
    int numPages; 
} __attribute__((packed));

} // namespace PocoTree
