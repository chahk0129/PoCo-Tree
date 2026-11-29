#pragma once
#include "system/global.h"
#include "system/manager.h"
#include "util/buffer.h"
#include "compression/compression_codec.h"

namespace BPlusTreeCompressed {

enum class NodeType : uint8_t {
    LEAF = 0,
    INTERNAL = 1
};

enum class NodeOperation {
    FIND = 0,
    INSERT,
    UPDATE,
    SPLIT,
    REMOVE,
    REBALANCE,
    NONE,
};

template <typename K>
class Node {
public:
    Node(NodeType type, int count = 0)
        : type(type), count(static_cast<uint16_t>(count)), keySize(0) { }

    NodeType getType() const       { return type; }
    int getCount() const           { return count; }
    void setCount(int newCount)    { count = static_cast<uint16_t>(newCount); }
    void incrementCount()          { ++count; }
    void decrementCount()          { --count; }
    uint32_t getKeySize() const    { return keySize; }
    void setKeySize(uint32_t size) { keySize = static_cast<uint16_t>(size); }

private:
    NodeType type;
    // uint16_t: real bound is InternalNode's ~1021 (PageID-children floor, kPageSize/sizeof(PageID)),
    // LeafNode's ~510 (V-values floor) -- both well under 65536, neither fits uint8_t (255).
    uint16_t count;
    // uint16_t: bounded by kPageSize (~4084 after header), well under 65536.
    uint16_t keySize;  // Size of compressed keys buffer (0 if not compressed)
} __attribute__((packed));

} // namespace BPlusTreeCompressed