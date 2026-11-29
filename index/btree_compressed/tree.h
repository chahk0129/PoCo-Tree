#pragma once
#include "system/file.h"
#include "system/page_table.h"
#include <cstdint>
#include <string>
#include <tuple>

namespace BPlusTreeCompressed {

template <typename K> class Node;
template <typename K, typename CompressionCodec> class InternalNode;
template <typename K, typename V, typename CompressionCodec> class LeafNode;

template <typename K, typename V, typename CompressionCodec = CompressionType>
class BTree {
public:
    BTree(std::string indexFile, bool truncate = true);

    void bulkLoad(std::vector<std::pair<K, V>>& data);
    bool insert(const K& key, const V& value);
    bool remove(const K& key);
    bool find(const K& key, V& value);
    int scan(const K& key, int num, std::vector<V>& results);

    void print();
    int height();
    uint64_t footprint();
    FootprintBreakdown footprintBreakdown();
    double utilization();
    // Per-level node/page/entry totals, root level first (see system/global.h's LevelKeyStats).
    std::vector<LevelKeyStats> keyStats();
    // Diagnostic (see tree.cpp) -- prints, per level, the min/avg/max number of keys a
    // single seek() call at that level actually has to walk.
    void printSeekKeyStats();
    FileManager::IOStats ioStats() const { return sm.getIOStats(); }
    void resetIOStats() { sm.resetIOStats(); }

private:
    void init(bool truncate);

    // Key/value have already been inserted into `left` by the time these are called
    // (LeafNode::insert / InternalNode::insert perform the mutation first and only then
    // report NodeOperation::SPLIT if the node overflowed) -- these just divide the
    // already-grown node and propagate the promoted separator upward.
    void splitLeafAndInsert(Buffer<K>* buffer, LeafNode<K, V, CompressionCodec>* left, PageID leftID);
    void splitInternalAndInsert(Buffer<K>* buffer, InternalNode<K, CompressionCodec>* left, PageID leftID);
    void makeRoot(const K& sepKey, PageID leftID, PageID rightID);

    void rebalanceLeaf(Buffer<K>* buffer, LeafNode<K, V, CompressionCodec>* node, PageID nodeID);
    void rebalanceInternal(Buffer<K>* buffer, InternalNode<K, CompressionCodec>* node, PageID nodeID);
    void shrinkRootIfNeeded();

    PageID alloc(size_t size);
    void free(PageID pageID);
    Offset getOffset(PageID pageID);
    Buffer<K>* read(PageID pageID, size_t size = kPageSize);
    // Raw read, skipping read()'s unconditional decompressKeys() -- for traversal hops that only
    // need to compute a child/lower-bound position (seek-based, no decode needed) rather than the
    // full decoded array. Callers that go on to mutate the node they land on must decompressKeys()
    // it themselves first.
    Buffer<K>* readNoDecode(PageID pageID, size_t size = kPageSize);
    void read(char* buffer, PageID pageID, size_t size = kPageSize);
    void write(Node<K>* node, PageID pageID, size_t size = kPageSize);
    void write(char* buffer, PageID pageID, size_t size = kPageSize);

    PageID rootID;
    FileManager sm;
    PageTable pageTable;
};

} // namespace BPlusTreeCompressed
