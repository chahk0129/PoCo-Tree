#pragma once
#include "system/file.h"
#include "system/page_table.h"
#include <cstdint>
#include <string>
#include <tuple>

namespace BPlusTree {

template <typename K> class Node;
template <typename K> class InternalNode;
template <typename K, typename V> class LeafNode;

template <typename K, typename V>
class BTree {
public:
    BTree(std::string indexFile, bool truncate = true);

    void bulkLoad(std::vector<std::pair<K, V>>& data);
    bool insert(const K& key, const V& value);
    bool remove(const K& key);
    bool find(const K& key, V& value);
    // Predecessor lookup: value of the largest stored key <= `key`. See LeafNode::findFloor's
    // comment for why the standard lowerBound-based descent already routes correctly for this.
    bool findFloor(const K& key, V& value);
    int scan(const K& key, int num, std::vector<V>& results);

    void print();
    int height();
    uint64_t footprint();
    FootprintBreakdown footprintBreakdown();
    double utilization();
    // Per-level node/page/entry totals, root level first (see system/global.h's LevelKeyStats).
    std::vector<LevelKeyStats> keyStats();
    FileManager::IOStats ioStats() const { return sm.getIOStats(); }
    void resetIOStats() { sm.resetIOStats(); }
#ifdef SMO_STATS
    // Split counts / volumes (system/global.h's SMOStats). B+ tree has no grow or redistribute;
    // rootSplit counts new-root creations (the root's own split is counted as a leaf/internal split).
    const SMOStats& smoStats() const { return smo; }
    void resetSMOStats() { smo = SMOStats(); }
#endif

private:
    void init(bool truncate);

    bool splitLeafAndInsert(LeafNode<K, V>* left, PageID leftID, const K& key, const V& value);
    bool splitInternalAndInsert(InternalNode<K>* left, PageID leftID, const K& sepKey, PageID rightChildID);
    void makeRoot(const K& sepKey, PageID leftID, PageID rightID);

    void rebalanceLeaf(LeafNode<K, V>* node, PageID nodeID);
    void rebalanceInternal(InternalNode<K>* node, PageID nodeID);
    void shrinkRootIfNeeded();

    PageID alloc(size_t size);
    void free(PageID pageID);
    Offset getOffset(PageID pageID);
    Node<K>* read(PageID pageID, size_t size = kPageSize);
    void read(char* buffer, PageID pageID, size_t size = kPageSize);
    // Single-page read used only from find()/findFloor()/scan()'s read-only traversal. Returns a
    // pointer directly into g_bufferPool's own storage on a hit (via BufferPool::peek() -- no
    // copy at all, safe here since Node<K>/InternalNode<K>/LeafNode<K,V> need no more than natural
    // 8-byte alignment and BufferPool's heap-allocated entries are at least that aligned) or into
    // a g_manager scratch buffer on a miss (same buffer source as the raw, pointer-returning
    // read() above), caching the page -- any node type, leaf included.
    // insert()/remove()/rebalance*/height()/footprint()/print()/utilization() use the raw read()
    // above.
    Node<K>* cachedRead(PageID pageID);
    void write(Node<K>* node, PageID pageID, size_t size = kPageSize);
    void write(char* buffer, PageID pageID, size_t size = kPageSize);

    PageID rootID;
    FileManager sm;
    PageTable pageTable;
#ifdef SMO_STATS
    SMOStats smo;
#endif
};

} // namespace BPlusTree
