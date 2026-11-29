#pragma once

#include "system/global.h"

#include "index/poco_tree/tree.h"
#include "index/btree/tree.h"
#include "index/btree_compressed/tree.h"
#include "index/poco_tree_compressed/tree.h"
#include "index/pgm/tree.h"
#include "index/fiting_tree/tree.h"
#include "index/ALEX/alex.h"
#include "index/lipp/tree.h"

#include <iostream>

template <typename K, typename V>
class Index {
public:
    Index() { }
    virtual ~Index() = default;

    static Index* create(IndexType indexType);
    static std::string indexName(IndexType indexType);
    
    virtual bool insert(const K& key, const V& value) = 0;
    virtual bool find(const K& key, V& value) const = 0;
    virtual bool remove(const K& key) const = 0;
    virtual int scan(const K& key, int num, std::vector<V>& results) const = 0;
    virtual void bulkLoad(std::vector<std::pair<K, V>>& data) = 0;
    virtual int height() const = 0;
    virtual uint64_t footprint() const = 0;
    virtual FootprintBreakdown footprintBreakdown() const = 0;
    virtual double utilization() const = 0;
    // Per-level node/page/entry totals; empty for indexes that don't implement it.
    virtual std::vector<LevelKeyStats> keyStats() const { return {}; }
    virtual void print() const { }
    virtual FileManager::IOStats ioStats() const = 0;
    virtual void resetIOStats() = 0;
#ifdef SMO_STATS
    // SMO counts since the last resetSMOStats(); false if the index doesn't count them.
    virtual bool smoStats(SMOStats& stats) const { return false; }
    virtual void resetSMOStats() { }
#endif

    void printIOStats() {
        auto stats = ioStats();
        std::cout << "[I/O Stats] "
                  << "Read Ops: " << stats.readOps << " , Write Ops: " << stats.writeOps
                  << " , Read Traffic (KB): " << stats.readBytes / 1024 << " , Write Traffic (KB): " << stats.writeBytes / 1024
                  << std::endl;
        resetIOStats();
    }
};

// Wrapper for PoCo-Tree index
template <typename K, typename V>
class PocoTreeIndex : public Index<K, V> {
public:
    using Idx = PocoTree::BTree<K, V>;

    PocoTreeIndex() : idx(new Idx(kDataFile, /*truncate=*/true)) { }
    bool insert(const K& key, const V& value) override { return idx->insert(key, value); }
    bool find(const K& key, V& value) const override { return idx->find(key, value); }
    bool remove(const K& key) const override { return true; } // TODO
    int scan(const K& key, int num, std::vector<V>& results) const override { return idx->scan(key, num, results); }
    void bulkLoad(std::vector<std::pair<K, V>>& data) override { idx->bulkLoad(data); }
    uint64_t footprint() const override { return idx->footprint(); }
    FootprintBreakdown footprintBreakdown() const override { return idx->footprintBreakdown(); }
    int height() const override { return idx->height(); }
    void print() const override { idx->print(); }
    double utilization() const override { return idx->utilization(); }
    std::vector<LevelKeyStats> keyStats() const override { return idx->keyStats(); }
    FileManager::IOStats ioStats() const override { return idx->ioStats(); }
    void resetIOStats() override { idx->resetIOStats(); }
#ifdef SMO_STATS
    bool smoStats(SMOStats& stats) const override { stats = idx->smoStats(); return true; }
    void resetSMOStats() override { idx->resetSMOStats(); }
#endif

private:
    Idx* idx;
};

// Wrapper for typical B+ tree index (leaf-level sibling pointers only)
template <typename K, typename V>
class BTreeIndex : public Index<K, V> {
public:
    using Idx = BPlusTree::BTree<K, V>;

    BTreeIndex() : idx(new Idx(kDataFile, /*truncate=*/true)) { }
    bool insert(const K& key, const V& value) override { return idx->insert(key, value); }
    bool find(const K& key, V& value) const override { return idx->find(key, value); }
    bool remove(const K& key) const override { return idx->remove(key); }
    int scan(const K& key, int num, std::vector<V>& results) const override { return idx->scan(key, num, results); }
    void bulkLoad(std::vector<std::pair<K, V>>& data) override { idx->bulkLoad(data); }
    uint64_t footprint() const override { return idx->footprint(); }
    FootprintBreakdown footprintBreakdown() const override { return idx->footprintBreakdown(); }
    double utilization() const override { return idx->utilization(); }
    std::vector<LevelKeyStats> keyStats() const override { return idx->keyStats(); }
    int height() const override { return idx->height(); }
    void print() const override { idx->print(); }
    FileManager::IOStats ioStats() const override { return idx->ioStats(); }
    void resetIOStats() override { idx->resetIOStats(); }
#ifdef SMO_STATS
    bool smoStats(SMOStats& stats) const override { stats = idx->smoStats(); return true; }
    void resetSMOStats() override { idx->resetSMOStats(); }
#endif

private:
    Idx* idx;
};

// Wrapper for the compressed B+ tree index (RLE on top of delta-of-delta). remove() forwards to
// idx->remove(), which asserts -- delete/rebalance is disabled because of a known data-corruption
// bug (compression_codec.h's decode() failing after a setSepKeyAt splice-and-re-encode).
template <typename K, typename V>
class BTreeCompressedIndex : public Index<K, V> {
public:
    using Idx = BPlusTreeCompressed::BTree<K, V>;

    BTreeCompressedIndex() : idx(new Idx(kDataFile, /*truncate=*/true)) { }
    bool insert(const K& key, const V& value) override { return idx->insert(key, value); }
    bool find(const K& key, V& value) const override { return idx->find(key, value); }
    bool remove(const K& key) const override { return idx->remove(key); }
    int scan(const K& key, int num, std::vector<V>& results) const override { return idx->scan(key, num, results); }
    void bulkLoad(std::vector<std::pair<K, V>>& data) override { idx->bulkLoad(data); }
    uint64_t footprint() const override { return idx->footprint(); }
    FootprintBreakdown footprintBreakdown() const override { return idx->footprintBreakdown(); }
    double utilization() const override { return idx->utilization(); }
    std::vector<LevelKeyStats> keyStats() const override { return idx->keyStats(); }
    int height() const override { return idx->height(); }
    void print() const override { idx->print(); }
    FileManager::IOStats ioStats() const override { return idx->ioStats(); }
    void resetIOStats() override { idx->resetIOStats(); }

private:
    Idx* idx;
};

// Wrapper for the compressed PoCo-Tree index (RLE on top of delta-of-delta, per page --
// both leaf and internal/root pages compressed). remove() is a stub, as in PoCo-Tree (no delete
// support in either).
template <typename K, typename V>
class PocoTreeCompressedIndex : public Index<K, V> {
public:
    using Idx = PocoTreeCompressed::BTree<K, V>;

    PocoTreeCompressedIndex() : idx(new Idx(kDataFile, /*truncate=*/true)) { }
    bool insert(const K& key, const V& value) override { return idx->insert(key, value); }
    bool find(const K& key, V& value) const override { return idx->find(key, value); }
    bool remove(const K& key) const override { return true; } // TODO
    int scan(const K& key, int num, std::vector<V>& results) const override { return idx->scan(key, num, results); }
    void bulkLoad(std::vector<std::pair<K, V>>& data) override { idx->bulkLoad(data); }
    uint64_t footprint() const override { return idx->footprint(); }
    FootprintBreakdown footprintBreakdown() const override { return idx->footprintBreakdown(); }
    int height() const override { return idx->height(); }
    void print() const override { idx->print(); }
    double utilization() const override { return idx->utilization(); }
    std::vector<LevelKeyStats> keyStats() const override { return idx->keyStats(); }
    FileManager::IOStats ioStats() const override { return idx->ioStats(); }
    void resetIOStats() override { idx->resetIOStats(); }
    // Direct access to the underlying tree, for its key-bounded scan(startKey, endKey) (not part
    // of the Index interface) -- used by test/tree_correctness.cpp.
    Idx* getUnderlyingTreeTEMP() { return idx; }

private:
    Idx* idx;
};

// Wrapper for the native disk-based PGM-index port. insert/find/scan/bulkLoad are implemented.
// remove() is not supported -- forwards to idx->remove(), which asserts rather than silently
// reporting success (unlike PoCo-Tree's `return true` stub).
template <typename K, typename V>
class PGMIndex : public Index<K, V> {
public:
    using Idx = PGM::Tree<K, V>;

    PGMIndex() : idx(new Idx(kDataFile, /*truncate=*/true)) { }
    bool insert(const K& key, const V& value) override { return idx->insert(key, value); }
    bool find(const K& key, V& value) const override { return idx->find(key, value); }
    bool remove(const K& key) const override { return idx->remove(key); }
    int scan(const K& key, int num, std::vector<V>& results) const override { return idx->scan(key, num, results); }
    void bulkLoad(std::vector<std::pair<K, V>>& data) override { idx->bulkLoad(data); }
    uint64_t footprint() const override { return idx->footprint(); }
    FootprintBreakdown footprintBreakdown() const override { return idx->footprintBreakdown(); }
    int height() const override { return idx->height(); }
    void print() const override { idx->print(); }
    double utilization() const override { return idx->utilization(); }
    FileManager::IOStats ioStats() const override { return idx->ioStats(); }
    void resetIOStats() override { idx->resetIOStats(); }

private:
    Idx* idx;
};

// Wrapper for the native disk-based FITing-Tree port. insert/find/scan/bulkLoad are implemented.
// remove() is not supported (as in index/pgm) -- forwards to idx->remove(), which asserts.
template <typename K, typename V>
class FITingTreeIndex : public Index<K, V> {
public:
    using Idx = FITingTree::Tree<K, V>;

    FITingTreeIndex() : idx(new Idx(kDataFile, /*truncate=*/true)) { }
    bool insert(const K& key, const V& value) override { return idx->insert(key, value); }
    bool find(const K& key, V& value) const override { return idx->find(key, value); }
    bool remove(const K& key) const override { return idx->remove(key); }
    int scan(const K& key, int num, std::vector<V>& results) const override { return idx->scan(key, num, results); }
    void bulkLoad(std::vector<std::pair<K, V>>& data) override { idx->bulkLoad(data); }
    uint64_t footprint() const override { return idx->footprint(); }
    FootprintBreakdown footprintBreakdown() const override { return idx->footprintBreakdown(); }
    int height() const override { return idx->height(); }
    void print() const override { idx->print(); }
    double utilization() const override { return idx->utilization(); }
    FileManager::IOStats ioStats() const override { return idx->ioStats(); }
    void resetIOStats() override { idx->resetIOStats(); }

private:
    Idx* idx;
};

// Wrapper for the native disk-based ALEX port. Full bulkLoad/insert/find/scan (cost-model-driven
// resize/split cascade, root domain expansion); remove() asserts, like the other learned-index
// ports. `insert`/`find`/`scan`/etc. on `alex::Alex` are the disk-native (ALL_DISK) entry points,
// distinct from the reference's in-memory-mode overloads of some of these names (different
// signatures where both exist, e.g. `find`).
template <typename K, typename V>
class AlexIndex : public Index<K, V> {
public:
    using Idx = alex::Alex<K, V>;

    AlexIndex() : idx(new Idx(kDataFile, /*truncate=*/true)) { }
    bool insert(const K& key, const V& value) override { return idx->insert(key, value); }
    bool find(const K& key, V& value) const override { return idx->find(key, value); }
    bool remove(const K& key) const override { return idx->remove(key); }
    int scan(const K& key, int num, std::vector<V>& results) const override { return idx->scan(key, num, results); }
    void bulkLoad(std::vector<std::pair<K, V>>& data) override { idx->bulkLoad(data); }
    uint64_t footprint() const override { return idx->footprint(); }
    FootprintBreakdown footprintBreakdown() const override { return idx->footprintBreakdown(); }
    int height() const override { return idx->height(); }
    void print() const override { idx->print(); }
    double utilization() const override { return idx->utilization(); }
    FileManager::IOStats ioStats() const override { return idx->ioStats(); }
    void resetIOStats() override { idx->resetIOStats(); }

private:
    Idx* idx;
};

// Wrapper for the native disk-based LIPP port. Full bulkLoad/insert/find/scan (FMCD model
// fitting, conflict-node creation on collision, root-to-leaf rebuild-trigger
// cascade); remove() is not supported (asserts), like the other learned-index ports.
template <typename K, typename V>
class LippIndex : public Index<K, V> {
public:
    using Idx = LIPP::Tree<K, V>;

    LippIndex() : idx(new Idx(kDataFile, /*truncate=*/true)) { }
    bool insert(const K& key, const V& value) override { return idx->insert(key, value); }
    bool find(const K& key, V& value) const override { return idx->find(key, value); }
    bool remove(const K& key) const override { return idx->remove(key); }
    int scan(const K& key, int num, std::vector<V>& results) const override { return idx->scan(key, num, results); }
    void bulkLoad(std::vector<std::pair<K, V>>& data) override { idx->bulkLoad(data); }
    uint64_t footprint() const override { return idx->footprint(); }
    FootprintBreakdown footprintBreakdown() const override { return idx->footprintBreakdown(); }
    int height() const override { return idx->height(); }
    void print() const override { idx->print(); }
    double utilization() const override { return idx->utilization(); }
    FileManager::IOStats ioStats() const override { return idx->ioStats(); }
    void resetIOStats() override { idx->resetIOStats(); }

private:
    Idx* idx;
};

template <typename K, typename V>
std::string Index<K, V>::indexName(IndexType indexType) {
    switch (indexType) {
        case IndexType::POCO_TREE:
            return "PoCo-Tree";
        case IndexType::BTREE:
            return "B+Tree";
        case IndexType::BTREE_COMPRESSED:
            return "B+Tree-Compressed";
        case IndexType::POCO_TREE_COMPRESSED:
            return "PoCo-Tree-Compressed";
        case IndexType::PGM_INDEX:
            return "PGM-Index";
        case IndexType::FITING_TREE:
            return "FITing-Tree";
        case IndexType::ALEX:
            return "ALEX";
        case IndexType::LIPP:
            return "LIPP";
        default:
            return "Unknown Index Type";
    }
}

template <typename K, typename V>
Index<K, V>* Index<K, V>::create(IndexType indexType) {
    auto name = indexName(indexType);
    std::cout << "Creating " << name << std::endl;
    if (indexType == IndexType::POCO_TREE)
        return new PocoTreeIndex<K, V>();
    else if (indexType == IndexType::BTREE)
        return new BTreeIndex<K, V>();
    else if (indexType == IndexType::BTREE_COMPRESSED)
        return new BTreeCompressedIndex<K, V>();
    else if (indexType == IndexType::POCO_TREE_COMPRESSED)
        return new PocoTreeCompressedIndex<K, V>();
    else if (indexType == IndexType::PGM_INDEX)
        return new PGMIndex<K, V>();
    else if (indexType == IndexType::FITING_TREE)
        return new FITingTreeIndex<K, V>();
    else if (indexType == IndexType::ALEX)
        return new AlexIndex<K, V>();
    else if (indexType == IndexType::LIPP)
        return new LippIndex<K, V>();
    throw std::invalid_argument("Unknown index type");
}
