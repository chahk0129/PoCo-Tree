#pragma once
#include "index/poco_tree/node.h"

namespace PocoTree {

template <typename K>
class alignas(kPageSize) RootNode : public Node {
public:
    static constexpr size_t kPageHeaderBytes = sizeof(Node);
    static constexpr size_t kChildEntryBytes = sizeof(ChildEntry<K>);
    static constexpr size_t kPageCap = (kPageSize - kPageHeaderBytes) / kChildEntryBytes;
    static constexpr size_t kMaxCnt = kPageCap;

    RootNode(PageID childID=0, int numPages=1);
    RootNode(const ChildEntry<K>& left, const ChildEntry<K>& right);

    int getCount() const { return Node::getNumPages(); }
    void setCount(int newCount) { Node::setNumPages(newCount); }
    bool isFull() const { return getCount() == kPageCap; }
    void lowerBound(const K& key, BlockInfo& info) const;

    PageID getChild(int index) { return entryAt(index).blockID; }
    void setChild(int index, PageID child) { entryAt(index).blockID = child; }
    int getNumPages(int index) { return entryAt(index).childPages; }
    K getChildPageKey(int index, int pageIdx) { return entryAt(index).keys[pageIdx]; }

    void updateAndInsert(const ChildEntry<K>& updateEntry, const ChildEntry<K>& insertEntry, int idx);
    void insert(const ChildEntry<K>& entry, int idx=-1);
    void update(const ChildEntry<K>& entry, int idx);
    // returns the entry index within the root that was followed to reach the next level --
    // callers stash it (BlockInfo::entryIndex) so a later SMO can splice this entry back in
    // without re-searching for it.
    int lowerBound(const K& key, BlockInfo& info);
    // Like lowerBound, but also captures -- from this same already-resident root page, zero
    // extra I/O -- every later sibling entry beyond the one key resolves to (see ScanHint<K>'s
    // own comment). Used only by scan(), which doesn't need the returned entry index the other
    // lowerBound() overload provides.
    void lowerBoundScan(const K& key, BlockInfo& info, ScanHint<K>& hint);
    // Like lowerBound, but also determines -- from the same already-resident root page, zero
    // extra I/O -- how much of [startKey, endKey] is already known. See RangeBound<K>'s own
    // comment (common.h) for what each of its fields means and how scanRange() uses them.
    int lowerBoundRange(const K& startKey, const K& endKey, BlockInfo& info, RangeBound<K>& bound);
    void buildFromSortedEntries(const ChildEntry<K>* _entries, size_t entryCount);
    int collectData(ChildEntry<K>* buffer, const ChildEntry<K>& originalEntry, const ChildEntry<K>& newEntry, int targetIdx) const;
    void sanityCheck() const;
    void print(PageID blockID=0) const;

private:
    // searchStart lets lowerBoundRange() resume the endKey search right after startKey's own
    // resolved index instead of re-comparing entries already known to be too small (endKey >=
    // startKey guarantees endKey's own index can't be smaller either) -- default preserves every
    // existing full-range caller unchanged.
    int lowerBoundPage(const K& key, int searchStart = 0) const;
    ChildEntry<K>& entryAt(int index) {
        assert(index < getCount());
        return entries[index];
    }

    ChildEntry<K> entries[kPageCap];
};

}