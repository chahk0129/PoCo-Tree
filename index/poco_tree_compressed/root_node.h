#pragma once
#include "index/poco_tree_compressed/node.h"
#include "index/poco_tree_compressed/child_entry_codec.h"

namespace PocoTreeCompressed {

// RootNode is always exactly one page, so unlike InternalNode there's no pageIdx concept -- just
// one [blockID[count]][keyEndOffsets[count]][compressed keys] region (see ChildEntryPageCodec's
// comment for what "keyEndOffsets" means). count has its own dedicated field (below), separate
// from the inherited Node::numPages -- an earlier design reused Node::numPages for it (a quirk
// carried over from the original uncompressed design), but that forced numPages to stay wide
// enough for RootNode's much larger range (up to kMaxCap=510) even though LeafNode/InternalNode's
// real page-span never exceeds kMaxPages (32). Node::numPages is inherited but otherwise unused
// here -- it's always just 1, matching its "page span" meaning for the other two node types
// (RootNode is always exactly one page).
// packed: see InternalNode's identical comment -- Node's header is no longer coincidentally
// 4-byte-aligned, so this class needs explicit packing too (no static_assert on this class's own
// size catches a padding regression the way Page's does in InternalNode/LeafNode).
template <typename K, typename CompressionCodec = CompressionType>
class __attribute__((aligned(kPageSize), packed)) RootNode : public Node {
public:
    // keySize: uint16_t storage (accessor interface stays uint32_t), bounded by kDataBytes
    // (measured ~4088), well under 65536.
    static constexpr size_t kPageHeaderBytes = sizeof(Node) + sizeof(uint16_t) + sizeof(uint16_t); // + keySize, count (keyCount is derived, not stored)
    static constexpr size_t kDataBytes = kPageSize - kPageHeaderBytes;
    static constexpr size_t kChildEntryBytes = sizeof(ChildEntry<K>);
    // Nominal capacity, used only as isFull()'s pre-check -- a conservative gate, since real
    // capacity (kMaxCap below) is always at least this large. insert()/update() are the actual
    // source of truth on whether an entry fits.
    static constexpr size_t kPageCap = kDataBytes / kChildEntryBytes;
    static constexpr size_t kMaxCnt = kPageCap;
    // Safe upper bound: blockID+key-end-offset metadata (kEntryMetaBytes/entry) is always raw, so
    // it alone bounds count regardless of how well the fence keys compress -- same reasoning as
    // LeafNode's kFirstPageMaxCap/kPageMaxCap. Bounds the stack scratch arrays used during insert().
    static constexpr size_t kEntryMetaBytes = sizeof(PageID) + sizeof(int);
    static constexpr size_t kMaxCap = kDataBytes / kEntryMetaBytes;

    RootNode(PageID childID=0, int numPages=1);
    RootNode(Buffer<K>* buffer, const ChildEntry<K>& left, const ChildEntry<K>& right);

    int getCount() const { return count; }
    void setCount(int newCount) { count = static_cast<uint16_t>(newCount); }
    // Diagnostic accessor -- see BTree::printSeekKeyStats() in tree.cpp. Derived from
    // keyEndOffsets[count-1] (the last entry's cumulative flat-key offset), not a stored field.
    uint32_t getKeyCount() const {
        const int count = getCount();
        if (count == 0) return 0;
        const auto* keyEndOffsets = reinterpret_cast<const int*>(data + count * sizeof(PageID));
        return static_cast<uint32_t>(keyEndOffsets[count - 1]);
    }
    // Real, byte-accurate check -- mirrors insert()/updateAndInsert()'s own source-of-truth
    // formula (count*kEntryMetaBytes + compressed-key-bytes vs kDataBytes), not a nominal entry
    // count. The OLD formula (getCount() == kPageCap) assumed every entry uses its full, fixed
    // 64-key array (sizeof(ChildEntry<K>) worst case) -- compression makes that wildly
    // conservative, since real per-entry cost is just kEntryMetaBytes (raw) plus a share of the
    // compressed key bytes, usually far less than the full-64-key assumption. The old formula
    // forced root to treat itself as "full" at just ~7 entries regardless of how much real room
    // was actually left (kMaxCap, the real ceiling, is 510).
    bool isFull() const { return static_cast<size_t>(getCount()) * kEntryMetaBytes + keySize >= kDataBytes; }
    // Real byte usage/budget for this (single) page -- same formula isFull() uses. Used by
    // BTree::utilization() (the printed "Level N Utilization" stat, previously nominal-count-based).
    void getByteUsage(size_t& used, size_t& budget) const { used = static_cast<size_t>(getCount()) * kEntryMetaBytes + keySize; budget = kDataBytes; }
    // returns the entry index within the root that was followed to reach the next level --
    // callers stash it (BlockInfo::entryIndex) so a later SMO can splice this entry back in
    // without re-seeking for it.
    int lowerBound(Buffer<K>* buffer, const K& key, BlockInfo& info) const;
    // Like lowerBound, but also captures -- from this same already-resident root page, zero
    // extra I/O -- every later sibling entry beyond the one key resolves to. Used only by the
    // count-based scan(), which doesn't need the returned entry index lowerBound() provides.
    // Deliberately does NOT set info.nextBlockID/rightmostBlock, matching lowerBound()'s own
    // choice (see this class's top-of-file comment) -- those two fields stay leaf/internal-level
    // concerns here; knownFutureEntries is independent, additive information.
    void lowerBoundScan(Buffer<K>* buffer, const K& key, BlockInfo& info, ScanHint<K>& hint) const;
    // Like lowerBound, but also determines -- from this same already-resident root page, zero
    // extra I/O -- how much of [startKey, endKey] is already known, via two independent seek()
    // calls (startKey, endKey). See RangeBound<K>'s own comment (common.h) for what each field
    // means. Also deliberately does not set info.nextBlockID/rightmostBlock, same reasoning as
    // lowerBoundScan above.
    void lowerBoundRange(Buffer<K>* buffer, const K& startKey, const K& endKey, BlockInfo& info, RangeBound<K>& bound) const;

    // blockID and each entry's own childPages count are always raw (uncompressed) -- see
    // ChildEntryPageCodec's comment -- so these two need no Buffer<K>/decode at all.
    PageID getChild(int index) const;
    int getNumPages(int index) const; // entry[index]'s own childPages count
    K getChildPageKey(Buffer<K>* buffer, int index, int pageIdx) const;

    // Fused, atomic update()+insert() (one decode/encode/write, not two -- see the .cpp).
    // idx is the update target's slot, found during descent (BlockInfo::entryIndex) -- no seek
    // needed to relocate it. Fully speculative (see node.h's InsertResult comment): false means it
    // doesn't fit and the page is left byte-for-byte untouched.
    bool updateAndInsert(Buffer<K>* buffer, const ChildEntry<K>& updateEntry, const ChildEntry<K>& insertEntry, int idx);
    bool insert(Buffer<K>* buffer, const ChildEntry<K>& entry, int idx=-1);
    // idx is the slot found during descent (BlockInfo::entryIndex) -- no seek needed to relocate
    // it.
    int update(Buffer<K>* buffer, const ChildEntry<K>& entry, int idx);
    // entryCount must be <= kMaxCap (a safe upper bound, not a guarantee -- see the .cpp). Fully
    // speculative like insert()/update(): verifies the exact encoded size and only commits if all
    // of entryCount fits, leaving the page untouched otherwise. Returns true if committed. The
    // root-split call site (entryCount==2) can never meaningfully fail; bulkLoad's call site
    // (entryCount up to kMaxCap) uses the return value to decide whether another internal level is
    // needed first.
    bool buildFromSortedEntries(Buffer<K>* buffer, const ChildEntry<K>* entries, size_t entryCount);
    // newEntry == nullptr means "replace originalEntry in place, no count change" (an update-only
    // overflow escalating to a split); non-null means "insert a new child" (a split's
    // originalEntry+newEntry pair) -- same nullable convention as InternalNode::collectData.
    // targetIdx is the slot found during descent (BlockInfo::entryIndex) -- no need to re-search
    // for originalEntry's position here.
    int collectData(Buffer<K>* buffer, ChildEntry<K>* out, const ChildEntry<K>& originalEntry, const ChildEntry<K>* newEntry, int targetIdx) const;
    void sanityCheck(Buffer<K>* buffer) const;
    void print(Buffer<K>* buffer, PageID blockID=0) const;

private:
    uint16_t keySize;
    // RootNode's own entry count -- distinct from the inherited Node::numPages (see top-of-file
    // comment). uint16_t: bounded by kMaxCap (510).
    uint16_t count;
    char data[kDataBytes];
};

} // namespace PocoTreeCompressed
