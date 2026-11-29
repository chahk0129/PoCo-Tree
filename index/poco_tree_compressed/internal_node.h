#pragma once
#include "index/poco_tree_compressed/node.h"
#include "index/poco_tree_compressed/child_entry_codec.h"

namespace PocoTreeCompressed {

// packed: Node's own header (NodeType + numPages) is no longer a coincidentally 4-byte-aligned
// 8 bytes -- without packed here too, the compiler could insert padding between the Node
// subobject and firstPageCount below, silently breaking every kFirstPageHeaderBytes-derived
// offset (there's no static_assert on this class's own size to catch that, unlike Page above).
template <typename K, typename CompressionCodec = CompressionType>
class __attribute__((aligned(kBlockSize), packed)) InternalNode : public Node {
public:
    static constexpr size_t kPageHeaderBytes = sizeof(Node);
    // + count, keySize (compressed byte length) -- both uint16_t in storage (public accessors
    // stay int/uint32_t): count is bounded by kPageMaxCap (measured 510), keySize by
    // kPageDataBytes (measured ~4087), both comfortably under 65536. Total flat key count is
    // derived on demand from keyEndOffsets[count-1] (the last entry's cumulative offset, already
    // stored on-page) rather than cached as its own field -- see pageKeyCountAt/getPageKeyCount.
    static constexpr size_t kFirstPageHeaderBytes = kPageHeaderBytes + sizeof(uint16_t) + sizeof(uint16_t);
    static constexpr size_t kFirstPageDataBytes = kPageSize - kFirstPageHeaderBytes;
    static constexpr size_t kPageHeaderBytesRest = sizeof(NodeType) + sizeof(uint16_t) + sizeof(uint16_t);
    static constexpr size_t kPageDataBytes = kPageSize - kPageHeaderBytesRest;

    // Nominal capacity (assumes each entry costs a full raw ChildEntry<K>, which embeds up to
    // kMaxPages keys regardless of how many it actually uses). NOT a hard per-page limit -- used
    // only as adjustPageStats' hint ceiling (tree.cpp), kMaxCnt, and isFull() below, none of which
    // are load-bearing for real capacity decisions. Real per-page capacity is typically far higher
    // once fence keys compress, since most of a ChildEntry's embedded keys[] array goes unused.
    static constexpr size_t kFirstPageCap = kFirstPageDataBytes / sizeof(ChildEntry<K>);
    static constexpr size_t kPageCap = kPageDataBytes / sizeof(ChildEntry<K>);
    static constexpr size_t kMaxCnt = kFirstPageCap + (kMaxPages - 1) * kPageCap;

    // Safe upper bound on how many entries could ever fit on a page: a page's raw metadata per
    // entry (one PageID + one int -- blockID and the on-page key-end-offset, see
    // ChildEntryPageCodec's comment) is always uncompressed, so it alone bounds count regardless
    // of how well the fence keys compress -- same reasoning as LeafNode's kFirstPageMaxCap/
    // kPageMaxCap. This is what adjustPageStats/buildFromSortedEntries actually rely on once real
    // compression is in play, and what bounds the stack scratch arrays used during insert().
    static constexpr size_t kEntryMetaBytes = sizeof(PageID) + sizeof(int);
    static constexpr size_t kFirstPageMaxCap = kFirstPageDataBytes / kEntryMetaBytes;
    static constexpr size_t kPageMaxCap = kPageDataBytes / kEntryMetaBytes;
    static constexpr size_t kMaxCntUpperBound = kFirstPageMaxCap + (kMaxPages - 1) * kPageMaxCap;

    // packed: NodeType (now 1 byte) no longer coincidentally 4-byte-aligns count/keySize on its
    // own -- without packed the compiler would insert padding, breaking the kPageHeaderBytesRest/
    // kPageDataBytes byte-sum accounting above (and tripping the static_assert below).
    struct __attribute__((aligned(kPageSize), packed)) Page {
        NodeType type;
        uint16_t count;
        uint16_t keySize;
        char data[kPageDataBytes];
    };
    static_assert(sizeof(Page) == kPageSize);

    InternalNode(int numPages=1);

    // static, page-based -- fully speculative (see node.h's InsertResult comment): build/verify
    // the exact resulting size in Buffer<K>'s scratch and only touch real page bytes once
    // confirmed to fit; a failure return leaves the page byte-for-byte untouched. Unlike LeafNode,
    // count-preserving update() never needs to relocate the page's raw blockID/key-end-offset
    // arrays (their offsets depend only on count, which doesn't change) -- only insert() does,
    // since growing count shifts every later region's offset.
    // entryIdx is the slot found during descent (BlockInfo::entryIndex) -- caller already knows
    // it, so no seek is needed to relocate the target. Returns the same entryIdx if committed, or
    // -1 if it doesn't fit.
    static int update(char* page, const ChildEntry<K>& entry, int pageIdx, int entryIdx, Buffer<K>* buffer);
    // entryIdx == -1 means "look it up via entry.getMinKey()". Returns true if committed (fits),
    // false if it doesn't (page left byte-for-byte untouched).
    static bool insert(char* page, const ChildEntry<K>& entry, int pageIdx, int entryIdx, Buffer<K>* buffer);
    // Fused, atomic update()+insert() for the split-driven-parent-update case (both always target
    // the same page). One decode/encode/write instead of two, and no window where the update half
    // commits while the insert half fails -- see the .cpp for the full rationale. entryIdx is the
    // update target's slot, found during descent (BlockInfo::entryIndex) -- no seek needed; the
    // insert always lands immediately after it. Returns true if committed (both fit), false if not
    // (page left byte-for-byte untouched).
    static bool updateAndInsert(char* page, const ChildEntry<K>& updateEntry, const ChildEntry<K>& insertEntry, int pageIdx, int entryIdx, Buffer<K>* buffer);
    // Also captures -- from this same already-read page, zero extra I/O -- every later sibling
    // entry beyond the one key resolves to (see ScanHint<K>'s own comment).
    static void scan(char* page, const K& key, BlockInfo& info, Buffer<K>* buffer, ScanHint<K>& hint);
    // Like scan(), but also narrows the endKey side via an independent seek() call: if
    // bound.endWithinSubtree is (still) true coming in, checks whether endKey's own entry on
    // this page is the same one startKey resolves to -- if so, stays true and endPageIndex is
    // refined to this level's exact child-page index; if not, searches this same page's later
    // sibling entries for endKey too, populating bound.knownFutureEntries when found there. If
    // bound.endWithinSubtree was already false coming in, the endKey seek is skipped entirely.
    // See RangeBound<K>'s own comment (common.h) for the full contract.
    static void scanRange(char* page, const K& startKey, const K& endKey, BlockInfo& info, RangeBound<K>& bound, Buffer<K>* buffer);
    // returns the ChildEntry index within this page that was followed to reach the next level --
    // callers stash it (BlockInfo::entryIndex) so a later SMO can splice this entry back in
    // without re-seeking for it.
    static int lowerBound(char* page, const K& key, BlockInfo& info, Buffer<K>* buffer);
    // Binary search over ChildEntry<K> records already materialized in memory (used by collectData
    // to find/splice the target entry after a full-page decode). Unchanged from the uncompressed
    // design -- operates on any in-memory ChildEntry array, compression-agnostic.
    static int lowerBoundPage(const ChildEntry<K>* entries, int count, const K& key);
    static int lowerBoundEntry(const K* keys, int count, const K& key);
    // Binary search directly over a page's raw, on-disk form: per-entry key-end-offsets (see
    // ChildEntryPageCodec) plus the flat decoded key vector -- entry i's max key is
    // flatKeys[keyEndOffsets[i]-1], so this needs no materialized ChildEntry array at all. This is
    // what the hot lookup path (lowerBound/scan) actually uses.
    static int lowerBoundPageCum(const int* keyEndOffsets, const K* flatKeys, int count, const K& key);

    int lowerBoundPage(Buffer<K>* buffer, const K& key) const;
    int lowerBoundEntry(Buffer<K>* buffer, const K& key, int pageIdx) const;
    void updateAndInsert(Buffer<K>* buffer, const ChildEntry<K>& updateEntry, const ChildEntry<K>& insertEntry);
    std::pair<int, int> update(Buffer<K>* buffer, const ChildEntry<K>& entry); // returns {pageIdx, entryIdx}, entryIdx==-1 if it doesn't fit
    bool insert(Buffer<K>* buffer, const ChildEntry<K>& entry, int pageIdx=-1, int entryIdx=-1);

    // Collects every page's entries into one flat array (via full per-page decode), replacing the
    // entry matching originalEntry's position with originalEntry itself, and (if newEntry is
    // non-null) inserting newEntry right after it. newEntry == nullptr means "update in place, no
    // count change" (a child merely grew/redistributed -- the case updateInternal now needs a
    // rebalance fallback for, since compression means a same-size update() can newly fail);
    // non-null means "insert a new child" (a child split), matching the original design.
    // targetPageIdx/targetEntryIdx are the slot found during descent (BlockInfo::pageIndex/
    // entryIndex) -- no need to re-identify originalEntry's page/position here.
    void collectData(Buffer<K>* buffer, NodeStat& stat, ChildEntry<K>* out, const ChildEntry<K>& originalEntry, const ChildEntry<K>* newEntry, int targetPageIdx, int targetEntryIdx);
    int collectData(Buffer<K>* buffer, ChildEntry<K>* out);
    // Both return false if this data doesn't fit within numPages pages even after in-page
    // recovery (see the .cpp) -- callers always build into a fresh scratch Buffer not yet written
    // to disk, so on failure they discard it and fall back to a strategy with more aggregate
    // capacity (see tree.cpp's grow/redistribute/split).
    bool buildFromSortedEntries(Buffer<K>* buffer, const ChildEntry<K>* entries, ChildEntry<K>& parentEntry, const NodeStat& stat);
    bool buildFromSortedEntries(Buffer<K>* buffer, const ChildEntry<K>* entries, int count, ChildEntry<K>& parentEntry); // for root split
    // Attempts to redistribute in place: mutates `this` directly, calling buildPage only for pages
    // whose entries actually shifted (position or count changed) and leaving every other page's
    // on-disk bytes untouched -- unlike buildFromSortedEntries on a fresh node, which unconditionally
    // decodes and re-encodes every page. Returns false if a changed page's buildPage() call backs
    // off from its computed target (possible here, unlike the uncompressed design, since a page's
    // real byte capacity is data-dependent) -- the caller then falls back to the existing
    // rebuild-from-scratch path, which has its own robust carry/recovery machinery; `this` is left
    // in an unspecified state on failure (some pages may already be overwritten), which is fine
    // since that fallback discards `this` and rebuilds into a fresh node instead of writing it back.
    // On success, firstChangedPage/lastChangedPage give the caller the exact page range that
    // actually needs writing to disk.
    bool redistributeInPlace(Buffer<K>* buffer, const ChildEntry<K>* entries, ChildEntry<K>& parentEntry,
                              const NodeStat& oldStat, NodeStat& newStat,
                              int& firstChangedPage, int& lastChangedPage);
    // No hint, no recovery sweep -- see LeafNode::buildGreedy's comment (same idea, entries here
    // are whole ChildEntry records rather than individual keys).
    int buildGreedy(Buffer<K>* buffer, const ChildEntry<K>* entries, int totalCandidates, ChildEntry<K>& parentEntry);
    // Encodes entries[0..accepted) onto pageIdx, backing accepted off by one entry at a time until
    // it fits, then commits. Public (unlike before) because bulkLoad's greedy, no-capacity-estimate
    // block construction (tree.cpp) calls this directly, one page at a time, rather than through a
    // pre-planned page-count list -- see the .cpp for the full rationale. fenceKeyOut, if non-null,
    // receives the page's last (max) key as a side effect of the encoding this already does.
    // Returns the final accepted count.
    int buildPage(Buffer<K>* buffer, int pageIdx, const ChildEntry<K>* entries, int accepted, K* fenceKeyOut = nullptr);

    // Real, byte-accurate ceiling (kFirstPageMaxCap/kPageMaxCap, safe regardless of compression)
    // at this block's CURRENT page count -- not kMaxCnt, which uses the nominal
    // kFirstPageCap/kPageCap (assumes raw, uncompressed per-entry size) and is wildly conservative
    // once compression is accounted for (same class of bug as RootNode::isFull() used to have).
    // Still not load-bearing for any capacity decision -- buildFromSortedEntries's own
    // hint-then-verify-then-recover machinery is the actual source of truth on whether new data
    // fits; this is a correct, cheap approximation for any caller that wants one (currently none).
    bool isFull() const { return static_cast<size_t>(getCount()) >= kFirstPageMaxCap + static_cast<size_t>(numPages - 1) * kPageMaxCap; }
    // blockIDs are always stored raw (never compressed), so this needs no Buffer<K>/decode at all.
    PageID getChild(int index) const;
    K getPageMaxKey(Buffer<K>* buffer, int pageIdx) const;

    int getCount() const;
    void setCount(int newCount);

    static NodeType getPageType(const char* page) { return *reinterpret_cast<const NodeType*>(page); }
    static int pageCountAt(const char* page, int pageIdx);
    static uint32_t pageKeySizeAt(const char* page, int pageIdx);
    static uint32_t pageKeyCountAt(const char* page, int pageIdx);
    static void setPageCount(char* page, int pageIdx, int newCount);
    static void setPageKeySize(char* page, int pageIdx, uint32_t keySize);
    // Decodes just the flat compressed key stream (not full ChildEntry records) into
    // buffer->getDecompressedKeys() -- what the lookup path and count-preserving update() need.
    static void decodePageKeysAt(const char* page, int pageIdx, Buffer<K>* buffer);
    // Flat lower-bound position of `key` across this whole page's key stream (spanning every
    // entry) without decoding it -- see RootNode::lowerBound's comment for how the result maps
    // back to (entryIdx, childIdx) via keyEndOffsets.
    static Compression::SeekResult seekPageKeyAt(const char* page, int pageIdx, const K& key);
    static size_t pageDataBudget(int pageIdx) { return pageIdx == 0 ? kFirstPageDataBytes : kPageDataBytes; }
    static size_t pageCapacity(int pageIdx) { return pageIdx == 0 ? kFirstPageCap : kPageCap; } // nominal, non-load-bearing

    // Real per-page byte usage/budget, straight from each page's already-stored byte counts (no
    // decoding needed) -- unlike a nominal, pre-compression entry-count ratio, this reads correctly
    // regardless of how well the data actually compressed. Shared by currentLoadFactor() (used by
    // balanceInternalNode's redistribute-vs-grow/split decision) and BTree::utilization() (the
    // printed "Level N Utilization" stat, previously nominal-count-based).
    void getByteUsage(size_t& used, size_t& budget) const;
    double currentLoadFactor() const;
    void sanityCheck(Buffer<K>* buffer) const;
    void print(Buffer<K>* buffer, PageID blockID=0) const;

private:
    int getPageCount(int pageIdx) const;
    void setPageCount(int pageIdx, int newCount);
    uint32_t getPageKeySize(int pageIdx) const;
    void setPageKeySize(int pageIdx, uint32_t keySize);
    // Derived from keyEndOffsets[count-1] (the last entry's cumulative offset), not a stored field.
    uint32_t getPageKeyCount(int pageIdx) const;
    // Full per-entry decode (blockID/childPages/keys all reconstructed) into a caller-provided
    // contiguous range -- used only where actual ChildEntry structs are needed (collectData,
    // sanityCheck, print), never on the raw lookup path.
    void decodePageEntries(Buffer<K>* buffer, int pageIdx, ChildEntry<K>* out) const;

    // first page contents (including node header). uint16_t storage, int/uint32_t accessor
    // interface above (getPageCount/getPageKeySize etc.) -- see kFirstPageHeaderBytes comment.
    uint16_t firstPageCount;
    uint16_t firstPageKeySize;
    char firstPageData[kFirstPageDataBytes];
    // rest pages
    Page restPages[kMaxPages - 1];
};

} // namespace PocoTreeCompressed
