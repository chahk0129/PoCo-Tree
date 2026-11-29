#pragma once
#include "index/poco_tree_compressed/node.h"
#include "compression/compression_codec.h"

namespace PocoTreeCompressed {

// packed: see InternalNode's identical comment -- Node's header is no longer coincidentally
// 4-byte-aligned, so this class needs explicit packing too (no static_assert on this class's own
// size catches a padding regression the way Page's does below).
template <typename K, typename V, typename CompressionCodec = CompressionType>
class __attribute__((aligned(kBlockSize), packed)) LeafNode : public Node {
public:
    static constexpr size_t kPageHeaderBytes = sizeof(Node);
    // count, keySize: uint16_t storage (public accessors stay int/uint32_t) -- count bounded by
    // kPageMaxCap (measured 510), keySize by kPageDataBytes (measured ~4087), both under 65536.
    static constexpr size_t kFirstPageHeaderBytes = kPageHeaderBytes + sizeof(uint16_t) + sizeof(PageID) + sizeof(uint16_t);
    static constexpr size_t kFirstPageDataBytes = kPageSize - kFirstPageHeaderBytes;
    static constexpr size_t kPageHeaderBytesRest = sizeof(NodeType) + sizeof(uint16_t) + sizeof(uint16_t);
    static constexpr size_t kPageDataBytes = kPageSize - kPageHeaderBytesRest;

    // Nominal capacities, computed the same way as the uncompressed layout (assuming a key costs
    // sizeof(K) bytes, same as a raw KeyValueType pair). NOT a hard per-page limit anymore -- used
    // only as (a) the initial per-page entry-count hint fed to adjustPageStats (tree.cpp), and (b)
    // in kMaxCnt below. The real, authoritative per-page check is byte-size-based (isPageFull).
    static constexpr size_t kFirstPageCap = kFirstPageDataBytes / sizeof(KeyValueType<K, V>);
    static constexpr size_t kPageCap = kPageDataBytes / sizeof(KeyValueType<K, V>);
    static constexpr size_t kMaxCnt = kFirstPageCap + (kMaxPages - 1) * kPageCap;

    // Safe upper bound on how many entries could ever fit on a page: even if a page's compressed
    // keys shrank to ~0 bytes (e.g. one long RLE run), values alone (sizeof(V) each, always raw)
    // still bound the count. Used to size scratch buffers that must hold "however many entries
    // could actually be collected from a page/block" -- kFirstPageCap/kPageCap are NOT safe for
    // that purpose, since real compression can pack more entries per page than their raw-size-based
    // nominal value assumes.
    static constexpr size_t kFirstPageMaxCap = kFirstPageDataBytes / sizeof(V);
    static constexpr size_t kPageMaxCap = kPageDataBytes / sizeof(V);
    static constexpr size_t kMaxCntUpperBound = kFirstPageMaxCap + (kMaxPages - 1) * kPageMaxCap;

    // packed: see InternalNode::Page's identical comment.
    struct __attribute__((aligned(kPageSize), packed)) Page {
        NodeType type;
        uint16_t count;
        uint16_t keySize;
        char data[kPageDataBytes];
    };
    static_assert(sizeof(Page) == kPageSize);

    LeafNode(int numPages=1, PageID next=0);

    // data functions -- all take a Buffer<K>* for decompressed-key/compressed-byte scratch space,
    // obtained by the caller (tree.cpp) from g_manager, exactly as in btree_compressed.
    InsertResult insert(Buffer<K>* buffer, const K& key, const V& value);
    int scan(Buffer<K>* buffer, const K& key, int num, std::vector<V>& results) const;
    static int scan(char* page, const K& key, std::vector<V>& values, int numValues, int numPagesLoaded, BlockInfo& info, Buffer<K>* buffer);
    // Range-bounded counterpart: both the start and stop positions come from seekPageKeyAt (no
    // decode at all, same as scan() above) -- endKey's own seek gives the exclusive stop index
    // directly, so no per-key comparison loop is needed to detect "past endKey" the way the
    // uncompressed design's key-by-key scan required.
    static int scanRange(char* page, const K& startKey, const K& endKey, std::vector<V>& values, int numPagesLoaded, BlockInfo& info, bool& reachedEnd, Buffer<K>* buffer);
    static bool search(char* page, const K& key, V& value, BlockInfo& info, Buffer<K>* buffer);
    // Fully speculative: builds the candidate in buffer's scratch space and checks its *exact*
    // encoded size before touching any real page bytes. NEEDS_BALANCE means the page was left
    // byte-for-byte untouched (see node.h's InsertResult comment for why this matters here).
    static InsertResult insert(char* page, const K& key, const V& value, BlockInfo& info, Buffer<K>* buffer);
    int lowerBoundPage(Buffer<K>* buffer, const K& key) const;
    int lowerBoundEntry(Buffer<K>* buffer, const K& key, int pageIdx) const;

    // Keys and values are collected/rebuilt as separate parallel arrays, not KeyValueType<K,V>
    // pairs -- matching how they're actually stored (compressed key stream + separate raw V
    // array), same convention as btree_compressed (which keeps a std::vector<K> and a raw V*
    // throughout, never pairing them into a struct). Avoids packing into pairs just to immediately
    // unpack them again on every page rebuild.
    // targetEntryIdx is the position within pageIndex that a prior speculative insert() attempt
    // already found via seekOrResume() before discovering NEEDS_BALANCE (BlockInfo::entryIndex,
    // unused at the leaf level otherwise) -- no need to re-search a page that's guaranteed
    // byte-for-byte unchanged since that attempt.
    void collectData(Buffer<K>* buffer, NodeStat& stat, K* keysOut, V* valuesOut, const K& key, const V& value, int pageIndex, int targetEntryIdx) const;
    int collectData(Buffer<K>* buffer, K* keysOut, V* valuesOut) const;
    // Returns false if this data doesn't fit within numPages pages even after in-page recovery
    // (see the .cpp) -- the object is left partially built in that case, but since callers always
    // build into a fresh scratch Buffer they haven't written to disk yet, they just discard it and
    // fall back to a strategy with more aggregate capacity (see tree.cpp's grow/redistribute/split).
    bool buildFromSortedEntries(Buffer<K>* buffer, const K* keys, const V* values, ChildEntry<K>& parentEntry, const NodeStat& stat);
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
    bool redistributeInPlace(Buffer<K>* buffer, const K* keys, const V* values, ChildEntry<K>& parentEntry,
                              const NodeStat& oldStat, NodeStat& newStat,
                              int& firstChangedPage, int& lastChangedPage);
    // No hint, no recovery sweep needed -- unlike buildFromSortedEntries (which must place an
    // EXACT, pre-decided total or fail, since adjustPageStats's hint can't know real per-page
    // capacity in advance), this just asks buildPage for "however many of the remaining candidates
    // fit" on each page in turn, so it can never come up short the way a wrong hint can. Stops once
    // either this node's pages are full or candidates run out; returns however many were actually
    // placed (which is always == totalCandidates unless this node's own page budget was the limit).
    // Used where the caller wants "pack this node as full as its real capacity allows" directly,
    // rather than hitting a specific pre-computed total (see splitLeafNode's SPLIT_SMALL_MIGRATE).
    int buildGreedy(Buffer<K>* buffer, const K* keys, const V* values, int totalCandidates, ChildEntry<K>& parentEntry);
    // Encodes up to `accepted` entries (keys/values) onto pageIdx, backing `accepted` off one
    // entry at a time until the exact encoded size fits the page's byte budget, then commits.
    // Public (unlike InternalNode's private buildPage) because bulkLoad's greedy, no-capacity-
    // estimate block construction calls this directly, one page at a time, rather than through a
    // pre-planned pageCounts list -- see tree.cpp's bulkLoad. fenceKeyOut, if non-null, receives
    // the page's last (max) key as a side effect of the encoding this already does. Returns the
    // final accepted count.
    int buildPage(Buffer<K>* buffer, int pageIdx, const K* keys, const V* values, int accepted, K* fenceKeyOut = nullptr);

    // metadata functions
    // Real, byte-accurate ceiling (kFirstPageMaxCap/kPageMaxCap, safe regardless of compression)
    // at this block's CURRENT page count -- not kMaxCnt, which uses the nominal
    // kFirstPageCap/kPageCap (assumes raw, uncompressed per-entry size) and is wildly conservative
    // once compression is accounted for (same class of bug as RootNode::isFull() used to have).
    // Still not load-bearing for any capacity decision -- buildFromSortedEntries's own
    // hint-then-verify-then-recover machinery is the actual source of truth on whether new data
    // fits; this is a correct, cheap approximation for any caller that wants one (currently none).
    bool isFull() const { return static_cast<size_t>(getCount()) >= kFirstPageMaxCap + static_cast<size_t>(numPages - 1) * kPageMaxCap; }
    PageID getNext() const { return next; }
    void setNext(PageID nextID) { next = nextID; }
    int getCount() const;
    K maxKey(Buffer<K>* buffer) const { return getPageMaxKey(buffer, static_cast<int>(getNumPages()) - 1); }
    K minKey(Buffer<K>* buffer) const;
    K getPageMaxKey(Buffer<K>* buffer, int pageIdx) const;
    static NodeType getPageType(const char* page) { return *reinterpret_cast<const NodeType*>(page); }
    static int pageCountAt(const char* page, int pageIdx);
    static uint32_t pageKeySizeAt(const char* page, int pageIdx);
    static void setPageCount(char* page, int pageIdx, int newCount);
    static void setPageKeySize(char* page, int pageIdx, uint32_t keySize);
    static V* pageValuesAt(char* page, int pageIdx);
    static const V* pageValuesAt(const char* page, int pageIdx);
    static void decodePageKeysAt(const char* page, int pageIdx, Buffer<K>* buffer); // decodes into buffer->getDecompressedKeys()
    // Lower-bound position of `key` on this page without decoding it -- see
    // compression.h's delta_of_delta_rle_u64_seek for why this only helps point lookups
    // (search/find/scan-start), not insert (which needs the full decoded array regardless).
    static Compression::SeekResult seekPageKeyAt(const char* page, int pageIdx, const K& key);
    static size_t pageDataBudget(int pageIdx) { return pageIdx == 0 ? kFirstPageDataBytes : kPageDataBytes; }
    int getPageFenceKeys(Buffer<K>* buffer, K* keys) const;
    // Real per-page byte usage/budget, straight from each page's already-stored byte counts (no
    // decoding needed) -- unlike a nominal, pre-compression entry-count ratio, this reads correctly
    // regardless of how well the data actually compressed. Shared by currentLoadFactor() (used by
    // balanceLeafNode's redistribute-vs-grow/split decision) and BTree::utilization() (the printed
    // "Level N Utilization" stat, previously nominal-count-based).
    void getByteUsage(size_t& used, size_t& budget) const;
    double currentLoadFactor() const;
    void sanityCheck(Buffer<K>* buffer) const;
    void print(Buffer<K>* buffer, PageID blockID=0) const;

private:
    int getPageCount(int pageIdx) const;
    void setPageCount(int pageIdx, int newCount);
    uint32_t getPageKeySize(int pageIdx) const;
    void setPageKeySize(int pageIdx, uint32_t keySize);
    V* getPageValues(int pageIdx);
    const V* getPageValues(int pageIdx) const;
    std::byte* getPageKeyBytes(int pageIdx);
    const std::byte* getPageKeyBytes(int pageIdx) const;
    void decodePageKeys(Buffer<K>* buffer, int pageIdx) const; // decodes into buffer->getDecompressedKeys()
    K pageFenceKey(Buffer<K>* buffer, int pageIdx) const { return getPageMaxKey(buffer, pageIdx); }

    // first page contents (including node header + next pointer). uint16_t storage, int/uint32_t
    // accessor interface above -- see kFirstPageHeaderBytes comment.
    PageID next;
    uint16_t firstPageCount;
    uint16_t firstPageKeySize;
    char firstPageData[kFirstPageDataBytes];
    // rest pages
    Page restPages[kMaxPages - 1];
};

} // namespace PocoTreeCompressed
