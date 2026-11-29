#pragma once

#include "index/stx_btree/tree.h"
#include "index/fiting_tree/segment.h"
#include "index/fiting_tree/store.h"
#include "system/file.h"
#include "system/page_table.h"
#include <cstdint>
#include <string>
#include <vector>

namespace FITingTree {

// Native disk-based FITing-Tree port. A real B+-tree (index/stx_btree's own machinery, reused
// as the key -> segment "navigating" structure) whose leaf level is replaced by compact
// PGM-style segments, each covering its own contiguous range of the sorted data via its own
// dedicated block chain (SegmentStore). insert() lands new keys in a segment's own small
// reserved buffer (kSegmentBufferCapacity); once that fills, the segment gets folded (real items
// + buffer) into one sorted run and re-segmented in place -- more localized than index/pgm's
// whole-level LSM cascade, since only one segment's own data range is touched.
template <typename K, typename V>
class Tree {
public:
    Tree(std::string indexFile, bool truncate = true);

    bool insert(const K& key, const V& value);
    bool find(const K& key, V& value);
    bool remove(const K& key);
    int scan(const K& key, int num, std::vector<V>& results);
    void bulkLoad(std::vector<std::pair<K, V>>& data);
    int height();
    uint64_t footprint();
    FootprintBreakdown footprintBreakdown();
    double utilization();
    void print();

    // Combines both underlying files' stats (navigation structure + segment storage) -- see
    // the `sm`/`nav` member comment below for why they're two separate FileManagers.
    FileManager::IOStats ioStats() const;
    void resetIOStats();

private:
    // Matches upstream PGMIndex's own default, same as index/pgm's kEpsilon -- the reference
    // (fiting_tree's test2.cpp) defaults to the same value too (`--error` flag default 64).
    static constexpr size_t kEpsilon = 64;

    // A cursor into `nav`'s own leaf, captured by the findFloor() call every insert() already
    // does -- lets insertIntoSegment() re-register the current segment's own key via a single
    // page read+write (updateAt) instead of a second full root-to-leaf nav.insert() descent for
    // what is really just a value update. See insertIntoSegment's own comment.
    using NavCursor = typename StxBTree::BTree<K, SegmentPointer>::Cursor;

    // Builds one segment's physical storage (chunked, sized for itemCount + the reserved local-
    // insert buffer) from a Segment<K> descriptor plus the sorted keys/values it covers, and
    // registers `key -> SegmentPointer` for it. Appends a new SegmentStore to `segments` (never
    // reuses/overwrites a live index -- see freeSegment).
    void buildSegmentStore(const Segment<K>& seg, const K* keys, const V* values,
                            std::vector<std::pair<K, SegmentPointer>>& navEntries);

    // Frees a segment's chunks and marks its SegmentStore dead -- called by insert() when a
    // segment gets replaced by re-segmentation.
    void freeSegment(SegmentStore<K, V>& store);

    // Binary-searches a segment's real [0, itemCount) items within [lo, hi) for the first item
    // with key >= `key`. Deliberately real-items-only -- the small (<=kSegmentBufferCapacity)
    // local-insert buffer is searched separately (it's cheap enough to just read in full and
    // linear/binary-search or merge in memory; see readBuffer, find(), scan()).
    int32_t lowerBoundInStore(const SegmentStore<K, V>& store, const K& key, int32_t lo, int32_t hi,
                               bool* exactMatch, V* valueOut);

    void readItems(const SegmentStore<K, V>& store, int64_t start, int64_t count, Item<K, V>* out);
    void writeItems(const SegmentStore<K, V>& store, int64_t start, int64_t count, const Item<K, V>* in);
    // Reads a segment's whole local-insert buffer (region [itemCount, itemCount+bufferCount)) --
    // always small and kept sorted, so callers can binary/linear-search or merge it directly.
    void readBuffer(const SegmentStore<K, V>& store, std::vector<Item<K, V>>& out);

    // find()/scan()-only twins of readItems()/lowerBoundInStore()/readBuffer() above, which go
    // through the buffer pool. Unlike pgm's readItems/lowerBoundInLevel split, lowerBoundInStore()
    // and readBuffer() are shared with insert()'s path -- insertIntoSegment() calls both during
    // re-segmentation -- so separate cached copies are needed (as with ALEX's
    // get_leaf_addr_cached()) to keep the insert path off the cache.
    // readItemsCached() mirrors readItems()'s own chunking loop, calling cachedReadStoreRange()
    // per chunk instead of a raw read()+memcpy (exactly how pgm's readItems/cachedReadIndexRange
    // relate). lowerBoundInStoreCached()/readBufferCached() mirror their originals, calling
    // readItemsCached() instead of readItems() internally.
    void readItemsCached(const SegmentStore<K, V>& store, int64_t start, int64_t count, Item<K, V>* out);
    int32_t lowerBoundInStoreCached(const SegmentStore<K, V>& store, const K& key, int32_t lo, int32_t hi,
                                      bool* exactMatch, V* valueOut);
    void readBufferCached(const SegmentStore<K, V>& store, std::vector<Item<K, V>>& out);

    // Appends up to `want` values with key >= `key` from this one segment to `results` (merging
    // its two separately-sorted runs: real items and the local-insert buffer), returning how
    // many were appended. `useEpsilonWindow` narrows the real-items search around the
    // epsilon-predicted position for `key` (only valid for the segment nav.findFloor actually
    // located `key` in); every subsequent segment visited during a multi-segment scan() must
    // search from its own beginning instead (still correct with plain `key`: every key in a
    // later segment is, by construction, already >= the original scan target).
    int32_t gatherFromSegment(const SegmentStore<K, V>& store, const K& key, bool useEpsilonWindow,
                               int32_t want, std::vector<V>& results);

    // Inserts (key,value) into segIdx's segment: exact-match update in the real items or buffer,
    // sorted positional insert into the buffer if there's room, or a full re-segmentation
    // (merge real items + buffer + the new entry, rebuild via buildSegments, replace this
    // segment's `nav` entry with one or more new ones) once the buffer is full. Returns true
    // (matches every other index's insert() convention here -- update-or-insert is not an
    // error). `segIdx` is looked up fresh from `segments` at each use rather than held as a
    // long-lived reference, since re-segmentation appends new entries to `segments` and a
    // `vector` reallocation would dangle any reference taken before that append. `navCursor` is
    // the cursor Tree::insert()'s own nav.findFloor() call already captured for `segIdx`'s
    // current key -- reused (via nav.updateAt()) if re-segmentation needs to re-register it,
    // instead of a second nav.insert() descent.
    bool insertIntoSegment(int32_t segIdx, const K& key, const V& value, const NavCursor& navCursor);

    Offset getOffset(PageID blockID);
    PageID alloc(size_t size, PageID blockID = static_cast<PageID>(-1));
    void free(Offset offset);
    void read(char* buffer, PageID blockID, int pageIdx, size_t size);
    void write(char* ptr, PageID blockID, int pageIdx, size_t size);
    // Buffer-pool-backed byte-range read used only from readItemsCached() -- see the
    // implementation's comment (fileId=1, majority/minority miss coalescing).
    void cachedReadStoreRange(char* dst, PageID blockID, size_t byteOffset, size_t len);

    // Single-slot page cache for read()/write() -- same fix, same rationale, as index/pgm's (see
    // index/pgm/tree.h's cacheValid comment): a segment's real-items epsilon-window search and
    // buffer read routinely re-request the same already-in-hand page (e.g. a small segment's
    // items and buffer can share one page).
    // read() serves an exact (blockID, pageIdx, size) match from the cache with no sm.read()
    // call (so no ioStats().readOps increment either, matching upstream's own counting
    // convention of only incrementing on an actual miss); write() unconditionally invalidates it.
    bool cacheValid = false;
    PageID cacheBlockID = 0;
    int cachePageIdx = 0;
    size_t cacheSize = 0;
    std::vector<char> cacheData;

    // Reuses index/stx_btree's machinery (its findFloor() and Cursor) as the key -> segment
    // navigator. Given its own file (indexFile + ".nav",
    // see tree.cpp's constructor) rather than sharing `indexFile` with the segment-storage
    // FileManager below -- two independent FileManager/Allocator instances writing to the same
    // file would silently race over the same offsets and corrupt each other's data.
    // ioStats()/footprint() combine both files'
    // contributions. remove() is intentionally never called on this member -- see
    // insertIntoSegment's own comment for why re-segmentation only ever needs upserts.
    StxBTree::BTree<K, SegmentPointer> nav;

    std::vector<SegmentStore<K, V>> segments; // SegmentPointer::blockID indexes into this
    FileManager sm;    // segment data storage (separate from nav's own FileManager)
    PageTable pageTable;
};

} // namespace FITingTree
