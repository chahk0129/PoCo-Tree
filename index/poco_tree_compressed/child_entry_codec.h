#pragma once

#include "index/poco_tree_compressed/common.h"
#include "compression/compression_codec.h"
#include <algorithm>
#include <cstring>

namespace PocoTreeCompressed {

// Compresses one page's worth of ChildEntry<K> records for internal/root nodes. blockID and
// childPages are never compressed -- they're written straight into the page's own raw arrays,
// exactly like LeafNode's raw V[] array. Only the concatenated fence-key sequence is compressed,
// via the same per-K codec LeafNode uses (concatenation is valid because
// each entry's own keys are sorted, and entries are ordered so one entry's keys all precede the
// next's, so the whole page's flattened keys form one globally sorted sequence).
//
// The on-page array stores, per entry, the END OFFSET of that entry's own keys within the page's
// flattened key stream (keyEndOffsets[i] = total flat keys through entry i) -- not each entry's
// own raw childPages count. Entry i's key run is then flatKeys[start(i), keyEndOffsets[i]) where
// start(i) is keyEndOffsets[i-1] (0 for i=0). This lets a page-level binary search over entries
// index straight into the flat key array -- entry i's max key is flatKeys[keyEndOffsets[i]-1] --
// with no prefix-sum precompute needed at lookup time. ChildEntry<K>::childPages itself is
// untouched everywhere else; these end offsets are purely this page layout's own on-disk
// encoding, produced/consumed only at the encode/decode boundary below.
// Output iterator for ChildEntryPageCodec::decode: consumes a page's whole flattened key stream in
// the same left-to-right order it was produced (KeyCodec::decodeTo delivers values via
// `*out++ = value`, exactly the order flatKeys used to hold them), scattering each value directly
// into the correct entry's keys[] slot instead of a separate flat buffer. Caches the current
// entry's end-offset and keys[] pointer instead of re-deriving them from keyEndOffsets[]/entries[]
// on every single key -- an earlier version did a `while (flatIdx >= keyEndOffsets[entryIdx])
// ++entryIdx` boundary check (a fresh memory load) on every key; caching the comparison target
// (`currentEnd`) and destination (`currentKeys`) in local members instead turns the common case
// into one cheap branch against an already-loaded value. Measured (decode microbenchmark, three
// key distributions, repeated runs): the uncached version
// was actually SLOWER than the original two-pass (decode-then-memcpy-per-entry) design it replaced
// for non-RLE-friendly data -- eliminating the memcpy pass doesn't pay for itself if the
// replacement write costs more per key than it saved per entry. This cached version is the one
// that actually wins across all three distributions (parity on RANDOM, ~1.1-1.4x on
// SEQUENTIAL/TIMESTAMP), including against a literal "batch into a small per-entry buffer, one
// memcpy per entry" design that was also tried and lost to this one (still pays memcpy's per-call
// overhead, and double-writes each key). Standard ostream_iterator/back_insert_iterator idiom:
// operator*/operator++ are trivial pass-throughs, operator= does the real write-and-advance.
template <typename K>
struct EntryKeyScatterIterator {
    ChildEntry<K>* entries;
    const int* keyEndOffsets; // cumulative flat-key count per entry
    int flatIdx = 0;
    int entryIdx = -1;
    int currentEnd = 0;
    K* currentKeys = nullptr;
    int withinIdx = 0;

    EntryKeyScatterIterator& operator*() { return *this; }
    EntryKeyScatterIterator& operator++() { return *this; }
    EntryKeyScatterIterator& operator++(int) { return *this; }
    EntryKeyScatterIterator& operator=(uint64_t v) {
        if (flatIdx >= currentEnd) {
            ++entryIdx;
            currentEnd = keyEndOffsets[entryIdx];
            currentKeys = entries[entryIdx].keys;
            withinIdx = 0;
        }
        currentKeys[withinIdx++] = static_cast<K>(v);
        ++flatIdx;
        return *this;
    }
};

// Random-access view for ChildEntryPageCodec::encode: lets KeyCodec::encodeFrom read each source
// key straight out of the entry that owns it, instead of requiring them pre-gathered into one
// contiguous array first. Unlike EntryKeyScatterIterator's writes (strictly forward, one call per
// position), the encode algorithm re-reads: detecting a run peeks ahead through several positions
// without consuming them, then a second pass re-reads the same range to actually advance state --
// so accesses are NOT simply monotonic, and a plain "advance on miss" cursor isn't enough. This
// view caches a [cachedStart,cachedEnd) window and tries the IMMEDIATELY NEXT entry first (O(1))
// before falling back to a binary search over keyEndOffsets -- the next-entry check alone covers
// the overwhelmingly common case (no run detected, so encode just reads forward by one entry at a
// time), and binary search only fires on a genuine jump (a real rewind, or skipping several
// entries). Measured (encode microbenchmark): a version with ONLY the binary-search
// fallback (no next-entry fast path) was 2-5x SLOWER than the original memcpy-gather approach --
// with small entries (e.g. childPages=2), an entry-boundary crossing happens on nearly every other
// read, so a full O(log count) search per crossing dominates. Adding the O(1) next-entry check
// before it fixed that: stable wins across all three key distributions in testing (parity on
// SEQUENTIAL, ~1.1-1.25x on RANDOM/TIMESTAMP).
template <typename K>
struct EntryKeyGatherView {
    const ChildEntry<K>* entries;
    const int* keyEndOffsets; // cumulative flat-key count per entry
    int count;
    mutable int cachedEntryIdx = -1;
    mutable int cachedStart = 0, cachedEnd = 0;
    mutable const K* cachedKeys = nullptr;

    uint64_t operator[](size_t idx) const {
        const int i = static_cast<int>(idx);
        if (i >= cachedStart && i < cachedEnd)
            return static_cast<uint64_t>(cachedKeys[i - cachedStart]);
        const int nextIdx = cachedEntryIdx + 1;
        if (nextIdx < count && i >= cachedEnd && i < keyEndOffsets[nextIdx]) {
            cachedEntryIdx = nextIdx;
            cachedStart = cachedEnd;
            cachedEnd = keyEndOffsets[nextIdx];
            cachedKeys = entries[nextIdx].keys;
            return static_cast<uint64_t>(cachedKeys[i - cachedStart]);
        }
        const int entryIdx = static_cast<int>(std::upper_bound(keyEndOffsets, keyEndOffsets + count, i) - keyEndOffsets);
        cachedEntryIdx = entryIdx;
        cachedStart = (entryIdx == 0) ? 0 : keyEndOffsets[entryIdx - 1];
        cachedEnd = keyEndOffsets[entryIdx];
        cachedKeys = entries[entryIdx].keys;
        return static_cast<uint64_t>(cachedKeys[i - cachedStart]);
    }
};

template <typename K, typename KeyCodec = CompressionType>
struct ChildEntryPageCodec {
    // Writes count entries' blockID/key-end-offsets straight into the caller's raw page pointers,
    // and compresses their concatenated keys into compressedKeys, reading each key straight out of
    // its owning entry via EntryKeyGatherView above -- no flat buffer to gather into first, and no
    // separate pass copying keys out of their entries before the codec ever sees them. keyCountOut
    // receives the total flat key count, meant to be stored as page metadata so decode() never has
    // to re-derive it. Returns 0 on success, -1 on failure.
    static int encode(const ChildEntry<K>* entries, int count,
                       PageID* blockIDsOut, int* keyEndOffsetsOut,
                       std::vector<std::byte>& compressedKeys,
                       uint32_t& keyCountOut) {
        size_t pos = 0;
        for (int i = 0; i < count; ++i) {
            blockIDsOut[i] = entries[i].blockID;
            pos += static_cast<size_t>(entries[i].childPages);
            keyEndOffsetsOut[i] = static_cast<int>(pos);
        }
        keyCountOut = static_cast<uint32_t>(pos);
        EntryKeyGatherView<K> gatherIn{entries, keyEndOffsetsOut, count};
        return KeyCodec::encodeFrom(gatherIn, pos, compressedKeys);
    }

    // Reconstructs count ChildEntry<K> records directly into the caller-provided contiguous `out`
    // range from a page's raw blockID[]/key-end-offsets[] arrays plus its compressed key blob.
    // `keyCount` is the page's stored total flat key count (page metadata -- see encode's
    // keyCountOut), so decode never has to re-sum anything just to learn it. Decodes straight into
    // each entry's own keys[] slot via KeyCodec::decodeTo + EntryKeyScatterIterator below -- no
    // intermediate flat-key vector, and no second memcpy pass splitting it back out per entry (the
    // two-pass shape this replaced: KeyCodec::decode into a flat scratch buffer, then one memcpy per
    // entry copying back out of it -- moving the same key bytes twice for no reason, since the
    // scatter destination is known up front from keyEndOffsets). Returns 0 on success, -1 on
    // failure (on failure, entries at/after the one being decoded when the underlying codec failed
    // may hold partially-written data -- every caller already treats a decode failure as fatal,
    // corrupted-persisted-state territory and asserts immediately, so this isn't a new risk, just no
    // longer masked by an intermediate buffer that happened to also get cleared on failure).
    static int decode(const PageID* blockIDs, const int* keyEndOffsets, int count,
                       const std::byte* compressedKeyData, size_t compressedSize, uint32_t keyCount,
                       ChildEntry<K>* out) {
        int prevEnd = 0;
        for (int i = 0; i < count; ++i) {
            out[i].blockID = blockIDs[i];
            out[i].childPages = keyEndOffsets[i] - prevEnd;
            prevEnd = keyEndOffsets[i];
        }
        EntryKeyScatterIterator<K> scatterOut{out, keyEndOffsets};
        return KeyCodec::decodeTo(compressedKeyData, compressedSize, keyCount, scatterOut);
    }
};

} // namespace PocoTreeCompressed
