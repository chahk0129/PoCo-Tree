#pragma once

#include "compression/compression.h"
#include <vector>
#include <cstdint>
#include <cstring>
#include <type_traits>

namespace Compression {

// Compression codec interface for key compression in B+ tree nodes
// All codecs assume keys are sorted in ascending order

// ---- Base Codec Traits ----
// Template specializations for different compression algorithms

template <typename K>
struct CompressionCodec {
    // Encode an array of sorted keys
    // Returns 0 on success, -1 on error
    static int encode(const K* keys, std::size_t n, std::vector<std::byte>& out);
    
    // Decode a byte stream into an array of keys
    // Returns 0 on success, -1 on error
    static int decode(const std::byte* data, std::size_t size, 
                      std::size_t n, std::vector<K>& out);
};

// ---- Delta Codec ----
// Simple delta encoding: d[i] = x[i] - x[i-1], with d[0] = x[0]
// Best for general use cases
template <typename K>
struct DeltaCodec {
    // No O(1) element access / structural edits -- see FrameOfReferenceCodec.
    static constexpr bool kRandomAccess = false;

    static int encode(const K* keys, std::size_t n, std::vector<std::byte>& out) {
        static_assert(std::is_integral_v<K>, "DeltaCodec requires integral types");
        if (n == 0) {
            out.clear();
            return 0;
        }
        
        // Convert to uint64_t for compression
        std::vector<uint64_t> converted(n);
        for (std::size_t i = 0; i < n; ++i) {
            converted[i] = static_cast<uint64_t>(keys[i]);
        }
        
        return delta_u64_encode(converted.data(), n, out);
    }
    
    static int decode(const std::byte* data, std::size_t size, 
                      std::size_t n, std::vector<K>& out) {
        static_assert(std::is_integral_v<K>, "DeltaCodec requires integral types");
        if (n == 0) {
            out.clear();
            return 0;
        }
        
        std::vector<uint64_t> decoded;
        int result = delta_u64_decode(data, size, n, decoded);
        // On failure, clear `out` rather than leaving it holding whatever it had from its
        // previous, unrelated use (these are pooled/reused scratch vectors) -- a caller that
        // doesn't check `result` gets an obviously-empty result instead of plausible-looking
        // stale data from a different decode.
        if (result != 0) { out.clear(); return result; }

        out.clear();
        out.reserve(n);
        for (std::size_t i = 0; i < n; ++i) {
            out.push_back(static_cast<K>(decoded[i]));
        }
        return 0;
    }
};

// ---- Delta-of-Delta Codec ----
// Better compression for monotonic sequences with varying deltas
template <typename K>
struct DeltaOfDeltaCodec {
    // No O(1) element access / structural edits -- see FrameOfReferenceCodec.
    static constexpr bool kRandomAccess = false;

    static int encode(const K* keys, std::size_t n, std::vector<std::byte>& out) {
        static_assert(std::is_integral_v<K>, "DeltaOfDeltaCodec requires integral types");
        if (n == 0) {
            out.clear();
            return 0;
        }
        
        std::vector<uint64_t> converted(n);
        for (std::size_t i = 0; i < n; ++i) {
            converted[i] = static_cast<uint64_t>(keys[i]);
        }
        
        return delta_of_delta_u64_encode(converted.data(), n, out);
    }
    
    static int decode(const std::byte* data, std::size_t size, 
                      std::size_t n, std::vector<K>& out) {
        static_assert(std::is_integral_v<K>, "DeltaOfDeltaCodec requires integral types");
        if (n == 0) {
            out.clear();
            return 0;
        }
        
        std::vector<uint64_t> decoded;
        int result = delta_of_delta_u64_decode(data, size, n, decoded);
        // See DeltaCodec::decode's identical comment on why `out` is cleared on failure too.
        if (result != 0) { out.clear(); return result; }

        out.clear();
        out.reserve(n);
        for (std::size_t i = 0; i < n; ++i) {
            out.push_back(static_cast<K>(decoded[i]));
        }
        return 0;
    }
};

// ---- Delta-of-Delta with RLE Codec ----
// Best compression for sequences with long runs of repeated deltas
template <typename K>
struct DeltaOfDeltaRLECodec {
    // No O(1) element access / structural edits -- see FrameOfReferenceCodec.
    static constexpr bool kRandomAccess = false;

    static int encode(const K* keys, std::size_t n, std::vector<std::byte>& out) {
        static_assert(std::is_integral_v<K>, "DeltaOfDeltaRLECodec requires integral types");
        if (n == 0) {
            out.clear();
            return 0;
        }
        // Casting view: reads each K value straight as a uint64_t for the algorithm -- no separate
        // uint64_t scratch vector to copy-convert into first (the two-pass shape this replaced;
        // see decode's identical CastingOutIt above).
        struct CastingView {
            const K* p;
            uint64_t operator[](std::size_t i) const { return static_cast<uint64_t>(p[i]); }
        };
        return encodeFrom(CastingView{keys}, n, out);
    }

    // Encodes straight from an arbitrary view instead of a contiguous const K* array -- for a
    // caller whose source values aren't contiguous at all (e.g. ChildEntryPageCodec::encode,
    // gathering several ChildEntry<K>::keys[] arrays into one flattened stream without first
    // copying them into a real contiguous buffer). `DataView` must support `data[i] -> uint64_t`
    // for arbitrary (not just monotonically increasing) `i` -- see delta_of_delta_rle_u64_encode_
    // from's own comment for why the algorithm's peek-then-rewind read pattern requires real
    // random-access re-readability, not just a forward-only iterator.
    template <typename DataView>
    static int encodeFrom(DataView data, std::size_t n, std::vector<std::byte>& out) {
        static_assert(std::is_integral_v<K>, "DeltaOfDeltaRLECodec requires integral types");
        if (n == 0) {
            out.clear();
            return 0;
        }
        return delta_of_delta_rle_u64_encode_from(data, n, out);
    }

    static int decode(const std::byte* data, std::size_t size,
                      std::size_t n, std::vector<K>& out) {
        static_assert(std::is_integral_v<K>, "DeltaOfDeltaRLECodec requires integral types");
        if (n == 0) {
            out.clear();
            return 0;
        }

        out.clear();
        out.resize(n);
        // Casting output iterator: writes each decoded uint64_t straight into `out[i]` as a K, so
        // there's no separate uint64_t scratch vector to decode into and then copy-convert out of
        // (the two-pass shape this replaced -- see decodeTo's own comment for the general case,
        // where the caller wants the values delivered somewhere other than a flat K vector at all).
        struct CastingOutIt {
            K* p;
            CastingOutIt& operator*() { return *this; }
            CastingOutIt& operator++() { return *this; }
            CastingOutIt& operator++(int) { return *this; }
            CastingOutIt& operator=(uint64_t v) { *p++ = static_cast<K>(v); return *this; }
        };
        int result = delta_of_delta_rle_u64_decode_to(data, size, n, CastingOutIt{out.data()});
        // See DeltaCodec::decode's identical comment on why `out` is cleared on failure too.
        if (result != 0) { out.clear(); return result; }
        return 0;
    }

    // Decodes straight into an arbitrary output iterator instead of a std::vector<K> -- for a
    // caller that wants the decoded values delivered somewhere other than one flat K array (e.g.
    // ChildEntryPageCodec::decode, scattering a page's whole flattened key stream directly into
    // several ChildEntry<K>::keys[] slots without ever materializing a flat intermediate). `OutIt`
    // must accept `*out++ = value` with `value` a uint64_t (the codec's own internal representation
    // regardless of K); cast to K, if needed, happens inside the iterator's own operator=, same as
    // CastingOutIt above.
    template <typename OutIt>
    static int decodeTo(const std::byte* data, std::size_t size, std::size_t n, OutIt out) {
        static_assert(std::is_integral_v<K>, "DeltaOfDeltaRLECodec requires integral types");
        if (n == 0) return 0;
        return delta_of_delta_rle_u64_decode_to(data, size, n, out);
    }

    // Locate the lower-bound position of `key` without decoding the page: resolves each
    // constant-delta run with one division instead of an element-by-element walk. See
    // delta_of_delta_rle_u64_seek's comment for why this is only a win for lookups, not inserts.
    static SeekResult seek(const std::byte* data, std::size_t size, std::size_t n, K key) {
        static_assert(std::is_integral_v<K>, "DeltaOfDeltaRLECodec requires integral types");
        if (n == 0) return {0, false};
        return delta_of_delta_rle_u64_seek(data, size, n, static_cast<uint64_t>(key));
    }

    // First/last key on a page without decoding it -- see delta_of_delta_rle_u64_last's comment.
    // Caller must not call these with n == 0 (matches decode()'s own precondition: an empty page
    // has no first/last key).
    static K first(const std::byte* data, std::size_t size) {
        static_assert(std::is_integral_v<K>, "DeltaOfDeltaRLECodec requires integral types");
        return static_cast<K>(delta_of_delta_rle_u64_first(data, size));
    }
    static K last(const std::byte* data, std::size_t size, std::size_t n) {
        static_assert(std::is_integral_v<K>, "DeltaOfDeltaRLECodec requires integral types");
        return static_cast<K>(delta_of_delta_rle_u64_last(data, size, n));
    }

    // Decodes only elements [skipCount, n) into `out` (sized n - skipCount) -- see
    // delta_of_delta_rle_u64_decode_from's comment. Paired with IncrementalEncoder::resumeFrom to
    // splice a run at an arbitrary [start, end) without ever materializing the whole page: resume
    // the prefix's encoder state up to `start`, decodeFrom(end) for just the untouched suffix
    // values, then append the new run followed by the suffix.
    static int decodeFrom(const std::byte* data, std::size_t size, std::size_t n, std::size_t skipCount, std::vector<K>& out) {
        static_assert(std::is_integral_v<K>, "DeltaOfDeltaRLECodec requires integral types");
        std::vector<uint64_t> decoded;
        int result = delta_of_delta_rle_u64_decode_from(data, size, n, skipCount, decoded);
        // See DeltaCodec::decode's identical comment on why `out` is cleared on failure too.
        if (result != 0) { out.clear(); return result; }

        out.clear();
        out.reserve(decoded.size());
        for (auto v : decoded)
            out.push_back(static_cast<K>(v));
        return 0;
    }

    // Thin K-typed wrapper around IncrementalRLEEncoder -- see its comment in compression.h. `out`
    // is caller-owned, reusable scratch (pass a Buffer<K>'s getCompressedKeys()), not allocated by
    // this wrapper -- avoids a fresh vector allocation on every construction (once per insert).
    class IncrementalEncoder {
    public:
        explicit IncrementalEncoder(std::vector<std::byte>& out) : enc(out) {}
        void reset() { enc.reset(); }
        void append(K value) {
            static_assert(std::is_integral_v<K>, "DeltaOfDeltaRLECodec requires integral types");
            enc.append(static_cast<uint64_t>(value));
        }
        void undoLast() { enc.undoLast(); }
        void resumeFrom(const std::byte* data, std::size_t size, std::size_t existingCount) {
            enc.resumeFrom(data, size, existingCount);
        }
        SeekResult seekOrResume(const std::byte* data, std::size_t size, std::size_t existingCount, K key) {
            static_assert(std::is_integral_v<K>, "DeltaOfDeltaRLECodec requires integral types");
            return enc.seekOrResume(data, size, existingCount, static_cast<uint64_t>(key));
        }
        std::size_t count() const { return enc.count(); }
        std::size_t byteSize() const { return enc.byteSize(); }
        const std::vector<std::byte>& bytes() const { return enc.bytes(); }
    private:
        IncrementalRLEEncoder enc;
    };
};


// ---- Delta + Bit-Packing Codec ----
// Bit-packed deltas between neighbouring keys (see delta_bitpack.h). Same interface as
// DeltaOfDeltaRLECodec, so it drops into every compressed tree via CompressionType unchanged.
template <typename K>
struct DeltaBitPackCodec {
    // No O(1) element access / structural edits -- see FrameOfReferenceCodec.
    static constexpr bool kRandomAccess = false;

    static int encode(const K* keys, std::size_t n, std::vector<std::byte>& out) {
        static_assert(std::is_integral_v<K>, "DeltaBitPackCodec requires integral types");
        struct CastingView {
            const K* p;
            uint64_t operator[](std::size_t i) const { return static_cast<uint64_t>(p[i]); }
        };
        return dbp_u64_encode_from(CastingView{keys}, n, out);
    }

    template <typename DataView>
    static int encodeFrom(DataView data, std::size_t n, std::vector<std::byte>& out) {
        static_assert(std::is_integral_v<K>, "DeltaBitPackCodec requires integral types");
        return dbp_u64_encode_from(data, n, out);
    }

    static int decode(const std::byte* data, std::size_t size, std::size_t n, std::vector<K>& out) {
        static_assert(std::is_integral_v<K>, "DeltaBitPackCodec requires integral types");
        out.clear();
        if (n == 0)
            return 0;
        out.resize(n);
        struct CastingOutIt {
            K* p;
            CastingOutIt& operator*() { return *this; }
            CastingOutIt& operator++() { return *this; }
            CastingOutIt& operator++(int) { return *this; }
            CastingOutIt& operator=(uint64_t v) { *p++ = static_cast<K>(v); return *this; }
        };
        int result = dbp_u64_decode_to(data, size, n, CastingOutIt{out.data()});
        if (result != 0) { out.clear(); return result; }
        return 0;
    }

    template <typename OutIt>
    static int decodeTo(const std::byte* data, std::size_t size, std::size_t n, OutIt out) {
        static_assert(std::is_integral_v<K>, "DeltaBitPackCodec requires integral types");
        return dbp_u64_decode_to(data, size, n, out);
    }

    static int decodeFrom(const std::byte* data, std::size_t size, std::size_t n, std::size_t skipCount, std::vector<K>& out) {
        static_assert(std::is_integral_v<K>, "DeltaBitPackCodec requires integral types");
        if constexpr (std::is_same_v<K, uint64_t>) {
            return dbp_u64_decode_from(data, size, n, skipCount, out);
        } else {
            std::vector<uint64_t> decoded;
            int result = dbp_u64_decode_from(data, size, n, skipCount, decoded);
            if (result != 0) { out.clear(); return result; }
            out.assign(decoded.begin(), decoded.end());
            return 0;
        }
    }

    static SeekResult seek(const std::byte* data, std::size_t size, std::size_t n, K key) {
        static_assert(std::is_integral_v<K>, "DeltaBitPackCodec requires integral types");
        return dbp_u64_seek(data, size, n, static_cast<uint64_t>(key));
    }

    static K first(const std::byte* data, std::size_t size) {
        return static_cast<K>(dbp_u64_first(data, size));
    }
    static K last(const std::byte* data, std::size_t size, std::size_t n) {
        return static_cast<K>(dbp_u64_last(data, size, n));
    }

    // Thin K-typed wrapper around IncrementalDBPEncoder -- same shape as
    // DeltaOfDeltaRLECodec::IncrementalEncoder (caller-owned `out` scratch).
    class IncrementalEncoder {
    public:
        explicit IncrementalEncoder(std::vector<std::byte>& out) : enc(out) {}
        void reset() { enc.reset(); }
        void append(K value) { enc.append(static_cast<uint64_t>(value)); }
        void undoLast() { enc.undoLast(); }
        void resumeFrom(const std::byte* data, std::size_t size, std::size_t existingCount) {
            enc.resumeFrom(data, size, existingCount);
        }
        SeekResult seekOrResume(const std::byte* data, std::size_t size, std::size_t existingCount, K key) {
            return enc.seekOrResume(data, size, existingCount, static_cast<uint64_t>(key));
        }
        std::size_t count() const { return enc.count(); }
        std::size_t byteSize() const { return enc.byteSize(); }
        const std::vector<std::byte>& bytes() const { return enc.bytes(); }
    private:
        IncrementalDBPEncoder enc;
    };
};


// ---- Frame-of-Reference Codec ----
// Bit-packed offsets from the page's first key (see frame_of_reference.h). Same interface as
// DeltaOfDeltaRLECodec, so it drops into every compressed tree via CompressionType unchanged, plus
// the kRandomAccess extension below: every key is independently addressable (base + slot), so
// callers can read one key, size an edit, and splice/slice/concat pages without decoding them.
template <typename K>
struct FrameOfReferenceCodec {
#if defined(FOR_DISABLE_NATIVE_OPS)
    // Ablation build (compile with -DFOR_DISABLE_NATIVE_OPS): the codec alone, with the trees on their
    // generic (decode/re-encode, resume/append) paths -- isolates what the kRandomAccess call-site
    // specializations add on top of the encoding itself.
    static constexpr bool kRandomAccess = false;
#else
    static constexpr bool kRandomAccess = true;
#endif

    static int encode(const K* keys, std::size_t n, std::vector<std::byte>& out) {
        static_assert(std::is_integral_v<K>, "FrameOfReferenceCodec requires integral types");
        struct CastingView {
            const K* p;
            uint64_t operator[](std::size_t i) const { return static_cast<uint64_t>(p[i]); }
        };
        return encodeFrom(CastingView{keys}, n, out);
    }

    template <typename DataView>
    static int encodeFrom(DataView data, std::size_t n, std::vector<std::byte>& out) {
        static_assert(std::is_integral_v<K>, "FrameOfReferenceCodec requires integral types");
        return for_u64_encode_from(data, n, out);
    }

    static int decode(const std::byte* data, std::size_t size, std::size_t n, std::vector<K>& out) {
        static_assert(std::is_integral_v<K>, "FrameOfReferenceCodec requires integral types");
        out.clear();
        if (n == 0)
            return 0;
        out.resize(n);
        struct CastingOutIt {
            K* p;
            CastingOutIt& operator*() { return *this; }
            CastingOutIt& operator++() { return *this; }
            CastingOutIt& operator++(int) { return *this; }
            CastingOutIt& operator=(uint64_t v) { *p++ = static_cast<K>(v); return *this; }
        };
        // See DeltaCodec::decode's comment on why `out` is cleared on failure too.
        if (for_u64_decode_to(data, size, n, CastingOutIt{out.data()}) != 0) { out.clear(); return -1; }
        return 0;
    }

    template <typename OutIt>
    static int decodeTo(const std::byte* data, std::size_t size, std::size_t n, OutIt out) {
        static_assert(std::is_integral_v<K>, "FrameOfReferenceCodec requires integral types");
        return for_u64_decode_to(data, size, n, out);
    }

    static int decodeFrom(const std::byte* data, std::size_t size, std::size_t n, std::size_t skipCount, std::vector<K>& out) {
        static_assert(std::is_integral_v<K>, "FrameOfReferenceCodec requires integral types");
        out.clear();
        if (skipCount >= n)
            return 0;
        if (for_check(data, size, n) != 0)
            return -1;
        out.resize(n - skipCount);
        for (std::size_t i = skipCount; i < n; ++i)
            out[i - skipCount] = static_cast<K>(for_u64_at(data, size, i));
        return 0;
    }

    // Lower bound among [lo, n). The key < first comparison is done in K's own order before the
    // unsigned offset arithmetic, so it's also correct for signed K (where a key below the page
    // minimum would otherwise wrap to a huge unsigned offset).
    static SeekResult seekFrom(const std::byte* data, std::size_t size, std::size_t n, K key, std::size_t lo) {
        static_assert(std::is_integral_v<K>, "FrameOfReferenceCodec requires integral types");
        if (n == 0)
            return {0, false};
        if (lo >= n)
            return {n, false};
        if (for_check(data, size, n) != 0)
            return {n, false};
        const K base = first(data, size);
        if (key <= base)
            return {lo, at(data, size, n, lo) == key};
        return for_u64_seek_offset(data, size, n, static_cast<uint64_t>(key) - static_cast<uint64_t>(base), lo);
    }

    static SeekResult seek(const std::byte* data, std::size_t size, std::size_t n, K key) {
        return seekFrom(data, size, n, key, 0);
    }

    static K first(const std::byte* data, std::size_t size) {
        return static_cast<K>(for_u64_first(data, size));
    }
    static K last(const std::byte* data, std::size_t size, std::size_t n) {
        return static_cast<K>(for_u64_last(data, size, n));
    }

    // ---- kRandomAccess extension ----

    // Element i in O(1). Precondition: i < n.
    static K at(const std::byte* data, std::size_t size, std::size_t n, std::size_t i) {
        (void)n;
        return static_cast<K>(for_u64_at(data, size, i));
    }

    // Exact encoded size of any sorted run of n keys from `firstKey` to `lastKey`, in O(1).
    static std::size_t sizeFor(K firstKey, K lastKey, std::size_t n) {
        return for_size_for(static_cast<uint64_t>(firstKey), static_cast<uint64_t>(lastKey), n);
    }

    // Exact encoded size of x[0..start) ++ vals[0..m) ++ x[end..n), in O(1).
    static std::size_t spliceSize(const std::byte* data, std::size_t size, std::size_t n,
                                  std::size_t start, std::size_t end, const K* vals, std::size_t m) {
        const U64Vals v(vals, m);
        return for_u64_splice_size(data, size, n, start, end, v.ptr, m);
    }

    // Encodes x[0..start) ++ vals[0..m) ++ x[end..n) into `out` without decoding the untouched
    // keys -- see for_u64_splice. `out` must not alias `data`.
    static int splice(const std::byte* data, std::size_t size, std::size_t n,
                      std::size_t start, std::size_t end, const K* vals, std::size_t m,
                      std::vector<std::byte>& out) {
        const U64Vals v(vals, m);
        return for_u64_splice(data, size, n, start, end, v.ptr, m, out);
    }

    // Inserts `key` at index pos in place, the stream moving `shift` bytes up in the same buffer
    // -- see for_u64_insert_shifted. Returns the new size, or 0 (data untouched) when base or
    // width would change, in which case the caller falls back to splice().
    static std::size_t insertShifted(std::byte* data, std::size_t size, std::size_t n, std::size_t pos,
                                     K key, std::size_t shift, std::size_t capacity) {
        return for_u64_insert_shifted(data, size, n, pos, static_cast<uint64_t>(key), shift, capacity);
    }

    // Encodes x[from..to) into `out` (`out` must not alias `data`).
    static int slice(const std::byte* data, std::size_t size, std::size_t n,
                     std::size_t from, std::size_t to, std::vector<std::byte>& out) {
        return for_u64_slice(data, size, n, from, to, out);
    }

    // Encodes a ++ b into `out` (every b key must exceed every a key).
    static int concat(const std::byte* a, std::size_t aSize, std::size_t na,
                      const std::byte* b, std::size_t bSize, std::size_t nb,
                      std::vector<std::byte>& out) {
        return for_u64_concat(a, aSize, na, b, bSize, nb, out);
    }

    // Thin K-typed wrapper around IncrementalFOREncoder -- same shape as
    // DeltaOfDeltaRLECodec::IncrementalEncoder (caller-owned `out` scratch).
    class IncrementalEncoder {
    public:
        explicit IncrementalEncoder(std::vector<std::byte>& out) : enc(out) {}
        void reset() { enc.reset(); }
        void append(K value) { enc.append(static_cast<uint64_t>(value)); }
        void undoLast() { enc.undoLast(); }
        void resumeFrom(const std::byte* data, std::size_t size, std::size_t existingCount) {
            enc.resumeFrom(data, size, existingCount);
        }
        SeekResult seekOrResume(const std::byte* data, std::size_t size, std::size_t existingCount, K key) {
            const SeekResult r = seek(data, size, existingCount, key);
            if (!r.found && r.index == existingCount)
                enc.resumeFrom(data, size, existingCount);
            return r;
        }
        std::size_t count() const { return enc.count(); }
        std::size_t byteSize() const { return enc.byteSize(); }
        const std::vector<std::byte>& bytes() const { return enc.bytes(); }
    private:
        IncrementalFOREncoder enc;
    };

private:
    // vals as uint64_t: a no-op reinterpretation when K already is a 64-bit integer (the only
    // instantiated case, Key = uint64_t); otherwise a small widened copy (callers pass at most a
    // couple of ChildEntry runs, <= 2 * kMaxPages keys).
    struct U64Vals {
        const uint64_t* ptr;
        std::vector<uint64_t> copy;
        U64Vals(const K* vals, std::size_t m) {
            if constexpr (sizeof(K) == sizeof(uint64_t)) {
                (void)m;
                ptr = reinterpret_cast<const uint64_t*>(vals);
            } else {
                copy.assign(vals, vals + m);
                ptr = copy.data();
            }
        }
    };
};

template struct DeltaCodec<Key>;
template struct DeltaOfDeltaCodec<Key>;
template struct DeltaOfDeltaRLECodec<Key>;
template struct DeltaBitPackCodec<Key>;
template struct FrameOfReferenceCodec<Key>;

} // namespace Compression
