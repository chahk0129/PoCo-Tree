#pragma once

#include "compression/primitives.h"

// ---- RLE on top of delta-of-delta ----
// Typical in time series: long runs of 0 second-deltas.
// Byte stream layout:
//   varint_u64(x0)
//   zigzag(d1)
//   then a sequence of tokens until n values reconstructed:
//     token = 0x00: run of zero-dd values, followed by varint_u64(runLen)
//     token = 0x01: a non-zero dd value, followed by zigzag_i64(dd)
//
// runLen counts how many consecutive dd==0 appear.

namespace Compression {

// View-based encode core: reads each source value via `data[idx]` (DataView must support
// `operator[](std::size_t) -> uint64_t`) instead of requiring a real contiguous `const uint64_t*`.
// delta_of_delta_rle_u64_encode (below) is now a thin wrapper over this for a plain pointer. Unlike
// decode_to's writes (always exactly one write per output position, strictly forward), this
// algorithm's READS are NOT simple forward-only: detecting a run's extent peeks ahead through
// data[i+1..i+run) WITHOUT consuming them, then a second pass re-reads data[i..i+run) again to
// actually advance prev/prevDelta -- every position in a run is read exactly twice, not once. A
// DataView that wants to serve scattered, non-contiguous source records efficiently (see
// ChildEntryPageCodec::encode, gathering per-entry keys[] arrays without first copying them into
// one contiguous buffer) needs its own caching that tolerates this peek-then-rewind pattern, not
// just a monotonically-advancing cursor -- a plain forward-only iterator wrapper would not be
// sufficient here the way it was for decode_to's OutIt.
template <typename DataView>
int delta_of_delta_rle_u64_encode_from(DataView data, std::size_t n, std::vector<std::byte>& out) {
    if (n == 0) {
        out.clear();
        return 0;
    }
    out.clear();
    out.reserve(n * 2);

    varint_u64_encode(static_cast<uint64_t>(data[0]), out);
    if (n == 1)
        return 0;

    int64_t d1 = static_cast<int64_t>(static_cast<uint64_t>(data[1]) - static_cast<uint64_t>(data[0]));
    zigzag_i64_encode(d1, out);
    if (n == 2)
        return 0;

    int64_t prevDelta = d1;
    uint64_t prev = static_cast<uint64_t>(data[1]);

    std::size_t i = 2;
    while (i < n) {
        uint64_t cur = static_cast<uint64_t>(data[i]);
        int64_t delta = static_cast<int64_t>(cur - prev);
        int64_t dd = delta - prevDelta;

        if (dd == 0) {
            uint64_t run = 1;
            int64_t pd = delta;
            uint64_t pv = cur;
            for (std::size_t j = i + 1; j < n; ++j) {
                uint64_t c2 = static_cast<uint64_t>(data[j]);
                int64_t d2 = static_cast<int64_t>(c2 - pv);
                int64_t dd2 = d2 - pd;
                if (dd2 != 0)
                    break;
                ++run;
                pd = d2;
                pv = c2;
            }

            out.push_back(static_cast<std::byte>(0x00));
            varint_u64_encode(run, out);

            for (std::size_t k = 0; k < run; ++k) {
                uint64_t c3 = static_cast<uint64_t>(data[i + k]);
                int64_t d3 = static_cast<int64_t>(c3 - prev);
                prevDelta = d3;
                prev = c3;
            }
            i += run;
            continue;
        }

        out.push_back(static_cast<std::byte>(0x01));
        zigzag_i64_encode(dd, out);
        prevDelta = delta;
        prev = cur;
        ++i;
    }
    return 0;
}

int delta_of_delta_rle_u64_encode(const uint64_t* data, std::size_t n, std::vector<std::byte>& out);

// Iterator-based decode core: writes each decoded value via `*out++ = value` (the standard
// ostream_iterator/back_insert_iterator idiom -- operator*/operator++ are trivial pass-throughs,
// operator=(uint64_t) does the real write-and-advance) instead of indexing into a fixed
// std::vector<uint64_t>. The token walk itself is unchanged from delta_of_delta_rle_u64_decode
// (which is now a thin wrapper over this) -- it was already purely sequential/forward-only, so
// this only changes HOW a decoded value is delivered, not the decode logic. Lets a caller who
// wants the decoded values somewhere other than a flat uint64_t array (e.g. cast directly to a
// different integral K, or scattered across several destination records) avoid materializing
// that flat array purely to copy out of it again right after -- see DeltaOfDeltaRLECodec<K>::
// decode/decodeTo and ChildEntryPageCodec::decode for the two call sites this was built for.
template <typename OutIt>
int delta_of_delta_rle_u64_decode_to(const std::byte* data, std::size_t size, std::size_t n, OutIt out) {
    if (!data && size != 0)
        return -1;
    if (n == 0)
        return 0;

    std::size_t pos = 0;
    uint64_t x0 = 0;
    if (varint_u64_decode(data, size, pos, x0) != 0)
        return -1;
    *out++ = x0;
    if (n == 1)
        return 0;

    int64_t d1 = 0;
    if (zigzag_i64_decode(data, size, pos, d1) != 0)
        return -1;
    uint64_t x1 = x0 + static_cast<uint64_t>(d1);
    *out++ = x1;
    if (n == 2)
        return 0;

    int64_t prevDelta = d1;
    uint64_t prev = x1;
    std::size_t i = 2;
    while (i < n) {
        if (pos >= size)
            return -1;
        uint8_t token = static_cast<uint8_t>(data[pos++]);
        if (token == 0x00) {
            uint64_t runLength = 0;
            if (varint_u64_decode(data, size, pos, runLength) != 0)
                return -1;
            for (uint64_t k = 0; k < runLength; ++k) {
                if (i >= n)
                    return -1;
                // dd == 0 -- delta stays the same
                int64_t delta = prevDelta;
                uint64_t cur = prev + static_cast<uint64_t>(delta);
                *out++ = cur;
                ++i;
                prev = cur;
                prevDelta = delta;
            }
        } else if (token == 0x01) {
            int64_t dd = 0;
            if (zigzag_i64_decode(data, size, pos, dd) != 0)
                return -1;
            int64_t delta = prevDelta + dd;
            uint64_t cur = prev + static_cast<uint64_t>(delta);
            *out++ = cur;
            ++i;
            prev = cur;
            prevDelta = delta;
        } else
            return -1;
    }
    return 0;
}

int delta_of_delta_rle_u64_decode(const std::byte* data, std::size_t size, std::size_t n, std::vector<uint64_t>& out);

// ---- RLE seek ----
// Locates the lower-bound position of `key` within an encoded stream without materializing
// the decoded values. Walks the same token stream as decode, but a 0x00 (constant-delta) run
// is resolved by solving for the position directly (one division) instead of iterating
// element-by-element, and a 0x01 token can short-circuit the instant the target is found or
// passed. `index` is the position of the first value >= key (== n if key exceeds every value
// on the page); `found` is true iff that value equals key exactly. (SeekResult itself lives in
// primitives.h -- shared with frame_of_reference's seek.)
SeekResult delta_of_delta_rle_u64_seek(const std::byte* data, std::size_t size, std::size_t n, uint64_t key);

// ---- RLE first/last ----
// Like seek, these walk the token stream (resolving a 0x00 run in one step via its closed form)
// without materializing any decoded values -- for reading just the first or last key on a page
// (e.g. a fence key), which never needs the full array either.
uint64_t delta_of_delta_rle_u64_first(const std::byte* data, std::size_t size);
uint64_t delta_of_delta_rle_u64_last(const std::byte* data, std::size_t size, std::size_t n);

// ---- RLE partial decode ----
// Decodes only elements [skipCount, n) into `out` (sized n - skipCount), skipping the leading
// `skipCount` elements without materializing them: a whole 0x00 run entirely below skipCount is
// skipped in one step via the same closed-form math as seek/resumeFrom (O(tokens), not
// O(elements)); only a run straddling the skipCount boundary, or elements at/after it, are walked
// one at a time. Lets a caller splicing a run at [start, end) decode just the untouched suffix
// [end, n) -- the only part that must be re-emitted through IncrementalRLEEncoder::append after
// resumeFrom(..., start) rebuilds the encoder state for the untouched prefix -- without ever
// paying for the whole array regardless of where [start, end) falls.
int delta_of_delta_rle_u64_decode_from(const std::byte* data, std::size_t size, std::size_t n,
                                        std::size_t skipCount, std::vector<uint64_t>& out);

// ---- RLE incremental encoder ----
// Builds a delta_of_delta_rle_u64_encode-compatible byte stream one element at a time instead of
// all at once, so a caller searching for "how many elements fit in a byte budget" (buildPage's
// job) can grow the encoding element-by-element and stop the instant the budget is exceeded --
// producing byte-for-byte the same output encode() would for the same prefix, without ever
// re-encoding elements it already committed. append() is O(1) amortized (bounded by one varint's
// worth of work, not the whole array): appending a value into an open run means rewriting only
// that run's own length-varint (always the last bytes in the buffer). undoLast() reverses appends
// one at a time, in LIFO order (a real stack, so any number of chained undo/append cycles are
// valid, not just a single step back).
class IncrementalRLEEncoder {
public:
    // `out` is caller-owned, reusable scratch (e.g. a Buffer<K>'s getCompressedKeys()) -- clearing
    // it (via reset(), called here so construction always starts clean regardless of whatever the
    // buffer held from its previous, unrelated use) drops contents but keeps allocated capacity,
    // so repeated construct/reset cycles across many calls (one per insert) don't re-allocate the
    // way an owned, freshly-constructed vector would.
    explicit IncrementalRLEEncoder(std::vector<std::byte>& out) : out(out) { reset(); }

    void reset();
    void append(uint64_t value);
    void undoLast();
    // Reconstructs running state (prev/prevDelta/open-run position) from an EXISTING, already-
    // encoded byte stream of `existingCount` elements, without decoding any of them -- same
    // token-walk-without-materializing trick as seek()/last(), so this costs O(tokens), not
    // O(existingCount). `data` is copied byte-for-byte as the starting buffer (append() extends it
    // from there); the copy itself is unavoidable (append needs a buffer it owns to extend/rewrite
    // the tail of), but no value in it is ever decoded. `existingCount` need not land on a real
    // token boundary of `data` -- a run straddling it is truncated in place (its length-varint
    // rewritten to the shorter count), the same way append()'s CONTINUE_RUN case rewrites a
    // growing run's length. Precondition: `data`/`size` must be a genuinely valid encode() (or
    // prior append-built) output of at least `existingCount` elements -- undefined otherwise.
    // undoStack starts empty after resume: only appends made AFTER this call can be undone, since
    // there's no record of how the resumed bytes themselves were built.
    void resumeFrom(const std::byte* data, std::size_t size, std::size_t existingCount);

    // Combines seek() (locate `key`, or its lower-bound insertion position) with resumeFrom()
    // (park this encoder's state so it's immediately ready for append()) in ONE walk of `data`.
    // Doing these as two separate walks is pure waste for the specific question "does this insert
    // land at the tail?": the walk resumeFrom needs to conclude "key exceeds everything, tail
    // position" IS the same walk seek needs to reach that same conclusion (both must reach the
    // real end of the stream either way) -- there's nothing to save by keeping them apart, and
    // real cost to paying for the walk twice.
    //
    // If the result is !found and index == existingCount (key belongs at the very end), this
    // object is left resumed and ready for append() at zero extra walk cost. Otherwise (found, or
    // a middle insertion point -- where the early-exit this shares with seek() triggers before
    // reaching the end), this object's state must be treated as unusable for appending -- same
    // as if a plain seek() had been called; the caller falls back to the full decode/splice path.
    SeekResult seekOrResume(const std::byte* data, std::size_t size, std::size_t existingCount, uint64_t key);

    std::size_t count() const { return n; }
    std::size_t byteSize() const { return out.size(); }
    const std::vector<std::byte>& bytes() const { return out; }

private:
    enum class UndoKind { INIT0, INIT1, CONTINUE_RUN, START_RUN, SINGLE_TOKEN };

    struct UndoRecord {
        UndoKind kind;
        std::size_t outSizeBefore;
        uint64_t prevBefore;
        int64_t prevDeltaBefore;
        bool runOpenBefore;
        std::size_t runLenPosBefore;
        std::size_t runLenSizeBefore;
        uint64_t runLengthBefore;
    };

    std::vector<std::byte>& out;
    std::size_t n = 0;
    uint64_t x0 = 0;
    uint64_t prev = 0;
    int64_t prevDelta = 0;

    bool runOpen = false;
    std::size_t runLenPos = 0;   // byte offset in `out` where the open run's length-varint starts
    std::size_t runLenSize = 0;  // current byte length of that varint
    uint64_t runLength = 0;

    std::vector<UndoRecord> undoStack;
};

// Generic delta-of-delta with RLE compression
template <typename T>
int delta_of_delta_rle_encode(const T* data, std::size_t n, std::vector<std::byte>& out);

template <typename T>
int delta_of_delta_rle_decode(const std::byte* data, std::size_t size, std::size_t n, std::vector<T>& out);

} // namespace Compression
