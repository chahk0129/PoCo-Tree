#pragma once

#include "compression/primitives.h"

// ---- Frame of Reference (FOR) ----
// For a sorted page x[0..n), store x[0] once as the frame ("base") and every later value as its
// offset from that base, bit-packed at the one fixed width that fits the largest offset. Because
// the input is sorted, the largest offset is always x[n-1] - x[0], so the width depends only on
// the first and last value. Byte stream layout (n >= 1; n == 0 encodes to zero bytes, like every
// other codec here -- n itself is never stored, the caller passes it in):
//
//   [0..8)  base  : uint64 little-endian, = x[0]
//   [8]     width : uint8 in [0, 64], = bit_width(x[n-1] - x[0])  (0 iff n == 1 or all equal)
//   [9..)   slots : x[i] - base for i = 1..n-1, `width` bits each, slot i at bit (i-1)*width,
//                   ceil((n-1)*width / 8) bytes; trailing pad bits of the last byte are zero
//
// x[0]'s own offset (always 0) is not stored. The pad bits being zero makes the encoding
// canonical: every operation below produces byte-for-byte what for_u64_encode() would for the
// same sequence, regardless of how it was built (incrementally, spliced, sliced, ...).
//
// Unlike the delta codecs, every slot is independent of every other: x[i] = base + slot(i). So
// seek is a real binary search over the packed offsets, first/last/at are O(1), and an edit that
// keeps base and width unchanged leaves every untouched slot valid bit-for-bit -- see
// for_u64_splice.

namespace Compression {

static constexpr std::size_t kFORHeaderSize = 9;

inline std::size_t for_packed_bytes(std::size_t n, unsigned w) {
    return n <= 1 ? 0 : ((n - 1) * w + 7) / 8;
}

// Exact encoded size of n sorted values at slot width w.
inline std::size_t for_size(std::size_t n, unsigned w) {
    return n == 0 ? 0 : kFORHeaderSize + for_packed_bytes(n, w);
}

// Exact encoded size of any sorted run of n values from `first` to `last` -- no encoding needed.
// Non-decreasing in n for a growing sorted prefix (both factors are), which is what lets callers
// binary-search the largest count that fits a byte budget.
inline std::size_t for_size_for(uint64_t first, uint64_t last, std::size_t n) {
    return n == 0 ? 0 : for_size(n, bit_width_u64(last - first));
}

inline uint64_t for_base(const std::byte* data) { return load_u64_le(data); }
inline unsigned for_width(const std::byte* data) { return static_cast<unsigned>(static_cast<uint8_t>(data[8])); }

// Offset of element i >= 1 from base. `size` is the whole stream's size (header included).
inline uint64_t for_slot(const std::byte* data, std::size_t size, unsigned w, std::size_t i) {
    return bitunpack_u64(data + kFORHeaderSize, size - kFORHeaderSize, (i - 1) * w, w);
}

// Validates a stored header against the caller's n: size must hold all n values at the stored
// width. Returns 0 on success, -1 on a malformed stream.
inline int for_check(const std::byte* data, std::size_t size, std::size_t n) {
    if (n == 0)
        return 0;
    if (!data || size < kFORHeaderSize)
        return -1;
    const unsigned w = for_width(data);
    if (w > 64 || size < for_size(n, w))
        return -1;
    return 0;
}

// Clears the pad bits after the last slot of an n-value stream at width w (canonical form).
inline void for_clear_pad(std::vector<std::byte>& out, std::size_t n, unsigned w) {
    if (n <= 1)
        return;
    const std::size_t bits = (n - 1) * w;
    if (bits & 7)
        out[kFORHeaderSize + bits / 8] &= static_cast<std::byte>(low_mask_u64(static_cast<unsigned>(bits & 7)));
}

// Builds a fresh stream of n values into `out` from a sequential generator: `next()` returns the
// values in order, x[0] first. `first`/`last` must be x[0]/x[n-1] (known up front, so the width
// is fixed before any slot is written). The one O(n) "write everything" path every slow case
// below funnels into.
template <typename Next>
void for_u64_build(std::vector<std::byte>& out, std::size_t n, uint64_t first, uint64_t last, Next&& next) {
    out.clear();
    if (n == 0)
        return;
    const unsigned w = bit_width_u64(last - first);
    out.assign(for_size(n, w), std::byte{0});
    store_u64_le(out.data(), first);
    out[8] = static_cast<std::byte>(w);
    (void)next(); // x[0] is the base itself, not stored as a slot
    std::byte* slots = out.data() + kFORHeaderSize;
    const std::size_t slotBytes = out.size() - kFORHeaderSize;
    std::size_t bit = 0;
    for (std::size_t i = 1; i < n; ++i, bit += w) {
        const uint64_t off = next() - first;
        assert(off <= last - first && "FOR requires sorted input");
        bitor_u64(slots, slotBytes, bit, w, off);
    }
}

// View-based encode: reads source values via `data[i] -> uint64_t` (DataView), same contract as
// delta_of_delta_rle_u64_encode_from. Reads data[0] and data[n-1] first (for base and width), then
// data[1..n-1] in order.
template <typename DataView>
int for_u64_encode_from(DataView data, std::size_t n, std::vector<std::byte>& out) {
    if (n == 0) {
        out.clear();
        return 0;
    }
    const uint64_t first = static_cast<uint64_t>(data[0]);
    const uint64_t last = static_cast<uint64_t>(data[n - 1]);
    std::size_t i = 0;
    for_u64_build(out, n, first, last, [&]() { return static_cast<uint64_t>(data[i++]); });
    return 0;
}

int for_u64_encode(const uint64_t* data, std::size_t n, std::vector<std::byte>& out);

// Iterator-based decode: `*out++ = value` once per element, strictly forward -- same contract as
// delta_of_delta_rle_u64_decode_to.
template <typename OutIt>
int for_u64_decode_to(const std::byte* data, std::size_t size, std::size_t n, OutIt out) {
    if (n == 0)
        return 0;
    if (for_check(data, size, n) != 0)
        return -1;
    const uint64_t base = for_base(data);
    const unsigned w = for_width(data);
    *out++ = base;
    const std::byte* slots = data + kFORHeaderSize;
    const std::size_t slotBytes = size - kFORHeaderSize;
    std::size_t bit = 0;
    for (std::size_t i = 1; i < n; ++i, bit += w)
        *out++ = base + bitunpack_u64(slots, slotBytes, bit, w);
    return 0;
}

int for_u64_decode(const std::byte* data, std::size_t size, std::size_t n, std::vector<uint64_t>& out);

// Decodes only elements [skipCount, n) -- a direct jump to slot skipCount, O(n - skipCount).
int for_u64_decode_from(const std::byte* data, std::size_t size, std::size_t n,
                        std::size_t skipCount, std::vector<uint64_t>& out);

// Element i, O(1). Precondition: i < n, stream valid.
inline uint64_t for_u64_at(const std::byte* data, std::size_t size, std::size_t i) {
    const uint64_t base = for_base(data);
    return i == 0 ? base : base + for_slot(data, size, for_width(data), i);
}

uint64_t for_u64_first(const std::byte* data, std::size_t size);
uint64_t for_u64_last(const std::byte* data, std::size_t size, std::size_t n);

// Lower bound of `key` among elements [lo, n): the first i >= lo with x[i] >= key (n if none).
// Unsigned comparison -- see FrameOfReferenceCodec<K>::seek for the K-typed wrapper. The search
// itself never reconstructs a value: key is turned into an offset (key - base) once, and the
// binary search compares that directly against the raw packed slots.
// The search proper, in the offset domain: first i >= max(lo, 1) with slot(i) >= target. Callers
// have already established x[0] < key (so target = key - base > 0 and index 0 can't be the answer).
SeekResult for_u64_seek_offset(const std::byte* data, std::size_t size, std::size_t n, uint64_t target, std::size_t lo);
SeekResult for_u64_seek_from(const std::byte* data, std::size_t size, std::size_t n, uint64_t key, std::size_t lo);
inline SeekResult for_u64_seek(const std::byte* data, std::size_t size, std::size_t n, uint64_t key) {
    return for_u64_seek_from(data, size, n, key, 0);
}

// ---- Structural edits without decoding ----
// Each returns/produces exactly encode() of the edited sequence (canonical form). `out` must not
// alias `data`.

// Exact encoded size of x[0..start) ++ vals[0..m) ++ x[end..n), in O(1).
std::size_t for_u64_splice_size(const std::byte* data, std::size_t size, std::size_t n,
                                std::size_t start, std::size_t end, const uint64_t* vals, std::size_t m);

// Encodes x[0..start) ++ vals[0..m) ++ x[end..n) into `out`. vals must be sorted and fit between
// its neighbours. Fast path -- base and width unchanged, i.e. start >= 1 and the new last value
// keeps the same bit width, which is always the case for an insert/remove strictly inside the
// page -- copies the prefix's packed bytes as-is, packs only the m new slots, and shifts the
// suffix's packed bits by (m - (end - start)) * width as one bit-run copy: no untouched value is
// ever unpacked individually. Otherwise rebuilds every slot in one rebase pass (slot + old base -
// new base). Returns 0 on success, -1 on a malformed input stream.
int for_u64_splice(const std::byte* data, std::size_t size, std::size_t n,
                   std::size_t start, std::size_t end, const uint64_t* vals, std::size_t m,
                   std::vector<std::byte>& out);

// In-place insert of one value at index pos, for a stream that also moves `shift` bytes up within
// the same buffer -- a page laid out as [values][keys], where the new value pushes the key region
// back by sizeof(V). Reads the stream at data[0, size) and writes exactly encode() of the result
// at data[shift, shift + newSize). `capacity` (>= both size and shift + newSize) is how many bytes
// of `data` may be read and written -- bytes past the new stream keep their contents, the slack
// only lets the bit moves run word-at-a-time to the stream's end. Only the
// fast case is handled -- base and width unchanged (pos >= 1, and val, or the old last value
// when pos < n, keeps the width): the suffix's packed bits are shifted once as one run, the
// header and prefix are a byte move, and only the new slot is packed. Returns the new size, or 0
// (with data untouched) when the case doesn't apply; use for_u64_splice then.
std::size_t for_u64_insert_shifted(std::byte* data, std::size_t size, std::size_t n, std::size_t pos,
                                   uint64_t val, std::size_t shift, std::size_t capacity);

// Encodes x[from..to) into `out`. A prefix (from == 0) whose width doesn't shrink is a plain byte
// copy; anything else is one rebase pass.
int for_u64_slice(const std::byte* data, std::size_t size, std::size_t n,
                  std::size_t from, std::size_t to, std::vector<std::byte>& out);

// Encodes a[0..na) ++ b[0..nb) into `out` (every b value must be > every a value).
int for_u64_concat(const std::byte* a, std::size_t aSize, std::size_t na,
                   const std::byte* b, std::size_t bSize, std::size_t nb,
                   std::vector<std::byte>& out);

// ---- FOR incremental encoder ----
// Same contract as IncrementalRLEEncoder (see delta_of_delta_rle.h), and the same canonical
// guarantee: after any sequence of append/undoLast/resumeFrom, `out` is byte-for-byte encode() of
// the values currently held. `out` is always kept in final form (never lazily packed), so a
// caller reading the scratch vector directly can't observe stale bytes.
//
// append is O(1) unless the new value needs a wider slot, in which case every stored slot is
// repacked in place (the width can only grow 64 times in total, and for sorted appends it grows
// only while x[n-1] - x[0] crosses a power of two -- almost entirely while n is still tiny).
// undoLast needs no history: since the encoding is canonical, the previous state (including a
// narrower width) is recomputed from the bytes, so any number of undos in a row is exact -- even
// past a resumeFrom point. resumeFrom copies the source bytes eagerly and never keeps a pointer
// into them (callers overwrite the source page before reading bytes()).
class IncrementalFOREncoder {
public:
    explicit IncrementalFOREncoder(std::vector<std::byte>& out) : out(out) { reset(); }

    void reset();
    void append(uint64_t value);
    void undoLast();
    // State for the first existingCount elements of `data`. A plain byte copy when the prefix
    // keeps the page's width (always true for existingCount == the page's n); one repack pass
    // over the prefix when cutting it narrows the width.
    void resumeFrom(const std::byte* data, std::size_t size, std::size_t existingCount);
    // seek, then resumeFrom iff the key belongs at the very end (!found && index ==
    // existingCount). Otherwise the encoder's state is unspecified for appending (matches
    // IncrementalRLEEncoder::seekOrResume).
    SeekResult seekOrResume(const std::byte* data, std::size_t size, std::size_t existingCount, uint64_t key);

    std::size_t count() const { return n; }
    std::size_t byteSize() const { return out.size(); }
    const std::vector<std::byte>& bytes() const { return out; }

private:
    void repack(unsigned newW);

    std::vector<std::byte>& out;
    std::size_t n = 0;
    uint64_t base = 0;
    unsigned w = 0;
};

// Generic (any integral T) FOR, for parity with the other codecs' generic templates.
template <typename T>
int frame_of_reference_encode(const T* data, std::size_t n, std::vector<std::byte>& out);

template <typename T>
int frame_of_reference_decode(const std::byte* data, std::size_t size, std::size_t n, std::vector<T>& out);

} // namespace Compression
