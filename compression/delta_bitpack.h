#pragma once

#include "compression/primitives.h"

// ---- Delta + bit packing (DBP) ----
// For a sorted page x[0..n), store x[0] once and every later value as its delta from the previous
// one, d[i] = x[i] - x[i-1], bit-packed at the one fixed width that fits the largest delta. Byte
// stream layout (n >= 1; n == 0 encodes to zero bytes, like every other codec here -- n itself is
// never stored, the caller passes it in):
//
//   [0..8)  first : uint64 little-endian, = x[0]
//   [8]     width : uint8 in [0, 64], = max bit_width(d[i])  (0 iff n == 1 or all equal)
//   [9..)   slots : d[i] for i = 1..n-1, `width` bits each, slot i at bit (i-1)*width,
//                   ceil((n-1)*width / 8) bytes; trailing pad bits of the last byte are zero
//
// Same header and slot layout as frame_of_reference.h, but a slot is relative to its neighbour
// rather than to x[0], so the width tracks the largest gap instead of the page's whole range --
// and, as with the other delta codecs, reaching x[i] needs the prefix sum of d[1..i]. So there is
// no random access: seek, last and decodeFrom walk the slots from the front, and the trees drive
// this codec through their generic (decode/re-encode, resume/append) paths. The pad bits being
// zero makes the encoding canonical: every path below produces byte-for-byte what
// dbp_u64_encode() would for the same sequence.

namespace Compression {

static constexpr std::size_t kDBPHeaderSize = 9;

inline std::size_t dbp_packed_bytes(std::size_t n, unsigned w) {
    return n <= 1 ? 0 : ((n - 1) * w + 7) / 8;
}

// Exact encoded size of n values at slot width w.
inline std::size_t dbp_size(std::size_t n, unsigned w) {
    return n == 0 ? 0 : kDBPHeaderSize + dbp_packed_bytes(n, w);
}

inline uint64_t dbp_first_value(const std::byte* data) { return load_u64_le(data); }
inline unsigned dbp_width(const std::byte* data) { return static_cast<unsigned>(static_cast<uint8_t>(data[8])); }

// Delta of element i >= 1 from element i-1. `size` is the whole stream's size (header included).
inline uint64_t dbp_slot(const std::byte* data, std::size_t size, unsigned w, std::size_t i) {
    return bitunpack_u64(data + kDBPHeaderSize, size - kDBPHeaderSize, (i - 1) * w, w);
}

// Validates a stored header against the caller's n: size must hold all n values at the stored
// width. Returns 0 on success, -1 on a malformed stream.
inline int dbp_check(const std::byte* data, std::size_t size, std::size_t n) {
    if (n == 0)
        return 0;
    if (!data || size < kDBPHeaderSize)
        return -1;
    const unsigned w = dbp_width(data);
    if (w > 64 || size < dbp_size(n, w))
        return -1;
    return 0;
}

// Clears the pad bits after the last slot of an n-value stream at width w (canonical form).
inline void dbp_clear_pad(std::vector<std::byte>& out, std::size_t n, unsigned w) {
    if (n <= 1)
        return;
    const std::size_t bits = (n - 1) * w;
    if (bits & 7)
        out[kDBPHeaderSize + bits / 8] &= static_cast<std::byte>(low_mask_u64(static_cast<unsigned>(bits & 7)));
}

// View-based encode: reads source values via `data[i] -> uint64_t` (DataView), same contract as
// delta_of_delta_rle_u64_encode_from. Two forward passes over data[0..n): the first finds the
// width (OR of every delta), the second packs.
template <typename DataView>
int dbp_u64_encode_from(DataView data, std::size_t n, std::vector<std::byte>& out) {
    out.clear();
    if (n == 0)
        return 0;
    uint64_t prev = static_cast<uint64_t>(data[0]);
    uint64_t all = 0;
    for (std::size_t i = 1; i < n; ++i) {
        const uint64_t x = static_cast<uint64_t>(data[i]);
        assert(x >= prev && "DBP requires sorted input");
        all |= x - prev;
        prev = x;
    }
    const unsigned w = bit_width_u64(all);
    out.assign(dbp_size(n, w), std::byte{0});
    prev = static_cast<uint64_t>(data[0]);
    store_u64_le(out.data(), prev);
    out[8] = static_cast<std::byte>(w);
    std::byte* slots = out.data() + kDBPHeaderSize;
    const std::size_t slotBytes = out.size() - kDBPHeaderSize;
    std::size_t bit = 0;
    for (std::size_t i = 1; i < n; ++i, bit += w) {
        const uint64_t x = static_cast<uint64_t>(data[i]);
        bitor_u64(slots, slotBytes, bit, w, x - prev);
        prev = x;
    }
    return 0;
}

int dbp_u64_encode(const uint64_t* data, std::size_t n, std::vector<std::byte>& out);

// Iterator-based decode: `*out++ = value` once per element, strictly forward -- same contract as
// delta_of_delta_rle_u64_decode_to.
template <typename OutIt>
int dbp_u64_decode_to(const std::byte* data, std::size_t size, std::size_t n, OutIt out) {
    if (n == 0)
        return 0;
    if (dbp_check(data, size, n) != 0)
        return -1;
    const unsigned w = dbp_width(data);
    uint64_t x = dbp_first_value(data);
    *out++ = x;
    const std::byte* slots = data + kDBPHeaderSize;
    const std::size_t slotBytes = size - kDBPHeaderSize;
    std::size_t bit = 0;
    for (std::size_t i = 1; i < n; ++i, bit += w) {
        x += bitunpack_u64(slots, slotBytes, bit, w);
        *out++ = x;
    }
    return 0;
}

int dbp_u64_decode(const std::byte* data, std::size_t size, std::size_t n, std::vector<uint64_t>& out);

// Decodes only elements [skipCount, n) -- still walks the skipped prefix's slots for its sum.
int dbp_u64_decode_from(const std::byte* data, std::size_t size, std::size_t n,
                        std::size_t skipCount, std::vector<uint64_t>& out);

uint64_t dbp_u64_first(const std::byte* data, std::size_t size);
// O(n): the sum of every slot.
uint64_t dbp_u64_last(const std::byte* data, std::size_t size, std::size_t n);

// Lower bound of `key`: the first i with x[i] >= key (n if none), by a forward prefix-sum walk
// that stops at the answer. Unsigned comparison.
SeekResult dbp_u64_seek(const std::byte* data, std::size_t size, std::size_t n, uint64_t key);

// ---- DBP incremental encoder ----
// Same contract as IncrementalRLEEncoder (see delta_of_delta_rle.h), and the same canonical
// guarantee: after any sequence of append/undoLast/resumeFrom, `out` is byte-for-byte encode() of
// the values currently held, kept in final form at all times.
//
// append is O(1) unless the new delta needs a wider slot, in which case every stored slot is
// repacked in place. undoLast is O(1) unless the removed delta was as wide as the slot width, in
// which case the remaining slots are walked once to find the (possibly narrower) new width.
// resumeFrom walks the prefix's slots once (for its last value and width) and then copies its
// bytes, or repacks them when cutting the page narrowed the width; it never keeps a pointer into
// the source (callers overwrite the source page before reading bytes()).
class IncrementalDBPEncoder {
public:
    explicit IncrementalDBPEncoder(std::vector<std::byte>& out) : out(out) { reset(); }

    void reset();
    void append(uint64_t value);
    void undoLast();
    void resumeFrom(const std::byte* data, std::size_t size, std::size_t existingCount);
    // seek, then resumeFrom iff the key belongs at the very end (!found && index ==
    // existingCount) -- in one walk: reaching the end has already summed every slot and seen
    // their width, so resuming is then just a byte copy. Otherwise the encoder's state is
    // unspecified for appending (matches IncrementalRLEEncoder::seekOrResume).
    SeekResult seekOrResume(const std::byte* data, std::size_t size, std::size_t existingCount, uint64_t key);

    std::size_t count() const { return n; }
    std::size_t byteSize() const { return out.size(); }
    const std::vector<std::byte>& bytes() const { return out; }

private:
    void repack(unsigned newW);
    // State for x[0..k) of `data`, given that prefix's last value and the OR of its deltas.
    void adopt(const std::byte* data, std::size_t size, std::size_t k, uint64_t lastValue, uint64_t deltaOr);

    std::vector<std::byte>& out;
    std::size_t n = 0;
    uint64_t last = 0;
    unsigned w = 0;
};

} // namespace Compression
