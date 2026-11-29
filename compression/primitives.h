#pragma once

#include <algorithm>
#include <cassert>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <type_traits>
#include <vector>

// Shared low-level building blocks every codec in this directory is built from: varints, ZigZag,
// and the type traits/byte helpers used to adapt them to arbitrary key types.

namespace Compression {

// ---- Type Traits ----
// Helpers to determine appropriate delta and varint types for compression

template <typename T>
struct delta_type {
    // For integral types, use a signed type that's at least as wide
    // For floating-point types, use the same type
    using type = std::conditional_t<
        std::is_floating_point_v<T>,
        T,
        std::conditional_t<
            std::is_signed_v<T>,
            T,
            std::make_signed_t<T>
        >
    >;
};

template <typename T>
using delta_type_t = typename delta_type<T>::type;

// Check if type is compressible (integral types and fixed-size byte arrays)
template <typename T>
constexpr bool is_compressible_v = std::is_integral_v<T>;

// For string-like types (e.g., StringKey), we need byte-level access
template <typename T>
constexpr bool is_string_like_v = false;

// ---- Byte Serialization Helpers ----
inline void write_bytes(std::vector<std::byte>& out, const std::byte* data, std::size_t size) {
    out.insert(out.end(), data, data + size);
}

inline int read_bytes(const std::byte* data, std::size_t size, std::size_t& pos, std::byte* out, std::size_t out_size) {
    if (pos + out_size > size)
        return -1;
    std::memcpy(out, data + pos, out_size);
    pos += out_size;
    return 0;
}

// ---- Varint (u64) ----
// Unsigned LEB128-style varints. `inline` and defined here (not primitives.cpp) so every hot
// call site -- delta_of_delta_rle's seek()/decode(), called once per token walked -- can actually
// inline these rather than paying a real cross-TU function-call boundary (this project doesn't
// build with LTO) for what's otherwise a handful of instructions.

inline void varint_u64_encode(uint64_t v, std::vector<std::byte>& out) {
    while (v >= 0x80) {
        out.push_back(static_cast<std::byte>((v & 0x7F) | 0x80));
        v >>= 7;
    }
    out.push_back(static_cast<std::byte>(v));
}

inline int varint_u64_decode(const std::byte* data, std::size_t size, std::size_t& pos, uint64_t& out) {
    if (pos >= size)
        return -1;
    // Fast path: the overwhelmingly common case (any value < 128, e.g. most zigzag-mapped small-
    // to-medium deltas) needs no loop, no shift-accumulation, and no per-byte overflow check.
    uint8_t b0 = static_cast<uint8_t>(data[pos]);
    if ((b0 & 0x80) == 0) {
        out = b0;
        pos += 1;
        return 0;
    }

    uint64_t v = b0 & 0x7F;
    unsigned shift = 7;
    std::size_t p = pos + 1;
    while (true) {
        if (p >= size)
            return -1;
        uint8_t b = static_cast<uint8_t>(data[p++]);
        v |= (static_cast<uint64_t>(b & 0x7F) << shift);
        if ((b & 0x80) == 0) {
            out = v;
            pos = p;
            return 0;
        }
        shift += 7;
        if (shift >= 64)
            return -1;
    }
}

// ---- ZigZag (i64) ----
// Maps signed values to unsigned so they can be varint-encoded: small-magnitude values (positive
// or negative) both produce small varints. Also `inline` for the same reason as the varint pair
// above -- these call straight into them on every token.

inline void zigzag_i64_encode(int64_t v, std::vector<std::byte>& out) {
    varint_u64_encode((static_cast<uint64_t>(v) << 1) ^ static_cast<uint64_t>(v >> 63), out);
}

inline int zigzag_i64_decode(const std::byte* data, std::size_t size, std::size_t& pos, int64_t& out) {
    uint64_t u = 0;
    if (varint_u64_decode(data, size, pos, u) != 0)
        return -1;
    out = static_cast<int64_t>(u >> 1) ^ -static_cast<int64_t>(u & 1);
    return 0;
}

// ---- Seek result ----
// Shared by every codec's seek(): `index` is the position of the first value >= key (== n if key
// exceeds every value); `found` is true iff that value equals key exactly.
struct SeekResult {
    std::size_t index;
    bool found;
};

// ---- Bit packing ----
// Fixed-width, LSB-first bit fields packed back to back with no per-value alignment -- a value
// of width w at bit position b occupies bits [b, b+w) of the byte stream, where bit k is bit
// (k & 7) of byte (k >> 3). Used by frame_of_reference (FOR). Little-endian only: the fast paths
// below reinterpret 8 raw bytes as one uint64_t.
static_assert(__BYTE_ORDER__ == __ORDER_LITTLE_ENDIAN__, "bit packing assumes a little-endian target");

inline unsigned bit_width_u64(uint64_t v) {
    return v == 0 ? 0u : 64u - static_cast<unsigned>(__builtin_clzll(v));
}

// Low `w` bits set; w == 64 handled explicitly (a 64-bit shift by 64 is undefined).
inline uint64_t low_mask_u64(unsigned w) {
    return w >= 64 ? ~uint64_t{0} : ((uint64_t{1} << w) - 1);
}

inline uint64_t load_u64_le(const std::byte* p) {
    uint64_t v;
    std::memcpy(&v, p, sizeof(v));
    return v;
}

inline void store_u64_le(std::byte* p, uint64_t v) {
    std::memcpy(p, &v, sizeof(v));
}

// Reads the `w`-bit field (0 <= w <= 64) at bit position `bitpos` of p[0, size). The field's own
// bytes must lie within [0, size). Fast path is one unaligned 8-byte load; the slow path covers a
// field ending within 8 bytes of the buffer's end (there is no tail padding on a page) and a
// field spanning 9 bytes (w > 57 at a non-zero bit offset).
inline uint64_t bitunpack_u64(const std::byte* p, std::size_t size, std::size_t bitpos, unsigned w) {
    if (w == 0)
        return 0;
    const std::size_t byte = bitpos >> 3;
    const unsigned sh = static_cast<unsigned>(bitpos & 7);
    if (sh + w <= 64 && byte + 8 <= size)
        return (load_u64_le(p + byte) >> sh) & low_mask_u64(w);
    const unsigned need = (sh + w + 7) / 8; // bytes the field touches, <= 9
    uint64_t lo = 0;
    std::memcpy(&lo, p + byte, need < 8 ? need : 8);
    uint64_t v = lo >> sh;
    if (need > 8) // sh > 0 here, so 64 - sh < 64
        v |= static_cast<uint64_t>(static_cast<uint8_t>(p[byte + 8])) << (64 - sh);
    return v & low_mask_u64(w);
}

// ORs the `w`-bit field `v` into p at `bitpos`. The destination bits must already be zero (the
// encoders below always write into a zero-filled buffer); use bitpack_u64 to overwrite instead.
inline void bitor_u64(std::byte* p, std::size_t size, std::size_t bitpos, unsigned w, uint64_t v) {
    if (w == 0)
        return;
    v &= low_mask_u64(w);
    const std::size_t byte = bitpos >> 3;
    const unsigned sh = static_cast<unsigned>(bitpos & 7);
    if (byte + 8 <= size) {
        store_u64_le(p + byte, load_u64_le(p + byte) | (v << sh));
        if (sh + w > 64)
            p[byte + 8] |= static_cast<std::byte>(v >> (64 - sh));
        return;
    }
    const unsigned need = (sh + w + 7) / 8;
    const unsigned __int128 x = static_cast<unsigned __int128>(v) << sh;
    for (unsigned k = 0; k < need; ++k)
        p[byte + k] |= static_cast<std::byte>(static_cast<uint8_t>(x >> (8 * k)));
}

// Overwrites (clear-then-set) the `w`-bit field at `bitpos` with `v`, leaving every other bit
// untouched -- safe for in-place repacking, where neighbouring fields are still live.
inline void bitpack_u64(std::byte* p, std::size_t size, std::size_t bitpos, unsigned w, uint64_t v) {
    if (w == 0)
        return;
    v &= low_mask_u64(w);
    const std::size_t byte = bitpos >> 3;
    const unsigned sh = static_cast<unsigned>(bitpos & 7);
    if (sh + w <= 64 && byte + 8 <= size) { // one 8-byte read-modify-write
        const uint64_t m = low_mask_u64(w) << sh;
        store_u64_le(p + byte, (load_u64_le(p + byte) & ~m) | (v << sh));
        return;
    }
    const unsigned need = (sh + w + 7) / 8;
    const unsigned __int128 m = static_cast<unsigned __int128>(low_mask_u64(w)) << sh;
    const unsigned __int128 x = static_cast<unsigned __int128>(v) << sh;
    for (unsigned k = 0; k < need; ++k) {
        const uint8_t mk = static_cast<uint8_t>(m >> (8 * k));
        const uint8_t xk = static_cast<uint8_t>(x >> (8 * k));
        p[byte + k] = static_cast<std::byte>((static_cast<uint8_t>(p[byte + k]) & ~mk) | xk);
    }
}

// Overwrites bits [dstBit, dstBit + nbits) of dst with bits [srcBit, srcBit + nbits) of src,
// leaving every other dst bit untouched -- shifting a whole run of packed fields by any bit amount
// without unpacking them. dst and src may be the same buffer with overlapping ranges (memmove
// semantics): the copy runs high-to-low when the destination lies above the source.
//
// Once the destination is byte-aligned, the bulk moves one 8-byte word per step (one unaligned
// load plus one byte at a constant sub-byte shift, one plain store) with no per-step bounds
// checks; only the < 8-bit head, the < 64-bit tail and words within 9 bytes of either buffer's
// end take the bounds-checked field path.
inline void bitmove(std::byte* dst, std::size_t dstSize, std::size_t dstBit,
                    const std::byte* src, std::size_t srcSize, std::size_t srcBit, std::size_t nbits) {
    if (nbits == 0)
        return;
    // Bits [from, to) of the run via <= 56-bit fields, ascending or descending.
    auto fields = [&](std::size_t from, std::size_t to, bool down) {
        while (from < to) {
            const unsigned chunk = to - from < 56 ? static_cast<unsigned>(to - from) : 56u;
            const std::size_t at = down ? to - chunk : from;
            bitpack_u64(dst, dstSize, dstBit + at, chunk, bitunpack_u64(src, srcSize, srcBit + at, chunk));
            if (down) to -= chunk; else from += chunk;
        }
    };
    const std::size_t head = std::min<std::size_t>((8 - (dstBit & 7)) & 7, nbits);
    std::size_t words = (nbits - head) / 64;
    const unsigned sh = static_cast<unsigned>((srcBit + head) & 7);
    // Bulk word k (k < words) writes dst bytes d + [8k, 8k + 8) from src bytes s + [8k, 8k + 9):
    // with sh == 0 that is a plain byte move; otherwise each output word is the shifted join of
    // two consecutive 8-byte source words, the second carried into the next step -- one load,
    // two shifts and one store per word. The carry form reads s + [8k, 8k + 16), so the bulk
    // stops where that would leave either buffer and the tail path takes the rest.
    std::byte* const d = dst + ((dstBit + head) >> 3);
    const std::byte* const s = src + ((srcBit + head) >> 3);
    if (words > 0) {
        const std::size_t dOff = static_cast<std::size_t>(d - dst), sOff = static_cast<std::size_t>(s - src);
        const std::size_t dFit = dOff < dstSize ? (dstSize - dOff) / 8 : 0;
        const std::size_t sFit = sOff + 8 <= srcSize ? (srcSize - sOff - 8) / 8 : 0;
        words = std::min(words, std::min(dFit, sh ? sFit : (sOff < srcSize ? (srcSize - sOff) / 8 : 0)));
    }
    const std::size_t bulkEnd = head + words * 64;
    const bool down = reinterpret_cast<std::uintptr_t>(dst) * 8 + dstBit >
                      reinterpret_cast<std::uintptr_t>(src) * 8 + srcBit;
    auto bulk = [&]() {
        if (words == 0)
            return;
        if (sh == 0) {
            std::memmove(d, s, words * 8);
            return;
        }
        // In either direction a step's loads precede its store, and no store lands on source
        // bytes a later step still needs: the destination trails the source in the direction of
        // travel, so it only ever overwrites words already consumed.
        if (!down) {
            uint64_t lo = load_u64_le(s);
            for (std::size_t k = 0; k < words; ++k) {
                const uint64_t hi = load_u64_le(s + 8 * k + 8);
                store_u64_le(d + 8 * k, (lo >> sh) | (hi << (64 - sh)));
                lo = hi;
            }
        } else {
            uint64_t hi = load_u64_le(s + 8 * words);
            for (std::size_t k = words; k-- > 0;) {
                const uint64_t lo = load_u64_le(s + 8 * k);
                store_u64_le(d + 8 * k, (lo >> sh) | (hi << (64 - sh)));
                hi = lo;
            }
        }
    };
    if (!down) {
        fields(0, head, false);
        bulk();
        fields(bulkEnd, nbits, false);
    } else {
        fields(bulkEnd, nbits, true);
        bulk();
        fields(0, head, true);
    }
}

// Copies `nbits` bits between distinct buffers -- bitmove without the overlap concern. (Kept as
// its own name for the encoders that build into a fresh output buffer.)
inline void bitcopy(std::byte* dst, std::size_t dstSize, std::size_t dstBit,
                    const std::byte* src, std::size_t srcSize, std::size_t srcBit, std::size_t nbits) {
    bitmove(dst, dstSize, dstBit, src, srcSize, srcBit, nbits);
}

// ---- Generic Templates ----
// These generic versions work with any numeric type and produce equivalent compression results.
// Used by the string-key path (see delta.h/delta_of_delta.h/delta_of_delta_rle.h's own generic
// wrappers) as well as directly.

// Generic varint encoding for unsigned integers that fit in 64 bits
template <typename T>
void varint_encode(T v, std::vector<std::byte>& out);

template <typename T>
int varint_decode(const std::byte* data, std::size_t size, std::size_t& pos, T& out);

// Generic ZigZag encoding for signed differences
template <typename T>
void zigzag_encode(T v, std::vector<std::byte>& out);

template <typename T>
int zigzag_decode(const std::byte* data, std::size_t size, std::size_t& pos, T& out);

// ---- Support for Fixed-Size Byte Array Types (e.g., StringKey) ----
// For types like StringKey<N>, you can use byte-level serialization.
// Helper functions to encode/decode fixed-size data types as raw bytes.

inline int encode_bytes(const void* data, std::size_t size, std::vector<std::byte>& out) {
    out.insert(out.end(), reinterpret_cast<const std::byte*>(data),
               reinterpret_cast<const std::byte*>(data) + size);
    return 0;
}

inline int decode_bytes(const std::byte* data, std::size_t size, std::size_t& pos,
                        void* out, std::size_t out_size) {
    if (pos + out_size > size)
        return -1;
    std::memcpy(out, data + pos, out_size);
    pos += out_size;
    return 0;
}

} // namespace Compression
