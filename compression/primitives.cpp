#include "compression/primitives.h"

// varint_u64_encode/decode and zigzag_i64_encode/decode are now `inline`, defined directly in
// primitives.h -- see its comment for why (cross-TU inlining into delta_of_delta_rle's hot
// seek()/decode() loops).

// ========== GENERIC TEMPLATE IMPLEMENTATIONS ==========

namespace Compression {

// ---- Generic Varint Encoding ----
template <typename T>
void varint_encode(T v, std::vector<std::byte>& out) {
    // Convert to unsigned 64-bit for varint encoding
    uint64_t u = static_cast<uint64_t>(v);
    while (u >= 0x80) {
        out.push_back(static_cast<std::byte>((u & 0x7F) | 0x80));
        u >>= 7;
    }
    out.push_back(static_cast<std::byte>(u));
}

template <typename T>
int varint_decode(const std::byte* data, std::size_t size, std::size_t& pos, T& out) {
    uint64_t v = 0;
    if (varint_u64_decode(data, size, pos, v) != 0)
        return -1;
    out = static_cast<T>(v);
    return 0;
}

// ---- Generic ZigZag Encoding ----
// Convert signed to unsigned and vice versa
template <typename T>
static inline uint64_t zigzag_from_signed(T v) {
    int64_t s = static_cast<int64_t>(v);
    return (static_cast<uint64_t>(s) << 1) ^ static_cast<uint64_t>(s >> 63);
}

template <typename T>
static inline T zigzag_to_signed(uint64_t u) {
    int64_t s = static_cast<int64_t>((u >> 1) ^ (~(u & 1) + 1));
    return static_cast<T>(s);
}

template <typename T>
void zigzag_encode(T v, std::vector<std::byte>& out) {
    varint_encode<uint64_t>(zigzag_from_signed<T>(v), out);
}

template <typename T>
int zigzag_decode(const std::byte* data, std::size_t size, std::size_t& pos, T& out) {
    uint64_t u = 0;
    if (varint_u64_decode(data, size, pos, u) != 0)
        return -1;
    out = zigzag_to_signed<T>(u);
    return 0;
}

// ========== EXPLICIT TEMPLATE INSTANTIATIONS ==========
// Instantiate templates for common types

// Integral types
template void varint_encode<int32_t>(int32_t, std::vector<std::byte>&);
template int varint_decode<int32_t>(const std::byte*, std::size_t, std::size_t&, int32_t&);
template void varint_encode<int64_t>(int64_t, std::vector<std::byte>&);
template int varint_decode<int64_t>(const std::byte*, std::size_t, std::size_t&, int64_t&);
template void varint_encode<uint32_t>(uint32_t, std::vector<std::byte>&);
template int varint_decode<uint32_t>(const std::byte*, std::size_t, std::size_t&, uint32_t&);
template void varint_encode<uint64_t>(uint64_t, std::vector<std::byte>&);
template int varint_decode<uint64_t>(const std::byte*, std::size_t, std::size_t&, uint64_t&);

// ZigZag for signed deltas
template void zigzag_encode<int32_t>(const int32_t, std::vector<std::byte>&);
template int zigzag_decode<int32_t>(const std::byte*, std::size_t, std::size_t&, int32_t&);
template void zigzag_encode<uint32_t>(const uint32_t, std::vector<std::byte>&);
template int zigzag_decode<uint32_t>(const std::byte*, std::size_t, std::size_t&, uint32_t&);
template void zigzag_encode<int64_t>(const int64_t, std::vector<std::byte>&);
template int zigzag_decode<int64_t>(const std::byte*, std::size_t, std::size_t&, int64_t&);
template void zigzag_encode<uint64_t>(const uint64_t, std::vector<std::byte>&);
template int zigzag_decode<uint64_t>(const std::byte*, std::size_t, std::size_t&, uint64_t&);

} // namespace Compression
