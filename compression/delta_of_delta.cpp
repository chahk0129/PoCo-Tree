#include "compression/delta_of_delta.h"

namespace Compression {

int delta_of_delta_u64_encode(const uint64_t* data, size_t n, std::vector<std::byte>& out) {
    if (!data && n != 0)
        return -1;
    out.clear();
    out.reserve(n * 2);
    if (n == 0)
        return 0;

    // d0
    varint_u64_encode(data[0], out);
    if (n == 1)
        return 0;

    int64_t d1 = static_cast<int64_t>(data[1] - data[0]);
    zigzag_i64_encode(d1, out);
    if (n == 2)
        return 0;

    int64_t prevDelta = d1;
    uint64_t prev = data[1];
    for (size_t i=2; i<n; i++) {
        uint64_t cur = data[i];
        int64_t delta = static_cast<int64_t>(cur - prev);
        int64_t dd = delta - prevDelta;
        zigzag_i64_encode(dd, out);
        prevDelta = delta;
        prev = cur;
    }
    return 0;
}

int delta_of_delta_u64_decode(const std::byte* data, size_t size, size_t n, std::vector<uint64_t>& out) {
    if (!data && size != 0)
        return -1;
    out.clear();
    out.resize(n);
    if (n == 0)
        return 0;

    size_t pos = 0;
    uint64_t x0 = 0;
    if (varint_u64_decode(data, size, pos, x0) != 0)
        return -1;

    out[0] = x0;
    if (n == 1)
        return 0;

    int64_t d1 = 0;
    if (zigzag_i64_decode(data, size, pos, d1) != 0)
        return -1;

    uint64_t x1 = x0 + static_cast<uint64_t>(d1);
    out[1] = x1;
    if (n == 2)
        return 0;

    int64_t prevDelta = d1;
    uint64_t prev = x1;
    for (size_t i=2; i<n; i++) {
        int64_t dd = 0;
        if (zigzag_i64_decode(data, size, pos, dd) != 0)
            return -1;
        int64_t delta = prevDelta + dd;
        uint64_t cur = prev + static_cast<uint64_t>(delta);
        out[i] = cur;
        prevDelta = delta;
        prev = cur;
    }
    return 0;
}

} // namespace Compression

// ========== GENERIC TEMPLATE IMPLEMENTATIONS ==========

namespace Compression {

// ---- Generic Delta-of-Delta Encoding ----
template <typename T>
int delta_of_delta_encode(const T* data, std::size_t n, std::vector<std::byte>& out) {
    if (!data && n != 0)
        return -1;
    out.clear();
    out.reserve(n * sizeof(T));
    if (n == 0)
        return 0;

    // x0
    varint_encode<T>(data[0], out);
    if (n == 1)
        return 0;

    // d1 = x1 - x0
    delta_type_t<T> d1 = static_cast<delta_type_t<T>>(data[1]) - static_cast<delta_type_t<T>>(data[0]);
    zigzag_encode<delta_type_t<T>>(d1, out);
    if (n == 2)
        return 0;

    delta_type_t<T> prevDelta = d1;
    T prev = data[1];
    for (std::size_t i = 2; i < n; i++) {
        T cur = data[i];
        delta_type_t<T> delta = static_cast<delta_type_t<T>>(cur) - static_cast<delta_type_t<T>>(prev);
        delta_type_t<T> dd = delta - prevDelta;
        zigzag_encode<delta_type_t<T>>(dd, out);
        prevDelta = delta;
        prev = cur;
    }
    return 0;
}

template <typename T>
int delta_of_delta_decode(const std::byte* data, std::size_t size, std::size_t n, std::vector<T>& out) {
    if (!data && size != 0)
        return -1;
    out.clear();
    out.resize(n);
    if (n == 0)
        return 0;

    std::size_t pos = 0;
    T x0 = 0;
    if (varint_decode<T>(data, size, pos, x0) != 0)
        return -1;

    out[0] = x0;
    if (n == 1)
        return 0;

    delta_type_t<T> d1 = 0;
    if (zigzag_decode<delta_type_t<T>>(data, size, pos, d1) != 0)
        return -1;

    T x1 = x0 + static_cast<T>(d1);
    out[1] = x1;
    if (n == 2)
        return 0;

    delta_type_t<T> prevDelta = d1;
    T prev = x1;
    for (std::size_t i = 2; i < n; i++) {
        delta_type_t<T> dd = 0;
        if (zigzag_decode<delta_type_t<T>>(data, size, pos, dd) != 0)
            return -1;
        delta_type_t<T> delta = prevDelta + dd;
        T cur = prev + static_cast<T>(delta);
        out[i] = cur;
        prevDelta = delta;
        prev = cur;
    }
    return 0;
}

// ========== EXPLICIT TEMPLATE INSTANTIATIONS ==========

template int delta_of_delta_encode<int32_t>(const int32_t*, std::size_t, std::vector<std::byte>&);
template int delta_of_delta_decode<int32_t>(const std::byte*, std::size_t, std::size_t, std::vector<int32_t>&);
template int delta_of_delta_encode<int64_t>(const int64_t*, std::size_t, std::vector<std::byte>&);
template int delta_of_delta_decode<int64_t>(const std::byte*, std::size_t, std::size_t, std::vector<int64_t>&);
template int delta_of_delta_encode<uint32_t>(const uint32_t*, std::size_t, std::vector<std::byte>&);
template int delta_of_delta_decode<uint32_t>(const std::byte*, std::size_t, std::size_t, std::vector<uint32_t>&);
template int delta_of_delta_encode<uint64_t>(const uint64_t*, std::size_t, std::vector<std::byte>&);
template int delta_of_delta_decode<uint64_t>(const std::byte*, std::size_t, std::size_t, std::vector<uint64_t>&);

} // namespace Compression
