#include "compression/delta.h"

namespace Compression {

int delta_u64_encode(const uint64_t* data, size_t n, std::vector<std::byte>& out) {
    if (!data && n != 0)
        return -1;
    out.clear();
    out.reserve(n * 2);

    uint64_t prev = 0;
    for (size_t i=0; i<n; i++) {
        uint64_t cur = data[i];
        uint64_t d = (i == 0) ? cur : (cur - prev);
        varint_u64_encode(d, out);
        prev = cur;
    }
    return 0;
}

int delta_u64_decode(const std::byte* data, size_t size, size_t n, std::vector<uint64_t>& out) {
    if (!data && size != 0)
        return -1;
    out.clear();
    out.resize(n);

    size_t pos = 0;
    uint64_t prev = 0;
    for (size_t i=0; i<n; i++) {
        uint64_t d = 0;
        if (varint_u64_decode(data, size, pos, d) != 0)
            return -1;
        uint64_t cur = (i == 0) ? d : (prev + d);
        out[i] = cur;
        prev = cur;
    }
    return 0;
}

} // namespace Compression

// ========== GENERIC TEMPLATE IMPLEMENTATIONS ==========

namespace Compression {

// ---- Generic Delta Encoding ----
template <typename T>
int delta_encode(const T* data, std::size_t n, std::vector<std::byte>& out) {
    if (!data && n != 0)
        return -1;
    out.clear();
    out.reserve(n * sizeof(T));

    T prev = 0;
    for (std::size_t i = 0; i < n; i++) {
        T cur = data[i];
        T d = (i == 0) ? cur : (cur - prev);
        varint_encode<T>(d, out);
        prev = cur;
    }
    return 0;
}

template <typename T>
int delta_decode(const std::byte* data, std::size_t size, std::size_t n, std::vector<T>& out) {
    if (!data && size != 0)
        return -1;
    out.clear();
    out.resize(n);

    std::size_t pos = 0;
    T prev = 0;
    for (std::size_t i = 0; i < n; i++) {
        T d = 0;
        if (varint_decode<T>(data, size, pos, d) != 0)
            return -1;
        T cur = (i == 0) ? d : (prev + d);
        out[i] = cur;
        prev = cur;
    }
    return 0;
}

// ========== EXPLICIT TEMPLATE INSTANTIATIONS ==========

template int delta_encode<int32_t>(const int32_t*, std::size_t, std::vector<std::byte>&);
template int delta_decode<int32_t>(const std::byte*, std::size_t, std::size_t, std::vector<int32_t>&);
template int delta_encode<int64_t>(const int64_t*, std::size_t, std::vector<std::byte>&);
template int delta_decode<int64_t>(const std::byte*, std::size_t, std::size_t, std::vector<int64_t>&);
template int delta_encode<uint32_t>(const uint32_t*, std::size_t, std::vector<std::byte>&);
template int delta_decode<uint32_t>(const std::byte*, std::size_t, std::size_t, std::vector<uint32_t>&);
template int delta_encode<uint64_t>(const uint64_t*, std::size_t, std::vector<std::byte>&);
template int delta_decode<uint64_t>(const std::byte*, std::size_t, std::size_t, std::vector<uint64_t>&);

} // namespace Compression
