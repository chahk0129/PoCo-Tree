#pragma once

#include "compression/primitives.h"

// ---- Delta-of-delta ----
// For monotonic sequences, encode second differences:
//   d0 = x0
//   d1 = x1 - x0
//   ddi = (xi - x{i-1}) - (x{i-1} - x{i-2})
// Encode as signed integers using ZigZag + varints.

namespace Compression {

int delta_of_delta_u64_encode(const uint64_t* data, std::size_t n, std::vector<std::byte>& out);
int delta_of_delta_u64_decode(const std::byte* data, std::size_t size, std::size_t n, std::vector<uint64_t>& out);

// Generic delta-of-delta encoding for monotonic sequences
template <typename T>
int delta_of_delta_encode(const T* data, std::size_t n, std::vector<std::byte>& out);

template <typename T>
int delta_of_delta_decode(const std::byte* data, std::size_t size, std::size_t n, std::vector<T>& out);

} // namespace Compression
