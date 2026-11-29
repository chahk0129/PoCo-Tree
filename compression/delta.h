#pragma once

#include "compression/primitives.h"

// ---- Delta ----
// Encode deltas: d[i] = x[i] - x[i-1] with d[0] = x[0].
// Deltas are encoded as unsigned varints. Simple, general-purpose baseline codec.

namespace Compression {

int delta_u64_encode(const uint64_t* data, std::size_t n, std::vector<std::byte>& out);
int delta_u64_decode(const std::byte* data, std::size_t size, std::size_t n, std::vector<uint64_t>& out);

// Generic delta encoding: d[i] = x[i] - x[i-1] with d[0] = x[0]
template <typename T>
int delta_encode(const T* data, std::size_t n, std::vector<std::byte>& out);

template <typename T>
int delta_decode(const std::byte* data, std::size_t size, std::size_t n, std::vector<T>& out);

} // namespace Compression
