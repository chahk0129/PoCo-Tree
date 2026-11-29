#include "compression/delta_bitpack.h"

namespace Compression {

int dbp_u64_encode(const uint64_t* data, std::size_t n, std::vector<std::byte>& out) {
    if (!data && n != 0)
        return -1;
    return dbp_u64_encode_from(data, n, out);
}

int dbp_u64_decode(const std::byte* data, std::size_t size, std::size_t n, std::vector<uint64_t>& out) {
    out.clear();
    out.resize(n);
    if (n == 0)
        return 0;
    if (dbp_u64_decode_to(data, size, n, out.begin()) != 0) {
        out.clear();
        return -1;
    }
    return 0;
}

int dbp_u64_decode_from(const std::byte* data, std::size_t size, std::size_t n,
                        std::size_t skipCount, std::vector<uint64_t>& out) {
    out.clear();
    if (skipCount >= n)
        return 0;
    if (dbp_check(data, size, n) != 0)
        return -1;
    out.resize(n - skipCount);
    const unsigned w = dbp_width(data);
    const std::byte* slots = data + kDBPHeaderSize;
    const std::size_t slotBytes = size - kDBPHeaderSize;
    uint64_t x = dbp_first_value(data);
    std::size_t i = 1, bit = 0;
    for (; i <= skipCount; ++i, bit += w)
        x += bitunpack_u64(slots, slotBytes, bit, w);
    // x is now element skipCount
    out[0] = x;
    for (std::size_t k = 1; i < n; ++i, ++k, bit += w) {
        x += bitunpack_u64(slots, slotBytes, bit, w);
        out[k] = x;
    }
    return 0;
}

uint64_t dbp_u64_first(const std::byte* data, std::size_t size) {
    (void)size;
    return dbp_first_value(data);
}

uint64_t dbp_u64_last(const std::byte* data, std::size_t size, std::size_t n) {
    const unsigned w = dbp_width(data);
    const std::byte* slots = data + kDBPHeaderSize;
    const std::size_t slotBytes = size - kDBPHeaderSize;
    uint64_t x = dbp_first_value(data);
    std::size_t bit = 0;
    for (std::size_t i = 1; i < n; ++i, bit += w)
        x += bitunpack_u64(slots, slotBytes, bit, w);
    return x;
}

SeekResult dbp_u64_seek(const std::byte* data, std::size_t size, std::size_t n, uint64_t key) {
    if (n == 0)
        return {0, false};
    if (dbp_check(data, size, n) != 0)
        return {n, false};
    uint64_t x = dbp_first_value(data);
    if (key <= x)
        return {0, x == key};
    const unsigned w = dbp_width(data);
    const std::byte* slots = data + kDBPHeaderSize;
    const std::size_t slotBytes = size - kDBPHeaderSize;
    std::size_t bit = 0;
    for (std::size_t i = 1; i < n; ++i, bit += w) {
        x += bitunpack_u64(slots, slotBytes, bit, w);
        if (x >= key)
            return {i, x == key};
    }
    return {n, false};
}

// ---- IncrementalDBPEncoder ----

void IncrementalDBPEncoder::reset() {
    out.clear();
    n = 0;
    last = 0;
    w = 0;
}

// Re-lays the n-1 stored slots out at width newW, in place. Growing walks backward and shrinking
// walks forward, so a slot's new position never overlaps a not-yet-moved slot's old one.
void IncrementalDBPEncoder::repack(unsigned newW) {
    if (n >= 2 && newW != w) {
        const std::size_t slots = n - 1;
        const std::size_t newSize = dbp_size(n, newW);
        if (newW > w) {
            out.resize(newSize, std::byte{0});
            std::byte* s = out.data() + kDBPHeaderSize;
            const std::size_t sb = out.size() - kDBPHeaderSize;
            for (std::size_t i = slots; i >= 1; --i)
                bitpack_u64(s, sb, (i - 1) * newW, newW, bitunpack_u64(s, sb, (i - 1) * w, w));
        } else {
            std::byte* s = out.data() + kDBPHeaderSize;
            const std::size_t sb = out.size() - kDBPHeaderSize;
            for (std::size_t i = 1; i <= slots; ++i)
                bitpack_u64(s, sb, (i - 1) * newW, newW, bitunpack_u64(s, sb, (i - 1) * w, w));
            out.resize(newSize);
        }
    }
    w = newW;
    if (n >= 1) {
        out[8] = static_cast<std::byte>(w);
        dbp_clear_pad(out, n, w);
    }
}

void IncrementalDBPEncoder::append(uint64_t value) {
    if (n == 0) {
        out.assign(kDBPHeaderSize, std::byte{0});
        store_u64_le(out.data(), value);
        last = value;
        w = 0;
        n = 1;
        return;
    }
    assert(value >= last && "DBP requires sorted input");
    const uint64_t d = value - last;
    const unsigned need = bit_width_u64(d);
    if (need > w)
        repack(need);
    out.resize(dbp_size(n + 1, w), std::byte{0});
    bitor_u64(out.data() + kDBPHeaderSize, out.size() - kDBPHeaderSize, (n - 1) * w, w, d);
    last = value;
    ++n;
}

void IncrementalDBPEncoder::undoLast() {
    assert(n > 0);
    if (n == 1) {
        reset();
        return;
    }
    const uint64_t d = dbp_slot(out.data(), out.size(), w, n - 1);
    last -= d;
    --n;
    out.resize(dbp_size(n, w));
    dbp_clear_pad(out, n, w);
    if (w > 0 && bit_width_u64(d) == w) {
        // The removed delta may have been the only one this wide.
        uint64_t all = 0;
        for (std::size_t i = 1; i < n; ++i)
            all |= dbp_slot(out.data(), out.size(), w, i);
        const unsigned need = bit_width_u64(all);
        if (need < w)
            repack(need);
    }
}

void IncrementalDBPEncoder::adopt(const std::byte* data, std::size_t size, std::size_t k,
                                  uint64_t lastValue, uint64_t deltaOr) {
    n = k;
    last = lastValue;
    w = bit_width_u64(deltaOr);
    const unsigned pageW = dbp_width(data);
    if (w == pageW) {
        out.assign(data, data + dbp_size(n, w));
        dbp_clear_pad(out, n, w);
        return;
    }
    // Cutting the page narrowed the width: repack the prefix's slots at the narrower width.
    out.assign(dbp_size(n, w), std::byte{0});
    store_u64_le(out.data(), dbp_first_value(data));
    out[8] = static_cast<std::byte>(w);
    const std::byte* src = data + kDBPHeaderSize;
    const std::size_t srcBytes = size - kDBPHeaderSize;
    std::byte* dst = out.data() + kDBPHeaderSize;
    const std::size_t dstBytes = out.size() - kDBPHeaderSize;
    for (std::size_t i = 1; i < n; ++i)
        bitor_u64(dst, dstBytes, (i - 1) * w, w, bitunpack_u64(src, srcBytes, (i - 1) * pageW, pageW));
}

void IncrementalDBPEncoder::resumeFrom(const std::byte* data, std::size_t size, std::size_t existingCount) {
    if (existingCount == 0) {
        reset();
        return;
    }
    const unsigned pageW = dbp_width(data);
    const std::byte* slots = data + kDBPHeaderSize;
    const std::size_t slotBytes = size - kDBPHeaderSize;
    uint64_t x = dbp_first_value(data), all = 0;
    std::size_t bit = 0;
    for (std::size_t i = 1; i < existingCount; ++i, bit += pageW) {
        const uint64_t d = bitunpack_u64(slots, slotBytes, bit, pageW);
        x += d;
        all |= d;
    }
    adopt(data, size, existingCount, x, all);
}

SeekResult IncrementalDBPEncoder::seekOrResume(const std::byte* data, std::size_t size, std::size_t existingCount, uint64_t key) {
    if (existingCount == 0) {
        reset();
        return {0, false};
    }
    if (dbp_check(data, size, existingCount) != 0)
        return {existingCount, false};
    uint64_t x = dbp_first_value(data);
    if (key <= x)
        return {0, x == key};
    const unsigned pageW = dbp_width(data);
    const std::byte* slots = data + kDBPHeaderSize;
    const std::size_t slotBytes = size - kDBPHeaderSize;
    uint64_t all = 0;
    std::size_t bit = 0;
    for (std::size_t i = 1; i < existingCount; ++i, bit += pageW) {
        const uint64_t d = bitunpack_u64(slots, slotBytes, bit, pageW);
        x += d;
        if (x >= key)
            return {i, x == key};
        all |= d;
    }
    adopt(data, size, existingCount, x, all);
    return {existingCount, false};
}

} // namespace Compression
