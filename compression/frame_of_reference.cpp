#include "compression/frame_of_reference.h"

namespace Compression {

int for_u64_encode(const uint64_t* data, std::size_t n, std::vector<std::byte>& out) {
    if (!data && n != 0)
        return -1;
    return for_u64_encode_from(data, n, out);
}

int for_u64_decode(const std::byte* data, std::size_t size, std::size_t n, std::vector<uint64_t>& out) {
    out.clear();
    out.resize(n);
    if (n == 0)
        return 0;
    if (for_u64_decode_to(data, size, n, out.begin()) != 0) {
        out.clear();
        return -1;
    }
    return 0;
}

int for_u64_decode_from(const std::byte* data, std::size_t size, std::size_t n,
                        std::size_t skipCount, std::vector<uint64_t>& out) {
    out.clear();
    if (skipCount >= n)
        return 0;
    if (for_check(data, size, n) != 0)
        return -1;
    out.resize(n - skipCount);
    const uint64_t base = for_base(data);
    const unsigned w = for_width(data);
    const std::byte* slots = data + kFORHeaderSize;
    const std::size_t slotBytes = size - kFORHeaderSize;
    std::size_t i = skipCount, k = 0;
    if (i == 0) {
        out[k++] = base;
        i = 1;
    }
    for (std::size_t bit = (i - 1) * w; i < n; ++i, ++k, bit += w)
        out[k] = base + bitunpack_u64(slots, slotBytes, bit, w);
    return 0;
}

uint64_t for_u64_first(const std::byte* data, std::size_t size) {
    (void)size;
    return for_base(data);
}

uint64_t for_u64_last(const std::byte* data, std::size_t size, std::size_t n) {
    return for_u64_at(data, size, n - 1);
}

SeekResult for_u64_seek_offset(const std::byte* data, std::size_t size, std::size_t n, uint64_t target, std::size_t lo) {
    const unsigned w = for_width(data);
    std::size_t left = lo < 1 ? 1 : lo, right = n;
    while (left < right) {
        const std::size_t mid = left + (right - left) / 2;
        if (for_slot(data, size, w, mid) < target)
            left = mid + 1;
        else
            right = mid;
    }
    return {left, left < n && for_slot(data, size, w, left) == target};
}

SeekResult for_u64_seek_from(const std::byte* data, std::size_t size, std::size_t n, uint64_t key, std::size_t lo) {
    if (n == 0)
        return {0, false};
    if (lo >= n || for_check(data, size, n) != 0)
        return {n, false};
    const uint64_t base = for_base(data);
    if (key <= base) // every x[i] >= base >= key, so the answer is lo itself
        return {lo, for_u64_at(data, size, lo) == key};
    return for_u64_seek_offset(data, size, n, key - base, lo);
}

namespace {

// First/last value and count of x[0..start) ++ vals[0..m) ++ x[end..n) -- needs only the edges
// of each segment, so O(1).
struct SpliceShape {
    std::size_t n;
    uint64_t first;
    uint64_t last;
};

SpliceShape splice_shape(const std::byte* data, std::size_t size, std::size_t n,
                         std::size_t start, std::size_t end, const uint64_t* vals, std::size_t m) {
    SpliceShape s{n - (end - start) + m, 0, 0};
    if (s.n == 0)
        return s;
    if (start > 0)
        s.first = for_base(data);
    else if (m > 0)
        s.first = vals[0];
    else
        s.first = for_u64_at(data, size, end);
    if (end < n)
        s.last = for_u64_at(data, size, n - 1);
    else if (m > 0)
        s.last = vals[m - 1];
    else
        s.last = for_u64_at(data, size, start - 1);
    return s;
}

} // namespace

std::size_t for_u64_splice_size(const std::byte* data, std::size_t size, std::size_t n,
                                std::size_t start, std::size_t end, const uint64_t* vals, std::size_t m) {
    const SpliceShape s = splice_shape(data, size, n, start, end, vals, m);
    return for_size_for(s.first, s.last, s.n);
}

int for_u64_splice(const std::byte* data, std::size_t size, std::size_t n,
                   std::size_t start, std::size_t end, const uint64_t* vals, std::size_t m,
                   std::vector<std::byte>& out) {
    assert(start <= end && end <= n);
    if (n > 0 && for_check(data, size, n) != 0)
        return -1;
    const SpliceShape s = splice_shape(data, size, n, start, end, vals, m);
    if (s.n == 0) {
        out.clear();
        return 0;
    }
    const unsigned newW = bit_width_u64(s.last - s.first);

    if (start >= 1 && newW == for_width(data)) {
        // Fast path: base (x[0], kept since start >= 1) and width both unchanged, so every
        // untouched slot's packed bits are still valid -- copy them, don't unpack them.
        const unsigned w = newW;
        const uint64_t base = s.first;
        // Every bit of the result is written below (prefix, new slots, suffix, then the pad), so
        // the buffer needs no zero-fill pass first.
        out.resize(for_size(s.n, w));
        store_u64_le(out.data(), base);
        out[8] = static_cast<std::byte>(w);
        std::byte* dst = out.data() + kFORHeaderSize;
        const std::size_t dstBytes = out.size() - kFORHeaderSize;
        const std::byte* src = data + kFORHeaderSize;
        const std::size_t srcBytes = size - kFORHeaderSize;

        // Prefix x[1..start): same bit positions in both streams. Its partial last byte is copied
        // whole; the bits above the prefix are overwritten next.
        const std::size_t prefixBits = (start - 1) * w;
        std::memcpy(dst, src, (prefixBits + 7) / 8);

        // New slots x'[start..start+m).
        std::size_t bit = prefixBits;
        for (std::size_t k = 0; k < m; ++k, bit += w)
            bitpack_u64(dst, dstBytes, bit, w, vals[k] - base);

        // Suffix x[end..n), shifted as one bit run.
        bitcopy(dst, dstBytes, bit, src, srcBytes, (end - 1) * w, (n - end) * w);
        for_clear_pad(out, s.n, w);
        return 0;
    }

    // Slow path: base or width changed -- one rebase pass over every value (x[0] can only change
    // when start == 0, the width only when an edge value changes).
    std::size_t j = 0;
    for_u64_build(out, s.n, s.first, s.last, [&]() {
        const std::size_t idx = j++;
        if (idx < start)
            return for_u64_at(data, size, idx);
        if (idx < start + m)
            return vals[idx - start];
        return for_u64_at(data, size, end + (idx - start - m));
    });
    return 0;
}

std::size_t for_u64_insert_shifted(std::byte* data, std::size_t size, std::size_t n, std::size_t pos,
                                   uint64_t val, std::size_t shift, std::size_t capacity) {
    if (n == 0 || pos == 0 || pos > n || for_check(data, size, n) != 0)
        return 0;
    const unsigned w = for_width(data);
    const uint64_t base = for_base(data);
    const uint64_t last = pos == n ? val : for_u64_at(data, size, n - 1);
    if (bit_width_u64(last - base) != w)
        return 0; // the new value widens the slots: every slot must be repacked, not shifted
    const std::size_t newSize = for_size(n + 1, w);
    assert(capacity >= shift + newSize && capacity >= size);
    // Bit moves are bounded by the whole buffer, not the stream: they never alter bits outside
    // their destination range, and the slack lets them run word-at-a-time up to the very end.
    const std::size_t cap = capacity;
    const std::size_t prefixBits = (pos - 1) * w;
    const std::size_t prefixBytes = kFORHeaderSize + prefixBits / 8; // header + whole prefix bytes

    // Suffix x[pos..n) first: it moves up by `shift` bytes plus one slot, and the header/prefix
    // move below lands on its old bytes.
    bitmove(data, cap, (kFORHeaderSize + shift) * 8 + prefixBits + w,
            data, cap, kFORHeaderSize * 8 + prefixBits, (n - pos) * w);
    // Header + prefix x[1..pos): the prefix's sub-byte tail (masked, so the suffix bits already
    // sharing its destination byte stay intact), then the whole bytes below it as one byte move
    // (shift is whole bytes) -- in that order, since the byte move lands on the tail's old byte.
    bitmove(data, cap, (prefixBytes + shift) * 8, data, cap, prefixBytes * 8, prefixBits & 7);
    std::memmove(data + shift, data, prefixBytes);
    // The new slot, then the pad bits after the last slot (stale bytes from the old layout).
    std::byte* out = data + shift;
    bitpack_u64(out + kFORHeaderSize, cap - shift - kFORHeaderSize, prefixBits, w, val - base);
    const std::size_t bits = n * w;
    if (bits & 7)
        out[kFORHeaderSize + bits / 8] &= static_cast<std::byte>(low_mask_u64(static_cast<unsigned>(bits & 7)));
    return newSize;
}

int for_u64_slice(const std::byte* data, std::size_t size, std::size_t n,
                  std::size_t from, std::size_t to, std::vector<std::byte>& out) {
    assert(from <= to && to <= n);
    if (n > 0 && for_check(data, size, n) != 0)
        return -1;
    const std::size_t cnt = to - from;
    if (cnt == 0) {
        out.clear();
        return 0;
    }
    const uint64_t first = for_u64_at(data, size, from);
    const uint64_t last = for_u64_at(data, size, to - 1);
    const unsigned newW = bit_width_u64(last - first);
    if (from == 0 && newW == for_width(data)) {
        out.assign(data, data + for_size(cnt, newW));
        for_clear_pad(out, cnt, newW);
        return 0;
    }
    std::size_t i = from;
    for_u64_build(out, cnt, first, last, [&]() { return for_u64_at(data, size, i++); });
    return 0;
}

int for_u64_concat(const std::byte* a, std::size_t aSize, std::size_t na,
                   const std::byte* b, std::size_t bSize, std::size_t nb,
                   std::vector<std::byte>& out) {
    if ((na > 0 && for_check(a, aSize, na) != 0) || (nb > 0 && for_check(b, bSize, nb) != 0))
        return -1;
    const std::size_t total = na + nb;
    if (total == 0) {
        out.clear();
        return 0;
    }
    const uint64_t first = na > 0 ? for_base(a) : for_base(b);
    const uint64_t last = nb > 0 ? for_u64_at(b, bSize, nb - 1) : for_u64_at(a, aSize, na - 1);
    std::size_t i = 0;
    for_u64_build(out, total, first, last, [&]() {
        const std::size_t idx = i++;
        return idx < na ? for_u64_at(a, aSize, idx) : for_u64_at(b, bSize, idx - na);
    });
    return 0;
}

// ---- IncrementalFOREncoder ----

void IncrementalFOREncoder::reset() {
    out.clear();
    n = 0;
    base = 0;
    w = 0;
}

// Re-lays the n-1 stored slots out at width newW, in place. Growing walks backward and shrinking
// walks forward, so a slot's new position never overlaps a not-yet-moved slot's old one.
void IncrementalFOREncoder::repack(unsigned newW) {
    if (n >= 2 && newW != w) {
        const std::size_t slots = n - 1;
        const std::size_t newSize = for_size(n, newW);
        if (newW > w) {
            out.resize(newSize, std::byte{0});
            std::byte* s = out.data() + kFORHeaderSize;
            const std::size_t sb = out.size() - kFORHeaderSize;
            for (std::size_t i = slots; i >= 1; --i)
                bitpack_u64(s, sb, (i - 1) * newW, newW, bitunpack_u64(s, sb, (i - 1) * w, w));
        } else {
            std::byte* s = out.data() + kFORHeaderSize;
            const std::size_t sb = out.size() - kFORHeaderSize;
            for (std::size_t i = 1; i <= slots; ++i)
                bitpack_u64(s, sb, (i - 1) * newW, newW, bitunpack_u64(s, sb, (i - 1) * w, w));
            out.resize(newSize);
        }
    }
    w = newW;
    if (n >= 1) {
        out[8] = static_cast<std::byte>(w);
        for_clear_pad(out, n, w);
    }
}

void IncrementalFOREncoder::append(uint64_t value) {
    if (n == 0) {
        out.assign(kFORHeaderSize, std::byte{0});
        store_u64_le(out.data(), value);
        base = value;
        w = 0;
        n = 1;
        return;
    }
    const uint64_t off = value - base;
    const unsigned need = bit_width_u64(off);
    if (need > w)
        repack(need);
    out.resize(for_size(n + 1, w), std::byte{0});
    bitor_u64(out.data() + kFORHeaderSize, out.size() - kFORHeaderSize, (n - 1) * w, w, off);
    ++n;
}

void IncrementalFOREncoder::undoLast() {
    assert(n > 0);
    if (n == 1) {
        reset();
        return;
    }
    --n;
    out.resize(for_size(n, w));
    for_clear_pad(out, n, w);
    const uint64_t lastOff = n >= 2 ? for_slot(out.data(), out.size(), w, n - 1) : 0;
    const unsigned need = bit_width_u64(lastOff);
    if (need < w)
        repack(need);
}

void IncrementalFOREncoder::resumeFrom(const std::byte* data, std::size_t size, std::size_t existingCount) {
    if (existingCount == 0) {
        reset();
        return;
    }
    base = for_base(data);
    const unsigned pageW = for_width(data);
    n = existingCount;
    const uint64_t lastOff = n >= 2 ? for_slot(data, size, pageW, n - 1) : 0;
    w = bit_width_u64(lastOff);
    if (w == pageW) {
        out.assign(data, data + for_size(n, w));
        for_clear_pad(out, n, w);
        return;
    }
    // Cutting the page narrowed the width: repack the prefix's slots at the narrower width.
    out.assign(for_size(n, w), std::byte{0});
    store_u64_le(out.data(), base);
    out[8] = static_cast<std::byte>(w);
    const std::byte* src = data + kFORHeaderSize;
    const std::size_t srcBytes = size - kFORHeaderSize;
    std::byte* dst = out.data() + kFORHeaderSize;
    const std::size_t dstBytes = out.size() - kFORHeaderSize;
    for (std::size_t i = 1; i < n; ++i)
        bitor_u64(dst, dstBytes, (i - 1) * w, w, bitunpack_u64(src, srcBytes, (i - 1) * pageW, pageW));
}

SeekResult IncrementalFOREncoder::seekOrResume(const std::byte* data, std::size_t size, std::size_t existingCount, uint64_t key) {
    const SeekResult r = for_u64_seek(data, size, existingCount, key);
    if (!r.found && r.index == existingCount)
        resumeFrom(data, size, existingCount);
    return r;
}

// ---- Generic template implementations ----

template <typename T>
int frame_of_reference_encode(const T* data, std::size_t n, std::vector<std::byte>& out) {
    if (!data && n != 0)
        return -1;
    struct CastingView {
        const T* p;
        uint64_t operator[](std::size_t i) const { return static_cast<uint64_t>(p[i]); }
    };
    return for_u64_encode_from(CastingView{data}, n, out);
}

template <typename T>
int frame_of_reference_decode(const std::byte* data, std::size_t size, std::size_t n, std::vector<T>& out) {
    out.clear();
    out.resize(n);
    if (n == 0)
        return 0;
    struct CastingOutIt {
        T* p;
        CastingOutIt& operator*() { return *this; }
        CastingOutIt& operator++() { return *this; }
        CastingOutIt& operator++(int) { return *this; }
        CastingOutIt& operator=(uint64_t v) { *p++ = static_cast<T>(v); return *this; }
    };
    if (for_u64_decode_to(data, size, n, CastingOutIt{out.data()}) != 0) {
        out.clear();
        return -1;
    }
    return 0;
}

template int frame_of_reference_encode<int32_t>(const int32_t*, std::size_t, std::vector<std::byte>&);
template int frame_of_reference_decode<int32_t>(const std::byte*, std::size_t, std::size_t, std::vector<int32_t>&);
template int frame_of_reference_encode<int64_t>(const int64_t*, std::size_t, std::vector<std::byte>&);
template int frame_of_reference_decode<int64_t>(const std::byte*, std::size_t, std::size_t, std::vector<int64_t>&);
template int frame_of_reference_encode<uint32_t>(const uint32_t*, std::size_t, std::vector<std::byte>&);
template int frame_of_reference_decode<uint32_t>(const std::byte*, std::size_t, std::size_t, std::vector<uint32_t>&);
template int frame_of_reference_encode<uint64_t>(const uint64_t*, std::size_t, std::vector<std::byte>&);
template int frame_of_reference_decode<uint64_t>(const std::byte*, std::size_t, std::size_t, std::vector<uint64_t>&);

} // namespace Compression
