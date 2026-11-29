#pragma once

// FITing-Tree segment, based on the disk-based FITing-Tree reference's segmentation code (itself
// a modified copy of PGM-index's piecewise_linear_model.hpp -- see index/pgm/segment.h's header
// comment). Reuses index/pgm's PGM::OptimalPiecewiseLinearModel (the actual convex-hull PLA fitting algorithm is identical;
// FITing-tree's only real difference is what each finished segment remembers about itself) --
// no algorithm is duplicated here, only the small bookkeeping the reference added on top.
//
// Where this differs from index/pgm/segment.h's Segment<K>: a FITing-tree segment covers a
// bounded, contiguous range [start, end] of the sorted input (its own dedicated block range on
// disk), not a whole flat level -- so its intercept is stored *relative to `start`* (predicts a
// key's offset WITHIN the segment's own range), and it carries [start, end] explicitly. There's
// no trailing sentinel segment either (unlike PGM's flat-level design): the reference's own
// segmentation code has that sentinel-adding logic commented out, because a real B-tree (here:
// index/stx_btree's machinery) navigates key -> segment and already
// handles "which segment for key X" including the boundary/last-segment case on its own.

#include "index/pgm/segment.h"
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <vector>

namespace FITingTree {

// A segment covering the contiguous range [start, end] (inclusive, absolute indices into the
// full sorted input) -- the FITing-tree analog of one or more B+-tree leaf pages compacted into
// a single descriptor. `operator()` predicts a key's offset *within this segment's own range*,
// not its global rank.
template <typename K, typename Floating = float>
struct Segment {
    K key;
    Floating slope;
    int32_t intercept; // relative to `start` -- see file header
    int32_t start;      // absolute index into the full sorted input
    int32_t end;         // absolute index (inclusive)

    Segment() = default;
    Segment(K key, Floating slope, int32_t intercept, int32_t start, int32_t end)
        : key(key), slope(slope), intercept(intercept), start(start), end(end) {}

    int32_t count() const { return end - start + 1; }

    // Approximate offset within [0, count()) for key k, assuming k falls within this segment.
    size_t operator()(const K& k) const {
        auto pos = static_cast<int64_t>(slope * (k - key)) + intercept;
        return pos > 0 ? static_cast<size_t>(pos) : 0ull;
    }
} __attribute__((packed));

// Builds segments covering the sorted range [first, last) -- same duplicate-key handling and
// underlying PLA fit as index/pgm/segment.h's buildSegments, but each Segment<K> additionally
// records the exact [start,end] range it covers and a start-relative intercept (mirrors the
// reference's `Seg` construction from a CanonicalSegment exactly: `intercept = cs_intercept -
// cs.get_start_index()`). No trailing sentinel -- see file header.
template <typename K, typename RandomIt>
std::vector<Segment<K>> buildSegments(RandomIt first, RandomIt last, size_t epsilon) {
    std::vector<Segment<K>> segments;
    size_t n = static_cast<size_t>(std::distance(first, last));
    if (n == 0)
        return segments;
    segments.reserve(epsilon > 0 ? n / (epsilon * epsilon) + 2 : n / 16 + 2);

    using Model = PGM::OptimalPiecewiseLinearModel<K, size_t>;
    Model opt(epsilon);

    auto emit = [&](const auto& cs, size_t startIdx, size_t endIdx) {
        K key = cs.get_first_x();
        auto [slope, interceptAbs] = cs.get_floating_point_segment(key);
        // Reference: intercept stored relative to the segment's own start index, so the model
        // predicts an offset within [0, count()) rather than a global rank.
        long double intercept = interceptAbs - static_cast<long double>(startIdx);
        if (intercept > std::numeric_limits<int32_t>::max() || intercept < std::numeric_limits<int32_t>::min())
            throw std::overflow_error("FITingTree segment intercept overflow -- segment too large for int32_t");
        segments.emplace_back(key, static_cast<float>(slope), static_cast<int32_t>(intercept),
                               static_cast<int32_t>(startIdx), static_cast<int32_t>(endIdx));
    };

    K prevKey = first[0];
    opt.add_point(prevKey, 0);
    size_t startIdx = 0;
    for (size_t i = 1; i < n; ++i) {
        K x = first[i];
        // Duplicate-key adjustment -- identical in spirit to index/pgm/segment.h's buildSegments:
        // at the end of a run of duplicates equal to x = first[i] such that x+1 != first[i+1],
        // map the unused keys x+1..first[i+1]-1 to rank i too, so the fitted model stays
        // consistent with a strictly-increasing-x requirement.
        bool flag = i + 1 < n && x == first[i - 1] && x != first[i + 1] && x + 1 != first[i + 1];
        K adjKey = static_cast<K>(x + (flag ? 1 : 0));
        if (adjKey == prevKey)
            continue;
        prevKey = adjKey;
        if (!opt.add_point(prevKey, i)) {
            emit(opt.get_segment(startIdx, i - 1), startIdx, i - 1);
            startIdx = i;
            opt.add_point(prevKey, i);
        }
    }
    emit(opt.get_segment(startIdx, n - 1), startIdx, n - 1);
    return segments;
}

} // namespace FITingTree
