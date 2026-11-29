#pragma once

// Ported (with adjustments noted below) from PGM-index's (https://github.com/gvinciguerra/PGM-index)
// include/pgm/piecewise_linear_model.hpp and the segment-building portion of
// include/pgm/pgm_index.hpp (Apache License 2.0 -- see index/pgm/pgm/LICENSE for the original
// license text).
//
// This file is deliberately storage-model-agnostic: it builds an in-memory segments array from a
// sorted run of (key, rank) points and does no file I/O at all, so it's reused unchanged by the
// native port regardless of how the resulting segments get paged to disk (that part lives in
// tree.cpp/level.h, built against this repo's own FileManager/PageTable/Buffer<K>).
//
// Deviations from upstream:
//  - EpsilonRecursive is dropped: each level's PGM index here is a single flat sorted array of
//    Segments (searched with upper_bound), not upstream's recursive index-over-the-index. Upstream
//    builds the recursive index to avoid a large in-memory linear/binary scan over the segments
//    vector; on disk that scan is already a page-bounded operation (segments are tiny structs, a
//    page holds many), so the recursive index's main benefit doesn't carry over the same way here.
//    Can be added later as a genuinely separate enhancement without touching this file's shape.
//  - make_segmentation_par (OpenMP-parallel variant) is dropped for this first cut; only the
//    sequential make_segmentation is ported. Segment construction happens during a level merge,
//    off the request path, so single-threaded build is an acceptable starting point.
//  - Floating is fixed to `float` (upstream's own default) rather than kept as a template knob.

#include <cstdint>
#include <limits>
#include <stdexcept>
#include <type_traits>
#include <vector>

namespace PGM {

// Widened signed type used for slope/intercept arithmetic during segment construction --
// large enough that (key - key) and (rank - rank) differences never overflow.
template <typename T>
using LargeSigned = typename std::conditional_t<std::is_floating_point_v<T>,
                                                  long double,
                                                  std::conditional_t<(sizeof(T) < 8), int64_t, __int128>>;

// The on-disk/in-memory unit of a PGM index: approximates the rank (position in the sorted key
// array) of any key in [this->key, next segment's key) as slope * (k - key) + intercept.
template <typename K, typename Floating = float>
struct Segment {
    K key;             // first key this segment covers
    Floating slope;
    int32_t intercept;

    Segment() = default;
    Segment(K key, Floating slope, int32_t intercept) : key(key), slope(slope), intercept(intercept) {}
    // Sentinel "end" segment appended after the last real segment of a level: covers no real key,
    // just carries `n` (the level's item count) as its intercept so lookups past the last key
    // still get a valid (out-of-range) position estimate to clamp against.
    explicit Segment(size_t n) : key(std::numeric_limits<K>::max()), slope(0), intercept(static_cast<int32_t>(n)) {}

    friend bool operator<(const Segment& s, const K& k) { return s.key < k; }
    friend bool operator<(const K& k, const Segment& s) { return k < s.key; }
    friend bool operator<(const Segment& s, const Segment& t) { return s.key < t.key; }

    // Approximate position of key k, assuming k falls within this segment's coverage.
    size_t operator()(const K& k) const {
        auto pos = static_cast<int64_t>(slope * (k - key)) + intercept;
        return pos > 0 ? static_cast<size_t>(pos) : 0ull;
    }
} __attribute__((packed));

// Incremental optimal piecewise-linear-model fitter (the actual "PGM" algorithm): consumes
// (x, y) points one at a time in increasing x order, maintaining the convex hull of the
// epsilon-widened feasible region; add_point returns false exactly when no single line can any
// longer pass within epsilon of every y seen so far, at which point the caller must call
// get_segment() to close out the current segment and start a new one at the same point.
template <typename X, typename Y>
class OptimalPiecewiseLinearModel {
private:
    using SX = LargeSigned<X>;
    using SY = LargeSigned<Y>;

    struct Slope {
        SX dx{};
        SY dy{};

        bool operator<(const Slope& p) const { return dy * p.dx < dx * p.dy; }
        bool operator>(const Slope& p) const { return dy * p.dx > dx * p.dy; }
        bool operator==(const Slope& p) const { return dy * p.dx == dx * p.dy; }
        bool operator!=(const Slope& p) const { return dy * p.dx != dx * p.dy; }
        explicit operator long double() const { return dy / (long double)dx; }
    };

    struct Point {
        X x{};
        Y y{};

        Slope operator-(const Point& p) const { return {SX(x) - p.x, SY(y) - p.y}; }
    };

    const Y epsilon;
    std::vector<Point> lower;
    std::vector<Point> upper;
    X first_x = 0;
    X last_x = 0;
    size_t lower_start = 0;
    size_t upper_start = 0;
    size_t points_in_hull = 0;
    Point rectangle[4];

    static auto cross(const Point& O, const Point& A, const Point& B) {
        auto OA = A - O;
        auto OB = B - O;
        return OA.dx * OB.dy - OA.dy * OB.dx;
    }

public:
    class CanonicalSegment;

    explicit OptimalPiecewiseLinearModel(Y epsilon) : epsilon(epsilon), lower(), upper() {
        if (epsilon < 0)
            throw std::invalid_argument("epsilon cannot be negative");
        upper.reserve(1u << 16);
        lower.reserve(1u << 16);
    }

    bool add_point(const X& x, const Y& y) {
        if (points_in_hull > 0 && x <= last_x)
            throw std::logic_error("Points must be increasing by x.");

        last_x = x;
        auto max_y = std::numeric_limits<Y>::max();
        auto min_y = std::numeric_limits<Y>::lowest();
        Point p1{x, y >= max_y - epsilon ? max_y : Y(y + epsilon)};
        Point p2{x, y <= min_y + epsilon ? min_y : Y(y - epsilon)};

        if (points_in_hull == 0) {
            first_x = x;
            rectangle[0] = p1;
            rectangle[1] = p2;
            upper.clear();
            lower.clear();
            upper.push_back(p1);
            lower.push_back(p2);
            upper_start = lower_start = 0;
            ++points_in_hull;
            return true;
        }

        if (points_in_hull == 1) {
            rectangle[2] = p2;
            rectangle[3] = p1;
            upper.push_back(p1);
            lower.push_back(p2);
            ++points_in_hull;
            return true;
        }

        auto slope1 = rectangle[2] - rectangle[0];
        auto slope2 = rectangle[3] - rectangle[1];
        bool outside_line1 = p1 - rectangle[2] < slope1;
        bool outside_line2 = p2 - rectangle[3] > slope2;

        if (outside_line1 || outside_line2) {
            points_in_hull = 0;
            return false;
        }

        if (p1 - rectangle[1] < slope2) {
            auto min = lower[lower_start] - p1;
            auto min_i = lower_start;
            for (auto i = lower_start + 1; i < lower.size(); i++) {
                auto val = lower[i] - p1;
                if (val > min)
                    break;
                min = val;
                min_i = i;
            }

            rectangle[1] = lower[min_i];
            rectangle[3] = p1;
            lower_start = min_i;

            auto end = upper.size();
            for (; end >= upper_start + 2 && cross(upper[end - 2], upper[end - 1], p1) <= 0; --end)
                continue;
            upper.resize(end);
            upper.push_back(p1);
        }

        if (p2 - rectangle[0] > slope1) {
            auto max = upper[upper_start] - p2;
            auto max_i = upper_start;
            for (auto i = upper_start + 1; i < upper.size(); i++) {
                auto val = upper[i] - p2;
                if (val < max)
                    break;
                max = val;
                max_i = i;
            }

            rectangle[0] = upper[max_i];
            rectangle[2] = p2;
            upper_start = max_i;

            auto end = lower.size();
            for (; end >= lower_start + 2 && cross(lower[end - 2], lower[end - 1], p2) >= 0; --end)
                continue;
            lower.resize(end);
            lower.push_back(p2);
        }

        ++points_in_hull;
        return true;
    }

    // startIndex/endIndex: optional, caller-supplied [start,end] range this segment covers in
    // the input sequence -- unused by this file's own buildSegments (always 0,0, harmless), but
    // read by index/fiting_tree/segment.h's buildSegments, which needs each segment to remember
    // its own covered range (FITing-tree segments cover a bounded range of the sorted data, not
    // a whole flat level the way PGM's do). Purely additive:
    // default-argument overload, no change to any existing call site's behavior.
    CanonicalSegment get_segment(size_t startIndex = 0, size_t endIndex = 0) {
        if (points_in_hull == 1)
            return CanonicalSegment(rectangle[0], rectangle[1], first_x, startIndex, endIndex);
        return CanonicalSegment(rectangle, first_x, startIndex, endIndex);
    }

    void reset() {
        points_in_hull = 0;
        lower.clear();
        upper.clear();
    }
};

// A finished segment expressed as the feasible rectangle it was built from -- resolved into a
// concrete (slope, intercept) pair (relative to `origin`, its first key) only once, via
// get_floating_point_segment, when it's turned into a Segment<K, Floating>.
template <typename X, typename Y>
class OptimalPiecewiseLinearModel<X, Y>::CanonicalSegment {
    friend class OptimalPiecewiseLinearModel;

    Point rectangle[4];
    X first;
    size_t startIndex = 0; // see get_segment()'s comment -- unused by this file's own callers
    size_t endIndex = 0;

    CanonicalSegment(const Point& p0, const Point& p1, X first, size_t startIndex = 0, size_t endIndex = 0)
        : rectangle{p0, p1, p0, p1}, first(first), startIndex(startIndex), endIndex(endIndex) {}
    CanonicalSegment(const Point (&rectangle)[4], X first, size_t startIndex = 0, size_t endIndex = 0)
        : rectangle{rectangle[0], rectangle[1], rectangle[2], rectangle[3]}, first(first),
          startIndex(startIndex), endIndex(endIndex) {}

    bool one_point() const {
        return rectangle[0].x == rectangle[2].x && rectangle[0].y == rectangle[2].y &&
               rectangle[1].x == rectangle[3].x && rectangle[1].y == rectangle[3].y;
    }

public:
    CanonicalSegment() = default;

    X get_first_x() const { return first; }
    size_t get_start_index() const { return startIndex; }
    size_t get_end_index() const { return endIndex; }

    std::pair<long double, long double> get_intersection() const {
        auto& p0 = rectangle[0];
        auto& p1 = rectangle[1];
        auto& p2 = rectangle[2];
        auto& p3 = rectangle[3];
        auto slope1 = p2 - p0;
        auto slope2 = p3 - p1;

        if (one_point() || slope1 == slope2)
            return {p0.x, p0.y};

        auto p0p1 = p1 - p0;
        auto a = slope1.dx * slope2.dy - slope1.dy * slope2.dx;
        auto b = (p0p1.dx * slope2.dy - p0p1.dy * slope2.dx) / static_cast<long double>(a);
        auto i_x = p0.x + b * slope1.dx;
        auto i_y = p0.y + b * slope1.dy;
        return {i_x, i_y};
    }

    std::pair<long double, SY> get_floating_point_segment(const X& origin) const {
        if (one_point())
            return {0, (rectangle[0].y + rectangle[1].y) / 2};

        if constexpr (std::is_integral_v<X> && std::is_integral_v<Y>) {
            auto slope = rectangle[3] - rectangle[1];
            auto intercept_n = slope.dy * (SX(origin) - rectangle[1].x);
            auto intercept_d = slope.dx;
            auto rounding_term = ((intercept_n < 0) ^ (intercept_d < 0) ? -1 : +1) * intercept_d / 2;
            auto intercept = (intercept_n + rounding_term) / intercept_d + rectangle[1].y;
            return {static_cast<long double>(slope), intercept};
        }

        auto [i_x, i_y] = get_intersection();
        auto [min_slope, max_slope] = get_slope_range();
        auto slope = (min_slope + max_slope) / 2.;
        auto intercept = i_y - (i_x - origin) * slope;
        return {slope, intercept};
    }

    std::pair<long double, long double> get_slope_range() const {
        if (one_point())
            return {0, 1};
        auto min_slope = static_cast<long double>(rectangle[2] - rectangle[0]);
        auto max_slope = static_cast<long double>(rectangle[3] - rectangle[1]);
        return {min_slope, max_slope};
    }
};

// Drives OptimalPiecewiseLinearModel over n points (produced by `in(i)`, i in [0, n)) with the
// given epsilon, emitting each finished CanonicalSegment through `out`. Returns the segment count.
template <typename Fin, typename Fout>
size_t makeSegmentation(size_t n, size_t epsilon, Fin in, Fout out) {
    if (n == 0)
        return 0;

    using X = typename std::invoke_result_t<Fin, size_t>::first_type;
    using Y = typename std::invoke_result_t<Fin, size_t>::second_type;
    size_t c = 0;
    auto p = in(0);

    OptimalPiecewiseLinearModel<X, Y> opt(epsilon);
    opt.add_point(p.first, p.second);

    for (size_t i = 1; i < n; ++i) {
        auto next_p = in(i);
        if (next_p.first == p.first)
            continue;
        p = next_p;
        if (!opt.add_point(p.first, p.second)) {
            out(opt.get_segment());
            opt.add_point(p.first, p.second);
            ++c;
        }
    }

    out(opt.get_segment());
    return ++c;
}

// Builds a flat, sorted Segment<K> array covering the sorted key range [first, last) (duplicate
// keys collapse to the rank of their first occurrence), plus a trailing sentinel segment whose
// intercept is the item count -- so a search for any key >= the last real key still resolves to
// a valid (one-past-the-end) position estimate. This is the whole on-disk PGM index for one
// level under this port's flat (non-recursive) design -- see the file header.
template <typename K, typename RandomIt>
std::vector<Segment<K>> buildSegments(RandomIt first, RandomIt last, size_t epsilon) {
    std::vector<Segment<K>> segments;
    size_t n = static_cast<size_t>(std::distance(first, last));
    if (n == 0)
        return segments;

    segments.reserve(epsilon > 0 ? n / (epsilon * epsilon) + 2 : n / 16 + 2);

    auto in_fun = [&](size_t i) {
        K x = first[i];
        // Duplicate-key adjustment (matches upstream): at the end of a run of duplicates equal to
        // x = first[i] such that x+1 != first[i+1], map the *unused* keys x+1..first[i+1]-1 to
        // rank i too, so the segment fitted here stays consistent with a strictly-increasing-x
        // requirement without ever needing to see those keys for real.
        bool flag = i > 0 && i + 1 < n && x == first[i - 1] && x != first[i + 1] && x + 1 != first[i + 1];
        return std::pair<K, size_t>(K(x + (flag ? 1 : 0)), i);
    };
    auto out_fun = [&](const auto& cs) {
        K key = cs.get_first_x();
        auto [slope, intercept] = cs.get_floating_point_segment(key);
        if (intercept > std::numeric_limits<int32_t>::max())
            throw std::overflow_error("PGM segment intercept overflow -- level too large for int32_t");
        // 3-arg form -- must not collide with the explicit-single-size_t sentinel constructor.
        segments.emplace_back(key, static_cast<float>(slope), static_cast<int32_t>(intercept));
    };

    makeSegmentation(n, epsilon, in_fun, out_fun);
    segments.emplace_back(n); // trailing sentinel, see comment above
    return segments;
}

// Recursive PGM index over the sorted key range [first, last), as upstream PGMIndex::build: the
// bottom index level is a segmentation of the keys with `epsilon`; each level above it is a
// segmentation of the keys of the level below (point i = (segment i's key, i)) with
// `epsilonRecursive`, until a level has a single segment. Each level ends with a sentinel
// (intercept = size of the level below), preceded, as upstream, by an extra (lastKey + 1, slope 0,
// size of the level below) segment when the level's last segment is flat, so keys past the last
// one still map to the end. Levels are concatenated bottom-up; `offsets` receives each level's
// start index plus a final end index (offsets.size() == index height + 1).
template <typename K, typename RandomIt>
std::vector<Segment<K>> buildRecursiveSegments(RandomIt first, RandomIt last, size_t epsilon,
                                               size_t epsilonRecursive, std::vector<int64_t>& offsets) {
    std::vector<Segment<K>> segments;
    offsets.clear();
    size_t n = static_cast<size_t>(std::distance(first, last));
    if (n == 0)
        return segments;
    const K lastKey = first[n - 1];

    auto out_fun = [&](const auto& cs) {
        K key = cs.get_first_x();
        auto [slope, intercept] = cs.get_floating_point_segment(key);
        if (intercept > std::numeric_limits<int32_t>::max())
            throw std::overflow_error("PGM segment intercept overflow -- level too large for int32_t");
        segments.emplace_back(key, static_cast<float>(slope), static_cast<int32_t>(intercept));
    };
    // Closes one index level over `levelN` points; returns its segment count (sentinel excluded).
    auto finish_level = [&](size_t nSegments, size_t levelN) {
        if (segments.back().slope == 0 && levelN > 1 && lastKey < std::numeric_limits<K>::max()) {
            segments.emplace_back(K(lastKey + 1), 0.0f, static_cast<int32_t>(levelN));
            ++nSegments;
        }
        segments.emplace_back(levelN); // sentinel
        offsets.push_back(static_cast<int64_t>(segments.size()));
        return nSegments;
    };

    offsets.push_back(0);
    auto in_fun = [&](size_t i) {
        K x = first[i];
        bool flag = i > 0 && i + 1 < n && x == first[i - 1] && x != first[i + 1] && x + 1 != first[i + 1];
        return std::pair<K, size_t>(K(x + (flag ? 1 : 0)), i);
    };
    size_t levelN = finish_level(makeSegmentation(n, epsilon, in_fun, out_fun), n);

    while (epsilonRecursive && levelN > 1) {
        size_t below = static_cast<size_t>(offsets[offsets.size() - 2]);
        // Copy the level below's keys first: out_fun appends to `segments`, which may reallocate.
        std::vector<K> keys(levelN);
        for (size_t i = 0; i < levelN; i++)
            keys[i] = segments[below + i].key;
        auto in_rec = [&](size_t i) { return std::pair<K, size_t>(keys[i], i); };
        levelN = finish_level(makeSegmentation(levelN, epsilonRecursive, in_rec, out_fun), levelN);
    }
    return segments;
}

} // namespace PGM
