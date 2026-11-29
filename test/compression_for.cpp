// Unit tests for the frame-of-reference (FOR) codec: bit-packing primitives, round trips, the
// canonical-encoding invariant (every incremental/structural path must produce byte-for-byte what
// encode() produces for the same sequence), size monotonicity, seek/at/first/last/decodeFrom
// against a std::lower_bound oracle, error handling, and the kRandomAccess structural ops.
#include "system/global.h"
#include "compression/compression_codec.h"
#include <algorithm>
#include <cstdlib>
#include <iostream>
#include <random>
#include <set>
#include <vector>

using Codec = Compression::FrameOfReferenceCodec<uint64_t>;
using Bytes = std::vector<std::byte>;

static int g_failures = 0;
#define CHECK(cond)                                                                       \
    do {                                                                                  \
        if (!(cond)) {                                                                    \
            std::cerr << "CHECK failed: " #cond " at " << __FILE__ << ":" << __LINE__ << "\n"; \
            if (++g_failures > 20) std::exit(1);                                          \
        }                                                                                 \
    } while (0)

static std::mt19937_64 rng(12345);

static Bytes enc(const std::vector<uint64_t>& v) {
    Bytes out;
    CHECK(Codec::encode(v.data(), v.size(), out) == 0);
    return out;
}

// ---- distributions ----
static std::vector<uint64_t> gen(int dist, size_t n) {
    std::set<uint64_t> s;
    std::vector<uint64_t> v;
    switch (dist) {
    case 0: // sequential
        for (size_t i = 0; i < n; ++i) v.push_back(1000 + i);
        return v;
    case 1: // constant stride
        for (size_t i = 0; i < n; ++i) v.push_back(7 + i * 977);
        return v;
    case 2: { // random gaps, moderate
        uint64_t x = rng() >> 4;
        for (size_t i = 0; i < n; ++i) { x += 1 + rng() % 100000; v.push_back(x); }
        return v;
    }
    case 3: { // timestamp-like: mostly regular with jitter and rare big jumps
        uint64_t x = 1600000000000000000ULL;
        for (size_t i = 0; i < n; ++i) { x += 1000 + rng() % 50 + ((rng() % 97 == 0) ? 1000000 : 0); v.push_back(x); }
        return v;
    }
    case 4: // uniform over full 64-bit range (width 64 territory)
        while (s.size() < n) s.insert(rng());
        return std::vector<uint64_t>(s.begin(), s.end());
    default: { // extreme edges
        v.push_back(0);
        for (size_t i = 1; i + 1 < n; ++i) v.push_back(i * 3);
        if (n > 1) v.push_back(~uint64_t{0});
        return v;
    }
    }
}
static constexpr int kDists = 6;

// ---- 1. primitives ----
static void test_primitives() {
    for (unsigned w = 0; w <= 64; ++w) {
        for (unsigned off = 0; off < 8; ++off) {
            // Field ending exactly at buffer end (slow path) and well inside (fast path).
            for (size_t tail : {size_t{0}, size_t{16}}) {
                const size_t bytes = (off + w + 7) / 8 + tail;
                Bytes buf(std::max<size_t>(bytes, 1), std::byte{0});
                const uint64_t v = rng() & Compression::low_mask_u64(w);
                Compression::bitor_u64(buf.data(), buf.size(), off, w, v);
                CHECK(Compression::bitunpack_u64(buf.data(), buf.size(), off, w) == v);
                // Overwrite keeps neighbours intact.
                Bytes buf2(buf.size() + 2, std::byte{0xFF});
                const uint64_t v2 = rng() & Compression::low_mask_u64(w);
                Compression::bitpack_u64(buf2.data(), buf2.size(), off, w, v2);
                CHECK(Compression::bitunpack_u64(buf2.data(), buf2.size(), off, w) == v2);
                if (off > 0) CHECK(Compression::bitunpack_u64(buf2.data(), buf2.size(), 0, off) == Compression::low_mask_u64(off));
                CHECK(Compression::bitunpack_u64(buf2.data(), buf2.size(), off + w, 8) == 0xFF);
            }
        }
    }
    CHECK(Compression::bit_width_u64(0) == 0);
    CHECK(Compression::bit_width_u64(1) == 1);
    CHECK(Compression::bit_width_u64(~uint64_t{0}) == 64);
    // bitcopy across arbitrary alignments
    for (int it = 0; it < 2000; ++it) {
        Bytes src(40);
        for (auto& b : src) b = static_cast<std::byte>(rng());
        const size_t srcBit = rng() % 64, dstBit = rng() % 64, nbits = rng() % 200;
        Bytes dst(40, std::byte{0});
        Compression::bitcopy(dst.data(), dst.size(), dstBit, src.data(), src.size(), srcBit, nbits);
        for (size_t k = 0; k < nbits; ++k)
            CHECK(Compression::bitunpack_u64(dst.data(), dst.size(), dstBit + k, 1) ==
                  Compression::bitunpack_u64(src.data(), src.size(), srcBit + k, 1));
    }
    // bitmove within one buffer: overlapping ranges in both directions, every bit outside the
    // destination range untouched, including buffers that end right at the run (no slack).
    for (int it = 0; it < 20000; ++it) {
        const size_t nbits = rng() % 700;
        const size_t srcBit = rng() % 80, dstBit = rng() % 80 + (it % 3 == 0 ? rng() % 64 : 0);
        const size_t bytes = (std::max(srcBit, dstBit) + nbits + 7) / 8 + (it % 2 ? 0 : rng() % 16);
        Bytes buf(std::max<size_t>(bytes, 1));
        for (auto& b : buf) b = static_cast<std::byte>(rng());
        const Bytes before = buf;
        Compression::bitmove(buf.data(), buf.size(), dstBit, buf.data(), buf.size(), srcBit, nbits);
        for (size_t k = 0; k < buf.size() * 8; ++k) {
            const bool inDst = k >= dstBit && k < dstBit + nbits;
            const size_t from = inDst ? srcBit + (k - dstBit) : k;
            CHECK(Compression::bitunpack_u64(buf.data(), buf.size(), k, 1) ==
                  Compression::bitunpack_u64(before.data(), before.size(), from, 1));
        }
    }
    std::cout << "  ok primitives\n";
}

// ---- 2. round trip / 4. monotonic size / 5. seek etc ----
static void check_page(const std::vector<uint64_t>& v) {
    const size_t n = v.size();
    Bytes e = enc(v);
    std::vector<uint64_t> d;
    CHECK(Codec::decode(e.data(), e.size(), n, d) == 0);
    CHECK(d == v);
    if (n == 0) { CHECK(e.empty()); return; }
    CHECK(e.size() == Compression::for_size_for(v.front(), v.back(), n));
    CHECK(Codec::first(e.data(), e.size()) == v.front());
    CHECK(Codec::last(e.data(), e.size(), n) == v.back());
    for (size_t i = 0; i < n; ++i) CHECK(Codec::at(e.data(), e.size(), n, i) == v[i]);
    for (size_t skip : {size_t{0}, size_t{1}, n / 2, n - 1, n}) {
        std::vector<uint64_t> part;
        CHECK(Codec::decodeFrom(e.data(), e.size(), n, skip, part) == 0);
        CHECK(part == std::vector<uint64_t>(v.begin() + skip, v.end()));
    }
    // decodeTo matches decode
    std::vector<uint64_t> d2;
    CHECK(Codec::decodeTo(e.data(), e.size(), n, std::back_inserter(d2)) == 0);
    CHECK(d2 == v);
    // seek oracle
    std::vector<uint64_t> probes = {0, ~uint64_t{0}, v.front(), v.back()};
    if (v.front() > 0) probes.push_back(v.front() - 1);
    if (v.back() < ~uint64_t{0}) probes.push_back(v.back() + 1);
    for (int k = 0; k < 40; ++k) {
        const uint64_t x = v[rng() % n];
        probes.push_back(x);
        if (x > 0) probes.push_back(x - 1);
        if (x < ~uint64_t{0}) probes.push_back(x + 1);
    }
    for (uint64_t key : probes) {
        for (size_t lo : {size_t{0}, size_t{1}, n / 3, n - 1}) {
            if (lo > n) continue;
            const size_t want = std::lower_bound(v.begin() + lo, v.end(), key) - v.begin();
            auto r = Codec::seekFrom(e.data(), e.size(), n, key, lo);
            CHECK(r.index == want);
            CHECK(r.found == (want < n && v[want] == key));
        }
    }
    // monotone size over prefixes
    size_t prev = 0;
    for (size_t k = 1; k <= n; k += std::max<size_t>(1, n / 50)) {
        const size_t s = Codec::sizeFor(v[0], v[k - 1], k);
        CHECK(s >= prev);
        prev = s;
    }
}

static void test_roundtrip() {
    for (int dist = 0; dist < kDists; ++dist)
        for (size_t n : {0, 1, 2, 3, 7, 8, 9, 63, 64, 65, 500, 2000})
            check_page(gen(dist, n));
    check_page({5, 5, 5, 5});                          // duplicates, width 0
    check_page({0, ~uint64_t{0}});                     // width 64, n = 2
    check_page({1, 2, ~uint64_t{0} - 1, ~uint64_t{0}}); // width 64
    std::cout << "  ok round trip / seek / at / decodeFrom / size monotonicity\n";
}

// ---- 3. canonical form across every incremental path ----
static void test_canonical() {
    for (int dist = 0; dist < kDists; ++dist) {
        for (size_t n : {1, 2, 3, 10, 64, 300}) {
            auto v = gen(dist, n);
            Bytes scratch;
            Codec::IncrementalEncoder ie(scratch);
            // (a) append prefix by prefix
            for (size_t k = 0; k < n; ++k) {
                ie.append(v[k]);
                CHECK(ie.bytes() == enc(std::vector<uint64_t>(v.begin(), v.begin() + k + 1)));
                CHECK(ie.byteSize() == ie.bytes().size());
            }
            // (b) undo all the way back, checking every step
            for (size_t k = n; k-- > 1;) {
                ie.undoLast();
                CHECK(ie.bytes() == enc(std::vector<uint64_t>(v.begin(), v.begin() + k)));
            }
            ie.undoLast();
            CHECK(ie.bytes().empty() && ie.count() == 0);
            // (c) resumeFrom every prefix length (incl. width-narrowing cuts), (d) then append a
            // different suffix, (e) and undo across the resume point.
            const Bytes full = enc(v);
            for (size_t k = 0; k <= n; ++k) {
                Bytes page = full; // resume from a copy we then scribble over (aliasing check)
                Bytes s2;
                Codec::IncrementalEncoder r(s2);
                r.resumeFrom(page.data(), page.size(), k);
                std::fill(page.begin(), page.end(), std::byte{0xAB});
                std::vector<uint64_t> expect(v.begin(), v.begin() + k);
                CHECK(r.bytes() == enc(expect));
                // append a fresh suffix of keys above v[k-1]
                uint64_t x = k ? v[k - 1] : 100;
                for (int j = 0; j < 5 && x < (~uint64_t{0} - (1ULL << 40)); ++j) {
                    x += 1 + rng() % (1ULL << (rng() % 40));
                    r.append(x);
                    expect.push_back(x);
                    CHECK(r.bytes() == enc(expect));
                }
                while (!expect.empty() && expect.size() + 3 > k) {
                    r.undoLast();
                    expect.pop_back();
                    CHECK(r.bytes() == enc(expect));
                }
            }
            // seekOrResume: tail case resumes, others report position
            for (int t = 0; t < 20 && n > 0; ++t) {
                Bytes s3;
                Codec::IncrementalEncoder r(s3);
                const uint64_t key = (t == 0 && v.back() < ~uint64_t{0}) ? v.back() + 1 : v[rng() % n] + (t & 1);
                auto res = r.seekOrResume(full.data(), full.size(), n, key);
                const size_t want = std::lower_bound(v.begin(), v.end(), key) - v.begin();
                CHECK(res.index == want);
                CHECK(res.found == (want < n && v[want] == key));
                if (!res.found && res.index == n) {
                    r.append(key);
                    auto e2 = v;
                    e2.push_back(key);
                    CHECK(r.bytes() == enc(e2));
                }
            }
        }
    }
    // repack-up across many power-of-two crossings
    {
        Bytes s;
        Codec::IncrementalEncoder ie(s);
        std::vector<uint64_t> v;
        uint64_t x = 3;
        for (int i = 0; i < 64; ++i) {
            v.push_back(x);
            ie.append(x);
            CHECK(ie.bytes() == enc(v));
            x += (uint64_t{1} << i);
        }
        ie.append(~uint64_t{0});
        v.push_back(~uint64_t{0});
        CHECK(ie.bytes() == enc(v));
    }
    std::cout << "  ok canonical encoding (append / undo / resume / seekOrResume)\n";
}

// ---- 8. error paths ----
static void test_errors() {
    auto v = gen(2, 100);
    Bytes e = enc(v);
    std::vector<uint64_t> out = {1, 2, 3};
    CHECK(Codec::decode(e.data(), e.size() - 1, v.size(), out) == -1);
    CHECK(out.empty());
    out = {1, 2, 3};
    CHECK(Codec::decode(e.data(), 5, v.size(), out) == -1);
    CHECK(out.empty());
    Bytes bad = e;
    bad[8] = std::byte{65};
    CHECK(Codec::decode(bad.data(), bad.size(), v.size(), out) == -1);
    CHECK(Codec::decode(nullptr, 0, 0, out) == 0 && out.empty());
    std::cout << "  ok error paths\n";
}

// ---- C1. structural ops ----
static void test_structural() {
    for (int it = 0; it < 4000; ++it) {
        const int dist = it % kDists;
        const size_t n = (it % 7 == 0) ? (rng() % 4) : 1 + rng() % 300;
        auto v = gen(dist, n + 40); // spare values to draw insertions from
        std::vector<uint64_t> pool;
        std::vector<uint64_t> page;
        // Take every other value into the page so there are gaps to insert into.
        for (size_t i = 0; i < v.size(); ++i) {
            if (i % 2 == 0 && page.size() < n) page.push_back(v[i]);
            else pool.push_back(v[i]);
        }
        const size_t pn = page.size();
        const Bytes e = enc(page);

        // splice: random [start, end) replaced by m sorted values that fit between neighbours
        const size_t start = pn ? rng() % (pn + 1) : 0;
        const size_t end = start + (pn - start ? rng() % std::min<size_t>(pn - start + 1, 6) : 0);
        const uint64_t lo = start ? page[start - 1] : 0;
        const uint64_t hi = end < pn ? page[end] : ~uint64_t{0};
        std::vector<uint64_t> cand;
        for (auto x : pool) if (x > lo && x < hi) cand.push_back(x);
        if (start == 0 && it % 5 == 0 && lo == 0 && hi > 0) cand.push_back(0);
        std::sort(cand.begin(), cand.end());
        cand.erase(std::unique(cand.begin(), cand.end()), cand.end());
        const size_t m = std::min<size_t>(cand.size(), rng() % 5);
        std::vector<uint64_t> vals;
        if (m) {
            std::vector<size_t> idx(cand.size());
            for (size_t i = 0; i < idx.size(); ++i) idx[i] = i;
            std::shuffle(idx.begin(), idx.end(), rng);
            for (size_t i = 0; i < m; ++i) vals.push_back(cand[idx[i]]);
            std::sort(vals.begin(), vals.end());
        }
        std::vector<uint64_t> expect(page.begin(), page.begin() + start);
        expect.insert(expect.end(), vals.begin(), vals.end());
        expect.insert(expect.end(), page.begin() + end, page.end());
        Bytes out;
        CHECK(Codec::spliceSize(e.data(), e.size(), pn, start, end, vals.data(), vals.size()) == enc(expect).size());
        CHECK(Codec::splice(e.data(), e.size(), pn, start, end, vals.data(), vals.size(), out) == 0);
        CHECK(out == enc(expect));

        // slice
        if (pn) {
            const size_t from = rng() % pn;
            const size_t to = from + rng() % (pn - from + 1);
            CHECK(Codec::slice(e.data(), e.size(), pn, from, to, out) == 0);
            CHECK(out == enc(std::vector<uint64_t>(page.begin() + from, page.begin() + to)));
            CHECK(Codec::slice(e.data(), e.size(), pn, 0, to, out) == 0);
            CHECK(out == enc(std::vector<uint64_t>(page.begin(), page.begin() + to)));
            // concat of the two halves of a cut reproduces the page
            const size_t cut = rng() % (pn + 1);
            Bytes a, b;
            Codec::slice(e.data(), e.size(), pn, 0, cut, a);
            Codec::slice(e.data(), e.size(), pn, cut, pn, b);
            CHECK(Codec::concat(a.data(), a.size(), cut, b.data(), b.size(), pn - cut, out) == 0);
            CHECK(out == e);
        }
    }
    std::cout << "  ok splice / spliceSize / slice / concat\n";

    // insertShifted: in place, with the stream moving up by `shift` bytes, against encode() of
    // the inserted sequence -- every position, every distribution (so widths 0..64), with the
    // buffer ending exactly at the new stream's end. When it declines (returns 0), the buffer
    // must be untouched and the result must be a case splice() rebases (base or width change).
    size_t applied = 0, declined = 0;
    for (int it = 0; it < 6000; ++it) {
        const int dist = it % kDists;
        const size_t n = 1 + rng() % 200;
        auto v = gen(dist, 2 * n + 2);
        std::vector<uint64_t> page, pool;
        for (size_t i = 0; i < v.size(); ++i) (i % 2 ? pool : page).push_back(v[i]);
        page.resize(std::min(page.size(), n));
        const size_t pn = page.size();
        if (pn == 0) continue;
        // A value strictly between neighbours at a random position (or past the end).
        const size_t pos = rng() % (pn + 1);
        const uint64_t lo = pos ? page[pos - 1] : 0, hi = pos < pn ? page[pos] : ~uint64_t{0};
        if (hi - lo < 2) continue;
        uint64_t val = lo + 1 + rng() % (hi - lo - 1);
        if (pos == 0 && lo == 0 && page[0] == 0) continue;
        if (pos == pn && it % 4 == 0) val = lo + 1; // tail append that keeps the width
        std::vector<uint64_t> expect = page;
        expect.insert(expect.begin() + pos, val);
        const Bytes e = enc(page), want = enc(expect);
        for (size_t shift : {size_t{0}, size_t{8}, size_t{3}}) {
          for (size_t slack : {size_t{0}, size_t{1}, size_t{8}, size_t{40}}) {
            // Tight buffer (slack 0) and slack whose contents must survive untouched.
            const size_t cap = std::max(e.size(), shift + want.size()) + slack;
            Bytes buf(cap);
            for (auto& b : buf) b = static_cast<std::byte>(rng());
            std::copy(e.begin(), e.end(), buf.begin());
            const Bytes before = buf;
            const size_t got = Codec::insertShifted(buf.data(), e.size(), pn, pos, val, shift, cap);
            if (got == 0) {
                CHECK(buf == before);
                CHECK(pos == 0 || Compression::for_width(want.data()) != Compression::for_width(e.data()));
                ++declined;
                continue;
            }
            ++applied;
            CHECK(got == want.size());
            CHECK(std::equal(want.begin(), want.end(), buf.begin() + shift));
            CHECK(std::equal(buf.begin() + shift + want.size(), buf.end(), before.begin() + shift + want.size()));
          }
        }
    }
    CHECK(applied > 10 * declined); // the in-place case is the common one, not a corner
    std::cout << "  ok insertShifted (" << applied << " in place, " << declined << " declined)\n";
}

// ---- generic templates (parity with the other codecs) ----
static void test_generic() {
    std::vector<int64_t> s = {-1000000, -5, -4, 0, 7, 1LL << 40};
    Bytes out;
    CHECK(Compression::frame_of_reference_encode<int64_t>(s.data(), s.size(), out) == 0);
    std::vector<int64_t> d;
    CHECK(Compression::frame_of_reference_decode<int64_t>(out.data(), out.size(), s.size(), d) == 0);
    CHECK(d == s);
    std::vector<uint32_t> u = {1, 2, 300, 70000, 4000000000u};
    Bytes out2;
    CHECK(Compression::frame_of_reference_encode<uint32_t>(u.data(), u.size(), out2) == 0);
    std::vector<uint32_t> du;
    CHECK(Compression::frame_of_reference_decode<uint32_t>(out2.data(), out2.size(), u.size(), du) == 0);
    CHECK(du == u);
    // signed K seek: key below a negative base must not wrap
    using SCodec = Compression::FrameOfReferenceCodec<int64_t>;
    Bytes e3;
    SCodec::encode(s.data(), s.size(), e3);
    for (int64_t key : {int64_t{-2000000}, int64_t{-1000000}, int64_t{-6}, int64_t{-4}, int64_t{1}, int64_t{1LL << 41}}) {
        const size_t want = std::lower_bound(s.begin(), s.end(), key) - s.begin();
        auto r = SCodec::seek(e3.data(), e3.size(), s.size(), key);
        CHECK(r.index == want);
        CHECK(r.found == (want < s.size() && s[want] == key));
    }
    std::cout << "  ok generic templates / signed keys\n";
}

int main() {
    std::cout << "FOR codec tests\n";
    test_primitives();
    test_roundtrip();
    test_canonical();
    test_errors();
    test_structural();
    test_generic();
    if (g_failures) {
        std::cout << g_failures << " FAILURE(S)\n";
        return 1;
    }
    std::cout << "ALL PASSED\n";
    return 0;
}
