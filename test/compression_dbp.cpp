// Unit tests for the delta + bit-packing (DBP) codec: round trips, exact size, seek/first/last/
// decodeFrom against a std::lower_bound oracle, the canonical-encoding invariant (every
// incremental path must produce byte-for-byte what encode() produces for the same sequence), and
// error handling.
#include "system/global.h"
#include "compression/compression_codec.h"
#include <algorithm>
#include <cstdlib>
#include <iostream>
#include <iterator>
#include <random>
#include <set>
#include <vector>

using Codec = Compression::DeltaBitPackCodec<uint64_t>;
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

static size_t expected_size(const std::vector<uint64_t>& v) {
    if (v.empty()) return 0;
    uint64_t all = 0;
    for (size_t i = 1; i < v.size(); ++i) all |= v[i] - v[i - 1];
    return Compression::dbp_size(v.size(), Compression::bit_width_u64(all));
}

// ---- 1. round trip / size / seek / first / last / decodeFrom ----
static void check_page(const std::vector<uint64_t>& v) {
    const size_t n = v.size();
    Bytes e = enc(v);
    std::vector<uint64_t> d;
    CHECK(Codec::decode(e.data(), e.size(), n, d) == 0);
    CHECK(d == v);
    if (n == 0) { CHECK(e.empty()); return; }
    CHECK(e.size() == expected_size(v));
    // deltas never exceed the page's range, so DBP is never larger than FOR
    CHECK(e.size() <= Compression::for_size_for(v.front(), v.back(), n));
    CHECK(Codec::first(e.data(), e.size()) == v.front());
    CHECK(Codec::last(e.data(), e.size(), n) == v.back());
    for (size_t skip : {size_t{0}, size_t{1}, n / 2, n - 1, n}) {
        std::vector<uint64_t> part;
        CHECK(Codec::decodeFrom(e.data(), e.size(), n, skip, part) == 0);
        CHECK(part == std::vector<uint64_t>(v.begin() + skip, v.end()));
    }
    std::vector<uint64_t> d2;
    CHECK(Codec::decodeTo(e.data(), e.size(), n, std::back_inserter(d2)) == 0);
    CHECK(d2 == v);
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
        const size_t want = std::lower_bound(v.begin(), v.end(), key) - v.begin();
        auto r = Codec::seek(e.data(), e.size(), n, key);
        CHECK(r.index == want);
        CHECK(r.found == (want < n && v[want] == key));
    }
}

static void test_roundtrip() {
    for (int dist = 0; dist < kDists; ++dist)
        for (size_t n : {0, 1, 2, 3, 7, 8, 9, 63, 64, 65, 500, 2000})
            check_page(gen(dist, n));
    check_page({5, 5, 5, 5});                          // duplicates, width 0
    check_page({0, ~uint64_t{0}});                     // width 64, n = 2
    check_page({1, 2, ~uint64_t{0} - 1, ~uint64_t{0}}); // width 64, one wide delta
    std::cout << "  ok round trip / size / seek / first / last / decodeFrom\n";
}

// ---- 2. canonical form across every incremental path ----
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
                    r.undoLast();
                    CHECK(r.bytes() == full);
                }
            }
        }
    }
    // repack-up across many power-of-two crossings, then undo back down through each of them
    {
        Bytes s;
        Codec::IncrementalEncoder ie(s);
        std::vector<uint64_t> v;
        uint64_t x = 3;
        for (int i = 0; i < 63; ++i) {
            v.push_back(x);
            ie.append(x);
            CHECK(ie.bytes() == enc(v));
            x += (uint64_t{1} << i);
        }
        ie.append(~uint64_t{0});
        v.push_back(~uint64_t{0});
        CHECK(ie.bytes() == enc(v));
        while (!v.empty()) {
            ie.undoLast();
            v.pop_back();
            CHECK(ie.bytes() == enc(v));
        }
    }
    // the widest delta sits mid-page: undoing past a narrower one must keep the width
    {
        std::vector<uint64_t> v = {10, 11, 1u << 20, (1u << 20) + 1, (1u << 20) + 2};
        Bytes s;
        Codec::IncrementalEncoder ie(s);
        for (auto k : v) ie.append(k);
        while (!v.empty()) {
            ie.undoLast();
            v.pop_back();
            CHECK(ie.bytes() == enc(v));
        }
    }
    std::cout << "  ok canonical encoding (append / undo / resume / seekOrResume)\n";
}

// ---- 3. error paths ----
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

int main() {
    std::cout << "DBP codec tests\n";
    test_roundtrip();
    test_canonical();
    test_errors();
    if (g_failures) {
        std::cout << g_failures << " FAILURE(S)\n";
        return 1;
    }
    std::cout << "ALL PASSED\n";
    return 0;
}
