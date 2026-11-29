#pragma once

#include <cstdint>
#include <iterator>
#include <map>
#include <set>
#include <utility>

// Byte-level space manager for indexes that pack variable-size nodes back to back in one file
// (index/lipp, index/ALEX), replacing FileManager's page-granular Allocator for them.
//
// New space comes from a single write cursor. Freed extents become holes, coalesced with
// neighbouring holes, and a hole that reaches the cursor gives its space back to the cursor.
// reserve() puts a request into the smallest hole it fits in entirely, else at the cursor.
//
// Placement is the caller's: reserve() is handed the request's minimum size and a function giving
// the request's exact end when laid out from a given start (layouts depend on block alignment),
// and returns the start to lay it out from. Gaps shorter than `minNodeBytes` (block-boundary skips,
// alignment shifts) can never hold a node, so extents separated only by such a gap coalesce.
class PackedSpace {
public:
    explicit PackedSpace(uint64_t minNodeBytes) : minNodeBytes_(minNodeBytes) { }

    template <typename EndFn>
    uint64_t reserve(uint64_t rawBytes, EndFn endIfPlacedAt) {
        // Best fit over the few smallest holes that are large enough on raw size; alignment can
        // make the real extent a little larger, so each candidate's exact end is checked.
        constexpr int kMaxCandidates = 8;
        auto it = holesBySize_.lower_bound({rawBytes, 0});
        for (int tries = 0; it != holesBySize_.end() && tries < kMaxCandidates; ++it, ++tries) {
            const uint64_t holeStart = it->second;
            const uint64_t holeEnd = holeStart + it->first;
            const uint64_t end = endIfPlacedAt(holeStart);
            if (end > holeEnd)
                continue;
            holesBySize_.erase(it);
            holes_.erase(holeStart);
            if (end < holeEnd)
                addHole(end, holeEnd);
            return holeStart;
        }
        const uint64_t start = cursor_;
        cursor_ = endIfPlacedAt(start);
        return start;
    }

    void release(uint64_t start, uint64_t end) {
        auto next = holes_.lower_bound(start);
        if (next != holes_.begin()) {
            auto prev = std::prev(next);
            if (adjacent(prev->second, start)) {
                start = prev->first;
                removeHole(prev);
            }
        }
        next = holes_.lower_bound(end);
        if (next != holes_.end() && adjacent(end, next->first)) {
            end = next->second;
            removeHole(next);
        }
        if (end >= cursor_ || adjacent(end, cursor_)) { // reaches the end of the file: give it back
            cursor_ = start;
            return;
        }
        addHole(start, end);
    }

    void reset() {
        cursor_ = 0;
        holes_.clear();
        holesBySize_.clear();
    }

    uint64_t cursor() const { return cursor_; }
    uint64_t holeBytes() const {
        uint64_t total = 0;
        for (const auto& h : holes_)
            total += h.second - h.first;
        return total;
    }

private:
    bool adjacent(uint64_t end, uint64_t nextStart) const {
        return nextStart >= end && nextStart - end < minNodeBytes_;
    }
    void addHole(uint64_t start, uint64_t end) {
        holes_[start] = end;
        holesBySize_.insert({end - start, start});
    }
    void removeHole(std::map<uint64_t, uint64_t>::iterator it) {
        holesBySize_.erase({it->second - it->first, it->first});
        holes_.erase(it);
    }

    uint64_t minNodeBytes_;
    uint64_t cursor_ = 0;
    std::map<uint64_t, uint64_t> holes_;                  // start -> end
    std::set<std::pair<uint64_t, uint64_t>> holesBySize_; // (size, start), for best fit
};
