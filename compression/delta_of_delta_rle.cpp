#include "compression/delta_of_delta_rle.h"

namespace Compression {

int delta_of_delta_rle_u64_encode(const uint64_t* data, size_t n, std::vector<std::byte>& out) {
    if (!data && n != 0)
        return -1;
    return delta_of_delta_rle_u64_encode_from(data, n, out);
}

int delta_of_delta_rle_u64_decode(const std::byte* data, size_t size, size_t n, std::vector<uint64_t>& out) {
    if (!data && size != 0)
        return -1;
    out.clear();
    out.resize(n);
    if (n == 0)
        return 0;
    return delta_of_delta_rle_u64_decode_to(data, size, n, out.begin());
}

SeekResult delta_of_delta_rle_u64_seek(const std::byte* data, size_t size, size_t n, uint64_t key) {
    if (n == 0)
        return {0, false};

    size_t pos = 0;
    uint64_t x0 = 0;
    if (varint_u64_decode(data, size, pos, x0) != 0)
        return {n, false};
    if (key <= x0)
        return {0, key == x0};
    if (n == 1)
        return {1, false};

    int64_t d1 = 0;
    if (zigzag_i64_decode(data, size, pos, d1) != 0)
        return {n, false};
    uint64_t x1 = x0 + static_cast<uint64_t>(d1);
    if (key <= x1)
        return {1, key == x1};
    if (n == 2)
        return {2, false};

    // Invariant maintained at the top of every iteration below: key > prev.
    int64_t prevDelta = d1;
    uint64_t prev = x1;
    size_t i = 2;
    while (i < n) {
        if (pos >= size)
            return {n, false};
        uint8_t token = static_cast<uint8_t>(data[pos++]);
        if (token == 0x00) {
            uint64_t runLength = 0;
            if (varint_u64_decode(data, size, pos, runLength) != 0)
                return {n, false};
            int64_t delta = prevDelta;
            if (delta > 0) {
                // Values in this run are prev + k*delta for k = 1..runLength -- an arithmetic
                // sequence, so solve for the smallest k reaching key instead of iterating.
                uint64_t gap = key - prev; // > 0, per the loop invariant
                uint64_t k = (gap + static_cast<uint64_t>(delta) - 1) / static_cast<uint64_t>(delta);
                if (k <= runLength) {
                    uint64_t val = prev + k * static_cast<uint64_t>(delta);
                    return {i + static_cast<size_t>(k) - 1, val == key};
                }
            }
            else {
                // Non-positive delta shouldn't occur for strictly-ascending B-tree keys, but
                // fall back to a plain per-element walk rather than assume.
                uint64_t curPrev = prev;
                for (uint64_t k = 1; k <= runLength; ++k) {
                    uint64_t cur = curPrev + static_cast<uint64_t>(delta);
                    if (key <= cur)
                        return {i + static_cast<size_t>(k) - 1, key == cur};
                    curPrev = cur;
                }
            }
            // key lies beyond this entire run: skip it in one step.
            prev = prev + runLength * static_cast<uint64_t>(delta);
            prevDelta = delta;
            i += runLength;
        }
        else if (token == 0x01) {
            int64_t dd = 0;
            if (zigzag_i64_decode(data, size, pos, dd) != 0)
                return {n, false};
            int64_t delta = prevDelta + dd;
            uint64_t cur = prev + static_cast<uint64_t>(delta);
            if (key <= cur)
                return {i, key == cur};
            prev = cur;
            prevDelta = delta;
            ++i;
        }
        else
            return {n, false};
    }
    return {n, false};
}

uint64_t delta_of_delta_rle_u64_first(const std::byte* data, size_t size) {
    size_t pos = 0;
    uint64_t x0 = 0;
    varint_u64_decode(data, size, pos, x0); // n==0 is the caller's contract to avoid; nothing
                                             // sane to return here if it decodes an empty stream
    return x0;
}

uint64_t delta_of_delta_rle_u64_last(const std::byte* data, size_t size, size_t n) {
    if (n == 0)
        return 0;
    size_t pos = 0;
    uint64_t x0 = 0;
    if (varint_u64_decode(data, size, pos, x0) != 0)
        return 0;
    if (n == 1)
        return x0;

    int64_t d1 = 0;
    if (zigzag_i64_decode(data, size, pos, d1) != 0)
        return x0;
    uint64_t x1 = x0 + static_cast<uint64_t>(d1);
    if (n == 2)
        return x1;

    int64_t prevDelta = d1;
    uint64_t prev = x1;
    size_t i = 2;
    while (i < n) {
        if (pos >= size)
            return prev;
        uint8_t token = static_cast<uint8_t>(data[pos++]);
        if (token == 0x00) {
            uint64_t runLength = 0;
            if (varint_u64_decode(data, size, pos, runLength) != 0)
                return prev;
            int64_t delta = prevDelta;
            // Same closed-form step as seek's run-skip: the run's final value, no per-element walk.
            prev = prev + runLength * static_cast<uint64_t>(delta);
            i += runLength;
        }
        else if (token == 0x01) {
            int64_t dd = 0;
            if (zigzag_i64_decode(data, size, pos, dd) != 0)
                return prev;
            int64_t delta = prevDelta + dd;
            prev = prev + static_cast<uint64_t>(delta);
            prevDelta = delta;
            ++i;
        }
        else
            return prev;
    }
    return prev;
}

int delta_of_delta_rle_u64_decode_from(const std::byte* data, size_t size, size_t n, size_t skipCount, std::vector<uint64_t>& out) {
    if (skipCount > n)
        skipCount = n;
    out.clear();
    out.resize(n - skipCount);
    if (n == 0 || skipCount == n)
        return 0;

    size_t pos = 0;
    uint64_t x0 = 0;
    if (varint_u64_decode(data, size, pos, x0) != 0)
        return -1;
    if (skipCount == 0)
        out[0] = x0;
    if (n == 1)
        return 0;

    int64_t d1 = 0;
    if (zigzag_i64_decode(data, size, pos, d1) != 0)
        return -1;
    uint64_t x1 = x0 + static_cast<uint64_t>(d1);
    if (skipCount <= 1)
        out[1 - skipCount] = x1;
    if (n == 2)
        return 0;

    int64_t prevDelta = d1;
    uint64_t prev = x1;
    size_t i = 2;
    while (i < n) {
        if (pos >= size)
            return -1;
        uint8_t token = static_cast<uint8_t>(data[pos++]);
        if (token == 0x00) {
            uint64_t runLength = 0;
            if (varint_u64_decode(data, size, pos, runLength) != 0)
                return -1;
            const int64_t delta = prevDelta;
            if (i + runLength <= skipCount) {
                // Entire run lies before the requested range: closed-form skip, same as
                // seek/resumeFrom's run-skip, no per-element writes.
                prev = prev + runLength * static_cast<uint64_t>(delta);
                i += runLength;
                continue;
            }
            for (uint64_t k = 0; k < runLength; k++) {
                uint64_t cur = prev + static_cast<uint64_t>(delta);
                if (i >= skipCount)
                    out[i - skipCount] = cur;
                prev = cur;
                ++i;
            }
        }
        else if (token == 0x01) {
            int64_t dd = 0;
            if (zigzag_i64_decode(data, size, pos, dd) != 0)
                return -1;
            int64_t delta = prevDelta + dd;
            uint64_t cur = prev + static_cast<uint64_t>(delta);
            if (i >= skipCount)
                out[i - skipCount] = cur;
            prev = cur;
            prevDelta = delta;
            ++i;
        }
        else
            return -1;
    }
    return 0;
}

void IncrementalRLEEncoder::reset() {
    out.clear();
    n = 0;
    x0 = 0;
    prev = 0;
    prevDelta = 0;
    runOpen = false;
    runLenPos = 0;
    runLenSize = 0;
    runLength = 0;
    undoStack.clear();
}

void IncrementalRLEEncoder::append(uint64_t value) {
    if (n == 0) {
        undoStack.push_back({UndoKind::INIT0, out.size(), prev, prevDelta, runOpen, runLenPos, runLenSize, runLength});
        x0 = value;
        varint_u64_encode(x0, out);
        n = 1;
        return;
    }
    if (n == 1) {
        undoStack.push_back({UndoKind::INIT1, out.size(), prev, prevDelta, runOpen, runLenPos, runLenSize, runLength});
        int64_t d1 = static_cast<int64_t>(value - x0);
        zigzag_i64_encode(d1, out);
        prev = value;
        prevDelta = d1;
        n = 2;
        return;
    }

    const uint64_t cur = value;
    const int64_t delta = static_cast<int64_t>(cur - prev);
    const int64_t dd = delta - prevDelta;

    // Snapshot everything undoLast() might need to restore, before mutating anything.
    undoStack.push_back({UndoKind::SINGLE_TOKEN /*placeholder, set below*/, out.size(), prev, prevDelta,
                          runOpen, runLenPos, runLenSize, runLength});

    if (runOpen && dd == 0) {
        // Continue the open run: rewrite just its length-varint (always the tail of `out`).
        undoStack.back().kind = UndoKind::CONTINUE_RUN;
        out.resize(out.size() - runLenSize);
        ++runLength;
        const size_t before = out.size();
        varint_u64_encode(runLength, out);
        runLenSize = out.size() - before;
        prev = cur;
        // prevDelta unchanged: dd == 0 means delta already equals prevDelta.
    }
    else if (dd == 0) {
        // No run was open, but this element starts one (length 1, matching encode()'s own
        // convention: any dd==0 element is always represented as a 0x00 run, even a length-1 one).
        undoStack.back().kind = UndoKind::START_RUN;
        out.push_back(static_cast<std::byte>(0x00));
        runLenPos = out.size();
        varint_u64_encode(1, out);
        runLenSize = out.size() - runLenPos;
        runLength = 1;
        runOpen = true;
        prev = cur;
    }
    else {
        // dd != 0: closes any open run (already fully, correctly written -- nothing more to do)
        // and emits a single-value token.
        undoStack.back().kind = UndoKind::SINGLE_TOKEN;
        runOpen = false;
        out.push_back(static_cast<std::byte>(0x01));
        zigzag_i64_encode(dd, out);
        prev = cur;
        prevDelta = delta;
    }
    ++n;
}

void IncrementalRLEEncoder::undoLast() {
    assert(!undoStack.empty() && "undoLast() called with no preceding append()");
    const UndoRecord rec = undoStack.back();
    undoStack.pop_back();

    if (rec.kind == UndoKind::CONTINUE_RUN) {
        // This append rewrote the run's length-varint IN PLACE (same start position, new value) --
        // truncating to outSizeBefore would leave THIS call's varint bytes sitting in that range,
        // not the prior one's, so the prior length has to be rewritten fresh, same as append() did
        // going forward. runLenPos/runOpen are untouched by a CONTINUE_RUN append, so they're
        // already correct and don't need restoring.
        out.resize(out.size() - runLenSize);
        runLength = rec.runLengthBefore;
        const size_t before = out.size();
        varint_u64_encode(runLength, out);
        runLenSize = out.size() - before;
        prev = rec.prevBefore;
        prevDelta = rec.prevDeltaBefore;
    }
    else {
        // INIT0/INIT1/START_RUN/SINGLE_TOKEN only ever append past the previous end -- they never
        // overwrite already-written bytes -- so truncating to the pre-call length is exact.
        out.resize(rec.outSizeBefore);
        prev = rec.prevBefore;
        prevDelta = rec.prevDeltaBefore;
        runOpen = rec.runOpenBefore;
        runLenPos = rec.runLenPosBefore;
        runLenSize = rec.runLenSizeBefore;
        runLength = rec.runLengthBefore;
    }
    --n;
}

void IncrementalRLEEncoder::resumeFrom(const std::byte* data, size_t size, size_t existingCount) {
    reset();
    n = existingCount;
    if (n == 0)
        return;

    // Walk `data` directly (not `out`) to find `pos`, the true end of a valid existingCount-
    // element encoding -- `size` only needs to be an upper bound (e.g. a caller-side buffer/page
    // capacity), not the exact length, so out is only populated once, at the very end, with
    // exactly the bytes that are actually part of the encoding.
    size_t pos = 0;
    varint_u64_decode(data, size, pos, x0);
    if (n == 1) {
        out.assign(data, data + pos);
        return;
    }

    int64_t d1 = 0;
    zigzag_i64_decode(data, size, pos, d1);
    prev = x0 + static_cast<uint64_t>(d1);
    prevDelta = d1;
    if (n == 2) {
        out.assign(data, data + pos);
        return;
    }

    size_t i = 2;
    while (i < n) {
        assert(pos < size && "resumeFrom: existingCount inconsistent with the encoded stream");
        const uint8_t token = static_cast<uint8_t>(data[pos++]);
        if (token == 0x00) {
            const size_t thisRunLenPos = pos;
            uint64_t runLen = 0;
            varint_u64_decode(data, size, pos, runLen);
            const int64_t delta = prevDelta;
            if (i + runLen > n) {
                // existingCount falls strictly inside this run: a run token is atomic in `data`
                // (it was encoded with full lookahead over the WHOLE array, not stopping at any
                // caller-chosen boundary), so entry boundaries -- unlike LeafNode's per-key tail
                // count, which is always a real token-ending position by construction -- can
                // legitimately land here. Truncate the run to just its first (n - i) elements,
                // rewriting the length-varint to the shorter count instead of reusing the token's
                // bytes verbatim -- the same rewrite append()'s CONTINUE_RUN case does when a run
                // is still growing.
                const uint64_t truncatedLen = n - i;
                prev = prev + truncatedLen * static_cast<uint64_t>(delta);
                out.assign(data, data + thisRunLenPos); // up to and including the 0x00 token byte
                runOpen = true;
                runLenPos = out.size();
                varint_u64_encode(truncatedLen, out);
                runLenSize = out.size() - runLenPos;
                runLength = truncatedLen;
                return;
            }
            const size_t thisRunLenSize = pos - thisRunLenPos;
            prev = prev + runLen * static_cast<uint64_t>(delta);
            i += runLen;
            if (i == n) {
                // Last token in the stream, and it's a run: this is the state append() needs to
                // keep extending it.
                runOpen = true;
                runLenPos = thisRunLenPos;
                runLenSize = thisRunLenSize;
                runLength = runLen;
            }
            else {
                runOpen = false; // more tokens follow -- this run is already closed.
            }
        }
        else {
            assert(token == 0x01 && "resumeFrom: corrupt token in encoded stream");
            int64_t dd = 0;
            zigzag_i64_decode(data, size, pos, dd);
            const int64_t delta = prevDelta + dd;
            prev = prev + static_cast<uint64_t>(delta);
            prevDelta = delta;
            ++i;
            runOpen = false;
        }
    }
    assert(i == n && pos <= size && "resumeFrom: existingCount inconsistent with the encoded stream");
    out.assign(data, data + pos);
}

SeekResult IncrementalRLEEncoder::seekOrResume(const std::byte* data, size_t size, size_t existingCount, uint64_t key) {
    reset();
    n = existingCount;
    if (n == 0)
        return {0, false}; // tail case, but a freshly-reset object is already append()-ready for it

    size_t pos = 0;
    varint_u64_decode(data, size, pos, x0);
    if (key <= x0)
        return {0, key == x0}; // found here, or a middle insertion point (n>=1 means index 0 != n)
    if (n == 1) {
        out.assign(data, data + pos);
        return {1, false}; // tail case: only element is x0, key belongs right after it
    }

    int64_t d1 = 0;
    zigzag_i64_decode(data, size, pos, d1);
    const uint64_t x1 = x0 + static_cast<uint64_t>(d1);
    if (key <= x1)
        return {1, key == x1};
    if (n == 2) {
        out.assign(data, data + pos);
        prev = x1;
        prevDelta = d1;
        return {2, false};
    }

    prev = x1;
    prevDelta = d1;
    size_t i = 2;
    while (i < n) {
        assert(pos < size && "seekOrResume: existingCount inconsistent with the encoded stream");
        const uint8_t token = static_cast<uint8_t>(data[pos++]);
        if (token == 0x00) {
            const size_t thisRunLenPos = pos;
            uint64_t runLen = 0;
            varint_u64_decode(data, size, pos, runLen);
            const size_t thisRunLenSize = pos - thisRunLenPos;
            const int64_t delta = prevDelta;

            if (delta > 0) {
                // Closed form, same as seek(): solve for the position directly instead of
                // walking the run element by element.
                const uint64_t gap = key - prev; // key > prev, per the loop invariant
                const uint64_t k = (gap + static_cast<uint64_t>(delta) - 1) / static_cast<uint64_t>(delta);
                if (k <= runLen) {
                    const uint64_t val = prev + k * static_cast<uint64_t>(delta);
                    return {i + k - 1, val == key}; // found or middle -- never the tail case
                }
            }
            else {
                // Non-positive delta shouldn't occur for strictly-ascending sorted keys, but stay
                // correct rather than assume (mirrors seek()'s own fallback).
                uint64_t curPrev = prev;
                for (uint64_t k = 1; k <= runLen; ++k) {
                    const uint64_t cur = curPrev + static_cast<uint64_t>(delta);
                    if (key <= cur)
                        return {i + k - 1, key == cur};
                    curPrev = cur;
                }
            }

            // key lies beyond this whole run: advance past it. If this is the last token in the
            // stream, this IS the resume state append() needs -- no separate walk required.
            prev = prev + runLen * static_cast<uint64_t>(delta);
            i += runLen;
            if (i == n) {
                runOpen = true;
                runLenPos = thisRunLenPos;
                runLenSize = thisRunLenSize;
                runLength = runLen;
            }
        }
        else {
            assert(token == 0x01 && "seekOrResume: corrupt token in encoded stream");
            int64_t dd = 0;
            zigzag_i64_decode(data, size, pos, dd);
            const int64_t delta = prevDelta + dd;
            const uint64_t cur = prev + static_cast<uint64_t>(delta);
            if (key <= cur)
                return {i, key == cur};
            prev = cur;
            prevDelta = delta;
            ++i;
            runOpen = false;
        }
    }
    // Reached the real end without finding key: tail case. The state needed to append() is
    // already exactly what the loop above left behind.
    out.assign(data, data + pos);
    return {n, false};
}

} // namespace Compression

// ========== GENERIC TEMPLATE IMPLEMENTATIONS ==========

namespace Compression {

// ---- Generic Delta-of-Delta with RLE ----
template <typename T>
int delta_of_delta_rle_encode(const T* data, std::size_t n, std::vector<std::byte>& out) {
    if (!data && n != 0)
        return -1;
    out.clear();
    out.reserve(n * sizeof(T));
    if (n == 0)
        return 0;

    // x0
    varint_encode<T>(data[0], out);
    if (n == 1)
        return 0;

    // d1 = x1 - x0
    delta_type_t<T> d1 = static_cast<delta_type_t<T>>(data[1]) - static_cast<delta_type_t<T>>(data[0]);
    zigzag_encode<delta_type_t<T>>(d1, out);
    if (n == 2)
        return 0;

    delta_type_t<T> prevDelta = d1;
    T prev = data[1];

    std::size_t i = 2;
    while (i < n) {
        T cur = data[i];
        delta_type_t<T> delta = static_cast<delta_type_t<T>>(cur) - static_cast<delta_type_t<T>>(prev);
        delta_type_t<T> dd = delta - prevDelta;

        if (dd == 0) {
            // Run of dd==0 starting at i
            uint64_t run = 1;
            delta_type_t<T> pd = delta;
            T pv = cur;
            for (std::size_t j = i + 1; j < n; j++) {
                T c2 = data[j];
                delta_type_t<T> d2 = static_cast<delta_type_t<T>>(c2) - static_cast<delta_type_t<T>>(pv);
                delta_type_t<T> dd2 = d2 - pd;
                if (dd2 != 0)
                    break;
                ++run;
                pd = d2;
                pv = c2;
            }

            out.push_back(static_cast<std::byte>(0x00));
            varint_u64_encode(run, out);

            // Consume run
            for (uint64_t k = 0; k < run; ++k) {
                T c3 = data[i + k];
                delta_type_t<T> d3 = static_cast<delta_type_t<T>>(c3) - static_cast<delta_type_t<T>>(prev);
                prevDelta = d3;
                prev = c3;
            }
            i += run;
            continue;
        }

        out.push_back(static_cast<std::byte>(0x01));
        zigzag_encode<delta_type_t<T>>(dd, out);
        prevDelta = delta;
        prev = cur;
        ++i;
    }
    return 0;
}

template <typename T>
int delta_of_delta_rle_decode(const std::byte* data, std::size_t size, std::size_t n, std::vector<T>& out) {
    if (!data && size != 0)
        return -1;
    out.clear();
    out.resize(n);
    if (n == 0)
        return 0;

    std::size_t pos = 0;
    T x0 = 0;
    if (varint_decode<T>(data, size, pos, x0) != 0)
        return -1;
    out[0] = x0;
    if (n == 1)
        return 0;

    delta_type_t<T> d1 = 0;
    if (zigzag_decode<delta_type_t<T>>(data, size, pos, d1) != 0)
        return -1;

    T x1 = x0 + static_cast<T>(d1);
    out[1] = x1;
    if (n == 2)
        return 0;

    delta_type_t<T> prevDelta = d1;
    T prev = x1;
    std::size_t i = 2;
    while (i < n) {
        if (pos >= size)
            return -1;
        uint8_t token = static_cast<uint8_t>(data[pos++]);
        if (token == 0x00) {
            uint64_t runLength = 0;
            if (varint_u64_decode(data, size, pos, runLength) != 0)
                return -1;
            for (uint64_t k = 0; k < runLength; k++) {
                if (i >= n)
                    return -1;
                // dd == 0 --> delta stays same
                delta_type_t<T> delta = prevDelta;
                T cur = prev + static_cast<T>(delta);
                out[i++] = cur;
                prev = cur;
                prevDelta = delta;
            }
        } else if (token == 0x01) {
            delta_type_t<T> dd = 0;
            if (zigzag_decode<delta_type_t<T>>(data, size, pos, dd) != 0)
                return -1;
            delta_type_t<T> delta = prevDelta + dd;
            T cur = prev + static_cast<T>(delta);
            out[i++] = cur;
            prev = cur;
            prevDelta = delta;
        } else {
            return -1;
        }
    }
    return 0;
}

// ========== EXPLICIT TEMPLATE INSTANTIATIONS ==========

template int delta_of_delta_rle_encode<int32_t>(const int32_t*, std::size_t, std::vector<std::byte>&);
template int delta_of_delta_rle_decode<int32_t>(const std::byte*, std::size_t, std::size_t, std::vector<int32_t>&);
template int delta_of_delta_rle_encode<int64_t>(const int64_t*, std::size_t, std::vector<std::byte>&);
template int delta_of_delta_rle_decode<int64_t>(const std::byte*, std::size_t, std::size_t, std::vector<int64_t>&);
template int delta_of_delta_rle_encode<uint32_t>(const uint32_t*, std::size_t, std::vector<std::byte>&);
template int delta_of_delta_rle_decode<uint32_t>(const std::byte*, std::size_t, std::size_t, std::vector<uint32_t>&);
template int delta_of_delta_rle_encode<uint64_t>(const uint64_t*, std::size_t, std::vector<std::byte>&);
template int delta_of_delta_rle_decode<uint64_t>(const std::byte*, std::size_t, std::size_t, std::vector<uint64_t>&);

} // namespace Compression
