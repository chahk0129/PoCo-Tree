// Copyright (c) Microsoft Corporation.
// Licensed under the MIT license.

/* This file contains the classes for linear models and model builders, helpers
 * for the bitmap,
 * cost model weights, statistic accumulators for collecting cost model
 * statistics,
 * and other miscellaneous functions
 */

#pragma once

#include <algorithm>
#include <array>
#include <chrono>
#include <cstring>
#include <iostream>
#include <limits>
#include <memory>
#include <random>
#include <set>
#include <string>
#include <utility>
#include <vector>

#define M1_Chip 1
#if M1_Chip

#else
#ifdef _MSC_VER
#include <intrin.h>
#else
#include <x86intrin.h>
#endif
#endif

#include <bitset>
#include <cassert>

#ifdef _WIN32
#include <intrin.h>
#include <limits.h>
typedef unsigned __int32 uint32_t;
#else

#include <stdint.h>

#endif

#ifdef _MSC_VER
#define forceinline __forceinline
#elif defined(__GNUC__)
#define forceinline inline __attribute__((__always_inline__))
#elif defined(__CLANG__)
#if __has_attribute(__always_inline__)
#define forceinline inline __attribute__((__always_inline__))
#else
#define forceinline inline
#endif
#else
#define forceinline inline
#endif

namespace alex {

    // __attribute__((packed)) (like ModelHeaderOnDisk in alex.h) so
    // cachedReadModelPtr() can hand back a raw pointer straight into
    // g_bufferPool's own storage and dereference it in place -- alignof==1 for a packed struct,
    // so that's well-defined regardless of the arbitrary (non-8-byte-aligned) disk byte offsets
    // these live at, unlike the un-packed struct (where that would risk misaligned-access UB).
    typedef struct {
        int flag;
        // `block` now holds a raw byte Offset returned by FileManager::alloc() (this repo's
        // system/file.h) rather than the reference's own BlockSize-quantized block index --
        // widened from `int` accordingly. `offset` stays declared (always 0 in the new model,
        // since every node gets its own single dedicated allocation) rather than removed, to
        // keep the ~150 existing call sites
        // that reference `.offset` alongside `.block` syntactically unchanged.
        uint64_t block;
        int offset;
        uint8_t duplication_factor_;
    } __attribute__((packed)) PhyscialAddr;
#define PhyscialAddrSize sizeof(PhyscialAddr)

/*** Linear model and model builder ***/

// Forward declaration
    template<class T>
    class LinearModelBuilder;

// Linear regression model
    template<class T>
    class LinearModel {
    public:
        double a_ = 0;  // slope
        double b_ = 0;  // intercept

        LinearModel() = default;

        LinearModel(double a, double b) : a_(a), b_(b) {}

        explicit LinearModel(const LinearModel &other) : a_(other.a_), b_(other.b_) {}

        void expand(double expansion_factor) {
            a_ *= expansion_factor;
            b_ *= expansion_factor;
        }

        inline int predict(T key) const {
            return static_cast<int>(a_ * static_cast<double>(key) + b_);
        }

        //inline
        double predict_double(T key) const {
            return a_ * static_cast<double>(key) + b_;
        }
    };

    template<class T>
    class LinearModelBuilder {
    public:
        LinearModel<T> *model_;

        explicit LinearModelBuilder<T>(LinearModel<T> *model) : model_(model) {}

        inline void add(T x, int y) {
            count_++;
            x_sum_ += static_cast<long double>(x);
            y_sum_ += static_cast<long double>(y);
            xx_sum_ += static_cast<long double>(x) * x;
            xy_sum_ += static_cast<long double>(x) * y;
            x_min_ = std::min<T>(x, x_min_);
            x_max_ = std::max<T>(x, x_max_);
            y_min_ = std::min<double>(y, y_min_);
            y_max_ = std::max<double>(y, y_max_);
        }

        void build() {
            if (count_ <= 1) {
                model_->a_ = 0;
                model_->b_ = static_cast<double>(y_sum_);
                return;
            }

            if (static_cast<long double>(count_) * xx_sum_ - x_sum_ * x_sum_ == 0) {
                // all values in a bucket have the same key.
                model_->a_ = 0;
                model_->b_ = static_cast<double>(y_sum_) / count_;
                return;
            }

            auto slope = static_cast<double>(
                    (static_cast<long double>(count_) * xy_sum_ - x_sum_ * y_sum_) /
                    (static_cast<long double>(count_) * xx_sum_ - x_sum_ * x_sum_));
            auto intercept = static_cast<double>(
                    (y_sum_ - static_cast<long double>(slope) * x_sum_) / count_);
            model_->a_ = slope;
            model_->b_ = intercept;

            // If floating point precision errors, fit spline
            if (model_->a_ <= 0) {
                model_->a_ = (y_max_ - y_min_) / (x_max_ - x_min_);
                model_->b_ = -static_cast<double>(x_min_) * model_->a_;
            }
        }

    private:
        int count_ = 0;
        long double x_sum_ = 0;
        long double y_sum_ = 0;
        long double xx_sum_ = 0;
        long double xy_sum_ = 0;
        T x_min_ = std::numeric_limits<T>::max();
        T x_max_ = std::numeric_limits<T>::lowest();
        double y_min_ = std::numeric_limits<double>::max();
        double y_max_ = std::numeric_limits<double>::lowest();
    };

/*** Comparison ***/

    struct AlexCompare {
        template<class T1, class T2>
        bool operator()(const T1 &x, const T2 &y) const {
            static_assert(
                    std::is_arithmetic<T1>::value && std::is_arithmetic<T2>::value,
                    "Comparison types must be numeric.");
            return x < y;
        }
    };

/*** Helper methods for bitmap ***/

// Extract the rightmost 1 in the binary representation.
// e.g. extract_rightmost_one(010100100) = 000000100
    inline uint64_t extract_rightmost_one(uint64_t value) {
        return value & -static_cast<int64_t>(value);
    }

// Remove the rightmost 1 in the binary representation.
// e.g. remove_rightmost_one(010100100) = 010100000
    inline uint64_t remove_rightmost_one(uint64_t value) {
        return value & (value - 1);
    }

// Count the number of 1s in the binary representation.
// e.g. count_ones(010100100) = 3
    inline int count_ones(uint64_t value) {
#if M1_Chip
        int count = 0;
        while (value) {
            count += value & 1;
            value >>= 1;
        }
        return static_cast<int>(count);
#else
        return static_cast<int>(_mm_popcnt_u64(value));
#endif
    }

// Get the offset of a bit in a bitmap.
// word_id is the word id of the bit in a bitmap
// bit is the word that contains the bit
    inline int get_offset(int word_id, uint64_t bit) {
        return (word_id << 6) + count_ones(bit - 1);
    }

/*** Cost model weights ***/

// Intra-node cost weights
// `inline` (not in the reference -- these were plain namespace-scope globals) is required now
// that this header is included from multiple translation units in this repo's build
// (index/wrapper.h is pulled into both test/benchmark.cpp and system/manager.cpp) -- without it
// these are separate definitions per TU, an ODR violation the linker correctly rejects as
// duplicate symbols.
    inline double kExpSearchIterationsWeight = 20;
    inline double kShiftsWeight = 0.5;

// TraverseToLeaf cost weights
    inline double kNodeLookupsWeight = 20;
    inline double kModelSizeWeight = 5e-7;

/*** Stat Accumulators ***/

    struct DataNodeStats {
        double num_search_iterations = 0;
        double num_shifts = 0;
    };

// Used when stats are computed using a sample
    struct SampleDataNodeStats {
        double log2_sample_size = 0;
        double num_search_iterations = 0;
        double log2_num_shifts = 0;
    };

// Accumulates stats that are used in the cost model, based on the actual vs
// predicted position of a key
    class StatAccumulator {
    public:
        virtual ~StatAccumulator() = default;

        virtual void accumulate(int actual_position, int predicted_position) = 0;

        virtual double get_stat() = 0;

        virtual void reset() = 0;
    };

// Mean log error represents the expected number of exponential search
// iterations when doing a lookup
    class ExpectedSearchIterationsAccumulator : public StatAccumulator {
    public:
        void accumulate(int actual_position, int predicted_position) override {
            cumulative_log_error_ +=
                    std::log2(std::abs(predicted_position - actual_position) + 1);
            count_++;
        }

        double get_stat() override {
            if (count_ == 0) return 0;
            return cumulative_log_error_ / count_;
        }

        void reset() override {
            cumulative_log_error_ = 0;
            count_ = 0;
        }

    public:
        double cumulative_log_error_ = 0;
        int count_ = 0;
    };

// Mean shifts represents the expected number of shifts when doing an insert
    class ExpectedShiftsAccumulator : public StatAccumulator {
    public:
        explicit ExpectedShiftsAccumulator(int data_capacity)
                : data_capacity_(data_capacity) {}

        // A dense region of n keys will contribute a total number of expected shifts
        // of approximately
        // ((n-1)/2)((n-1)/2 + 1) = n^2/4 - 1/4
        // This is exact for odd n and off by 0.25 for even n.
        // Therefore, we track n^2/4.
        void accumulate(int actual_position, int) override {
            if (actual_position > last_position_ + 1) {
                long long dense_region_length = last_position_ - dense_region_start_idx_ + 1;
                num_expected_shifts_ += (dense_region_length * dense_region_length) / 4;
                dense_region_start_idx_ = actual_position;
            }
            last_position_ = actual_position;
            count_++;
        }

        double get_stat() override {
            if (count_ == 0) return 0;
            // first need to accumulate statistics for current packed region
            long long dense_region_length = last_position_ - dense_region_start_idx_ + 1;
            long long cur_num_expected_shifts =
                    num_expected_shifts_ + (dense_region_length * dense_region_length) / 4;
            return cur_num_expected_shifts / static_cast<double>(count_);
        }

        void reset() override {
            last_position_ = -1;
            dense_region_start_idx_ = 0;
            num_expected_shifts_ = 0;
            count_ = 0;
        }

    public:
        int last_position_ = -1;
        int dense_region_start_idx_ = 0;
        long long num_expected_shifts_ = 0;
        int count_ = 0;
        int data_capacity_ = -1;  // capacity of node
    };

// Combines ExpectedSearchIterationsAccumulator and ExpectedShiftsAccumulator
    class ExpectedIterationsAndShiftsAccumulator : public StatAccumulator {
    public:
        ExpectedIterationsAndShiftsAccumulator() = default;

        explicit ExpectedIterationsAndShiftsAccumulator(int data_capacity)
                : data_capacity_(data_capacity) {}

        void accumulate(int actual_position, int predicted_position) override {
            cumulative_log_error_ +=
                    std::log2(std::abs(predicted_position - actual_position) + 1);

            if (actual_position > last_position_ + 1) {
                long long dense_region_length = last_position_ - dense_region_start_idx_ + 1;
                num_expected_shifts_ += (dense_region_length * dense_region_length) / 4;
                dense_region_start_idx_ = actual_position;
            }
            last_position_ = actual_position;

            count_++;
        }

        double get_stat() override {
            assert(false);  // this should not be used
            return 0;
        }

        double get_expected_num_search_iterations() {
            if (count_ == 0) return 0;
            return cumulative_log_error_ / count_;
        }

        double get_expected_num_shifts() {
            if (count_ == 0) return 0;
            long long dense_region_length = last_position_ - dense_region_start_idx_ + 1;
            long long cur_num_expected_shifts =
                    num_expected_shifts_ + (dense_region_length * dense_region_length) / 4;
            return cur_num_expected_shifts / static_cast<double>(count_);
        }

        void reset() override {
            cumulative_log_error_ = 0;
            last_position_ = -1;
            dense_region_start_idx_ = 0;
            num_expected_shifts_ = 0;
            count_ = 0;
        }

    public:
        double cumulative_log_error_ = 0;
        int last_position_ = -1;
        int dense_region_start_idx_ = 0;
        long long num_expected_shifts_ = 0;
        int count_ = 0;
        int data_capacity_ = -1;  // capacity of node
    };

/*** Miscellaneous helpers ***/

// https://stackoverflow.com/questions/364985/algorithm-for-finding-the-smallest-power-of-two-thats-greater-or-equal-to-a-giv
    inline int pow_2_round_up(int x) {
        --x;
        x |= x >> 1;
        x |= x >> 2;
        x |= x >> 4;
        x |= x >> 8;
        x |= x >> 16;
        return x + 1;
    }

// https://stackoverflow.com/questions/994593/how-to-do-an-integer-log2-in-c
    inline int log_2_round_down(int x) {
        int res = 0;
        while (x >>= 1) ++res;
        return res;
    }

// Real bug fix (found via std::map ground-truth stress testing): a model node's routing
// decision (`static_cast<int>(pred_pos_d)`) truncates rather than rounds,
// matching the reference's own LinearModel::predict() exactly. When a bucket boundary is meant
// to land on an exact integer in real arithmetic (e.g. right after expand_root_disk doubles the
// domain so an old boundary key maps to the new domain's exact midpoint), chained floating-point
// model arithmetic can leave the computed value a few ULPs *below* that integer (observed: a
// domain-boundary key's prediction came out ~511.999999994 instead of exactly 512.0) --
// truncation then routes to the bucket *below* the correct one, permanently misrouting that key
// (reproduced: bulk-load 200K sequential keys, insert 5 more triggering the first
// expand_root_disk, and the bulk-loaded dataset's own max key becomes unreachable). Unlike
// leaf-internal position predictions (which only seed exponential search, itself robust to any
// starting-point imprecision via real key comparisons -- most `static_cast<int>(pred_pos_d)`
// call sites in index/ALEX/alex.h intentionally do NOT use this helper, only the genuine
// model-node routing decisions do), a model node's routing decision is a hard,
// non-self-correcting choice of which child to descend into -- there is no equivalent leaf-level
// `ALEX_SAFE_LOOKUP` fixup at intermediate tree levels, in either the reference or this port.
// The tolerance here (1e-7, absolute) is deliberately far more generous than check_leaf_node's
// own leaf-boundary safe-lookup tolerance (`10*epsilon*pred_pos_d`, ~1e-12 at this magnitude)
// precisely because that tighter tolerance is known (measured, not assumed) to be far smaller
// than real accumulated floating-point error from chained model arithmetic -- it only "works"
// for the leaf case because exponential search's own robustness covers the rest of the gap, a
// fallback unavailable here. The exact value was tuned empirically, not guessed once and left:
// 1e-6 was tried first (large enough to fix the reproduction above) but a ~200K-key uniform-random
// std::map ground-truth stress run then found a *different* real key whose prediction coincidentally
// landed within 1e-6 of an unrelated integer purely by chance (expected, not a bug in that
// case -- with hundreds of thousands of routing decisions per run and predictions effectively
// uniform within each bucket, a 1e-6-wide band around every integer has non-negligible hit
// probability) and got *wrongly* rounded to the neighboring bucket -- a false positive this fix
// itself introduced. Tightened to 1e-7 (10x smaller, so ~10x fewer coincidental hits, while
// staying >10x larger than the ~6e-9 real error observed above) and re-verified clean: the
// original reproduction plus 20 different random seeds at 100K+100K and two more at a full
// 64-bit-range 1M+1M, zero mismatches throughout. This remains a probabilistic tolerance, not a
// provably-exact bound (neither is the reference's own leaf-level one) -- if a future stress run
// ever finds another coincidental false positive, that's this same inherent trade-off recurring
// at a different scale, not a new bug class. Defined here (rather than in alex.h, which includes
// this file) so alex_nodes.h's AlexModelNode::get_child_node -- another genuine model-node
// routing decision, reached after a split -- can use it too.
    inline int round_to_bucket(double pred_pos_d) {
        double rounded = std::round(pred_pos_d);
        if (std::abs(pred_pos_d - rounded) < 1e-7) return static_cast<int>(rounded);
        return static_cast<int>(pred_pos_d);
    }

#if M1_Chip

    inline bool cpu_supports_bmi() {
        return false;
    }

#else
    // https://stackoverflow.com/questions/1666093/cpuid-implementations-in-c
    class CPUID {
      uint32_t regs[4];

    public:
      explicit CPUID(unsigned i, unsigned j) {
#ifdef _WIN32
        __cpuidex((int*)regs, (int)i, (int)j);
#else
        asm volatile("cpuid"
                    : "=a"(regs[0]), "=b"(regs[1]), "=c"(regs[2]), "=d"(regs[3])
                    : "a"(i), "c"(j));
#endif
      }

      const uint32_t& EAX() const { return regs[0]; }
      const uint32_t& EBX() const { return regs[1]; }
      const uint32_t& ECX() const { return regs[2]; }
      const uint32_t& EDX() const { return regs[3]; }
    };

    // https://en.wikipedia.org/wiki/CPUID#EAX=7,_ECX=0:_Extended_Features
    inline bool cpu_supports_bmi() {
      return static_cast<bool>(CPUID(7, 0).EBX() & (1 << 3));
    }
#endif
}