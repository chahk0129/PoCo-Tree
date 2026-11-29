// Copyright (c) Microsoft Corporation.
// Licensed under the MIT license.

/*
 * ALEX with key type T and payload type P, combined type V=std::pair<T, P>.
 * Iterating through keys is done using an "Iterator".
 * Iterating through tree nodes is done using a "NodeIterator".
 *
 * Core user-facing API of Alex:
 * - Alex()
 * - void bulk_load(V values[], int num_keys)
 * - void insert(T key, P payload)
 * - int erase_one(T key)
 * - int erase(T key)
 * - Iterator find(T key)  // for exact match
 * - Iterator begin()
 * - Iterator end()
 * - Iterator lower_bound(T key)
 * - Iterator upper_bound(T key)
 *
 * User-facing API of Iterator:
 * - void operator ++ ()  // post increment
 * - V operator * ()  // does not return reference to V by default
 * - const T& key ()
 * - P& payload ()
 * - bool is_end()
 * - bool operator == (const Iterator & rhs)
 * - bool operator != (const Iterator & rhs)
 */

#pragma once

#include <fstream>
#include <iostream>
#include <set>
#include <stack>
#include <type_traits>

#include "alex_base.h"
#include "alex_fanout_tree.h"
#include "alex_nodes.h"
#include "system/file.h"
#include "system/buffer_pool.h"
#include "system/packed_space.h"

#define DiskSetting 1
#define _Debug 0
#define Profiling 1
// Whether we account for floating-point precision issues when traversing down
// ALEX.
// These issues rarely occur in practice but can cause incorrect behavior.
// Turning this on will cause slight performance overhead due to extra
// computation and possibly accessing two data nodes to perform a lookup.
#define ALEX_SAFE_LOOKUP 1
namespace alex {

// Sentinel "no address" value for every widened block/offset field below (PhyscialAddr.block,
// DataHeaderOnDisk.pre_leaf_block/next_leaf_block, MetaNode's own block fields). The reference
// used -1 (with one inconsistent `> 0` check found at write_data_node's next-leaf patch site)
// because block 0 was permanently reserved for its on-disk MetaNode, so
// 0 could never be a real node address. Under the new model block 0 is a perfectly ordinary
// allocation, so -1-as-unsigned (which silently becomes UINT64_MAX anyway) and 0 are both real
// possible addresses -- kNoAddr is the actual sentinel now, used consistently everywhere a block
// field means "no such node" (fixing that inconsistency, not just relocating it).
static constexpr uint64_t kNoAddr = std::numeric_limits<uint64_t>::max();

// Replaces storage_management.h's StorageManager/BlockSize/Block/MetaNode (a single-file,
// append-only, never-freed design). Every
// node now gets its own single `FileManager::alloc()`'d region sized exactly to its own
// header+payload (never block-quantized, never spans multiple allocations -- guaranteed by
// lowering params_.max_node_size, see the Alex() constructors below), so there is no shared
// write cursor and no block-spanning-read concept left to port; MetaNode keeps only the fields
// that still carry real meaning (root pointer, outermost-leaf pointers), stays in-memory-only
// (never persisted/reloaded, matching every other index in this repo), and drops
// next_block/next_offset (the old shared cursor) entirely.
typedef struct {
    uint64_t root_block_id = kNoAddr;
    int root_offset = 0;
    int is_leaf = 1; // 1 = ALEXDataType, 0 = ALEXModelType, matches PhyscialAddr.flag's convention
    uint64_t last_data_node_block = kNoAddr; // most-recently-written data node -- the implicit
                                             // "previous leaf" cursor write_data_node's
                                             // sibling-patch logic reads
    int last_data_node_offset = 0;
    uint64_t left_most_block = kNoAddr;
    int left_most_offset = 0;
    uint64_t right_most_block = kNoAddr;
    int right_most_offset = 0;
    uint8_t dup_left = 0;
    uint8_t dup_right = 0;
    uint8_t dup_root = 0;
} MetaNode;

template <class T, class P, class Compare = AlexCompare,
          class Alloc = std::allocator<std::pair<T, P>>,
          bool allow_duplicates = true>
class Alex {
  static_assert(std::is_arithmetic<T>::value, "ALEX key type must be numeric.");
  static_assert(std::is_same<Compare, AlexCompare>::value,
                "Must use AlexCompare.");

 public:
  // Value type, returned by dereferencing an iterator
  typedef std::pair<T, P> V;

  // ALEX class aliases
  typedef Alex<T, P, Compare, Alloc, allow_duplicates> self_type;
  typedef AlexModelNode<T, P, Alloc> model_node_type;
  typedef AlexDataNode<T, P, Compare, Alloc, allow_duplicates> data_node_type;

  // Forward declaration for iterators
  class Iterator;
  class ConstIterator;
  class ReverseIterator;
  class ConstReverseIterator;
  class NodeIterator;  // Iterates through all nodes with pre-order traversal

  AlexNode<T, P>* root_node_ = nullptr;
  model_node_type* superroot_ =
      nullptr;  // phantom node that is the root's parent

  /* User-changeable parameters */
  struct Params {
    // When bulk loading, Alex can use provided knowledge of the expected
    // fraction of operations that will be inserts
    // For simplicity, operations are either point lookups ("reads") or inserts
    // ("writes)
    // i.e., 0 means we expect a read-only workload, 1 means write-only
    double expected_insert_frac = 1;
    // Maximum node size, in bytes. By default, 16MB.
    // Higher values result in better average throughput, but worse tail/max
    // insert latency
    int max_node_size = 1 << 24;
    // Approximate model computation: bulk load faster by using sampling to
    // train models
    bool approximate_model_computation = true;
    // Approximate cost computation: bulk load faster by using sampling to
    // compute cost
    bool approximate_cost_computation = false;
  };
  Params params_;

  /* Setting max node size automatically changes these parameters */
  struct DerivedParams {
    // The defaults here assume the default max node size of 16MB
    int max_fanout = 1 << 21;  // assumes 8-byte pointers
    int max_data_node_slots = (1 << 24) / sizeof(V);
//      int max_data_node_slots = (1 << 15) / sizeof(V);

  };
  DerivedParams derived_params_;

  /* Counters, useful for benchmarking and profiling */
  struct Stats {
    int num_keys = 0;
    int num_model_nodes = 0;  // num model nodes
    int num_data_nodes = 0;   // num data nodes
    int num_expand_and_scales = 0;
    int num_expand_and_retrains = 0;
    int num_downward_splits = 0;
    int num_sideways_splits = 0;
    int num_model_node_expansions = 0;
    int num_model_node_splits = 0;
    long long num_downward_split_keys = 0;
    long long num_sideways_split_keys = 0;
    long long num_model_node_expansion_pointers = 0;
    long long num_model_node_split_pointers = 0;
    mutable long long num_node_lookups = 0;
    mutable long long num_lookups = 0;
    long long num_inserts = 0;
    double splitting_time = 0;
    double cost_computation_time = 0;
  };
  Stats stats_;

  /* These are for research purposes, a user should not change these */
  struct ExperimentalParams {
    // Fanout selection method used during bulk loading: 0 means use bottom-up
    // fanout tree, 1 means top-down
    int fanout_selection_method = 0;
    // Policy when a data node experiences significant cost deviation.
    // 0 means always split node in 2
    // 1 means decide between no splitting or splitting in 2
    // 2 means use a full fanout tree to decide the splitting strategy
    int splitting_policy_method = 1;
    // Splitting upwards means that a split can propagate all the way up to the
    // root, like a B+ tree
    // Splitting upwards can result in a better RMI, but has much more overhead
    // than splitting sideways
    bool allow_splitting_upwards = false;
  };
  ExperimentalParams experimental_params_;

  /* Structs used internally */

 private:
  /* Statistics related to the key domain.
   * The index can hold keys outside the domain, but lookups/inserts on those
   * keys will be inefficient.
   * If enough keys fall outside the key domain, then we expand the key domain.
   */
  struct InternalStats {
    T key_domain_min_ = std::numeric_limits<T>::max();
    T key_domain_max_ = std::numeric_limits<T>::lowest();
    int num_keys_above_key_domain = 0;
    int num_keys_below_key_domain = 0;
    int num_keys_at_last_right_domain_resize = 0;
    int num_keys_at_last_left_domain_resize = 0;
    T min_key_in_left = std::numeric_limits<T>::max();
    T max_key_in_right = std::numeric_limits<T>::lowest();
  };
  InternalStats istats_;

  /* Save the traversal path down the RMI by having a linked list of these
   * structs. */
  struct TraversalNode {
    model_node_type* node = nullptr;
    int bucketID = -1;
  };

  /* Used when finding the best way to propagate up the RMI when splitting
   * upwards.
   * Cost is in terms of additional model size created through splitting
   * upwards, measured in units of pointers.
   * One instance of this struct is created for each node on the traversal path.
   * User should take into account the cost of metadata for new model nodes
   * (base_cost). */
  struct SplitDecisionCosts {
    static constexpr double base_cost =
        static_cast<double>(sizeof(model_node_type)) / sizeof(void*);
    // Additional cost due to this node if propagation stops at this node.
    // Equal to 0 if redundant slot exists, otherwise number of new pointers due
    // to node expansion.
    double stop_cost = 0;
    // Additional cost due to this node if propagation continues past this node.
    // Equal to number of new pointers due to node splitting, plus size of
    // metadata of new model node.
    double split_cost = 0;
  };

  // At least this many keys must be outside the domain before a domain
  // expansion is triggered.
  static const int kMinOutOfDomainKeys = 5;
  // After this many keys are outside the domain, a domain expansion must be
  // triggered.
  static const int kMaxOutOfDomainKeys = 1000;
  // When the number of max out-of-domain (OOD) keys is between the min and
  // max, expand the domain if the number of OOD keys is greater than the
  // expected number of OOD due to randomness by greater than the tolereance
  // factor.
  static const int kOutOfDomainToleranceFactor = 2;

  Compare key_less_ = Compare();
  Alloc allocator_ = Alloc();

  /*** Constructors and setters ***/
 public:
  // Two FileManager instances (system/file.h) replace the reference's own StorageManager* sm/
  // data_node_sm. metanode/
  // metanode_data_node stay as ordinary in-memory fields (never persisted/reloaded across
  // restarts, matching every other index port here) -- load_metanode()/sync_metanode() and their
  // block-0 on-disk MetaNode layout are dropped entirely.
  FileManager modelFile_;
  FileManager dataFile_;
  // Packed placement and reuse of freed node space, one per file.
  PackedSpace modelSpace_{sizeof(ModelHeaderOnDisk)};
  PackedSpace dataSpace_{sizeof(DataHeaderOnDisk)};
  MetaNode metanode;
  MetaNode metanode_data_node;

  #define ALL_DISK 0
  #define LEAF_DISK 1
  int hybrid_mode = ALL_DISK;

  // The one constructor this port actually uses -- matches this repo's own convention (every
  // other index here takes `(const std::string& file, bool truncate)`, see index/wrapper.h).
  // Two on-disk files, matching the reference's own two-StorageManager design: `file` for model
  // nodes, `file + ".alexdata"` for data nodes.
  // 8 KB max_node_size: 512-slot data nodes, fanout <= 1024.
  Alex(const std::string& file, bool truncate) : modelFile_(file, truncate), dataFile_(file + ".alexdata", truncate) {
    set_max_node_size(1 << 13);
  }

  Alex() = delete;

  ~Alex() {
  }

  Alex(const Compare& comp, const Alloc& alloc = Alloc())
      : key_less_(comp), allocator_(alloc) {
    // Set up root as empty data node
    auto empty_data_node = new (data_node_allocator().allocate(1))
        data_node_type(key_less_, allocator_);
    empty_data_node->bulk_load(nullptr, 0);
    root_node_ = empty_data_node;
    stats_.num_data_nodes++;
    create_superroot();
  }

  Alex(const Alloc& alloc) : allocator_(alloc) {
    // Set up root as empty data node
    auto empty_data_node = new (data_node_allocator().allocate(1))
        data_node_type(key_less_, allocator_);
    empty_data_node->bulk_load(nullptr, 0);
    root_node_ = empty_data_node;
    stats_.num_data_nodes++;
    create_superroot();
  }

  // Initializes with range [first, last). The range does not need to be
  // sorted. This creates a temporary copy of the data. If possible, we
  // recommend directly using bulk_load() instead.
  template <class InputIterator>
  explicit Alex(InputIterator first, InputIterator last, const Compare& comp,
                const Alloc& alloc = Alloc())
      : key_less_(comp), allocator_(alloc) {
    std::vector<V> values;
    for (auto it = first; it != last; ++it) {
      values.push_back(*it);
    }
    std::sort(values.begin(), values.end(),
              [this](auto const& a, auto const& b) {
                return key_less_(a.first, b.first);
              });
    bulk_load(values.data(), static_cast<int>(values.size()));
  }

  // Initializes with range [first, last). The range does not need to be
  // sorted. This creates a temporary copy of the data. If possible, we
  // recommend directly using bulk_load() instead.
  template <class InputIterator>
  explicit Alex(InputIterator first, InputIterator last,
                const Alloc& alloc = Alloc())
      : allocator_(alloc) {
    std::vector<V> values;
    for (auto it = first; it != last; ++it) {
      values.push_back(*it);
    }
    std::sort(values.begin(), values.end(),
              [this](auto const& a, auto const& b) {
                return key_less_(a.first, b.first);
              });
    bulk_load(values.data(), static_cast<int>(values.size()));
  }

  explicit Alex(const self_type& other)
      : params_(other.params_),
        derived_params_(other.derived_params_),
        stats_(other.stats_),
        experimental_params_(other.experimental_params_),
        istats_(other.istats_),
        key_less_(other.key_less_),
        allocator_(other.allocator_) {
    superroot_ =
        static_cast<model_node_type*>(copy_tree_recursive(other.superroot_));
    root_node_ = superroot_->children_[0];
  }

  Alex& operator=(const self_type& other) {
    if (this != &other) {
      for (NodeIterator node_it = NodeIterator(this); !node_it.is_end();
           node_it.next()) {
        delete_node(node_it.current());
      }
      delete_node(superroot_);
      params_ = other.params_;
      derived_params_ = other.derived_params_;
      experimental_params_ = other.experimental_params_;
      istats_ = other.istats_;
      stats_ = other.stats_;
      key_less_ = other.key_less_;
      allocator_ = other.allocator_;
      superroot_ =
          static_cast<model_node_type*>(copy_tree_recursive(other.superroot_));
      root_node_ = superroot_->children_[0];
    }
    return *this;
  }

  void swap(const self_type& other) {
    std::swap(params_, other.params_);
    std::swap(derived_params_, other.derived_params_);
    std::swap(experimental_params_, other.experimental_params_);
    std::swap(istats_, other.istats_);
    std::swap(stats_, other.stats_);
    std::swap(key_less_, other.key_less_);
    std::swap(allocator_, other.allocator_);
    std::swap(superroot_, other.superroot_);
    std::swap(root_node_, other.root_node_);
  }

  ////////////// Code for Disk Setting /////////////
  #define ALEXModelType 0
  #define ALEXDataType 1
  // __attribute__((packed)) (matching PhyscialAddr's own, alex_base.h) -- see that struct's
  // comment for why: makes a raw pointer into g_bufferPool's own storage safe to dereference in
  // place regardless of the arbitrary disk byte offset it starts at.
  typedef struct {
    char node_type;
    char empty_byte_count;
    int children_number;
    double slope;
    double intercept;
    // Need to add other stats later
    double cost;
    int level;
    uint8_t duplication_factor_;
  } __attribute__((packed)) ModelHeaderOnDisk;
  #define ModelHeaderOnDiskSize sizeof(ModelHeaderOnDisk)

  typedef struct {
    char node_type;
	  char empty_byte_count_1; // dead under the new single-alloc-per-node model -- always 0
    char empty_byte_count_2; // same
    // Widened to match PhyscialAddr.block (alex_base.h) -- holds a raw FileManager Offset now,
    // not a BlockSize-quantized block index.
    uint64_t pre_leaf_block;
    int pre_leaf_offset;
    uint64_t next_leaf_block;
    int next_leaf_offset;
    int data_capacity;
    int num_keys;
    int bitmap_size;
    double slope;
    double intercept;
    T first_key;
    T last_key;

     // stats
    double cost;
    int level;
    uint8_t duplication_factor_;
    long long num_shifts_;
    long long num_exp_search_iterations_;
    int num_lookups_;
    int num_inserts_;
    int num_resizes_;
    int num_right_out_of_bounds_inserts_;
    int num_left_out_of_bounds_inserts_;
    double expected_avg_exp_search_iterations_;
    double expected_avg_shifts_;
    T max_key_;
    T min_key_;
    double expansion_threshold_;
    double contraction_threshold_;
    int  max_slots_;
  } DataHeaderOnDisk;
  #define DataHeaderOnDiskSize sizeof(DataHeaderOnDisk)

  // __attribute__((packed)) (like ModelHeaderOnDisk/PhyscialAddr) -- purely a safety annotation
  // here, not a layout change: two same-size 8-byte fields have no internal padding anyway. Lets
  // get_key_cached/get_value_cached reinterpret_cast a cachedReadDataPtr() result directly as
  // ItemOnDisk* with no alignment UB, on top of the on-disk layout's own guarantee
  // (dataNodeStart's comment) that every item's byte offset is already ItemOnDiskSize-aligned.
  typedef struct {
    T key;
    P value;
  } __attribute__((packed)) ItemOnDisk;
  #define ItemOnDiskSize sizeof(ItemOnDisk)

  // ==== Packed on-disk layout (kPageSize blocks) ====
  // Nodes are packed back to back in each file. A node's header never straddles a block: if it
  // doesn't fit in what's left of the cursor's block, the node starts at the next block.
  //
  // Data node = [DataHeaderOnDisk | bitmap | items], contiguous. Its start is shifted by 8 B when
  // needed so the items are ItemOnDiskSize-aligned, so no item or bitmap word straddles a block.
  static uint64_t dataNodeStart(uint64_t cursor, int bitmap_size) {
    for (;;) {
      if (kPageSize - cursor % kPageSize < DataHeaderOnDiskSize) {
        cursor += kPageSize - cursor % kPageSize;
        continue;
      }
      const uint64_t misalign = (cursor + DataHeaderOnDiskSize + static_cast<uint64_t>(bitmap_size) * sizeof(uint64_t)) % ItemOnDiskSize;
      if (misalign != 0) {
        cursor += ItemOnDiskSize - misalign;
        continue;
      }
      return cursor;
    }
  }
  static uint64_t dataNodeEnd(uint64_t start, int bitmap_size, int data_capacity) {
    return start + DataHeaderOnDiskSize + static_cast<uint64_t>(bitmap_size) * sizeof(uint64_t) +
           static_cast<uint64_t>(data_capacity) * ItemOnDiskSize;
  }

  // Model node = [ModelHeaderOnDisk | pad | children]: pad so the rest of the header's block is a
  // whole number of children, the first c1 children fill it, then kChildrenPerBlock per full block
  // (block tail unused), so no child pointer straddles a block.
  static constexpr int kChildrenPerBlock = static_cast<int>(kPageSize / PhyscialAddrSize);
  struct ModelLayout {
    uint64_t addr;          // header address
    uint64_t childrenStart; // address of child 0
    int c1;                 // children that fit in the header's block
    uint64_t end;           // first byte after the node
  };
  static ModelLayout modelLayout(uint64_t cursor, int children_number) {
    ModelLayout l;
    if (kPageSize - cursor % kPageSize < ModelHeaderOnDiskSize)
      cursor += kPageSize - cursor % kPageSize;
    l.addr = cursor;
    uint64_t s = cursor + ModelHeaderOnDiskSize;
    if (s % kPageSize != 0)
      s += (kPageSize - s % kPageSize) % PhyscialAddrSize;
    l.childrenStart = s;
    l.c1 = (s % kPageSize == 0) ? 0 : static_cast<int>((kPageSize - s % kPageSize) / PhyscialAddrSize);
    const int first = std::min(l.c1, children_number);
    const int rest = children_number - first;
    uint64_t e = s + static_cast<uint64_t>(first) * PhyscialAddrSize;
    if (rest > 0) // block-aligned here: the first c1 children exactly fill the header's block
      e += static_cast<uint64_t>(rest / kChildrenPerBlock) * kPageSize + static_cast<uint64_t>(rest % kChildrenPerBlock) * PhyscialAddrSize;
    l.end = e;
    return l;
  }
  static uint64_t childSlotAddr(const ModelLayout& l, int i) {
    if (i < l.c1)
      return l.childrenStart + static_cast<uint64_t>(i) * PhyscialAddrSize;
    const uint64_t base = (l.childrenStart + kPageSize - 1) / kPageSize * kPageSize; // first full block
    const int r = i - l.c1;
    return base + static_cast<uint64_t>(r / kChildrenPerBlock) * kPageSize +
           static_cast<uint64_t>(r % kChildrenPerBlock) * PhyscialAddrSize;
  }
  // `addr` is a model node's header address (the layout only depends on it, not on the count).
  static uint64_t childSlotAddr(uint64_t addr, int i) { return childSlotAddr(modelLayout(addr, i + 1), i); }

  // Children [start, start+count): one read for the run in the header's block, then the rest of
  // the (contiguous) full blocks in bounded multi-block reads.
  void readChildren(uint64_t addr, int start, int count, PhyscialAddr* dst) {
    const ModelLayout l = modelLayout(addr, start + count);
    int done = 0;
    if (start < l.c1) {
      const int n = std::min(count, l.c1 - start);
      modelFile_.read(reinterpret_cast<char*>(dst), childSlotAddr(l, start), static_cast<size_t>(n) * PhyscialAddrSize);
      done = n;
    }
    constexpr int kSpanBlocks = 256;
    std::vector<char> span;
    while (done < count) {
      const int r0 = start + done - l.c1;
      const int blockIdx = r0 / kChildrenPerBlock;
      const int inSpan = std::min(count - done, kSpanBlocks * kChildrenPerBlock - r0 % kChildrenPerBlock);
      const int rLast = r0 + inSpan - 1;
      const uint64_t spanAddr = childSlotAddr(l, l.c1 + blockIdx * kChildrenPerBlock);
      const uint64_t spanBytes = static_cast<uint64_t>(rLast / kChildrenPerBlock - blockIdx) * kPageSize +
                                 static_cast<uint64_t>(rLast % kChildrenPerBlock + 1) * PhyscialAddrSize;
      span.resize(spanBytes);
      modelFile_.read(span.data(), spanAddr, spanBytes);
      for (int r = r0; r <= rLast; r++) {
        const uint64_t off = static_cast<uint64_t>(r / kChildrenPerBlock - blockIdx) * kPageSize +
                             static_cast<uint64_t>(r % kChildrenPerBlock) * PhyscialAddrSize;
        std::memcpy(dst + done++, span.data() + off, PhyscialAddrSize);
      }
    }
  }

  // Children [start, start+count) in one write: the image spans their slots, with any block-tail
  // gap in between (unused bytes of this same node) zero-filled.
  void writeChildren(uint64_t addr, int start, int count, const PhyscialAddr* src) {
    if (count <= 0) return;
    const ModelLayout l = modelLayout(addr, start + count);
    const uint64_t first = childSlotAddr(l, start);
    const uint64_t last = childSlotAddr(l, start + count - 1) + PhyscialAddrSize;
    std::vector<char> image(last - first, 0);
    for (int i = 0; i < count; i++)
      std::memcpy(image.data() + (childSlotAddr(l, start + i) - first), src + i, PhyscialAddrSize);
    modelFile_.write(image.data(), first, image.size());
  }

  void freeDataNode(uint64_t addr, int bitmap_size, int data_capacity) {
    dataSpace_.release(addr, dataNodeEnd(addr, bitmap_size, data_capacity));
  }
  void freeModelNode(uint64_t addr, int children_number) {
    modelSpace_.release(addr, modelLayout(addr, children_number).end);
  }

void init_model_node_from_disk(model_node_type *model_node, ModelHeaderOnDisk mh, PhyscialAddr *children) {
  model_node->num_children_ = mh.children_number;
  model_node->level_ = mh.level;
  model_node->cost_ = mh.cost;
  model_node->model_.a_ = mh.slope;
  model_node->model_.b_ = mh.intercept;
  model_node->childrenAddrs = new PhyscialAddr[model_node->num_children_];
  for (int i = 0; i < model_node->num_children_; i++) {
    model_node->childrenAddrs[i] = children[i];
  }
  model_node->duplication_factor_ = mh.duplication_factor_;
}

  void init_from_disk(data_node_type *data_node ,DataHeaderOnDisk dh, uint64_t *bitmaps_, ItemOnDisk *items) {
    data_node->data_capacity_ = dh.data_capacity;
    data_node->num_keys_ = dh.num_keys;
    data_node->bitmap_size_ = dh.bitmap_size;
    data_node->num_shifts_ = dh.num_shifts_;
    data_node->num_exp_search_iterations_ = dh.num_exp_search_iterations_;
    data_node->num_lookups_ = dh.num_lookups_;
    data_node->num_inserts_ = dh.num_inserts_;
    data_node->num_resizes_ = dh.num_resizes_;
    data_node->max_key_ = dh.max_key_;
    data_node->min_key_ = dh.min_key_;
    data_node->num_right_out_of_bounds_inserts_ = dh.num_right_out_of_bounds_inserts_;
    data_node->num_left_out_of_bounds_inserts_ = dh.num_left_out_of_bounds_inserts_;
    data_node->expected_avg_exp_search_iterations_ = dh.expected_avg_exp_search_iterations_;
    data_node->expected_avg_shifts_ = dh.expected_avg_shifts_;
    data_node->duplication_factor_ = dh.duplication_factor_;
    data_node->level_ = dh.level;
    data_node->cost_ = dh.cost;
    data_node->model_.a_ = dh.slope;
    data_node->model_.b_ = dh.intercept;
    data_node->expansion_threshold_ = dh.expansion_threshold_;
    data_node->contraction_threshold_ = dh.contraction_threshold_;
    data_node->max_slots_ = dh.max_slots_;
    #if ALEX_DATA_NODE_SEP_ARRAYS
    // Was plain `new T[...]`/`new P[...]` -- mismatched with ~AlexDataNode()'s
    // key_allocator().deallocate()/payload_allocator().deallocate() (an alloc-dealloc mismatch:
    // operator new[] freed via a std::allocator-style deallocate, confirmed by AddressSanitizer).
    // Undefined behavior that happened to mostly work for these trivial types, but not reliably --
    // matches this file's own established pattern (see initialize() above and the #else branch
    // right below, which already gets this right) of placement-new into allocator-provided memory.
    data_node->key_slots_ = new (data_node->key_allocator().allocate(data_node->data_capacity_)) T[data_node->data_capacity_];
    for (int i = 0; i < data_node->data_capacity_; i++) {
      data_node->key_slots_[i] = items[i].key;
    }
    data_node->payload_slots_ = new (data_node->payload_allocator().allocate(data_node->data_capacity_)) P[data_node->data_capacity_];
    for (int i = 0; i < data_node->data_capacity_; i++) {
      data_node->payload_slots_[i] = items[i].value;
    }
    #else
        data_node->data_slots_ = new (value_allocator().allocate(data_node->data_capacity_))
            V[data_node->data_capacity_];
        std::copy(other.data_slots_, other.data_slots_ + other.data_capacity_,
                  data_slots_);
    #endif
        // Same alloc-dealloc mismatch as key_slots_/payload_slots_ above (plain new[] vs
        // ~AlexDataNode()'s bitmap_allocator().deallocate()) -- same fix.
        data_node->bitmap_ = new (data_node->bitmap_allocator().allocate(data_node->bitmap_size_)) uint64_t[data_node->bitmap_size_];
        std::copy(bitmaps_, bitmaps_ + data_node->bitmap_size_, data_node->bitmap_);
  }

  // ==== Meta Data ====
  // node type@char
  // model: a, b@double
  // children number@int
  // = alignment char =
  // ====== Data ======
  // pointer_array@2*int
  // ==================
  ModelHeaderOnDisk write_model_node(model_node_type *model_node, PhyscialAddr *r_addr, bool write_on_r_ddr = false) {
    ModelHeaderOnDisk mhd;
    mhd.node_type = ALEXModelType;
    mhd.slope = (model_node->model_).a_;
    mhd.intercept = (model_node->model_).b_;
    mhd.children_number = model_node->num_children_;
    mhd.duplication_factor_ = model_node->duplication_factor_;
    mhd.cost = model_node->cost_;
    mhd.level = model_node->level_;
    return write_model_node(mhd, model_node->childrenAddrs, r_addr, write_on_r_ddr);
  }

  //==== Meta Data =====
  // node type@char
  // model: a, b@double
  // pre_leaf@int*2
  // next_leaf@int*2
  // data_capacity@int
  // bitmap_size@int
  // num_keys_@int
  // first_key@T
  // last_key@T
  // Empty Bytes
  //==== Data ==========
  // bitmap@uint_64 array
  // Empty Bytes
  // key_payload@T+P arrayslots@T
  //====================
  // Rewritten for the single-alloc-per-node model.
  // `next_node_block`/`next_node_offset` default to kNoAddr/0 now (was -1/-1) -- callers
  // that pass an explicit "no next leaf yet" must use kNoAddr, not -1 (still works numerically
  // since -1 converted to uint64_t is UINT64_MAX == kNoAddr, but spelling it out avoids relying
  // on that).
  //
  // write_on_r_ddr=false places the node in fresh space; the caller releases the node it replaces.
  // write_on_r_ddr=true rewrites in place and is only used with an unchanged or smaller node.
  DataHeaderOnDisk write_data_node(data_node_type *data_node, PhyscialAddr *r_addr, bool write_on_r_ddr, T first_key, T last_key, uint64_t next_node_block = kNoAddr, int next_node_offset = 0) {
    DataHeaderOnDisk dnh;
    dnh.node_type = ALEXDataType;

    dnh.slope = (data_node->model_).a_;
    dnh.intercept = (data_node->model_).b_;
    dnh.first_key = first_key;
    dnh.last_key = last_key;
    dnh.data_capacity = data_node->data_capacity_;
    dnh.num_keys = data_node->num_keys_;
    dnh.bitmap_size = data_node->bitmap_size_;
    dnh.cost = data_node->cost_;
    dnh.level = data_node->level_;
    dnh.duplication_factor_ = data_node->duplication_factor_;

    // dnh.expansion_threshold_ = data_node.expansion_threshold_;
    // dnh.contraction_threshold_ = data_node.contraction_threshold_;
    dnh.num_shifts_ = data_node->num_shifts_;
    dnh.num_exp_search_iterations_ = data_node->num_exp_search_iterations_;
    dnh.num_lookups_ = data_node->num_lookups_;
    dnh.num_inserts_ = data_node->num_inserts_;
    dnh.num_resizes_ = data_node->num_resizes_;
    dnh.max_key_ = data_node->max_key_;
    dnh.min_key_ = data_node->min_key_;
    dnh.num_right_out_of_bounds_inserts_ = data_node->num_right_out_of_bounds_inserts_;
    dnh.num_left_out_of_bounds_inserts_ = data_node->num_left_out_of_bounds_inserts_;
    dnh.expected_avg_exp_search_iterations_ = data_node->expected_avg_exp_search_iterations_;
    dnh.expected_avg_shifts_ = data_node->expected_avg_shifts_;
    dnh.contraction_threshold_ = data_node->contraction_threshold_;
    dnh.max_slots_ = data_node->max_slots_;

    dnh.expansion_threshold_ = data_node->expansion_threshold_;

    uint64_t *bitmap_arr = data_node->bitmap_;

    ItemOnDisk *all_data = new ItemOnDisk[dnh.data_capacity];
    for (int i = 0; i < dnh.data_capacity; i++) {
      all_data[i].key = data_node->key_slots_[i];
      all_data[i].value = data_node->payload_slots_[i];
    }

    uint64_t totalSize = DataHeaderOnDiskSize + static_cast<uint64_t>(dnh.bitmap_size) * sizeof(uint64_t) +
                          static_cast<uint64_t>(dnh.data_capacity) * ItemOnDiskSize;
    if (!write_on_r_ddr) {
      const int bitmap_size = dnh.bitmap_size, data_capacity = dnh.data_capacity;
      const uint64_t start = dataSpace_.reserve(totalSize, [&](uint64_t s) {
        return dataNodeEnd(dataNodeStart(s, bitmap_size), bitmap_size, data_capacity); });
      r_addr->block = dataNodeStart(start, bitmap_size);
      r_addr->offset = 0;
      r_addr->flag = ALEXDataType;
    }
    r_addr->duplication_factor_ =  data_node->duplication_factor_;
    dnh.pre_leaf_block = metanode_data_node.last_data_node_block;
    dnh.pre_leaf_offset = metanode_data_node.last_data_node_offset;
    dnh.next_leaf_block = next_node_block;
    dnh.next_leaf_offset = next_node_offset;
    metanode_data_node.last_data_node_block = r_addr->block;
    metanode_data_node.last_data_node_offset = r_addr->offset;
    if (dnh.pre_leaf_block != kNoAddr) {
      // Patch only the previous leaf's own header (DataHeaderOnDiskSize bytes), not its entire
      // former BlockSize-sized block.
      DataHeaderOnDisk _dhd;
      dataFile_.read((char*)&_dhd, dnh.pre_leaf_block, DataHeaderOnDiskSize);
      _dhd.next_leaf_block = r_addr->block;
      _dhd.next_leaf_offset = r_addr->offset;
      dataFile_.write((char*)&_dhd, dnh.pre_leaf_block, DataHeaderOnDiskSize);
    } else {
      // Note we put them into the metanode
      metanode.left_most_block = r_addr->block;
      metanode.left_most_offset = r_addr->offset;
      metanode.dup_left = data_node->duplication_factor_;
      istats_.min_key_in_left = first_key;
    }
    // Fixed sentinel: the reference's own `> 0` here (vs. `!= -1` everywhere else) is a latent
    // bug once block/offset 0 is an ordinary valid address (it no longer reserves block 0 for a
    // MetaNode). `!= kNoAddr` is the correct, consistent check.
    if (dnh.next_leaf_block != kNoAddr) {
      DataHeaderOnDisk _dhd;
      dataFile_.read((char*)&_dhd, dnh.next_leaf_block, DataHeaderOnDiskSize);
      _dhd.pre_leaf_block = r_addr->block;
      _dhd.pre_leaf_offset = r_addr->offset;
      dataFile_.write((char*)&_dhd, dnh.next_leaf_block, DataHeaderOnDiskSize);
    } else {
      metanode.right_most_block = r_addr->block;
      metanode.right_most_offset = r_addr->offset;
      metanode.dup_right = data_node->duplication_factor_;
      istats_.max_key_in_right = last_key;
    }

    // Items are aligned by dataNodeStart(), so no padding bytes.
    dnh.empty_byte_count_1 = 0;
    dnh.empty_byte_count_2 = 0;

    dataFile_.write((char*)&dnh, r_addr->block, DataHeaderOnDiskSize);
    dataFile_.write((char*)bitmap_arr, r_addr->block + DataHeaderOnDiskSize, dnh.bitmap_size * sizeof(uint64_t));
    dataFile_.write((char*)all_data, r_addr->block + DataHeaderOnDiskSize + dnh.bitmap_size * sizeof(uint64_t),
                     dnh.data_capacity * ItemOnDiskSize);

    delete []all_data;
    return dnh;
  }

  // Laid out per modelLayout(). As with write_data_node, write_on_r_ddr=false takes fresh space and
  // the caller releases the replaced node; write_on_r_ddr=true keeps the child count unchanged.
  ModelHeaderOnDisk write_model_node(ModelHeaderOnDisk mhd, PhyscialAddr *children, PhyscialAddr *r_addr, bool write_on_r_ddr = false) {
    const int children_number = mhd.children_number;
    if (!write_on_r_ddr) {
      const uint64_t rawSize = ModelHeaderOnDiskSize + static_cast<uint64_t>(children_number) * PhyscialAddrSize;
      const uint64_t start = modelSpace_.reserve(rawSize, [&](uint64_t s) { return modelLayout(s, children_number).end; });
      r_addr->block = modelLayout(start, children_number).addr;
      r_addr->offset = 0;
      r_addr->flag = ALEXModelType;
    }
    r_addr->duplication_factor_ = mhd.duplication_factor_;
    const ModelLayout l = modelLayout(r_addr->block, children_number);
    mhd.empty_byte_count = static_cast<char>(l.childrenStart - l.addr - ModelHeaderOnDiskSize);

    modelFile_.write((char*)&mhd, r_addr->block, ModelHeaderOnDiskSize);
    writeChildren(r_addr->block, 0, children_number, children);

    return mhd;
  }

  // `block` is now the data node's own single dedicated allocation's base Offset -- an item's
  // byte position collapses to one flat computation, no more block-spanning/buffer-reuse
  // bookkeeping (`_block_`/`_offset_`/`last_block`/`data` are gone). Each call does its own
  // small `dataFile_.read` (matching the reference's own per-position-call granularity in
  // `exp_search`'s doubling/binary-search loop; a single-slot page cache, as in the other index
  // ports here, would be a possible optimization).
  T get_key(DataHeaderOnDisk *data_node, int pred_pos, uint64_t block, int *r_block_count) {
      uint64_t key_offset = block + DataHeaderOnDiskSize + data_node->bitmap_size * sizeof(uint64_t)
                      + static_cast<uint64_t>(pred_pos) * ItemOnDiskSize;
      ItemOnDisk item;
      dataFile_.read((char*)&item, key_offset, ItemOnDiskSize);
      *r_block_count += 1;
      return item.key;
  }

  P get_value(DataHeaderOnDisk *data_node, int pred_pos, uint64_t block) {
      uint64_t key_offset = block + DataHeaderOnDiskSize + data_node->bitmap_size * sizeof(uint64_t)
                      + static_cast<uint64_t>(pred_pos) * ItemOnDiskSize;
      ItemOnDisk item;
      dataFile_.read((char*)&item, key_offset, ItemOnDiskSize);
      return item.value;
  }

  bool _key_greater(T key1, T key2) {
    return key1 > key2;
  }

  bool _key_lessequal(T key1, T key2) {
    return key1 <= key2;
  }

  bool _key_equal(T key1, T key2) {
    return key1 == key2;
  }

  P* exp_search(DataHeaderOnDisk *data_node, int pred_pos, T key, uint64_t block, int *POS, int *r_block_count, bool is_insert = false) {
      int bound = 1;
      int l, r;
      if (_key_greater(get_key(data_node, pred_pos, block, r_block_count), key)) {
          int size = pred_pos;
          while (bound < size && _key_greater(get_key(data_node, pred_pos - bound, block, r_block_count), key)) {
              bound *= 2;
              data_node->num_exp_search_iterations_ ++;
          }
          l = pred_pos - std::min<int>(bound, size);
          r = pred_pos - bound / 2;
      } else {
          int size = data_node->data_capacity - pred_pos;
          while (bound < size && _key_lessequal(get_key(data_node, pred_pos + bound, block, r_block_count), key)) {
              bound *= 2;
              data_node->num_exp_search_iterations_ ++;
          }
          l = pred_pos + bound / 2;
          r = pred_pos + std::min<int>(bound, size);
      }
      // binary search
      while (l < r) {
          int mid = l + (r -l) / 2;
          if (_key_lessequal(get_key(data_node, mid, block, r_block_count), key)) {
              l = mid + 1;
          } else {
              r = mid;
          }
      }
      if (is_insert) {
        *POS = l;
        return nullptr;
      }
      l -= 1;
      if (l < 0 || !_key_equal(get_key(data_node, l, block, r_block_count), key)) {
        if (POS != nullptr)
          *POS = *POS = l > 0 ? l : 0;
        return nullptr;
      }
      P _v = get_value(data_node, l, block);

      if (POS != nullptr) {
          *POS = l;
          return nullptr;
      }
      P *v = (P *)malloc(sizeof(P));
      *v = _v;
      return v;
  }

  P *get_payload_on_disk(T key, uint64_t block, int *r_block_count, int *POS = nullptr) {
    DataHeaderOnDisk _data_node;
    dataFile_.read((char*)&_data_node, block, DataHeaderOnDiskSize);
    *r_block_count += 1;
    double pred_pos_d = _data_node.slope * static_cast<double>(key) +  _data_node.intercept;
    int pred_pos_i = static_cast<int>(pred_pos_d);
    pred_pos_i = std::min<int>(std::max<int>(pred_pos_i, 0), _data_node.data_capacity - 1);
    return exp_search(&_data_node, pred_pos_i, key, block, POS, r_block_count);
  }

  // get_leaf_disk_hybrid (LEAF_DISK-only traversal) deleted -- dead code under ALL_DISK.

  // Dropped `same`/`offset`/`data` params -- under the single-alloc-per-node model there's no
  // stale already-loaded buffer to conditionally reuse (get_leaf_disk_all always reads a node's
  // header fresh when it lands on it), and `offset` is always 0. Sentinel checks fixed to the
  // explicit `kNoAddr` (see its own comment) rather than the reference's `!= -1`/`> 0`
  // inconsistency (numerically equivalent for `!= -1` once `pre_leaf_block`/`next_leaf_block`
  // are `uint64_t`, but `kNoAddr` documents intent and matches every other sentinel check in
  // this file).
  bool check_leaf_node(T key, P *v, uint64_t block, double pred_pos_d, int *r_block_count, int *r_level) {
      DataHeaderOnDisk dh;
      dataFile_.read((char*)&dh, block, DataHeaderOnDiskSize);
      *r_block_count += 1;
      *r_level += 1;
      int pred_pos_i_rounded = static_cast<int>(pred_pos_d + 0.5);
      double tolerance = 10 * std::numeric_limits<double>::epsilon() * pred_pos_d;
      if (std::abs(pred_pos_d - pred_pos_i_rounded) <= tolerance) {
          if (pred_pos_i_rounded <= pred_pos_d) {
              if (dh.pre_leaf_block != kNoAddr) {
                  DataHeaderOnDisk pre_dh;
                  dataFile_.read((char*)&pre_dh, dh.pre_leaf_block, DataHeaderOnDiskSize);
                  *r_block_count += 1;
                  if (pre_dh.last_key >= key) {
                      P *_v = get_payload_on_disk(key, dh.pre_leaf_block, r_block_count);
                      if (_v == nullptr) return false;
                      *v = *_v;
                      free(_v);
                      return true;
                  }
              }
          } else {
              if (dh.next_leaf_block != kNoAddr) {
                  DataHeaderOnDisk next_dh;
                  dataFile_.read((char*)&next_dh, dh.next_leaf_block, DataHeaderOnDiskSize);
                  *r_block_count += 1;
                  if (next_dh.first_key <= key) {
                      P *_v = get_payload_on_disk(key, dh.next_leaf_block, r_block_count);
                      if (_v == nullptr) return false;
                      *v = *_v;
                      free(_v);
                      return true;
                  }
              }
          }
      }
      P *_v = get_payload_on_disk(key, block, r_block_count);
      if (_v == nullptr) return false;
      *v = *_v;
      free(_v);
      return true;
  }

  bool get_leaf_disk(T key, P *v, int *r_block_count, int *r_level, int *r_inner_block) {
    if (hybrid_mode == ALL_DISK) return get_leaf_disk_all(key, v, r_block_count, r_level, r_inner_block);
    else if (hybrid_mode == LEAF_DISK) return get_leaf_disk_hybrid(key, v, r_block_count, r_level);
    else {std::invalid_argument("unclear model... in get_leaf_disk()");}
  }

  // Rewritten for the single-alloc-per-node storage model: every node lives in its own dedicated
  // FileManager allocation, so there is
  // no more "does the next child pointer live in this same block or a subsequent one" arithmetic
  // (`c1`/`block_in_inode`/`MaxModeCount` are gone) -- each level of the descent is just "read
  // this node's header fresh, compute the child's byte offset directly, read that one
  // PhyscialAddr." `offset` (always 0 now) and the `block==child_addr.block`
  // already-buffered-check `check_leaf_node` used to take are dropped from this call site
  // accordingly -- see check_leaf_node's own rewrite for why passing "false" there is correct
  // (we no longer carry a stale still-loaded buffer across levels the way the reference did).
  bool get_leaf_disk_all(T key, P *v, int *r_block_count, int *r_level, int *r_inner_block) {
    uint64_t block = metanode.root_block_id;
    ModelHeaderOnDisk mhd;
    modelFile_.read((char*)&mhd, block, ModelHeaderOnDiskSize);
    *r_block_count += 1;
    *r_inner_block += 1;
    *r_level += 1;

    PhyscialAddr child_addr;
    while (true) {
      double pred_pos_d = mhd.slope * static_cast<double>(key) + mhd.intercept;
      int pred_pos_i = round_to_bucket(pred_pos_d);
      pred_pos_i = std::min<int>(std::max<int>(pred_pos_i, 0), mhd.children_number - 1);

      modelFile_.read((char*)&child_addr, childSlotAddr(block, pred_pos_i), PhyscialAddrSize);
      *r_block_count += 1;

      if (child_addr.flag == ALEXModelType) {
          block = child_addr.block;
          modelFile_.read((char*)&mhd, block, ModelHeaderOnDiskSize);
          *r_block_count += 1;
          *r_inner_block += 1;
          *r_level += 1;
          continue;
      }
      bool found = check_leaf_node(key, v, child_addr.block, pred_pos_d, r_block_count, r_level);
      return found;
    }
  }

  // IndexIterator/get_it/scan (reference's own iterator machinery for range scans) deleted --
  // heavily BlockSize-arithmetic-coupled and coupled to LEAF_DISK mode (get_ii_hybrid) too. A
  // new, self-contained scan() is written separately below using the same primitives ported
  // above, rather than porting this whole buffering/caching iterator class.


 private:
  // Deep copy of tree starting at given node
  AlexNode<T, P>* copy_tree_recursive(const AlexNode<T, P>* node) {
    if (!node) return nullptr;
    if (node->is_leaf_) {
      return new (data_node_allocator().allocate(1))
          data_node_type(*static_cast<const data_node_type*>(node));
    } else {
      auto node_copy = new (model_node_allocator().allocate(1))
          model_node_type(*static_cast<const model_node_type*>(node));
      int cur = 0;
      while (cur < node_copy->num_children_) {
        AlexNode<T, P>* child_node = node_copy->children_[cur];
        AlexNode<T, P>* child_node_copy = copy_tree_recursive(child_node);
        int repeats = 1 << child_node_copy->duplication_factor_;
        for (int i = cur; i < cur + repeats; i++) {
          node_copy->children_[i] = child_node_copy;
        }
        cur += repeats;
      }
      return node_copy;
    }
  }

 public:
  // When bulk loading, Alex can use provided knowledge of the expected fraction
  // of operations that will be inserts
  // For simplicity, operations are either point lookups ("reads") or inserts
  // ("writes)
  // i.e., 0 means we expect a read-only workload, 1 means write-only
  // This is only useful if you set it before bulk loading
  void set_expected_insert_frac(double expected_insert_frac) {
    assert(expected_insert_frac >= 0 && expected_insert_frac <= 1);
    params_.expected_insert_frac = expected_insert_frac;
  }

  // Maximum node size, in bytes.
  // Higher values result in better average throughput, but worse tail/max
  // insert latency.
  void set_max_node_size(int max_node_size) {
    assert(max_node_size >= sizeof(V));
    params_.max_node_size = max_node_size;
    derived_params_.max_fanout = params_.max_node_size / sizeof(void*);
    derived_params_.max_data_node_slots = params_.max_node_size / sizeof(V);
  }

  // Bulk load faster by using sampling to train models.
  // This is only useful if you set it before bulk loading.
  void set_approximate_model_computation(bool approximate_model_computation) {
    params_.approximate_model_computation = approximate_model_computation;
  }

  // Bulk load faster by using sampling to compute cost.
  // This is only useful if you set it before bulk loading.
  void set_approximate_cost_computation(bool approximate_cost_computation) {
    params_.approximate_cost_computation = approximate_cost_computation;
  }

  /*** General helpers ***/

 public:
// Return the data node that contains the key (if it exists).
// Also optionally return the traversal path to the data node.
// traversal_path should be empty when calling this function.
// The returned traversal path begins with superroot and ends with the data
// node's parent.
#if ALEX_SAFE_LOOKUP
  forceinline data_node_type* get_leaf(
      T key, std::vector<TraversalNode>* traversal_path = nullptr) const {
    if (traversal_path) {
      traversal_path->push_back({superroot_, 0});
    }
    AlexNode<T, P>* cur = root_node_;
    if (cur->is_leaf_) {
      return static_cast<data_node_type*>(cur);
    }

    while (true) {
      auto node = static_cast<model_node_type*>(cur);
      double bucketID_prediction = node->model_.predict_double(key);
      int bucketID = static_cast<int>(bucketID_prediction);
      bucketID =
          std::min<int>(std::max<int>(bucketID, 0), node->num_children_ - 1);
      if (traversal_path) {
        traversal_path->push_back({node, bucketID});
      }
      cur = node->children_[bucketID];
      if (cur->is_leaf_) {
        stats_.num_node_lookups += cur->level_;
        auto leaf = static_cast<data_node_type*>(cur);
        // Doesn't really matter if rounding is incorrect, we just want it to be
        // fast.
        // So we don't need to use std::round or std::lround.
        int bucketID_prediction_rounded =
            static_cast<int>(bucketID_prediction + 0.5);
        double tolerance =
            10 * std::numeric_limits<double>::epsilon() * bucketID_prediction;
        // https://stackoverflow.com/questions/17333/what-is-the-most-effective-way-for-float-and-double-comparison
        if (std::abs(bucketID_prediction - bucketID_prediction_rounded) <=
            tolerance) {
          if (bucketID_prediction_rounded <= bucketID_prediction) {
            if (leaf->prev_leaf_ && leaf->prev_leaf_->last_key() >= key) {
              if (traversal_path) {
                // Correct the traversal path
                correct_traversal_path(leaf, *traversal_path, true);
              }
              return leaf->prev_leaf_;
            }
          } else {
            if (leaf->next_leaf_ && leaf->next_leaf_->first_key() <= key) {
              if (traversal_path) {
                // Correct the traversal path
                correct_traversal_path(leaf, *traversal_path, false);
              }
              return leaf->next_leaf_;
            }
          }
        }
        return leaf;
      }
    }
  }
#else
  data_node_type* get_leaf(
      T key, std::vector<TraversalNode>* traversal_path = nullptr) const {
    if (traversal_path) {
      traversal_path->push_back({superroot_, 0});
    }
    AlexNode<T, P>* cur = root_node_;

    while (!cur->is_leaf_) {
      auto node = static_cast<model_node_type*>(cur);
      int bucketID = node->model_.predict(key);
      bucketID =
          std::min<int>(std::max<int>(bucketID, 0), node->num_children_ - 1);
      if (traversal_path) {
        traversal_path->push_back({node, bucketID});
      }
      cur = node->children_[bucketID];
    }

    stats_.num_node_lookups += cur->level_;
    return static_cast<data_node_type*>(cur);
  }
#endif

 private:
  // Make a correction to the traversal path to instead point to the leaf node
  // that is to the left or right of the current leaf node.
  inline void correct_traversal_path(data_node_type* leaf,
                                     std::vector<TraversalNode>& traversal_path,
                                     bool left, int _dup = 0) const {
    if (left) {
      int repeats = hybrid_mode == LEAF_DISK ? 1 << _dup : 1 << leaf->duplication_factor_;
      TraversalNode& tn = traversal_path.back();
      model_node_type* parent = tn.node;
      // First bucket whose pointer is to leaf
      int start_bucketID = tn.bucketID - (tn.bucketID % repeats);
      if (start_bucketID == 0) {
        // Traverse back up the traversal path to make correction
        while (start_bucketID == 0) {
          traversal_path.pop_back();
          repeats = 1 << parent->duplication_factor_;
          tn = traversal_path.back();
          parent = tn.node;
          start_bucketID = tn.bucketID - (tn.bucketID % repeats);
        }
        int correct_bucketID = start_bucketID - 1;
        tn.bucketID = correct_bucketID;
        AlexNode<T, P>* cur = parent->children_[correct_bucketID];
        bool _is_leaf = hybrid_mode != LEAF_DISK ?
                cur->is_leaf_ : parent->is_leaf[correct_bucketID] == 1;
        while (!_is_leaf) {
          auto node = static_cast<model_node_type*>(cur);
          traversal_path.push_back({node, node->num_children_ - 1});
          _is_leaf = hybrid_mode != LEAF_DISK ?
                  (node->children_[node->num_children_ - 1])->is_leaf_ : node->is_leaf[node->num_children_ - 1] == 1;
          if (!_is_leaf) cur = node->children_[node->num_children_ - 1];
        }
        //assert(cur == leaf->prev_leaf_);
      } else {
        tn.bucketID = start_bucketID - 1;
      }
    } else {
      int repeats = hybrid_mode == LEAF_DISK ? 1 << _dup : 1 << leaf->duplication_factor_;
      TraversalNode& tn = traversal_path.back();
      model_node_type* parent = tn.node;
      // First bucket whose pointer is not to leaf
      int end_bucketID = tn.bucketID - (tn.bucketID % repeats) + repeats;
      if (end_bucketID == parent->num_children_) {
        // Traverse back up the traversal path to make correction
        while (end_bucketID == parent->num_children_) {
          traversal_path.pop_back();
          repeats = 1 << parent->duplication_factor_;
          tn = traversal_path.back();
          parent = tn.node;
          end_bucketID = tn.bucketID - (tn.bucketID % repeats) + repeats;
        }
        int correct_bucketID = end_bucketID;
        tn.bucketID = correct_bucketID;
        AlexNode<T, P>* cur = parent->children_[correct_bucketID];
          bool _is_leaf = hybrid_mode != LEAF_DISK ?
                          cur->is_leaf_ : parent->is_leaf[correct_bucketID] == 1;
        while (!_is_leaf) {
          auto node = static_cast<model_node_type*>(cur);
          traversal_path.push_back({node, 0});
          _is_leaf = hybrid_mode != LEAF_DISK ?
                  (node->children_[0])->is_leaf_ : node->is_leaf[0] == 1;
            if (!_is_leaf) cur = node->children_[0];
        }
        //assert(cur == leaf->next_leaf_);
      } else {
        tn.bucketID = end_bucketID;
      }
    }
  }

  // Return left-most data node
  data_node_type* first_data_node() const {
    AlexNode<T, P>* cur = root_node_;

    while (!cur->is_leaf_) {
      cur = static_cast<model_node_type*>(cur)->children_[0];
    }
    return static_cast<data_node_type*>(cur);
  }

  // Return right-most data node
  data_node_type* last_data_node() const {
    AlexNode<T, P>* cur = root_node_;

    while (!cur->is_leaf_) {
      auto node = static_cast<model_node_type*>(cur);
      cur = node->children_[node->num_children_ - 1];
    }
    return static_cast<data_node_type*>(cur);
  }

  // Returns minimum key in the index
  T get_min_key() const { return first_data_node()->first_key(); }

  // Returns maximum key in the index
  T get_max_key() const { return last_data_node()->last_key(); }

  // Link all data nodes together. Used after bulk loading.
  void link_all_data_nodes() {
    data_node_type* prev_leaf = nullptr;
    for (NodeIterator node_it = NodeIterator(this); !node_it.is_end();
         node_it.next()) {
      AlexNode<T, P>* cur = node_it.current();
      if (cur->is_leaf_) {
        auto node = static_cast<data_node_type*>(cur);
        if (prev_leaf != nullptr) {
          prev_leaf->next_leaf_ = node;
          node->prev_leaf_ = prev_leaf;
        }
        prev_leaf = node;
      }
    }
  }

  // Link the new data nodes together when old data node is replaced by two new
  // data nodes.
  void link_data_nodes(const data_node_type* old_leaf,
                       data_node_type* left_leaf, data_node_type* right_leaf) {
    if (old_leaf->prev_leaf_ != nullptr) {
      old_leaf->prev_leaf_->next_leaf_ = left_leaf;
    }
    left_leaf->prev_leaf_ = old_leaf->prev_leaf_;
    left_leaf->next_leaf_ = right_leaf;
    right_leaf->prev_leaf_ = left_leaf;
    right_leaf->next_leaf_ = old_leaf->next_leaf_;
    if (old_leaf->next_leaf_ != nullptr) {
      old_leaf->next_leaf_->prev_leaf_ = right_leaf;
    }
  }

  /*** Allocators and comparators ***/

 public:
  Alloc get_allocator() const { return allocator_; }

  Compare key_comp() const { return key_less_; }

 private:
  typename model_node_type::alloc_type model_node_allocator() {
    return typename model_node_type::alloc_type(allocator_);
  }

  typename data_node_type::alloc_type data_node_allocator() {
    return typename data_node_type::alloc_type(allocator_);
  }

  typename model_node_type::pointer_alloc_type pointer_allocator() {
    return typename model_node_type::pointer_alloc_type(allocator_);
  }

  void delete_node(AlexNode<T, P>* node) {
    if (node == nullptr) {
      return;
    } else if (node->is_leaf_) {
      data_node_allocator().destroy(static_cast<data_node_type*>(node));
      data_node_allocator().deallocate(static_cast<data_node_type*>(node), 1);
    } else {
      model_node_allocator().destroy(static_cast<model_node_type*>(node));
      model_node_allocator().deallocate(static_cast<model_node_type*>(node), 1);
    }
  }

  // True if a == b
  template <class K>
  forceinline bool key_equal(const T& a, const K& b) const {
    return !key_less_(a, b) && !key_less_(b, a);
  }

  /*** Bulk loading ***/

 public:
  // values should be the sorted array of key-payload pairs.
  // The number of elements should be num_keys.
  // The index must be empty when calling this method.
  void bulk_load(const V values[], int num_keys) {
    if (stats_.num_keys > 0 || num_keys <= 0) {
      return;
    }
    delete_node(root_node_);  // delete the empty root node from constructor

    stats_.num_keys = num_keys;

    // Build temporary root model, which outputs a CDF in the range [0, 1]
    root_node_ =
        new (model_node_allocator().allocate(1)) model_node_type(0, allocator_);
    T min_key = values[0].first;
    T max_key = values[num_keys - 1].first;
    root_node_->model_.a_ = 1.0 / (max_key - min_key);
    root_node_->model_.b_ = -1.0 * min_key * root_node_->model_.a_;

    // Compute cost of root node
    LinearModel<T> root_data_node_model;
    data_node_type::build_model(values, num_keys, &root_data_node_model,
                                params_.approximate_model_computation);
    DataNodeStats stats;
    root_node_->cost_ = data_node_type::compute_expected_cost(
        values, num_keys, data_node_type::kInitDensity_,
        params_.expected_insert_frac, &root_data_node_model,
        params_.approximate_cost_computation, &stats);

    // Recursively bulk load
    PhyscialAddr RootNodeDisk;
    bulk_load_node(values, num_keys, root_node_, num_keys, &RootNodeDisk,
                   0, 0, 0,
                   &root_data_node_model);

    if (root_node_->is_leaf_) {
      static_cast<data_node_type*>(root_node_)
          ->expected_avg_exp_search_iterations_ = stats.num_search_iterations;
      static_cast<data_node_type*>(root_node_)->expected_avg_shifts_ =
          stats.num_shifts;
    }
    create_superroot();
    update_superroot_key_domain();
//    link_all_data_nodes();
#if DiskSetting
    std::cout << RootNodeDisk.flag << std::endl;
    metanode.root_block_id = RootNodeDisk.block;
    metanode.root_offset = RootNodeDisk.offset;
    metanode.is_leaf = RootNodeDisk.flag;
    metanode.dup_root = RootNodeDisk.duplication_factor_;
    for (NodeIterator node_it = NodeIterator(this); !node_it.is_end();
        node_it.next()) {
        if (node_it.current()->is_leaf_ && hybrid_mode == LEAF_DISK)
            delete_node(node_it.current());
        else if (hybrid_mode == ALL_DISK) delete_node(node_it.current());
    }
#endif

  }

 private:
  // Only call this after creating a root node
  void create_superroot() {
    if (!root_node_) return;
    delete_node(superroot_);
    superroot_ = new (model_node_allocator().allocate(1))
        model_node_type(static_cast<short>(root_node_->level_ - 1), allocator_);
    superroot_->num_children_ = 1;
    superroot_->children_ =
        new (pointer_allocator().allocate(1)) AlexNode<T, P>*[1];
    update_superroot_pointer();
  }

  // Updates the key domain based on the min/max keys and retrains the model.
  // Should only be called immediately after bulk loading or when the root node
  // is a data node.
  void update_superroot_key_domain() {
    assert(stats_.num_inserts == 0 || root_node_->is_leaf_);
    istats_.key_domain_min_ = get_min_key();
    istats_.key_domain_max_ = get_max_key();
    istats_.num_keys_at_last_right_domain_resize = stats_.num_keys;
    istats_.num_keys_at_last_left_domain_resize = stats_.num_keys;
    istats_.num_keys_above_key_domain = 0;
    istats_.num_keys_below_key_domain = 0;
    superroot_->model_.a_ =
        1.0 / (istats_.key_domain_max_ - istats_.key_domain_min_);
    superroot_->model_.b_ =
        -1.0 * istats_.key_domain_min_ * superroot_->model_.a_;
  }

  void update_superroot_pointer() {
    superroot_->children_[0] = root_node_;
    superroot_->level_ = static_cast<short>(root_node_->level_ - 1);
  }

  // Recursively bulk load a single node.
  // Assumes node has already been trained to output [0, 1), has cost.
  // Figures out the optimal partitioning of children.
  // node is trained as if it's a model node.
  // data_node_model is what the node's model would be if it were a data node of
  // dense keys.

  // the return flag shows the built node is model or leaf
  bool bulk_load_node(const V values[], int num_keys, AlexNode<T, P>*& node,
                      int total_keys, PhyscialAddr *r_addr, uint8_t duplication_factor_,
                      double expected_avg_exp_search_iterations_, double expected_avg_shifts_,
                      const LinearModel<T>* data_node_model = nullptr) {
    // Automatically convert to data node when it is impossible to be better
    // than current cost
    if (num_keys <= derived_params_.max_data_node_slots *
                        data_node_type::kInitDensity_ &&
        (node->cost_ < kNodeLookupsWeight || node->model_.a_ == 0)) {
      stats_.num_data_nodes++;
      auto data_node = new (data_node_allocator().allocate(1))
          data_node_type(node->level_, derived_params_.max_data_node_slots,
                         key_less_, allocator_);
      data_node->bulk_load(values, num_keys, data_node_model,
                           params_.approximate_model_computation);
      data_node->cost_ = node->cost_;
      data_node->duplication_factor_ = duplication_factor_;
      data_node->expected_avg_exp_search_iterations_ = expected_avg_exp_search_iterations_;
      data_node->expected_avg_shifts_ = expected_avg_shifts_;
      delete_node(node);
      node = data_node;

      #if DiskSetting
      write_data_node(data_node, r_addr, false, values[0].first, values[num_keys-1].first);
      #endif
      return true;
    }

    // Use a fanout tree to determine the best way to divide the key space into
    // child nodes
    std::vector<fanout_tree::FTNode> used_fanout_tree_nodes;
    std::pair<int, double> best_fanout_stats;
    if (experimental_params_.fanout_selection_method == 0) {
      int max_data_node_keys = static_cast<int>(
          derived_params_.max_data_node_slots * data_node_type::kInitDensity_);
      best_fanout_stats = fanout_tree::find_best_fanout_bottom_up<T, P>(
          values, num_keys, node, total_keys, used_fanout_tree_nodes,
          derived_params_.max_fanout, max_data_node_keys,
          params_.expected_insert_frac, params_.approximate_model_computation,
          params_.approximate_cost_computation, key_less_);
    } else if (experimental_params_.fanout_selection_method == 1) {
      best_fanout_stats = fanout_tree::find_best_fanout_top_down<T, P>(
          values, num_keys, node, total_keys, used_fanout_tree_nodes,
          derived_params_.max_fanout, params_.expected_insert_frac,
          params_.approximate_model_computation,
          params_.approximate_cost_computation, key_less_);
    }
    int best_fanout_tree_depth = best_fanout_stats.first;
    double best_fanout_tree_cost = best_fanout_stats.second;

    // Decide whether this node should be a model node or data node
    if (best_fanout_tree_cost < node->cost_ ||
        num_keys > derived_params_.max_data_node_slots *
                       data_node_type::kInitDensity_) {
      // Convert to model node based on the output of the fanout tree
      stats_.num_model_nodes++;
      auto model_node = new (model_node_allocator().allocate(1))
          model_node_type(node->level_, allocator_);
      if (best_fanout_tree_depth == 0) {
        // slightly hacky: we assume this means that the node is relatively
        // uniform but we need to split in
        // order to satisfy the max node size, so we compute the fanout that
        // would satisfy that condition
        // in expectation
        best_fanout_tree_depth =
            static_cast<int>(std::log2(static_cast<double>(num_keys) /
                                       derived_params_.max_data_node_slots)) +
            1;
        // Clamp to the model node's own single-alloc() cap (max_fanout). The log2 estimate
        // above has no ceiling of its own, and an unclamped depth can pick a fanout wide
        // enough that write_model_node()'s single allocation for it exceeds the storage
        // layer's per-allocation limit (system/allocator.h), aborting the process. If a
        // child still doesn't fit within max_data_node_slots after capping here, the
        // recursive bulk_load_node() call below splits it again on its own subset of keys.
        int max_fanout_depth = static_cast<int>(std::log2(static_cast<double>(derived_params_.max_fanout)));
        best_fanout_tree_depth = std::min(best_fanout_tree_depth, std::max(max_fanout_depth, 1));
        used_fanout_tree_nodes.clear();
        int max_data_node_keys = static_cast<int>(
            derived_params_.max_data_node_slots * data_node_type::kInitDensity_);
        fanout_tree::compute_level<T, P>(
            values, num_keys, node, total_keys, used_fanout_tree_nodes,
            best_fanout_tree_depth, max_data_node_keys,
            params_.expected_insert_frac, params_.approximate_model_computation,
            params_.approximate_cost_computation);
      }
      int fanout = 1 << best_fanout_tree_depth;
      model_node->model_.a_ = node->model_.a_ * fanout;
      model_node->model_.b_ = node->model_.b_ * fanout;
      model_node->num_children_ = fanout;
      model_node->children_ =
          new (pointer_allocator().allocate(fanout)) AlexNode<T, P>*[fanout];

      //#if DiskSetting
      model_node->childrenAddrs = new PhyscialAddr[fanout];
      // Not every one of these `fanout` slots is guaranteed to be assigned below (an empty
      // fanout-tree piece -- left_boundary == right_boundary, i.e. zero actual keys in it -- can
      // leave its slot(s) untouched if it isn't absorbed into a used neighbor). write_model_node
      // unconditionally serializes all `fanout` slots to disk regardless, so any slot left at its
      // raw `new[]` value gets written as uninitialized heap garbage -- confirmed via
      // AddressSanitizer (whose malloc_fill_byte=0xbe made an unfilled slot's every byte read back
      // as 0xbe) causing a later tree descent that happens to land on that slot to read garbage
      // and fail. Match every other "not a real address" placeholder in this file: kNoAddr.
      std::fill_n(model_node->childrenAddrs, fanout, PhyscialAddr{0, kNoAddr, 0, 0});
      //#endif
      if (hybrid_mode == LEAF_DISK) {
          model_node->is_leaf = new int[fanout];;
          for (int i = 0; i < fanout; i++) {
              // 0 is model 1 is leaf
              model_node->is_leaf[i] = 0;
          }
      }
      // Instantiate all the child nodes and recurse
      int cur = 0;
      for (fanout_tree::FTNode& tree_node : used_fanout_tree_nodes) {
        auto child_node = new (model_node_allocator().allocate(1))
            model_node_type(static_cast<short>(node->level_ + 1), allocator_);
        child_node->cost_ = tree_node.cost;
        child_node->duplication_factor_ =
            static_cast<uint8_t>(best_fanout_tree_depth - tree_node.level);
        int repeats = 1 << child_node->duplication_factor_;
        double left_value = static_cast<double>(cur) / fanout;
        double right_value = static_cast<double>(cur + repeats) / fanout;
        double left_boundary = (left_value - node->model_.b_) / node->model_.a_;
        double right_boundary =
            (right_value - node->model_.b_) / node->model_.a_;
        child_node->model_.a_ = 1.0 / (right_boundary - left_boundary);
        child_node->model_.b_ = -child_node->model_.a_ * left_boundary;
        model_node->children_[cur] = child_node;
        LinearModel<T> child_data_node_model(tree_node.a, tree_node.b);
        bool is_leaf = bulk_load_node(values + tree_node.left_boundary,
                       tree_node.right_boundary - tree_node.left_boundary,
                       model_node->children_[cur], total_keys, // here we write the pointer for model node
                       &(model_node->childrenAddrs[cur]), // here we write the location for leaf node
                       static_cast<uint8_t>(best_fanout_tree_depth - tree_node.level),
                       tree_node.expected_avg_search_iterations,
                       tree_node.expected_avg_shifts,
                       &child_data_node_model);
        model_node->children_[cur]->duplication_factor_ =
            static_cast<uint8_t>(best_fanout_tree_depth - tree_node.level);
        if (model_node->children_[cur]->is_leaf_) {
          static_cast<data_node_type*>(model_node->children_[cur])
              ->expected_avg_exp_search_iterations_ =
              tree_node.expected_avg_search_iterations;
          static_cast<data_node_type*>(model_node->children_[cur])
              ->expected_avg_shifts_ = tree_node.expected_avg_shifts;
        }
        if (is_leaf && hybrid_mode == LEAF_DISK) {
            model_node->is_leaf[cur] = 1;
        }
        // if the returned one is leaf,
        for (int i = cur + 1; i < cur + repeats; i++) {
            // set flag
            if (is_leaf && hybrid_mode == LEAF_DISK) model_node->is_leaf[i] = 1;
            model_node->children_[i] = model_node->children_[cur];
          #if DiskSetting
            model_node->childrenAddrs[i] = model_node->childrenAddrs[cur];
          #endif
        }
        cur += repeats;
      }

      delete_node(node);
      node = model_node;
      model_node->duplication_factor_ = duplication_factor_;

      #if DiskSetting
      if (hybrid_mode == ALL_DISK)
        write_model_node(model_node, r_addr);
      #endif

      return false;
    } else {
      // Convert to data node
      stats_.num_data_nodes++;
      auto data_node = new (data_node_allocator().allocate(1))
          data_node_type(node->level_, derived_params_.max_data_node_slots,
                         key_less_, allocator_);
      data_node->bulk_load(values, num_keys, data_node_model,
                           params_.approximate_model_computation);
      data_node->cost_ = node->cost_;
      data_node->duplication_factor_ = duplication_factor_;
      data_node->expected_avg_exp_search_iterations_ = expected_avg_exp_search_iterations_;
      data_node->expected_avg_shifts_ = expected_avg_shifts_;
      delete_node(node);
      node = data_node;

      #if DiskSetting
      write_data_node(data_node, r_addr, false, values[0].first, values[num_keys-1].first);
      #endif

      return true;
    }
  }

  // Caller needs to set the level, duplication factor, and neighbor pointers of
  // the returned data node
  data_node_type* bulk_load_leaf_node_from_existing(
      const data_node_type* existing_node, int left, int right,
      bool compute_cost = true, const fanout_tree::FTNode* tree_node = nullptr,
      bool reuse_model = false, bool keep_left = false,
      bool keep_right = false) {
    auto node = new (data_node_allocator().allocate(1))
        data_node_type(key_less_, allocator_);
    stats_.num_data_nodes++;
    if (tree_node) {
      // Use the model and num_keys saved in the tree node so we don't have to
      // recompute it
      LinearModel<T> precomputed_model(tree_node->a, tree_node->b);
      node->bulk_load_from_existing(existing_node, left, right, keep_left,
                                    keep_right, &precomputed_model,
                                    tree_node->num_keys);
    } else if (reuse_model) {
      // Use the model from the existing node
      // Assumes the model is accurate
      int num_actual_keys = existing_node->num_keys_in_range(left, right);
      LinearModel<T> precomputed_model(existing_node->model_);
      precomputed_model.b_ -= left;
      precomputed_model.expand(static_cast<double>(num_actual_keys) /
                               (right - left));
      node->bulk_load_from_existing(existing_node, left, right, keep_left,
                                    keep_right, &precomputed_model,
                                    num_actual_keys);
    } else {
      node->bulk_load_from_existing(existing_node, left, right, keep_left,
                                    keep_right);
    }
    node->max_slots_ = derived_params_.max_data_node_slots;
    if (compute_cost) {
      node->cost_ = node->compute_expected_cost(existing_node->frac_inserts());
    }
    return node;
  }

  /*** Lookup ***/

 public:
  // Looks for an exact match of the key
  // If the key does not exist, returns an end iterator
  // If there are multiple keys with the same value, returns an iterator to the
  // right-most key
  // If you instead want an iterator to the left-most key with the input value,
  // use lower_bound()
  typename self_type::Iterator find(const T& key) {
    stats_.num_lookups++;
    data_node_type* leaf = get_leaf(key);
    int idx = leaf->find_key(key);
    if (idx < 0) {
      return end();
    } else {
      return Iterator(leaf, idx);
    }
  }

  typename self_type::ConstIterator find(const T& key) const {
    stats_.num_lookups++;
    data_node_type* leaf = get_leaf(key);
    int idx = leaf->find_key(key);
    if (idx < 0) {
      return cend();
    } else {
      return ConstIterator(leaf, idx);
    }
  }

  size_t count(const T& key) {
    ConstIterator it = lower_bound(key);
    size_t num_equal = 0;
    while (!it.is_end() && key_equal(it.key(), key)) {
      num_equal++;
      ++it;
    }
    return num_equal;
  }

  // Returns an iterator to the first key no less than the input value
  typename self_type::Iterator lower_bound(const T& key) {
    stats_.num_lookups++;
    data_node_type* leaf = get_leaf(key);
    int idx = leaf->find_lower(key);
    return Iterator(leaf, idx);  // automatically handles the case where idx ==
                                 // leaf->data_capacity
  }

  typename self_type::ConstIterator lower_bound(const T& key) const {
    stats_.num_lookups++;
    data_node_type* leaf = get_leaf(key);
    int idx = leaf->find_lower(key);
    return ConstIterator(leaf, idx);  // automatically handles the case where
                                      // idx == leaf->data_capacity
  }

  // Returns an iterator to the first key greater than the input value
  typename self_type::Iterator upper_bound(const T& key) {
    stats_.num_lookups++;
    data_node_type* leaf = get_leaf(key);
    int idx = leaf->find_upper(key);
    return Iterator(leaf, idx);  // automatically handles the case where idx ==
                                 // leaf->data_capacity
  }

  typename self_type::ConstIterator upper_bound(const T& key) const {
    stats_.num_lookups++;
    data_node_type* leaf = get_leaf(key);
    int idx = leaf->find_upper(key);
    return ConstIterator(leaf, idx);  // automatically handles the case where
                                      // idx == leaf->data_capacity
  }

  std::pair<Iterator, Iterator> equal_range(const T& key) {
    return std::pair<Iterator, Iterator>(lower_bound(key), upper_bound(key));
  }

  std::pair<ConstIterator, ConstIterator> equal_range(const T& key) const {
    return std::pair<ConstIterator, ConstIterator>(lower_bound(key),
                                                   upper_bound(key));
  }

  // Directly returns a pointer to the payload found through find(key)
  // This avoids the overhead of creating an iterator
  // Returns null pointer if there is no exact match of the key
  P* get_payload(const T& key) const {
    stats_.num_lookups++;
    data_node_type* leaf = get_leaf(key);
    int idx = leaf->find_key(key);
    if (idx < 0) {
      return nullptr;
    } else {
      return &(leaf->get_payload(idx));
    }
  }

  // Looks for the last key no greater than the input value
  // Conceptually, this is equal to the last key before upper_bound()
  typename self_type::Iterator find_last_no_greater_than(const T& key) {
    stats_.num_lookups++;
    data_node_type* leaf = get_leaf(key);
    const int idx = leaf->upper_bound(key) - 1;
    if (idx >= 0) {
      return Iterator(leaf, idx);
    }

    // Edge case: need to check previous data node(s)
    while (true) {
      if (leaf->prev_leaf_ == nullptr) {
        return Iterator(leaf, 0);
      }
      leaf = leaf->prev_leaf_;
      if (leaf->num_keys_ > 0) {
        return Iterator(leaf, leaf->last_pos());
      }
    }
  }

  // Directly returns a pointer to the payload found through
  // find_last_no_greater_than(key)
  // This avoids the overhead of creating an iterator
  P* get_payload_last_no_greater_than(const T& key) {
    stats_.num_lookups++;
    data_node_type* leaf = get_leaf(key);
    const int idx = leaf->upper_bound(key) - 1;
    if (idx >= 0) {
      return &(leaf->get_payload(idx));
    }

    // Edge case: Need to check previous data node(s)
    while (true) {
      if (leaf->prev_leaf_ == nullptr) {
        return &(leaf->get_payload(leaf->first_pos()));
      }
      leaf = leaf->prev_leaf_;
      if (leaf->num_keys_ > 0) {
        return &(leaf->get_payload(leaf->last_pos()));
      }
    }
  }

  typename self_type::Iterator begin() {
    AlexNode<T, P>* cur = root_node_;

    while (!cur->is_leaf_) {
      cur = static_cast<model_node_type*>(cur)->children_[0];
    }
    return Iterator(static_cast<data_node_type*>(cur), 0);
  }

  typename self_type::Iterator end() {
    Iterator it = Iterator();
    it.cur_leaf_ = nullptr;
    it.cur_idx_ = 0;
    return it;
  }

  typename self_type::ConstIterator cbegin() const {
    AlexNode<T, P>* cur = root_node_;

    while (!cur->is_leaf_) {
      cur = static_cast<model_node_type*>(cur)->children_[0];
    }
    return ConstIterator(static_cast<data_node_type*>(cur), 0);
  }

  typename self_type::ConstIterator cend() const {
    ConstIterator it = ConstIterator();
    it.cur_leaf_ = nullptr;
    it.cur_idx_ = 0;
    return it;
  }

  typename self_type::ReverseIterator rbegin() {
    AlexNode<T, P>* cur = root_node_;

    while (!cur->is_leaf_) {
      auto model_node = static_cast<model_node_type*>(cur);
      cur = model_node->children_[model_node->num_children_ - 1];
    }
    auto data_node = static_cast<data_node_type*>(cur);
    return ReverseIterator(data_node, data_node->data_capacity_ - 1);
  }

  typename self_type::ReverseIterator rend() {
    ReverseIterator it = ReverseIterator();
    it.cur_leaf_ = nullptr;
    it.cur_idx_ = 0;
    return it;
  }

  typename self_type::ConstReverseIterator crbegin() const {
    AlexNode<T, P>* cur = root_node_;

    while (!cur->is_leaf_) {
      auto model_node = static_cast<model_node_type*>(cur);
      cur = model_node->children_[model_node->num_children_ - 1];
    }
    auto data_node = static_cast<data_node_type*>(cur);
    return ConstReverseIterator(data_node, data_node->data_capacity_ - 1);
  }

  typename self_type::ConstReverseIterator crend() const {
    ConstReverseIterator it = ConstReverseIterator();
    it.cur_leaf_ = nullptr;
    it.cur_idx_ = 0;
    return it;
  }

  /*** Insert ***/

 public:
  // insert(const V&) / insert(InputIterator, InputIterator) (thin wrappers around the
  // reference's own in-memory insert(T,P) below) deleted along with it -- see that deletion's
  // own comment.


  bool should_expand_right_disk() {
    return (metanode.is_leaf == 0 &&
            ((istats_.num_keys_above_key_domain >= kMinOutOfDomainKeys &&
              istats_.num_keys_above_key_domain >=
                  kOutOfDomainToleranceFactor *
                      (stats_.num_keys /
                           istats_.num_keys_at_last_right_domain_resize -
                       1)) ||
             istats_.num_keys_above_key_domain >= kMaxOutOfDomainKeys));
  }

  bool should_expand_left_disk() {
    return (metanode.is_leaf == 0 &&
            ((istats_.num_keys_below_key_domain >= kMinOutOfDomainKeys &&
              istats_.num_keys_below_key_domain >=
                  kOutOfDomainToleranceFactor *
                      (stats_.num_keys /
                           istats_.num_keys_at_last_left_domain_resize -
                       1)) ||
             istats_.num_keys_below_key_domain >= kMaxOutOfDomainKeys));
  }

  // Rewritten for the single-alloc-per-node model. The
  // `metanode_data_node.last_data_node_block = kNoAddr` reset before every write in
  // the expand_left loop below is NOT a bug (double-checked against write_data_node's own
  // bidirectional sibling-patch logic): expand_left walks new leaves right-to-left, so each new
  // leaf's true left neighbor doesn't exist yet at write time -- the pre_leaf side is
  // legitimately unknown then, and gets correctly patched in *retroactively* on the very next
  // (further-left) iteration's own write, via that write's `next_node_block` param triggering
  // write_data_node's "patch the next leaf's pre_leaf_block" branch. A confirmed **real bug** was
  // fixed here though: the reference's own expand_left-branch `write_data_node(...)` call was
  // missing its `write_on_r_ddr` argument entirely (silently shifting every following positional
  // argument by one -- `first_key()` bound to the bool parameter, etc.) -- the expand_right
  // branch's equivalent call correctly passes `false`; added it here too.
  void expand_root_disk(T key, bool expand_left) {
    ModelHeaderOnDisk root_disk_storage;
    modelFile_.read((char*)&root_disk_storage, metanode.root_block_id, ModelHeaderOnDiskSize);
    ModelHeaderOnDisk *root_disk = &root_disk_storage;
    ModelHeaderOnDisk new_root_disk_;

    T domain_size = istats_.key_domain_max_ - istats_.key_domain_min_;
    int expansion_factor;
    T new_domain_min = istats_.key_domain_min_;
    T new_domain_max = istats_.key_domain_max_;
    uint64_t block_outer = kNoAddr;
    int offset_outer = 0;
    if (expand_left) {
      auto key_difference = static_cast<double>(istats_.key_domain_min_ -
                                                std::min(key, istats_.min_key_in_left));
      expansion_factor = pow_2_round_up(static_cast<int>(
          std::ceil((key_difference + domain_size) / domain_size)));
      T half_expandable_domain =
          istats_.key_domain_max_ / 2 - std::numeric_limits<T>::lowest() / 2;
      T half_expanded_domain_size = expansion_factor / 2 * domain_size;
      if (half_expandable_domain < half_expanded_domain_size) {
        new_domain_min = std::numeric_limits<T>::lowest();
      } else {
        new_domain_min = istats_.key_domain_max_;
        new_domain_min -= half_expanded_domain_size;
        new_domain_min -= half_expanded_domain_size;
      }
      istats_.num_keys_at_last_left_domain_resize = stats_.num_keys;
      istats_.num_keys_below_key_domain = 0;
      block_outer = metanode.left_most_block;
      offset_outer = metanode.left_most_offset;
    } else {
      auto key_difference = static_cast<double>(std::max(key, istats_.max_key_in_right) -
                                                istats_.key_domain_max_);
      expansion_factor = pow_2_round_up(static_cast<int>(
          std::ceil((key_difference + domain_size) / domain_size)));
      // Check for overflow. To avoid overflow on signed types while doing
      // this check, we do comparisons using half of the relevant quantities.
      T half_expandable_domain =
          std::numeric_limits<T>::max() / 2 - istats_.key_domain_min_ / 2;
      T half_expanded_domain_size = expansion_factor / 2 * domain_size;
      if (half_expandable_domain < half_expanded_domain_size) {
        new_domain_max = std::numeric_limits<T>::max();
      } else {
        new_domain_max = istats_.key_domain_min_;
        new_domain_max += half_expanded_domain_size;
        new_domain_max += half_expanded_domain_size;
      }
      istats_.num_keys_at_last_right_domain_resize = stats_.num_keys;
      istats_.num_keys_above_key_domain = 0;
      block_outer = metanode.right_most_block;
      offset_outer = metanode.right_most_offset;
    }

    int new_nodes_start;
    int new_nodes_end;
    PhyscialAddr *new_root_children = nullptr;
    if (static_cast<size_t>(root_disk->children_number) * expansion_factor <=
        static_cast<size_t>(derived_params_.max_fanout)) {
      // Expand root node
      stats_.num_model_node_expansions++;
      stats_.num_model_node_expansion_pointers += root_disk->children_number;

      int new_num_children = root_disk->children_number * expansion_factor;

      new_root_children = new PhyscialAddr[new_num_children];
      // The [new_nodes_start, new_nodes_end) slots below are filled in by the caller only after
      // this function returns and writes the node to disk (a few lines down) -- so at the point
      // of that write, they're still whatever new[] gave back. Same fix/rationale as the
      // childrenAddrs allocations in bulk_load_node/split_downwards_disk: default every slot to
      // kNoAddr first so a read that lands here before the caller's later patch (or a bug in that
      // later patch) sees a recognized sentinel, not uninitialized heap garbage.
      std::fill_n(new_root_children, new_num_children, PhyscialAddr{0, kNoAddr, 0, 0});
      int copy_start;
      if (expand_left) {
        copy_start = new_num_children - root_disk->children_number;
        new_nodes_start = 0;
        new_nodes_end = copy_start;
        root_disk->intercept += new_num_children - root_disk->children_number;
      } else {
        copy_start = 0;
        new_nodes_start = root_disk->children_number;
        new_nodes_end = new_num_children;
      }
      // load old children pointers
      PhyscialAddr *old_children = new PhyscialAddr[root_disk->children_number];
      readChildren(metanode.root_block_id, 0, root_disk->children_number, old_children);
      for (int i = 0; i < root_disk->children_number; i++) {
        new_root_children[copy_start + i] =old_children[i];
      }
      delete []old_children;
      const uint64_t replaced_root_block = metanode.root_block_id;
      const int replaced_root_children = root_disk->children_number;
      root_disk->children_number = new_num_children;
      // flush on disk & update root node addr
      PhyscialAddr new_root_addr;
      ModelHeaderOnDisk r = write_model_node(*root_disk, new_root_children, &new_root_addr);
      freeModelNode(replaced_root_block, replaced_root_children);
      metanode.root_block_id = new_root_addr.block;
      metanode.root_offset = new_root_addr.offset;
      metanode.is_leaf = new_root_addr.flag;
      metanode.dup_root = new_root_addr.duplication_factor_;
      memcpy(&new_root_disk_, &r, ModelHeaderOnDiskSize);
    } else {
      ModelHeaderOnDisk new_root_disk;
      new_root_disk.slope = root_disk->slope / root_disk->children_number;
      new_root_disk.intercept = root_disk->intercept / root_disk->children_number;
      new_root_disk.level = root_disk->level - 1;
      if (expand_left) new_root_disk.intercept += expansion_factor - 1;

      new_root_disk.children_number = expansion_factor;
      new_root_children = new PhyscialAddr[expansion_factor];
      // Same fix as the other branch above -- default every slot before it's possibly written or
      // read.
      std::fill_n(new_root_children, expansion_factor, PhyscialAddr{0, kNoAddr, 0, 0});
      if (expand_left) {
        new_root_children[expansion_factor - 1].block = metanode.root_block_id;
        new_root_children[expansion_factor - 1].offset = metanode.root_offset;
        new_nodes_start = 0;
      } else {
        new_root_children[0].block = metanode.root_block_id;
        new_root_children[0].offset = metanode.root_offset;
        new_nodes_start = 1;
      }
      new_nodes_end = new_nodes_start + expansion_factor - 1;
      PhyscialAddr new_root_addr;
      ModelHeaderOnDisk r = write_model_node(new_root_disk, new_root_children, &new_root_addr);
      metanode.root_block_id = new_root_addr.block;
      metanode.root_offset = new_root_addr.offset;
      metanode.is_leaf = new_root_addr.flag;
      metanode.dup_root = new_root_addr.duplication_factor_;
      memcpy(&new_root_disk_, &r, ModelHeaderOnDiskSize);
    }

    int in_bounds_new_nodes_start = new_nodes_start;
    int in_bounds_new_nodes_end = new_nodes_end;
    //static_cast<int>(new_root_disk_.slope * static_cast<double>(new_domain_min) + new_root_disk_.intercept);
    if (expand_left) {
      in_bounds_new_nodes_start =
          std::max(new_nodes_start, static_cast<int>(new_root_disk_.slope * static_cast<double>(new_domain_min) + new_root_disk_.intercept));
    } else {
      in_bounds_new_nodes_end =
      std::min(new_nodes_end, static_cast<int>(new_root_disk_.slope * static_cast<double>(new_domain_max) + new_root_disk_.intercept) + 1);
    }

    int n = new_root_disk_.children_number - (new_nodes_end - new_nodes_start);
    auto new_node_duplication_factor =
        static_cast<uint8_t>(log_2_round_down(n));
    // build old_data_node in main memory

    //////////// build old node ///////////
      DataHeaderOnDisk old_dh;
      dataFile_.read((char*)&old_dh, block_outer, DataHeaderOnDiskSize);
      uint64_t _start_offset_ = block_outer + DataHeaderOnDiskSize;
      std::vector<uint64_t> bitmaps_(static_cast<size_t>(old_dh.bitmap_size));
      dataFile_.read((char*)bitmaps_.data(), _start_offset_, old_dh.bitmap_size * sizeof(uint64_t));
      _start_offset_ += static_cast<uint64_t>(old_dh.bitmap_size) * sizeof(uint64_t);
      ItemOnDisk *items = new ItemOnDisk [old_dh.data_capacity];
      dataFile_.read((char*)items, _start_offset_, old_dh.data_capacity*ItemOnDiskSize);
      auto old_data_node = new (data_node_allocator().allocate(1)) data_node_type(old_dh.level, derived_params_.max_data_node_slots, key_less_, allocator_);
      if (expand_left) {
        old_dh.duplication_factor_ = metanode.dup_left;
      } else {
        old_dh.duplication_factor_ = metanode.dup_right;
      }
      init_from_disk(old_data_node, old_dh, bitmaps_.data(), items);
   ///////////////////////////////////

    if (expand_left) {
      T left_boundary_value = istats_.key_domain_min_;
      int left_boundary = old_data_node->lower_bound(left_boundary_value);
      uint64_t next_block = block_outer;
      int next_offset = offset_outer;

      for (int i = new_nodes_end; i > new_nodes_start; i -= n) {
        if (i <= in_bounds_new_nodes_start) {
          // Do not initialize nodes that fall outside the key type's domain
          break;
        }
        int right_boundary = left_boundary;
        if (i - n <= in_bounds_new_nodes_start) {
          left_boundary = 0;
        } else {
          left_boundary_value -= domain_size;
          left_boundary = old_data_node->lower_bound(left_boundary_value);
        }
        data_node_type* new_node = bulk_load_leaf_node_from_existing(
            old_data_node, left_boundary, right_boundary, true);
        new_node->level_ = static_cast<short>(new_root_disk_.level + 1);
        new_node->duplication_factor_ = new_node_duplication_factor;
        PhyscialAddr _addr;
        metanode_data_node.last_data_node_block = kNoAddr;
        metanode_data_node.last_data_node_offset = 0;
        // Fixed a real bug here: the reference's own call was missing the `write_on_r_ddr`
        // (false) argument, silently shifting every argument after it by one -- see this
        // function's own header comment.
        DataHeaderOnDisk new_dnh = write_data_node(new_node, &_addr, false, new_node->first_key(), new_node->last_key(), next_block, next_offset);
        next_block = _addr.block;
        next_offset = _addr.offset;
        delete_node(new_node);
        for (int j = i - 1; j >= i - n; j--) {
          new_root_children[j].block = _addr.block;
          new_root_children[j].offset = _addr.offset;
          new_root_children[j].flag = _addr.flag;
          new_root_children[j].duplication_factor_ = _addr.duplication_factor_;
        }
      }
    }
    else {
      T right_boundary_value = istats_.key_domain_max_;
      int right_boundary = old_data_node->lower_bound(right_boundary_value);
      uint64_t pre_block = block_outer;
      int pre_offset = offset_outer;
      for (int i = new_nodes_start; i < new_nodes_end; i += n) {
        if (i >= in_bounds_new_nodes_end) {
          // Do not initialize nodes that fall outside the key type's domain
          break;
        }
        int left_boundary = right_boundary;
        if (i + n >= in_bounds_new_nodes_end) {
          right_boundary = old_data_node->data_capacity_;
        } else {
          right_boundary_value += domain_size;
          right_boundary = old_data_node->lower_bound(right_boundary_value);
        }
        data_node_type* new_node = bulk_load_leaf_node_from_existing(
            old_data_node, left_boundary, right_boundary, true);
        new_node->level_ = static_cast<short>(new_root_disk_.level + 1);
        new_node->duplication_factor_ = new_node_duplication_factor;
        PhyscialAddr _addr;
        metanode_data_node.last_data_node_block = pre_block;
        metanode_data_node.last_data_node_offset = pre_offset;
        DataHeaderOnDisk new_dnh = write_data_node(new_node, &_addr, false, new_node->first_key(), new_node->last_key());
        // memcpy(&cur_dh, &new_dnh, DataHeaderOnDiskSize);
        pre_block = _addr.block;
        pre_offset = _addr.offset;
        delete_node(new_node);
        for (int j = i; j < i + n; j++) {
          new_root_children[j].block = _addr.block;
          new_root_children[j].offset = _addr.offset;
          new_root_children[j].flag = _addr.flag;
          new_root_children[j].duplication_factor_ = _addr.duplication_factor_;
        }
      }
    }

    if (expand_left) {
      old_data_node->erase_range(new_domain_min, istats_.key_domain_min_);
      PhyscialAddr last_new_leaf =  new_root_children[new_nodes_end - 1];
      metanode_data_node.last_data_node_block = last_new_leaf.block;
      metanode_data_node.last_data_node_offset = last_new_leaf.offset;
      PhyscialAddr old_addr;
      old_addr.block = block_outer;
      old_addr.offset = offset_outer;
      // we update the its pre_node's next node in write_data_node function
      write_data_node(old_data_node, &old_addr, true, old_data_node->first_key(), old_data_node->last_key(), old_dh.next_leaf_block, old_dh.next_leaf_offset);
    }
    else {
      old_data_node->erase_range(istats_.key_domain_max_, new_domain_max,
                                  true);
      PhyscialAddr old_addr;
      old_addr.block = block_outer;
      old_addr.offset = offset_outer;

      PhyscialAddr first_new_leaf = new_root_children[new_nodes_start];
      metanode_data_node.last_data_node_block = old_dh.pre_leaf_block;
      metanode_data_node.last_data_node_offset = old_dh.pre_leaf_offset;
      write_data_node(old_data_node, &old_addr, true, old_data_node->first_key(), old_data_node->last_key(), first_new_leaf.block, first_new_leaf.offset);
    }
    delete []items;
    const uint64_t replaced_root_block = metanode.root_block_id;
    PhyscialAddr new_root_addr;
    write_model_node(new_root_disk_, new_root_children, &new_root_addr);
    freeModelNode(replaced_root_block, new_root_disk_.children_number);
    metanode.root_block_id = new_root_addr.block;
    metanode.root_offset = new_root_addr.offset;
    metanode.is_leaf = new_root_addr.flag;
    metanode.dup_root = new_root_addr.duplication_factor_;
    istats_.key_domain_min_ = new_domain_min;
    istats_.key_domain_max_ = new_domain_max;
    delete_node(old_data_node);
  }
  typedef struct {
    PhyscialAddr addr; //node start position
    PhyscialAddr addr_in_p;
    ModelHeaderOnDisk header; // node header
    int child_offset;
  } TraversalPathDisk;
  // Both were previously declared with no initializer and never listed in the (sole, ALL_DISK)
  // constructor's member-initializer-list, leaving them genuinely uninitialized garbage for the
  // object's whole lifetime -- confirmed via AddressSanitizer + a debug print: get_leaf_addr's
  // root-level sentinel traversal_path entry pushes these, and something downstream read
  // EMPTY_ADDR.block as a real disk offset, landing on a uniform byte-repeat garbage value
  // (0xBEBEBEBEBEBEBEBE) that made pread() fail with EINVAL. Every other "not a real address"
  // sentinel in this file uses kNoAddr, not 0 (block 0 is an ordinary valid address here) -- match
  // that convention so any code that does read these placeholders as real data gets a value the
  // existing `!= kNoAddr` checks already handle, instead of undefined-behavior garbage.
  PhyscialAddr EMPTY_ADDR = {0, kNoAddr, 0, 0};
  ModelHeaderOnDisk EMPTY_M_HEADER = {};


  // Real implementation of what was an empty, never-filled-in stub in the reference (flagged by
  // its own authors with `printf("correct me!!!\n")` right before calling it). When the
  // safe-lookup fixup below re-routes to a sibling leaf, the
  // traversal_path built so far describes the path to the *originally predicted* leaf's parent,
  // which is not reliably the sibling's own parent (a sibling can cross a parent boundary).
  // Fixed the same way the now-deleted tree.cpp's getLeafWithParent proved correct: re-route
  // from the root using the sibling's own first_key, which -- since a leaf's own minimum key
  // always predicts to itself -- is guaranteed to land exactly back on that sibling and build a
  // correct traversal_path to it, without ever re-triggering this same fixup branch again in
  // practice (and if it somehow did, it would just correctly cascade one more hop).
  PhyscialAddr correct_traversal_path_on_disk(T routing_key, DataHeaderOnDisk *LEAF_NODE, int *r_block_count, uint64_t *p_addr,
                                               std::vector<TraversalPathDisk> *traversal_path) {
    if (traversal_path) traversal_path->clear();
    return get_leaf_addr(routing_key, LEAF_NODE, r_block_count, p_addr, traversal_path);
  }

  // Rewritten for the single-alloc-per-node model. Dropped the `block_data2` buffer param
  // (no more shared read-buffer reuse across
  // levels) and collapsed `p_block`/`p_offset` into one `p_addr` -- the flat byte offset, within
  // the parent's own allocation, where this leaf's own child-pointer slot lives (used later by
  // insert_disk_all/split to patch that slot). `addr_in_p` in each TraversalPathDisk entry now
  // holds that same flat offset in its own `.block` field (`.offset` stays 0, matching
  // PhyscialAddr's new convention everywhere else).
  PhyscialAddr get_leaf_addr(T key, DataHeaderOnDisk *LEAF_NODE, int *r_block_count, uint64_t *p_addr,
                              std::vector<TraversalPathDisk> *traversal_path = nullptr) {
    if (traversal_path) {
      traversal_path->push_back({EMPTY_ADDR, EMPTY_ADDR, EMPTY_M_HEADER, -1});
    }
    PhyscialAddr addr;

    uint64_t block = metanode.root_block_id;
    uint8_t duplication_factor_ = metanode.dup_root;
    ModelHeaderOnDisk cur;
    modelFile_.read((char*)&cur, block, ModelHeaderOnDiskSize);
    *r_block_count += 1;
    uint64_t addr_in_p = kNoAddr; // the root has no parent slot pointing at it

    while (true) {
      double pred_pos_d = cur.slope * static_cast<double>(key) + cur.intercept;
      int pred_pos_i = round_to_bucket(pred_pos_d);
      pred_pos_i = std::min<int>(std::max<int>(pred_pos_i, 0), cur.children_number - 1);

      if (traversal_path) {
        traversal_path->push_back({PhyscialAddr{ALEXModelType, block, 0, duplication_factor_},
                                    PhyscialAddr{ALEXModelType, addr_in_p, 0, duplication_factor_}, cur, pred_pos_i});
      }

      uint64_t child_slot_addr = childSlotAddr(block, pred_pos_i);
      PhyscialAddr child_addr;
      modelFile_.read((char*)&child_addr, child_slot_addr, PhyscialAddrSize);
      *r_block_count += 1;
      duplication_factor_ = child_addr.duplication_factor_;

      if (child_addr.flag == ALEXModelType) {
          block = child_addr.block;
          addr_in_p = child_slot_addr;
          modelFile_.read((char*)&cur, block, ModelHeaderOnDiskSize);
          *r_block_count += 1;
          continue;
      }

      // find leaf!!!
      *p_addr = child_slot_addr;
      DataHeaderOnDisk data_node;
      dataFile_.read((char*)&data_node, child_addr.block, DataHeaderOnDiskSize);
      *r_block_count += 1;
      int pred_pos_i_rounded = static_cast<int>(pred_pos_d + 0.5);
      double tolerance = 10 * std::numeric_limits<double>::epsilon() * pred_pos_d;
      if (std::abs(pred_pos_d - pred_pos_i_rounded) <= tolerance) {
          if (pred_pos_i_rounded <= pred_pos_d) {
              if (data_node.pre_leaf_block != kNoAddr) {
                  DataHeaderOnDisk pre_data_node;
                  dataFile_.read((char*)&pre_data_node, data_node.pre_leaf_block, DataHeaderOnDiskSize);
                  *r_block_count += 1;
                  if (pre_data_node.last_key >= key) {
                      return correct_traversal_path_on_disk(pre_data_node.first_key, LEAF_NODE, r_block_count, p_addr, traversal_path);
                  }
              }
          } else {
              if (data_node.next_leaf_block != kNoAddr) {
                  DataHeaderOnDisk next_data_node;
                  dataFile_.read((char*)&next_data_node, data_node.next_leaf_block, DataHeaderOnDiskSize);
                  *r_block_count += 1;
                  if (next_data_node.first_key <= key) {
                      return correct_traversal_path_on_disk(next_data_node.first_key, LEAF_NODE, r_block_count, p_addr, traversal_path);
                  }
              }
          }
      }
      addr.block = child_addr.block;
      addr.offset = 0;
      addr.duplication_factor_ = duplication_factor_;
      *LEAF_NODE = data_node;
      return addr;
    }
  }

  // Buffer-pool-backed byte-range read from modelFile_ only, returning a pointer instead of
  // copying into a caller-owned destination. Safe to reinterpret_cast the result directly as
  // ModelHeaderOnDisk*/PhyscialAddr* and dereference in place: both are __attribute__((packed))
  // (alignof == 1, see alex_base.h/this file's own comments on them), so there's no alignment UB
  // regardless of the arbitrary (non-8-byte-aligned) disk byte offset this starts at -- unlike
  // every other module's page-granular cachedRead, which returns a *whole page*, this can return
  // a sub-page pointer straight from BufferPool's own storage because the type it's cast to
  // doesn't care about alignment. modelFile_ holds exclusively model/routing nodes (dataFile_, a
  // completely separate file, is the only place leaf/data nodes live), so every byte read through
  // here is unconditionally non-leaf -- no type check needed. Used only from
  // get_leaf_addr_cached() below -- get_leaf_addr() (insert's own traversal, above) is untouched
  // and always raw, same as every other module's insert path never touching the cache.
  // The returned pointer is only valid until the next g_bufferPool call that could evict/reuse it
  // (another cachedReadModelPtr miss, or this same one on the next descent step) --
  // get_leaf_addr_cached only ever needs one field-set's worth of it before moving on to the next
  // read, so this holds (checked at every call site).
  const char* cachedReadModelPtr(uint64_t offset, size_t len) {
    if (!g_bufferPool->enabled()) {
      char* dst = g_bufferPool->getNextReadBuffer()->getData();
      modelFile_.read(dst, offset, len);
      return dst;
    }

    const size_t pageStart = static_cast<size_t>(offset / kPageSize);
    const size_t pageEnd = static_cast<size_t>((offset + len - 1) / kPageSize);
    if (pageStart == pageEnd) { // common case (always true for get_leaf_addr_cached's own fixed
                                 // small reads): entirely within one page, zero-copy on a hit
      const Offset pageOffset = static_cast<Offset>(pageStart) * kPageSize;
      if (const char* cached = g_bufferPool->peek(pageOffset))
        return cached + (offset - pageOffset);
      char* pageBuf = g_bufferPool->getNextReadBuffer()->getData();
      modelFile_.read(pageBuf, pageOffset, kPageSize);
      g_bufferPool->put(pageOffset, pageBuf);
      return pageBuf + (offset - pageOffset);
    }

    // Straddles a page boundary (rare) -- no single pointer can represent two discontiguous
    // cache entries, so assemble into a ring scratch buffer and return a pointer to that instead.
    char* dst = g_bufferPool->getNextReadBuffer()->getData();
    for (size_t p = pageStart; p <= pageEnd; ++p) {
      const Offset pageOffset = static_cast<Offset>(p) * kPageSize;
      const uint64_t copyStart = std::max<uint64_t>(offset, pageOffset);
      const uint64_t copyEnd = std::min<uint64_t>(offset + len, pageOffset + kPageSize);
      char* dstPtr = dst + (copyStart - offset);
      if (const char* cached = g_bufferPool->peek(pageOffset)) {
        std::memcpy(dstPtr, cached + (copyStart - pageOffset), copyEnd - copyStart);
        continue;
      }
      char pageBuf[kPageSize] = {};
      modelFile_.read(pageBuf, pageOffset, kPageSize);
      g_bufferPool->put(pageOffset, pageBuf);
      std::memcpy(dstPtr, pageBuf + (copyStart - pageOffset), copyEnd - copyStart);
    }
    return dst;
  }

  // dataFile_ counterpart of cachedReadModelPtr() above. Identical shape, just targeting dataFile_ and passing fileId=1 on every
  // peek()/put() call: modelFile_ and dataFile_ are two independent FileManagers that can (and
  // do) both allocate from byte offset 0, so without a distinct fileId a model page and a data
  // page at the same byte offset would collide in g_bufferPool's single pool and silently serve
  // the wrong file's bytes (see system/buffer_pool.h's class comment). cachedReadModelPtr keeps
  // using the implicit default fileId=0. Used only from get_key_cached()/get_value_cached() --
  // small, fixed-size ItemOnDisk reads that the on-disk layout already guarantees never straddle
  // a page (dataNodeStart's own comment: items are ItemOnDiskSize-aligned, and kPageSize is a
  // multiple of ItemOnDiskSize), so the straddling branch below is unreachable for this file's
  // own callers but kept for the same general-purpose-correctness reason cachedReadModelPtr kept
  // it.
  const char* cachedReadDataPtr(uint64_t offset, size_t len) {
    if (!g_bufferPool->enabled()) {
      char* dst = g_bufferPool->getNextReadBuffer()->getData();
      dataFile_.read(dst, offset, len);
      return dst;
    }

    const size_t pageStart = static_cast<size_t>(offset / kPageSize);
    const size_t pageEnd = static_cast<size_t>((offset + len - 1) / kPageSize);
    if (pageStart == pageEnd) {
      const Offset pageOffset = static_cast<Offset>(pageStart) * kPageSize;
      if (const char* cached = g_bufferPool->peek(pageOffset, /*fileId=*/1))
        return cached + (offset - pageOffset);
      char* pageBuf = g_bufferPool->getNextReadBuffer()->getData();
      dataFile_.read(pageBuf, pageOffset, kPageSize);
      g_bufferPool->put(pageOffset, pageBuf, /*fileId=*/1);
      return pageBuf + (offset - pageOffset);
    }

    char* dst = g_bufferPool->getNextReadBuffer()->getData();
    for (size_t p = pageStart; p <= pageEnd; ++p) {
      const Offset pageOffset = static_cast<Offset>(p) * kPageSize;
      const uint64_t copyStart = std::max<uint64_t>(offset, pageOffset);
      const uint64_t copyEnd = std::min<uint64_t>(offset + len, pageOffset + kPageSize);
      char* dstPtr = dst + (copyStart - offset);
      if (const char* cached = g_bufferPool->peek(pageOffset, /*fileId=*/1)) {
        std::memcpy(dstPtr, cached + (copyStart - pageOffset), copyEnd - copyStart);
        continue;
      }
      char pageBuf[kPageSize] = {};
      dataFile_.read(pageBuf, pageOffset, kPageSize);
      g_bufferPool->put(pageOffset, pageBuf, /*fileId=*/1);
      std::memcpy(dstPtr, pageBuf + (copyStart - pageOffset), copyEnd - copyStart);
    }
    return dst;
  }

  // Copy-into-caller-buffer dataFile_ byte-range read, used for reads this phase's other data-side
  // consumers can't safely serve via a raw pointer: DataHeaderOnDisk isn't packed (unlike
  // ModelHeaderOnDisk/PhyscialAddr/ItemOnDisk), so a pointer at its arbitrary disk byte offset
  // isn't safe to reinterpret_cast and dereference directly -- copying the bytes out into the
  // caller's own naturally-aligned destination sidesteps that regardless of source alignment.
  // Also used for scan()'s bulk bitmap/items reads, which can span many pages (unlike
  // cachedReadDataPtr's fixed-size ring-buffer fallback, which both consumers' own reads
  // already don't exercise -- see that function's comment): no fixed-size intermediate here,
  // copies straight into whatever caller-owned buffer `dst` already is, exactly matching pgm's
  // own cachedReadIndexRange/cachedReadDataRange shape. Same fileId=1 reasoning as
  // cachedReadDataPtr above.
  // Misses use majority/minority coalescing (as in lipp/fiting_tree): scan()'s bitmap/items reads
  // size with a leaf's own data_capacity, which can span many pages, so one read per missed
  // page would be slow.
  //
  // With the buffer pool disabled this does one precise, byte-exact read. The page math below is
  // only needed when the cache (keyed by whole pages) is on; rounding disabled-mode reads up to
  // whole pages inflated bytes read by 3.5x-14.7x (measured).
  void cachedReadDataRange(char* dst, uint64_t offset, size_t len) {
    if (!g_bufferPool->enabled()) {
      dataFile_.read(dst, offset, len);
      return;
    }

    const size_t pageStart = offset / kPageSize;
    const size_t pageEnd = (offset + len - 1) / kPageSize;
    const size_t numPages = pageEnd - pageStart + 1;

    if (numPages == 1) {
      const Offset pageOffset = static_cast<Offset>(pageStart) * kPageSize;
      if (const char* cached = g_bufferPool->peek(pageOffset, /*fileId=*/1)) {
        std::memcpy(dst, cached + (offset - pageStart * kPageSize), len);
        return;
      }
      char pageBuf[kPageSize];
      dataFile_.read(pageBuf, pageStart * kPageSize, kPageSize);
      g_bufferPool->put(pageOffset, pageBuf, /*fileId=*/1);
      std::memcpy(dst, pageBuf + (offset - pageStart * kPageSize), len);
      return;
    }

    bool miss[numPages];
    size_t missCount = 0;
    for (size_t idx = 0; idx < numPages; idx++) {
      const size_t pageByteStart = (pageStart + idx) * kPageSize;
      const size_t copyStart = std::max<size_t>(offset, pageByteStart);
      const size_t copyEnd = std::min<size_t>(offset + len, pageByteStart + kPageSize);
      const Offset pageOffset = static_cast<Offset>(pageStart + idx) * kPageSize;
      if (const char* cached = g_bufferPool->peek(pageOffset, /*fileId=*/1)) {
        std::memcpy(dst + (copyStart - offset), cached + (copyStart - pageByteStart), copyEnd - copyStart);
        miss[idx] = false;
      } else {
        miss[idx] = true;
        ++missCount;
      }
    }
    if (missCount == 0)
      return;

    if (missCount > numPages / 2) {
      std::vector<char> buf(numPages * kPageSize);
      dataFile_.read(buf.data(), pageStart * kPageSize, numPages * kPageSize);
      for (size_t idx = 0; idx < numPages; idx++) {
        const size_t pageByteStart = (pageStart + idx) * kPageSize;
        const size_t copyStart = std::max<size_t>(offset, pageByteStart);
        const size_t copyEnd = std::min<size_t>(offset + len, pageByteStart + kPageSize);
        const Offset pageOffset = static_cast<Offset>(pageStart + idx) * kPageSize;
        char* pagePtr = buf.data() + idx * kPageSize;
        std::memcpy(dst + (copyStart - offset), pagePtr + (copyStart - pageByteStart), copyEnd - copyStart);
        g_bufferPool->put(pageOffset, pagePtr, /*fileId=*/1);
      }
      return;
    }

    size_t idx = 0;
    while (idx < numPages) {
      if (!miss[idx]) {
        idx++;
        continue;
      }
      const size_t runStart = idx;
      while (idx < numPages && miss[idx])
        idx++;
      const size_t runLen = idx - runStart;
      std::vector<char> buf(runLen * kPageSize);
      dataFile_.read(buf.data(), (pageStart + runStart) * kPageSize, runLen * kPageSize);
      for (size_t j = 0; j < runLen; j++) {
        const size_t pageByteStart = (pageStart + runStart + j) * kPageSize;
        const size_t copyStart = std::max<size_t>(offset, pageByteStart);
        const size_t copyEnd = std::min<size_t>(offset + len, pageByteStart + kPageSize);
        const Offset pageOffset = static_cast<Offset>(pageStart + runStart + j) * kPageSize;
        char* pagePtr = buf.data() + j * kPageSize;
        std::memcpy(dst + (copyStart - offset), pagePtr + (copyStart - pageByteStart), copyEnd - copyStart);
        g_bufferPool->put(pageOffset, pagePtr, /*fileId=*/1);
      }
    }
  }

  // find()/scan()-only twins of get_key()/get_value()/exp_search()/get_payload_on_disk() above --
  // going through the buffer pool. Same duplicate-twin reasoning as
  // get_leaf_addr_cached(): exp_search() is shared with insert's own call site
  // (insert_into_leaf_node's exp_search(..., /*is_insert=*/true) call), so it can't simply be
  // modified in place. is_insert/POS are dropped entirely in the cached twins since find()'s own
  // call (the only caller) never needs them -- get_payload_on_disk's own default-argument usage.
  T get_key_cached(DataHeaderOnDisk *data_node, int pred_pos, uint64_t block, int *r_block_count) {
    uint64_t key_offset = block + DataHeaderOnDiskSize + data_node->bitmap_size * sizeof(uint64_t)
                    + static_cast<uint64_t>(pred_pos) * ItemOnDiskSize;
    auto* item = reinterpret_cast<const ItemOnDisk*>(cachedReadDataPtr(key_offset, ItemOnDiskSize));
    *r_block_count += 1;
    return item->key;
  }

  P get_value_cached(DataHeaderOnDisk *data_node, int pred_pos, uint64_t block) {
    uint64_t key_offset = block + DataHeaderOnDiskSize + data_node->bitmap_size * sizeof(uint64_t)
                    + static_cast<uint64_t>(pred_pos) * ItemOnDiskSize;
    auto* item = reinterpret_cast<const ItemOnDisk*>(cachedReadDataPtr(key_offset, ItemOnDiskSize));
    return item->value;
  }

  P* exp_search_cached(DataHeaderOnDisk *data_node, int pred_pos, T key, uint64_t block, int *r_block_count) {
    int bound = 1;
    int l, r;
    if (_key_greater(get_key_cached(data_node, pred_pos, block, r_block_count), key)) {
        int size = pred_pos;
        while (bound < size && _key_greater(get_key_cached(data_node, pred_pos - bound, block, r_block_count), key)) {
            bound *= 2;
            data_node->num_exp_search_iterations_ ++;
        }
        l = pred_pos - std::min<int>(bound, size);
        r = pred_pos - bound / 2;
    } else {
        int size = data_node->data_capacity - pred_pos;
        while (bound < size && _key_lessequal(get_key_cached(data_node, pred_pos + bound, block, r_block_count), key)) {
            bound *= 2;
            data_node->num_exp_search_iterations_ ++;
        }
        l = pred_pos + bound / 2;
        r = pred_pos + std::min<int>(bound, size);
    }
    while (l < r) {
        int mid = l + (r - l) / 2;
        if (_key_lessequal(get_key_cached(data_node, mid, block, r_block_count), key)) {
            l = mid + 1;
        } else {
            r = mid;
        }
    }
    l -= 1;
    if (l < 0 || !_key_equal(get_key_cached(data_node, l, block, r_block_count), key))
        return nullptr;
    P _v = get_value_cached(data_node, l, block);
    P *v = (P *)malloc(sizeof(P));
    *v = _v;
    return v;
  }

  P *get_payload_on_disk_cached(T key, uint64_t block, int *r_block_count) {
    DataHeaderOnDisk _data_node;
    cachedReadDataRange((char*)&_data_node, block, DataHeaderOnDiskSize);
    *r_block_count += 1;
    double pred_pos_d = _data_node.slope * static_cast<double>(key) + _data_node.intercept;
    int pred_pos_i = static_cast<int>(pred_pos_d);
    pred_pos_i = std::min<int>(std::max<int>(pred_pos_i, 0), _data_node.data_capacity - 1);
    return exp_search_cached(&_data_node, pred_pos_i, key, block, r_block_count);
  }

  // find()/scan()-only twin of correct_traversal_path_on_disk()/get_leaf_addr() above -- same
  // descent logic exactly, but every modelFile_ read goes through cachedReadModel() instead.
  // Duplicated rather than shared via a runtime flag so this matches every other module's own
  // pattern here: a dedicated cached-read call path used only by read-only traversal, entirely
  // separate from insert's.
  PhyscialAddr correct_traversal_path_on_disk_cached(T routing_key, DataHeaderOnDisk *LEAF_NODE, int *r_block_count, uint64_t *p_addr,
                                                      std::vector<TraversalPathDisk> *traversal_path) {
    if (traversal_path) traversal_path->clear();
    return get_leaf_addr_cached(routing_key, LEAF_NODE, r_block_count, p_addr, traversal_path);
  }

  PhyscialAddr get_leaf_addr_cached(T key, DataHeaderOnDisk *LEAF_NODE, int *r_block_count, uint64_t *p_addr,
                                     std::vector<TraversalPathDisk> *traversal_path = nullptr) {
    if (traversal_path) {
      traversal_path->push_back({EMPTY_ADDR, EMPTY_ADDR, EMPTY_M_HEADER, -1});
    }
    PhyscialAddr addr;

    uint64_t block = metanode.root_block_id;
    uint8_t duplication_factor_ = metanode.dup_root;
    auto cur = reinterpret_cast<const ModelHeaderOnDisk*>(cachedReadModelPtr(block, ModelHeaderOnDiskSize));
    *r_block_count += 1;
    uint64_t addr_in_p = kNoAddr; // the root has no parent slot pointing at it

    while (true) {
      double pred_pos_d = cur->slope * static_cast<double>(key) + cur->intercept;
      int pred_pos_i = round_to_bucket(pred_pos_d);
      pred_pos_i = std::min<int>(std::max<int>(pred_pos_i, 0), cur->children_number - 1);

      if (traversal_path) {
        traversal_path->push_back({PhyscialAddr{ALEXModelType, block, 0, duplication_factor_},
                                    PhyscialAddr{ALEXModelType, addr_in_p, 0, duplication_factor_}, *cur, pred_pos_i});
      }

      uint64_t child_slot_addr = childSlotAddr(block, pred_pos_i);
      auto child_addr = reinterpret_cast<const PhyscialAddr*>(cachedReadModelPtr(child_slot_addr, PhyscialAddrSize));
      *r_block_count += 1;
      duplication_factor_ = child_addr->duplication_factor_;

      if (child_addr->flag == ALEXModelType) {
          block = child_addr->block;
          addr_in_p = child_slot_addr;
          cur = reinterpret_cast<const ModelHeaderOnDisk*>(cachedReadModelPtr(block, ModelHeaderOnDiskSize));
          *r_block_count += 1;
          continue;
      }

      // find leaf!!! -- everything from here on is dataFile_ (leaf/data), cacheable too
      // via cachedReadDataRange(). child_addr stays valid throughout (nothing below
      // touches g_bufferPool's modelFile_-side entries, only dataFile_-side ones via fileId=1).
      *p_addr = child_slot_addr;
      DataHeaderOnDisk data_node;
      cachedReadDataRange((char*)&data_node, child_addr->block, DataHeaderOnDiskSize);
      *r_block_count += 1;
      int pred_pos_i_rounded = static_cast<int>(pred_pos_d + 0.5);
      double tolerance = 10 * std::numeric_limits<double>::epsilon() * pred_pos_d;
      if (std::abs(pred_pos_d - pred_pos_i_rounded) <= tolerance) {
          if (pred_pos_i_rounded <= pred_pos_d) {
              if (data_node.pre_leaf_block != kNoAddr) {
                  DataHeaderOnDisk pre_data_node;
                  cachedReadDataRange((char*)&pre_data_node, data_node.pre_leaf_block, DataHeaderOnDiskSize);
                  *r_block_count += 1;
                  if (pre_data_node.last_key >= key) {
                      return correct_traversal_path_on_disk_cached(pre_data_node.first_key, LEAF_NODE, r_block_count, p_addr, traversal_path);
                  }
              }
          } else {
              if (data_node.next_leaf_block != kNoAddr) {
                  DataHeaderOnDisk next_data_node;
                  cachedReadDataRange((char*)&next_data_node, data_node.next_leaf_block, DataHeaderOnDiskSize);
                  *r_block_count += 1;
                  if (next_data_node.first_key <= key) {
                      return correct_traversal_path_on_disk_cached(next_data_node.first_key, LEAF_NODE, r_block_count, p_addr, traversal_path);
                  }
              }
          }
      }
      addr.block = child_addr->block;
      addr.offset = 0;
      addr.duplication_factor_ = duplication_factor_;
      *LEAF_NODE = data_node;
      return addr;
    }
  }
  // Const confs.
  static constexpr double kAppendMostlyThreshold_Disk = 0.9;
  static constexpr double kMaxDensity_Disk = 0.8;
  static constexpr double kInitDensity_Disk = 0.7;
  static constexpr double kMinDensity_Disk = 0.6;
  // Floor below which significant_cost_deviation must not trigger a further split (see its call
  // site in insert_into_leaf_node). A node this small was just split off moments ago with a
  // baseline cost_ near zero (a tiny/near-duplicate key cluster fits its own local linear model
  // almost perfectly), but the very next real insert's empirical cost is never actually zero --
  // exponential/galloping search has an inherent minimum iteration count regardless of node size
  // -- so empirical_cost() > 1.5*cost_ trips on essentially every insert into a freshly-split
  // micro-node, recursing into another split whose child inherits the exact same trap. Confirmed
  // by direct repro: a cluster of keys ~10-20ns apart (rdtsc()-based TIMESTAMP keys generated
  // back-to-back in a tight loop) collapsed into a long run of data_capacity=2-3, num_keys=1-2
  // leaves, making scan() (which has no choice but to walk the leaf chain node-by-node) take tens
  // of thousands of hops to cover what should be a handful of properly-sized leaves -- externally
  // indistinguishable from a hang. catastrophic_cost and the hard max_slots_ cap (fail 2 and 3)
  // are untouched by this floor and still force a split/reject when actually warranted.
  static constexpr int kMinSplitSize_Disk = 32;

  // Empirical average number of exponential search iterations per operation
  // (either lookup or insert)
  double exp_search_iterations_per_operation(DataHeaderOnDisk leaf_node) {
    if (leaf_node.num_inserts_ + leaf_node.num_lookups_ == 0) {
      return 0;
    }
    return leaf_node.num_exp_search_iterations_ /
           static_cast<double>(leaf_node.num_inserts_ + leaf_node.num_lookups_);
  }

  double shifts_per_insert(DataHeaderOnDisk leaf_node) {
    if (leaf_node.num_inserts_ == 0) {
      return 0;
    }
    return leaf_node.num_shifts_ / static_cast<double>(leaf_node.num_inserts_);
  }

  double empirical_cost(DataHeaderOnDisk leaf_node) {
    if (leaf_node.num_inserts_ + leaf_node.num_lookups_ == 0) {
      return 0;
    }
    double frac_inserts =
        static_cast<double>(leaf_node.num_inserts_) / (leaf_node.num_inserts_ + leaf_node.num_lookups_);
    return kExpSearchIterationsWeight * exp_search_iterations_per_operation(leaf_node) +
           kShiftsWeight * shifts_per_insert(leaf_node) * frac_inserts;
  }

  // Empirical fraction of operations (either lookup or insert) that are inserts
  double frac_inserts(DataHeaderOnDisk leaf_node) const {
    int num_ops = leaf_node.num_inserts_ + leaf_node.num_lookups_;
    if (num_ops == 0) {
      return 0;  // if no operations, assume no inserts
    }
    return static_cast<double>(leaf_node.num_inserts_) / (leaf_node.num_inserts_ + leaf_node.num_lookups_);
  }



  bool significant_cost_deviation(DataHeaderOnDisk leaf_node) {
    double emp_cost = empirical_cost(leaf_node);
    return emp_cost > kNodeLookupsWeight && emp_cost > 1.5 * leaf_node.cost;
  }

  bool catastrophic_cost(DataHeaderOnDisk leaf_node) {
    return shifts_per_insert(leaf_node) > 100 || leaf_node.expected_avg_shifts_ > 100;
  }

  inline bool is_append_mostly_right(DataHeaderOnDisk leaf_node) const {
    return static_cast<double>(leaf_node.num_right_out_of_bounds_inserts_) /
               leaf_node.num_inserts_ >
           kAppendMostlyThreshold_Disk;
  }

  inline bool is_append_mostly_left(DataHeaderOnDisk leaf_node) const {
    return static_cast<double>(leaf_node.num_left_out_of_bounds_inserts_) / leaf_node.num_inserts_ >
           kAppendMostlyThreshold_Disk;
  }


  // Rewritten for the single-alloc-per-node model. Dropped `offset` (always 0)/`DATA`
  // buffer/`last_block` bookkeeping throughout this
  // whole group of helpers (check_exist/set_bit/set_key/insert_element_at/closest_gap/
  // insert_using_shifts/get_next_filled_position) -- each does its own small flat
  // `dataFile_.read`/`write` at `block + relativeFieldOffset` now, matching the same collapse
  // pattern already applied to get_key/get_value above. Control flow (which bits/positions get
  // touched, in what order) is untouched.
  bool check_exist(int pos, uint64_t block, const DataHeaderOnDisk &leaf_node) {
    int bitmap_pos = pos >> 6;
    int bit_pos = pos - (bitmap_pos << 6);
    uint64_t _start_offset_ = block + DataHeaderOnDiskSize + static_cast<uint64_t>(bitmap_pos) * sizeof(uint64_t);
    uint64_t _bt;
    dataFile_.read((char*)&_bt, _start_offset_, sizeof(uint64_t));
    return static_cast<bool>(_bt & (1ULL << bit_pos));
  }


#if Profiling
  long long INSERT_TIME_IN_LEAF_NODE = 0;
  long long SEARCH_TIME_IN_LEAF_NODE = 0;
  long long SMO_TIME_IN_LEAF_NODE = 0;
  long long MAINTAIN_TIME_IN_LEAF_NODE = 0;
  int SMO_COUNT  = 0;
  int SMO_TUPLES = 0;
#endif

  // Rewritten for the single-alloc-per-node model. Dropped the `data` buffer param;
  // `p_block, p_offset` collapsed into one `p_addr`
  // (the flat offset, in the parent's own allocation, of this leaf's own child-pointer slot --
  // see get_leaf_addr). Confirmed NOT to deserialize into a full data_node_type object for the
  // common (no-resize) path -- only the resize branch below does.
  std::pair<int, int> insert_into_leaf_node(T key, P value, DataHeaderOnDisk *leaf_node, PhyscialAddr *addr,
                                            uint64_t p_addr,
                                            std::vector<TraversalPathDisk> traversal_path,
                                            std::vector<TraversalNode> traversal_path2) {
#if Profiling
      INSERT_TIME_IN_LEAF_NODE = 0;
      SEARCH_TIME_IN_LEAF_NODE = 0;
      SMO_TIME_IN_LEAF_NODE = 0;
      MAINTAIN_TIME_IN_LEAF_NODE = 0;
#endif

    if (leaf_node->num_inserts_ % 64 == 0 && catastrophic_cost(*leaf_node)) {
      return {2, -1};
    }

#if Profiling
    auto smo_start = std::chrono::high_resolution_clock::now();
#endif
    // Check if node is full (based on expansion_threshold)
    if (leaf_node->num_keys >=leaf_node->expansion_threshold_) {
      if (leaf_node->num_keys >= kMinSplitSize_Disk && significant_cost_deviation(*leaf_node)) {
        return {1, -1};
      }
      if (catastrophic_cost(*leaf_node)) {
        return {2, -1};
      }
      if (leaf_node->num_keys > leaf_node->max_slots_ * kMinDensity_Disk) {
        return {3, -1};
      }
      // Expand
#if Profiling
        SMO_COUNT += 1;
#endif
      bool keep_left = is_append_mostly_right(*leaf_node);
      bool keep_right = is_append_mostly_left(*leaf_node);
      // resize(kMinDensity_, false, keep_left, keep_right);
      {
        uint64_t bitmapOffset = addr->block + DataHeaderOnDiskSize;
        uint64_t *bitmaps_ = new uint64_t[leaf_node->bitmap_size];
        dataFile_.read((char*)bitmaps_, bitmapOffset, leaf_node->bitmap_size * sizeof(uint64_t));
        uint64_t itemsOffset = bitmapOffset + static_cast<uint64_t>(leaf_node->bitmap_size) * sizeof(uint64_t);
        ItemOnDisk *items = new ItemOnDisk[leaf_node->data_capacity];
        dataFile_.read((char*)items, itemsOffset, leaf_node->data_capacity*ItemOnDiskSize);
        auto old_data_node = new (data_node_allocator().allocate(1)) data_node_type(leaf_node->level, derived_params_.max_data_node_slots, key_less_, allocator_);

        leaf_node->duplication_factor_ = addr->duplication_factor_;

        init_from_disk(old_data_node, *leaf_node, bitmaps_, items);
#if _Debug
          printf("###insert_into_leaf_node-datanode resize\n");
#endif
        old_data_node->resize(kMinDensity_Disk, false, keep_left, keep_right);
        old_data_node->num_resizes_++;
        // flush the new node on disk
        metanode_data_node.last_data_node_block = leaf_node->pre_leaf_block;
        metanode_data_node.last_data_node_offset = leaf_node->pre_leaf_offset;
        const uint64_t replaced_block = addr->block;
        const int replaced_bitmap_size = leaf_node->bitmap_size, replaced_capacity = leaf_node->data_capacity;
        DataHeaderOnDisk r = write_data_node(old_data_node, addr, false,
                                             old_data_node->first_key(), old_data_node->last_key(), leaf_node->next_leaf_block, leaf_node->next_leaf_offset);
        delete_node(old_data_node);
        delete []bitmaps_;
        delete []items;
        memcpy(leaf_node, &r, DataHeaderOnDiskSize);
            // update its address on its parent // bug
        // re-construct the main memory parent
        if (leaf_node->duplication_factor_ > 0) {
            if (hybrid_mode == ALL_DISK) {
                TraversalPathDisk parent = traversal_path.back();
                int repeats = 1 << leaf_node->duplication_factor_;
                int start_bucketID = parent.child_offset - (parent.child_offset % repeats);
                int end_bucketID = start_bucketID + repeats;
                int item_size = end_bucketID - start_bucketID;
                PhyscialAddr *items = new PhyscialAddr[item_size];
                for (int i = 0; i < item_size; i++) {
                    items[i] = *addr;
                }
                writeChildren(parent.addr.block, start_bucketID, item_size, items);
                delete []items;
            } else {//update the addr in main memory
                TraversalNode parent = traversal_path2.back();
                int repeats = 1 << leaf_node->duplication_factor_;
                int start_bucketID = parent.bucketID - (parent.bucketID % repeats);
                int end_bucketID = start_bucketID + repeats;
                for (int i = start_bucketID; i < end_bucketID; i++) {
                    parent.node->childrenAddrs[i] = *addr;
                }
                parent.node->childrenAddrs[parent.bucketID] = *addr;
            }

        }
        else {
            if (hybrid_mode == ALL_DISK)
                modelFile_.write((char*)addr, p_addr, PhyscialAddrSize);
            else { // update main memory only
                TraversalNode parent = traversal_path2.back();
                parent.node->childrenAddrs[parent.bucketID] = *addr;
            }
        }
        freeDataNode(replaced_block, replaced_bitmap_size, replaced_capacity);
      }
    }

#if Profiling
      auto smo_end = std::chrono::high_resolution_clock::now();
      auto smo_b = std::chrono::duration_cast<std::chrono::nanoseconds>(
              smo_end - smo_start)
              .count();
      SMO_TIME_IN_LEAF_NODE += smo_b;
      // find the position to insert
      auto search_start = std::chrono::high_resolution_clock::now();
#endif
      double pred_pos_d = leaf_node->slope * static_cast<double>(key) + leaf_node->intercept;
      int pred_pos_i = static_cast<int>(pred_pos_d);
      pred_pos_i = std::min<int>(std::max<int>(pred_pos_i, 0), leaf_node->data_capacity - 1);
      int c = 0;
      int pos;
      int upper_bound_pos;
      int insertion_position;
      exp_search(leaf_node, pred_pos_i, key, addr->block, &pos, &c, true);
      if (pred_pos_i <= pos || check_exist(pos, addr->block, *leaf_node)) {
        upper_bound_pos = pos;
        insertion_position = pos;
      } else {
        //
        insertion_position = std::min(pred_pos_i, get_next_filled_position(addr->block, pos, true, *leaf_node) - 1);
        upper_bound_pos = pos;
      }

#if Profiling
      auto search_end = std::chrono::high_resolution_clock::now();
      auto search_b = std::chrono::duration_cast<std::chrono::nanoseconds>(
              search_end - search_start)
              .count();
      SEARCH_TIME_IN_LEAF_NODE += search_b;

//      char *BitmapCache = new char[BlockSize];
//      int last_bitmap_block = -1;
      auto insert_start = std::chrono::high_resolution_clock::now();
#endif
      if (insertion_position < leaf_node->data_capacity && !check_exist(insertion_position, addr->block, *leaf_node)) {
        // insert at
        insert_element_at(key, value, insertion_position, addr->block, *leaf_node);
      } else {
        insert_using_shifts(key, value, insertion_position, addr->block, leaf_node);
      }

#if Profiling
      auto insert_end = std::chrono::high_resolution_clock::now();
      auto insert_b = std::chrono::duration_cast<std::chrono::nanoseconds>(
              insert_end - insert_start)
              .count();
      INSERT_TIME_IN_LEAF_NODE += insert_b;
      // update stats & refresh header on disk
      auto maintain_start = std::chrono::high_resolution_clock::now();
#endif
      leaf_node->num_keys++;
      leaf_node->num_inserts_++;
      if (key > leaf_node->max_key_) {
        leaf_node->max_key_ = key;
        leaf_node->num_right_out_of_bounds_inserts_++;
      }
      if (key < leaf_node->min_key_) {
        leaf_node->min_key_ = key;
        leaf_node->num_left_out_of_bounds_inserts_++;
      }
      dataFile_.write((char*)leaf_node, addr->block, DataHeaderOnDiskSize);

#if Profiling
      auto maintain_end = std::chrono::high_resolution_clock::now();
      auto maintain_b = std::chrono::duration_cast<std::chrono::nanoseconds>(
              maintain_end - maintain_start)
              .count();
      MAINTAIN_TIME_IN_LEAF_NODE += maintain_b;
#endif

      return {0, -1};
  }

  void set_bit(int pos, uint64_t block, const DataHeaderOnDisk &leaf_node) {
    int bitmap_pos = pos >> 6;
    int bit_pos = pos - (bitmap_pos << 6);
    uint64_t _start_offset_ = block + DataHeaderOnDiskSize + static_cast<uint64_t>(bitmap_pos) * sizeof(uint64_t);
    uint64_t _bt;
    dataFile_.read((char*)&_bt, _start_offset_, sizeof(uint64_t));
    _bt |= (1ULL << bit_pos);
    dataFile_.write((char*)&_bt, _start_offset_, sizeof(uint64_t));
  }

  void set_key(T key, int pos, uint64_t block, const DataHeaderOnDisk &leaf_node) {
    ItemOnDisk item;
    item.key = key;
    item.value = P();
    uint64_t _start_offset_ = block + DataHeaderOnDiskSize + static_cast<uint64_t>(leaf_node.bitmap_size) * sizeof(uint64_t) +
                               static_cast<uint64_t>(pos) * ItemOnDiskSize;
    dataFile_.write((char*)&item, _start_offset_, ItemOnDiskSize);
  }

  void insert_element_at(T key, P value, int pos, uint64_t block, const DataHeaderOnDisk &leaf_node) {
    ItemOnDisk item;
    item.key = key;
    item.value = value;
    uint64_t _start_offset_ = block + DataHeaderOnDiskSize + static_cast<uint64_t>(leaf_node.bitmap_size) * sizeof(uint64_t) +
                               static_cast<uint64_t>(pos) * ItemOnDiskSize;
    dataFile_.write((char*)&item, _start_offset_, ItemOnDiskSize);
    set_bit(pos, block, leaf_node);
    pos--;
    while (pos >= 0 && !check_exist(pos, block, leaf_node)) {
      set_key(key, pos, block, leaf_node);
      pos--;
    }
  }

  int closest_gap(int pos, uint64_t block, const DataHeaderOnDisk &leaf_node) {
    int max_left_offset = pos;
    int max_right_offset = leaf_node.data_capacity - pos - 1;
    int max_bidirectional_offset =
        std::min<int>(max_left_offset, max_right_offset);
    int distance = 1;
    while (distance <= max_bidirectional_offset) {
      if (!check_exist(pos - distance, block, leaf_node)) {
        return pos - distance;
      }
      if (!check_exist(pos + distance, block, leaf_node)) {
        return pos + distance;
      }
      distance++;
    }
    if (max_left_offset > max_right_offset) {
      for (int i = pos - distance; i >= 0; i--) {
        if (!check_exist(i, block, leaf_node)) return i;
      }
    } else {
      for (int i = pos + distance; i < leaf_node.data_capacity; i++) {
        if (!check_exist(i, block, leaf_node)) return i;
      }
    }
    return -1;
  }
  void insert_using_shifts(T key, P value, int pos, uint64_t block, DataHeaderOnDisk *leaf_node) {
    int gap_pos = closest_gap(pos, block, *leaf_node);
    if (gap_pos < 0) {
      // closest_gap() found no free slot anywhere in the node. Used to fall through and use -1
      // as a bitmap/array index and file offset below (set_bit(-1, ...), insert_element_at(...,
      // pos - 1, ...) with pos possibly 0) -- silently corrupting this node's own on-disk header
      // (the bytes immediately before the bitmap), which only surfaced much later as an
      // "unaligned tcache chunk detected" abort when something eventually read the corrupted
      // header's data_capacity/num_keys back and passed a garbage size to operator new. A node
      // reaching here at all means something upstream let it accept an insert past what its own
      // expansion_threshold_ should have permitted -- fail loudly here instead of corrupting
      // memory silently, so that root cause stays diagnosable.
      fprintf(stderr, "[ALEX] insert_using_shifts: no free slot in node (block=%lu pos=%d "
              "data_capacity=%d num_keys=%d expansion_threshold=%f)\n",
              block, pos, leaf_node->data_capacity, leaf_node->num_keys, leaf_node->expansion_threshold_);
      abort();
    }
    set_bit(gap_pos, block, *leaf_node);
    uint64_t itemsBase = block + DataHeaderOnDiskSize + static_cast<uint64_t>(leaf_node->bitmap_size) * sizeof(uint64_t);
    if (gap_pos >= pos) {
      int read_size = (gap_pos-pos) * ItemOnDiskSize;
      std::vector<ItemOnDisk> items(static_cast<size_t>(gap_pos - pos));
      uint64_t start_offset = itemsBase + static_cast<uint64_t>(pos) * ItemOnDiskSize;
      dataFile_.read((char*)items.data(), start_offset, read_size);
      dataFile_.write((char*)items.data(), start_offset + ItemOnDiskSize, read_size);
      insert_element_at(key, value, pos, block, *leaf_node);
      leaf_node->num_shifts_ += gap_pos - pos;
    } else {
      uint64_t start_offset = itemsBase + static_cast<uint64_t>(gap_pos + 1) * ItemOnDiskSize;
      long read_size = (pos - gap_pos-1) * ItemOnDiskSize;
      std::vector<ItemOnDisk> items(static_cast<size_t>(pos - gap_pos - 1));
      dataFile_.read((char*)items.data(), start_offset, read_size);
      dataFile_.write((char*)items.data(), start_offset - ItemOnDiskSize, read_size);
      insert_element_at(key, value, pos-1, block, *leaf_node);
      leaf_node->num_shifts_ += pos - gap_pos - 1;
    }
  }

  int get_next_filled_position(uint64_t block, int pos, bool exclusive, const DataHeaderOnDisk &leaf_node) {
    if (exclusive) {
      pos++;
      if (pos == leaf_node.data_capacity) {
        return leaf_node.data_capacity;
      }
    }

    int curBitmapIdx = pos >> 6;
    uint64_t curBitmapData;
    uint64_t _start_offset_ = block + DataHeaderOnDiskSize + static_cast<uint64_t>(curBitmapIdx) * sizeof(uint64_t);
    dataFile_.read((char*)&curBitmapData, _start_offset_, sizeof(uint64_t));
    int bit_pos = pos - (curBitmapIdx << 6);
    curBitmapData &= ~((1ULL << (bit_pos)) - 1);
    while (curBitmapData == 0) {
      curBitmapIdx++;
      if (curBitmapIdx >= leaf_node.bitmap_size) {
        return leaf_node.data_capacity;
      }
      _start_offset_ = block + DataHeaderOnDiskSize + static_cast<uint64_t>(curBitmapIdx) * sizeof(uint64_t);
      dataFile_.read((char*)&curBitmapData, _start_offset_, sizeof(uint64_t));
    }
    uint64_t bit = extract_rightmost_one(curBitmapData);
    return get_offset(curBitmapIdx, bit);
  }

  // expand_root_hybrid/insert_disk_hybrid (LEAF_DISK-only) deleted -- dead code under ALL_DISK.
  void insert_disk_all(T key, P value, long long* search_time, long long *insert_time,
                       long long *smo_time, long long *maintain_time, int *smo_count) {
#if Profiling
    auto smo_start = std::chrono::high_resolution_clock::now();
#endif
    if (key > istats_.key_domain_max_) {
        istats_.max_key_in_right = std::max(istats_.max_key_in_right, key);
      istats_.num_keys_above_key_domain++;
      if (should_expand_right_disk()) {
#if _Debug
          printf("###expand_root_disk-right\n");
#endif
        expand_root_disk(key, false);

#if Profiling
          SMO_COUNT += 1;
#endif
      }
    }else if (key < istats_.key_domain_min_) {
      istats_.num_keys_below_key_domain++;
        istats_.min_key_in_left = std::min(istats_.min_key_in_left, key);
      if (should_expand_left()) {
#if _Debug
          printf("###expand_root_disk-left\n");
#endif
        expand_root_disk(key, true);  // expand to the left
#if Profiling
          SMO_COUNT += 1;
#endif
      }
    }

#if Profiling
    auto smo_end = std::chrono::high_resolution_clock::now();
    auto smo_b = std::chrono::duration_cast<std::chrono::nanoseconds>(
              smo_end - smo_start)
              .count();
    *smo_time += smo_b;

    auto search_start = std::chrono::high_resolution_clock::now();
#endif

    DataHeaderOnDisk LEAF_NODE;
    int count = 0;
    uint64_t p_addr;
    std::vector<TraversalPathDisk> traversal_path;
    std::vector<TraversalNode> traversal_path2;
    PhyscialAddr leaf_addr = get_leaf_addr(key, &LEAF_NODE, &count, &p_addr, &traversal_path);

#if Profiling
    auto search_end = std::chrono::high_resolution_clock::now();
    auto search_b = std::chrono::duration_cast<std::chrono::nanoseconds>(
              search_end - search_start)
              .count();
    *search_time += search_b;
#endif

    std::pair<int, int> ret = insert_into_leaf_node(key, value, &LEAF_NODE, &leaf_addr, p_addr, traversal_path,
                                                    traversal_path2);

#if Profiling
    *insert_time += INSERT_TIME_IN_LEAF_NODE;
    *search_time += SEARCH_TIME_IN_LEAF_NODE;
    *smo_time += SMO_TIME_IN_LEAF_NODE;
    *maintain_time += MAINTAIN_TIME_IN_LEAF_NODE;
#endif

    int fail = ret.first;
    if (fail == -1) {
      printf("repeated!!\n");
      return;
    }

    bool is_first = true;
    while (fail) {
#if Profiling
        search_start = std::chrono::high_resolution_clock::now();
#endif
        if (!is_first) {
            leaf_addr = get_leaf_addr(key, &LEAF_NODE, &count, &p_addr, &traversal_path);
        } else {
            is_first = false;
        }
      TraversalPathDisk parent = traversal_path.back();
      if (parent.child_offset == -1) { // supperroot
        printf("child_offset is -1\n");
      }
      // int pred_pos = parent.header.slope
      double pred_pos_d = parent.header.slope * static_cast<double>(key) +  parent.header.intercept;
      int pred_pos_i = round_to_bucket(pred_pos_d);
      pred_pos_i = std::min<int>(std::max<int>(pred_pos_i, 0),  parent.header.children_number - 1);

#if Profiling
      search_end = std::chrono::high_resolution_clock::now();
      search_b = std::chrono::duration_cast<std::chrono::nanoseconds>(
                search_end - search_start)
                .count();
      *search_time += search_b;
#endif

      std::vector<fanout_tree::FTNode> used_fanout_tree_nodes;


      // Hai LAN this can be optimized to reduce one read...
#if Profiling
      SMO_COUNT += 1;
      smo_start = std::chrono::high_resolution_clock::now();
#endif

      DataHeaderOnDisk dh;
      dataFile_.read((char*)&dh, leaf_addr.block, DataHeaderOnDiskSize);
      // Both branches below replace this leaf; it is released at the end of the iteration.
      const uint64_t replaced_leaf_block = leaf_addr.block;
      uint64_t _start_offset_ = leaf_addr.block + DataHeaderOnDiskSize;
      uint64_t *bitmaps_ = new uint64_t [dh.bitmap_size];
      dataFile_.read((char*)bitmaps_, _start_offset_, dh.bitmap_size * sizeof(uint64_t));
      _start_offset_ += static_cast<uint64_t>(dh.bitmap_size) * sizeof(uint64_t);
      ItemOnDisk *items2 = new ItemOnDisk[dh.data_capacity];
      dataFile_.read((char*)items2, _start_offset_, dh.data_capacity*ItemOnDiskSize);
      auto node = new (data_node_allocator().allocate(1)) data_node_type(dh.level, derived_params_.max_data_node_slots, key_less_, allocator_);
      dh.duplication_factor_ = leaf_addr.duplication_factor_;
      init_from_disk(node, dh, bitmaps_, items2);
      delete []items2;
      delete []bitmaps_;

      int fanout_tree_depth = 1;
      // Never let the expand-in-place shortcut below run for a node that's already past the
      // same num_keys > max_slots_*kMinDensity_Disk cap insert_into_leaf_node's own resize-guard
      // enforces (this is the same check, reusing node->num_keys_ from init_from_disk above).
      // `fail` alone isn't a reliable proxy for this: fail==1 (significant_cost_deviation) also
      // reaches here, and find_best_fanout_existing_node()'s fanout_tree_depth==0 answer is a
      // pure cost-model heuristic with no idea about the disk allocator's per-node size limit --
      // it can say "expand in place is fine" for a node that's already oversized. Skipping the
      // call entirely (rather than calling it and overriding the result afterward) avoids ending
      // up with a stale/undersized `used_fanout_tree_nodes` for the forced-split fallback below.
      bool expand_would_exceed_cap = node->num_keys_ >
          static_cast<int>(derived_params_.max_data_node_slots * kMinDensity_Disk);
      bool may_expand_in_place = fail < 2 && !expand_would_exceed_cap;
      if (may_expand_in_place && experimental_params_.splitting_policy_method == 0) {
          // always split in 2. No extra work required here
      }
      else if (may_expand_in_place && experimental_params_.splitting_policy_method == 1) {
          fanout_tree_depth = find_best_fanout_existing_node(nullptr, parent.header, parent.addr, leaf_addr,
                                                            pred_pos_i, stats_.num_keys, used_fanout_tree_nodes, 2, node);
      }
      else if (may_expand_in_place && experimental_params_.splitting_policy_method == 2) {
          fanout_tree_depth = find_best_fanout_existing_node(nullptr, parent.header, parent.addr, leaf_addr,
                                                            pred_pos_i, stats_.num_keys, used_fanout_tree_nodes, derived_params_.max_fanout, node);
      }
      // else (fail >= 2, or expand_would_exceed_cap, any method): always split in 2 --
      // fanout_tree_depth stays 1.
      int best_fanout = 1 << fanout_tree_depth;
      if (fanout_tree_depth == 0) {
          // expand existing data node and retrain model
#if _Debug
          printf("###insert_into_leaf_node-datanode resize fanout 0\n");
#endif
          node->resize(data_node_type::kMinDensity_, true,
                       node->is_append_mostly_right(),
                       node->is_append_mostly_left());
          fanout_tree::FTNode& tree_node = used_fanout_tree_nodes[0];
          node->cost_ = tree_node.cost;
          node->expected_avg_exp_search_iterations_ =
              tree_node.expected_avg_search_iterations;
          node->expected_avg_shifts_ = tree_node.expected_avg_shifts;
          node->reset_stats();
          stats_.num_expand_and_retrains++;
          PhyscialAddr l_addr;
          metanode_data_node.last_data_node_block = dh.pre_leaf_block;
          metanode_data_node.last_data_node_offset = dh.pre_leaf_offset;
          DataHeaderOnDisk r =  write_data_node(node, &l_addr, false, node->first_key(), node->last_key(), dh.next_leaf_block, dh.next_leaf_offset);
          if (node->duplication_factor_ > 0) {
              TraversalPathDisk parent = traversal_path.back();
              int repeats = 1 << node->duplication_factor_;
              int start_bucketID = parent.child_offset - (parent.child_offset % repeats);
              int end_bucketID = start_bucketID + repeats;
              int item_size = end_bucketID - start_bucketID;
              PhyscialAddr *items = new PhyscialAddr[item_size];
              for (int i = 0; i < item_size; i++) {
                  items[i] = l_addr;
              }
              writeChildren(parent.addr.block, start_bucketID, item_size, items);
              delete []items;
          }
          else modelFile_.write((char*)&l_addr, p_addr, PhyscialAddrSize);

#if Profiling
          smo_end = std::chrono::high_resolution_clock::now();
          smo_b = std::chrono::duration_cast<std::chrono::nanoseconds>(
                  smo_end - smo_start)
                  .count();
          *smo_time += smo_b;
#endif
          memcpy(&LEAF_NODE, &r, DataHeaderOnDiskSize);
          std::vector<TraversalNode> traversal_path2;

          std::pair<int, int> ret = insert_into_leaf_node(key, value, &LEAF_NODE, &l_addr, p_addr, traversal_path,
                                                          traversal_path2);

#if Profiling
        *insert_time += INSERT_TIME_IN_LEAF_NODE;
        *search_time += SEARCH_TIME_IN_LEAF_NODE;
        *smo_time += SEARCH_TIME_IN_LEAF_NODE;
        *maintain_time += MAINTAIN_TIME_IN_LEAF_NODE;
#endif
          fail = ret.first;

          if (fail == -1) {
            printf("repeated!!\n");
            return;
          }
      }
      else {
          /// build the parent in main memory data structure/////
          PhyscialAddr *items = new PhyscialAddr[parent.header.children_number];
          readChildren(parent.addr.block, 0, parent.header.children_number, items);
          auto model_node = new (model_node_allocator().allocate(1))
          model_node_type(parent.header.level, allocator_);
          parent.header.duplication_factor_ = parent.addr.duplication_factor_;
          init_model_node_from_disk(model_node, parent.header, items);

          bool reuse_model = (fail == 3);
          // either split sideways or downwards
          bool should_split_downwards =
              (model_node->num_children_ * best_fanout /
                       (1 << node->duplication_factor_) >
                   derived_params_.max_fanout ||
              //FIXME: check superroot....
               model_node->level_ == -1);
          int empty_size = 0;
          if (should_split_downwards) {
#if _Debug
              printf("###split_down\n");
#endif
            model_node = split_downwards_disk(model_node, pred_pos_i, fanout_tree_depth,
                                     used_fanout_tree_nodes, node, dh, &parent.addr, reuse_model, &empty_size);
          } else {
#if _Debug
              printf("###split_sideway\n");
#endif
            split_sideways_disk(model_node, pred_pos_i, fanout_tree_depth, dh,
                           used_fanout_tree_nodes, reuse_model, node, parent.addr_in_p.block, &parent.addr, &empty_size, traversal_path);
          }

#if Profiling
          smo_end = std::chrono::high_resolution_clock::now(); // align with if branch
          smo_b = std::chrono::duration_cast<std::chrono::nanoseconds>(
                  smo_end - smo_start)
                  .count();
          *smo_time += smo_b;

          search_start = std::chrono::high_resolution_clock::now();
#endif
          int pos = 0;
          PhyscialAddr leaf_addr = model_node->get_child_node(key, &pos);
          p_addr = childSlotAddr(parent.addr.block, pos);
          // The leaf's parent and bucket may have changed in the split.
          traversal_path.back().addr = parent.addr;
          traversal_path.back().child_offset = pos;
          dataFile_.read((char*)&LEAF_NODE, leaf_addr.block, DataHeaderOnDiskSize);
          // the traversal_path here is tale while we do not need it.
          std::vector<TraversalNode> traversal_path2;

#if Profiling
          search_end = std::chrono::high_resolution_clock::now();
          search_b = std::chrono::duration_cast<std::chrono::nanoseconds>(
                  search_end - search_start)
                  .count();
          *search_time += search_b;
#endif
          std::pair<int, int> ret = insert_into_leaf_node(key, value, &LEAF_NODE, &leaf_addr, p_addr, traversal_path,
                                                          traversal_path2);

#if Profiling
          *insert_time += INSERT_TIME_IN_LEAF_NODE;
          *search_time += SEARCH_TIME_IN_LEAF_NODE;
          *smo_time += SEARCH_TIME_IN_LEAF_NODE;
          *maintain_time += MAINTAIN_TIME_IN_LEAF_NODE;
#endif
          fail = ret.first;
          delete []items;
          if (fail == -1) {
            printf("repeated!!\n");
            return;
          }
          delete []model_node->childrenAddrs;
          delete_node(model_node);
      }
      freeDataNode(replaced_leaf_block, dh.bitmap_size, dh.data_capacity);
      delete_node(node);
    } // end if (fail)
    std::vector<TraversalPathDisk>().swap(traversal_path);
    stats_.num_inserts++;
    stats_.num_keys++;
  }

  // With the bad implementation before, we implement fanout function here, we'd better set the Node as template
  int find_best_fanout_existing_node(const AlexModelNode<T, P> *parent, ModelHeaderOnDisk header, PhyscialAddr parent_addr,
                                     PhyscialAddr child_addr, int pos, int total_keys,
                                    std::vector<fanout_tree::FTNode> &used_fanout_tree_nodes, int max_fanout, data_node_type *node) {
    // int start_offset = addr.block * BlockSize + addr.offset + ModelHeaderOnDiskSize
    //                   + header.empty_byte_count + pos * PhyscialAddrSize;

    int num_keys = node->num_keys_;
    int repeats = 1 << node->duplication_factor_;
    int best_level = 0;
    double best_cost = std::numeric_limits<double>::max();
    std::vector<double> fanout_costs;
    std::vector<std::vector<fanout_tree::FTNode>> fanout_tree;

    // int repeats = 1 << dh.duplication_factor_;

    int start_pos = pos - (pos % repeats);
    int end_pos = start_pos + repeats;

    double left_boundary_value = (start_pos - (hybrid_mode == ALL_DISK ? header.intercept: parent->model_.b_))
            / (hybrid_mode == ALL_DISK ? header.slope : parent->model_.a_);
    double right_boundary_value = (end_pos - (hybrid_mode == ALL_DISK ? header.intercept: parent->model_.b_))
            / (hybrid_mode == ALL_DISK ? header.slope : parent->model_.a_);
    LinearModel<T> base_model;
    base_model.a_ = 1.0 / (right_boundary_value - left_boundary_value);
    base_model.b_ = -1.0 * base_model.a_ * left_boundary_value;

    for (int fanout = 1, fanout_tree_level = 0; fanout <= max_fanout;
          fanout *= 2, fanout_tree_level++) {
      std::vector<fanout_tree::FTNode> new_level;
      double cost = 0.0;
      double a = base_model.a_ * fanout;
      double b = base_model.b_ * fanout;
      int left_boundary = 0;
      int right_boundary = 0;
      for (int i = 0; i < fanout; i++) {
        left_boundary = right_boundary;
        right_boundary = i == fanout - 1 ? node->data_capacity_
                                        : node->lower_bound(((i + 1) - b) / a);
        if (left_boundary == right_boundary) {
          new_level.push_back({fanout_tree_level, i, 0, left_boundary,
                              right_boundary, false, 0, 0, 0, 0, 0});
          continue;
        }
        int num_actual_keys = 0;
        LinearModel<T> model;
        typename AlexDataNode<T, P>::const_iterator_type it(node, left_boundary);
        LinearModelBuilder<T> builder(&model);
        for (int j = 0; it.cur_idx_ < right_boundary && !it.is_end(); it++, j++) {
          builder.add(it.key(), j);
          num_actual_keys++;
        }
        builder.build();

        double empirical_insert_frac = node->frac_inserts();
        DataNodeStats stats;
        double node_cost =
            AlexDataNode<T, P>::compute_expected_cost_from_existing(
                node, left_boundary, right_boundary,
                AlexDataNode<T, P>::kInitDensity_, empirical_insert_frac, &model,
                &stats);

        cost += node_cost * num_actual_keys / num_keys;

        new_level.push_back({fanout_tree_level, i, node_cost, left_boundary,
                            right_boundary, false, stats.num_search_iterations,
                            stats.num_shifts, model.a_, model.b_,
                            num_actual_keys});
      }
      // model weight reflects that it has global effect, not local effect
      double traversal_cost =
          kNodeLookupsWeight +
          (kModelSizeWeight * fanout *
          (sizeof(AlexDataNode<T, P>) + sizeof(void*)) * total_keys / num_keys);
      cost += traversal_cost;
      fanout_costs.push_back(cost);
      // stop after expanding fanout increases cost twice in a row
      if (fanout_costs.size() >= 3 &&
          fanout_costs[fanout_costs.size() - 1] >
              fanout_costs[fanout_costs.size() - 2] &&
          fanout_costs[fanout_costs.size() - 2] >
              fanout_costs[fanout_costs.size() - 3]) {
      break;
      }
      if (cost < best_cost) {
        best_cost = cost;
        best_level = fanout_tree_level;
      }
      fanout_tree.push_back(new_level);
    }
    for (fanout_tree::FTNode& tree_node : fanout_tree[best_level]) {
      tree_node.use = true;
    }
    fanout_tree::merge_nodes_upwards<T, P>(best_level, best_cost, num_keys, total_keys,
                            fanout_tree);
    fanout_tree::collect_used_nodes(fanout_tree, best_level, used_fanout_tree_nodes);
    return best_level;
    // return 1;
  }


  // Disk-native insert -- replaces the reference's own in-memory-mode insert(T,P) (dead code
  // once this repo only ever drives the ALL_DISK entry points; deleted rather than left
  // alongside since it shared this exact name/signature and could not otherwise be reused for
  // it). Thin wrapper around insert_disk_all.
  bool insert(const T &key, const P &value) {
    long long search_time = 0, insert_time = 0, smo_time = 0, maintain_time = 0;
    int smo_count = 0;
    insert_disk_all(key, value, &search_time, &insert_time, &smo_time, &maintain_time, &smo_count);
    return true;
  }

 private:
  // Our criteria for when to expand the root, thereby expanding the key domain.
  // We want to strike a balance between expanding too aggressively and too
  // slowly.
  // Specifically, the number of inserted keys falling to the right of the key
  // domain must have one of two properties: (1) above some maximum threshold,
  // or
  // (2) above some minimum threshold and the number is much more than we would
  // expect from randomness alone.
  bool should_expand_right() const {
    return (!root_node_->is_leaf_ &&
            ((istats_.num_keys_above_key_domain >= kMinOutOfDomainKeys &&
              istats_.num_keys_above_key_domain >=
                  kOutOfDomainToleranceFactor *
                      (stats_.num_keys /
                           istats_.num_keys_at_last_right_domain_resize -
                       1)) ||
             istats_.num_keys_above_key_domain >= kMaxOutOfDomainKeys));
  }

  // Similar to should_expand_right, but for insertions to the left of the key
  // domain.
  bool should_expand_left() const {
    return (!root_node_->is_leaf_ &&
            ((istats_.num_keys_below_key_domain >= kMinOutOfDomainKeys &&
              istats_.num_keys_below_key_domain >=
                  kOutOfDomainToleranceFactor *
                      (stats_.num_keys /
                           istats_.num_keys_at_last_left_domain_resize -
                       1)) ||
             istats_.num_keys_below_key_domain >= kMaxOutOfDomainKeys));
  }

  int best_split_propagation(std::vector<TraversalPathDisk>& traversal_path, DataHeaderOnDisk leaf_node) {
    // if (root_node_->is_leaf_) {
    //   return superroot_->level_;
    // }
    std::vector<SplitDecisionCosts> traversal_costs;
    for (int i = 0; i < traversal_path.size(); i++) {
      double stop_cost;
      uint8_t next_duplication_factor_ = i == traversal_path.size() - 1 ? leaf_node.duplication_factor_ : traversal_path.at(i+1).duplication_factor_;
      int num_children = i == 0 ? 0 : traversal_path.at(i).children_number;
      if (next_duplication_factor_ > 0) {
        stop_cost = 0;
      } else {
        stop_cost = num_children > derived_params_.max_fanout ? std::numeric_limits<double>::max() : num_children * SplitDecisionCosts::base_cost;
      }
      traversal_costs.push_back({stop_cost, num_children <= 2 ? 0 : num_children / 2 + SplitDecisionCosts::base_cost});
    }
    double cumulative_cost = 0;
    double best_cost = std::numeric_limits<double>::max();
    int best_path_level = traversal_path.at(1).header.level - 1;
    for (int i = traversal_costs.size() - 1; i >= 0; i--) {
      SplitDecisionCosts& c = traversal_costs[i];
      if (c.stop_cost != std::numeric_limits<double>::max() &&
          cumulative_cost + c.stop_cost < best_cost) {
        best_cost = cumulative_cost + c.stop_cost;
        best_path_level = traversal_path[i].node->level_;
      }
      cumulative_cost += c.split_cost;
    }
    return best_path_level;
  }

  // When splitting upwards, find best internal node to propagate upwards to.
  // Returns the level of that node. Returns superroot's level if splitting
  // sideways not possible.
  int best_split_propagation(const std::vector<TraversalNode>& traversal_path,
                             bool verbose = false) const {
    if (root_node_->is_leaf_) {
      return superroot_->level_;
    }

    // Find costs on the path down to data node
    std::vector<SplitDecisionCosts> traversal_costs;
    for (const TraversalNode& tn : traversal_path) {
      double stop_cost;
      AlexNode<T, P>* next = tn.node->children_[tn.bucketID];
      if (next->duplication_factor_ > 0) {
        stop_cost = 0;
      } else {
        stop_cost =
            tn.node->num_children_ >= derived_params_.max_fanout
                ? std::numeric_limits<double>::max()
                : tn.node->num_children_ + SplitDecisionCosts::base_cost;
      }
      traversal_costs.push_back(
          {stop_cost,
           tn.node->num_children_ <= 2
               ? 0
               : tn.node->num_children_ / 2 + SplitDecisionCosts::base_cost});
    }

    // Compute back upwards to find the optimal node to stop propagation.
    // Ignore the superroot (the first node in the traversal path).
    double cumulative_cost = 0;
    double best_cost = std::numeric_limits<double>::max();
    int best_path_level = superroot_->level_;
    for (int i = traversal_costs.size() - 1; i >= 0; i--) {
      SplitDecisionCosts& c = traversal_costs[i];
      if (c.stop_cost != std::numeric_limits<double>::max() &&
          cumulative_cost + c.stop_cost < best_cost) {
        best_cost = cumulative_cost + c.stop_cost;
        best_path_level = traversal_path[i].node->level_;
      }
      cumulative_cost += c.split_cost;
    }

    if (verbose) {
      std::cout << "[Best split propagation] best level: " << best_path_level
                << ", parent level: " << traversal_path.back().node->level_
                << ", best cost: " << best_cost
                << ", traversal path (level/addr/n_children): ";
      for (const TraversalNode& tn : traversal_path) {
        std::cout << tn.node->level_ << "/" << tn.node << "/"
                  << tn.node->num_children_ << " ";
      }
      std::cout << std::endl;
    }
    return best_path_level;
  }

  // Expand the key value space that is covered by the index.
  // Expands the root node (which is a model node).
  // If the root node is at the max node size, then we split the root and create
  // a new root node.
  void expand_root(T key, bool expand_left) {
    auto root = static_cast<model_node_type*>(root_node_);

    // Find the new bounds of the key domain.
    // Need to be careful to avoid overflows in the key type.
    T domain_size = istats_.key_domain_max_ - istats_.key_domain_min_;
    int expansion_factor;
    T new_domain_min = istats_.key_domain_min_;
    T new_domain_max = istats_.key_domain_max_;
    data_node_type* outermost_node;
    if (expand_left) {
      auto key_difference = static_cast<double>(istats_.key_domain_min_ -
                                                std::min(key, get_min_key()));
      expansion_factor = pow_2_round_up(static_cast<int>(
          std::ceil((key_difference + domain_size) / domain_size)));
      // Check for overflow. To avoid overflow on signed types while doing
      // this check, we do comparisons using half of the relevant quantities.
      T half_expandable_domain =
          istats_.key_domain_max_ / 2 - std::numeric_limits<T>::lowest() / 2;
      T half_expanded_domain_size = expansion_factor / 2 * domain_size;
      if (half_expandable_domain < half_expanded_domain_size) {
        new_domain_min = std::numeric_limits<T>::lowest();
      } else {
        new_domain_min = istats_.key_domain_max_;
        new_domain_min -= half_expanded_domain_size;
        new_domain_min -= half_expanded_domain_size;
      }
      istats_.num_keys_at_last_left_domain_resize = stats_.num_keys;
      istats_.num_keys_below_key_domain = 0;
      outermost_node = first_data_node();
    } else {
      auto key_difference = static_cast<double>(std::max(key, get_max_key()) -
                                                istats_.key_domain_max_);
      expansion_factor = pow_2_round_up(static_cast<int>(
          std::ceil((key_difference + domain_size) / domain_size)));
      // Check for overflow. To avoid overflow on signed types while doing
      // this check, we do comparisons using half of the relevant quantities.
      T half_expandable_domain =
          std::numeric_limits<T>::max() / 2 - istats_.key_domain_min_ / 2;
      T half_expanded_domain_size = expansion_factor / 2 * domain_size;
      if (half_expandable_domain < half_expanded_domain_size) {
        new_domain_max = std::numeric_limits<T>::max();
      } else {
        new_domain_max = istats_.key_domain_min_;
        new_domain_max += half_expanded_domain_size;
        new_domain_max += half_expanded_domain_size;
      }
      istats_.num_keys_at_last_right_domain_resize = stats_.num_keys;
      istats_.num_keys_above_key_domain = 0;
      outermost_node = last_data_node();
    }
    assert(expansion_factor > 1);

    // Modify the root node appropriately
    int new_nodes_start;  // index of first pointer to a new node
    int new_nodes_end;    // exclusive
    if (static_cast<size_t>(root->num_children_) * expansion_factor <=
        static_cast<size_t>(derived_params_.max_fanout)) {
      // Expand root node
      stats_.num_model_node_expansions++;
      stats_.num_model_node_expansion_pointers += root->num_children_;

      int new_num_children = root->num_children_ * expansion_factor;
      auto new_children = new (pointer_allocator().allocate(new_num_children))
          AlexNode<T, P>*[new_num_children];
      int copy_start;
      if (expand_left) {
        copy_start = new_num_children - root->num_children_;
        new_nodes_start = 0;
        new_nodes_end = copy_start;
        root->model_.b_ += new_num_children - root->num_children_;
      } else {
        copy_start = 0;
        new_nodes_start = root->num_children_;
        new_nodes_end = new_num_children;
      }
      for (int i = 0; i < root->num_children_; i++) {
        new_children[copy_start + i] = root->children_[i];
      }
      pointer_allocator().deallocate(root->children_, root->num_children_);
      root->children_ = new_children;
      root->num_children_ = new_num_children;
    } else {
      // Create new root node
      auto new_root = new (model_node_allocator().allocate(1))
          model_node_type(static_cast<short>(root->level_ - 1), allocator_);
      new_root->model_.a_ = root->model_.a_ / root->num_children_;
      new_root->model_.b_ = root->model_.b_ / root->num_children_;
      if (expand_left) {
        new_root->model_.b_ += expansion_factor - 1;
      }
      new_root->num_children_ = expansion_factor;
      new_root->children_ = new (pointer_allocator().allocate(expansion_factor))
          AlexNode<T, P>*[expansion_factor];
      if (expand_left) {
        new_root->children_[expansion_factor - 1] = root;
        new_nodes_start = 0;
      } else {
        new_root->children_[0] = root;
        new_nodes_start = 1;
      }
      new_nodes_end = new_nodes_start + expansion_factor - 1;
      root_node_ = new_root;
      update_superroot_pointer();
      root = new_root;
    }
    // Determine if new nodes represent a range outside the key type's domain.
    // This happens when we're preventing overflows.
    int in_bounds_new_nodes_start = new_nodes_start;
    int in_bounds_new_nodes_end = new_nodes_end;
    if (expand_left) {
      in_bounds_new_nodes_start =
          std::max(new_nodes_start, root->model_.predict(new_domain_min));
    } else {
      in_bounds_new_nodes_end =
          std::min(new_nodes_end, root->model_.predict(new_domain_max) + 1);
    }

    // Fill newly created child pointers of the root node with new data nodes.
    // To minimize empty new data nodes, we create a new data node per n child
    // pointers, where n is the number of pointers to existing nodes.
    // Requires reassigning some keys from the outermost pre-existing data node
    // to the new data nodes.
    int n = root->num_children_ - (new_nodes_end - new_nodes_start);
    assert(root->num_children_ % n == 0);
    auto new_node_duplication_factor =
        static_cast<uint8_t>(log_2_round_down(n));

    if (expand_left) {
      T left_boundary_value = istats_.key_domain_min_;
      int left_boundary = outermost_node->lower_bound(left_boundary_value);
      data_node_type* next = outermost_node;
      for (int i = new_nodes_end; i > new_nodes_start; i -= n) {
        if (i <= in_bounds_new_nodes_start) {
          // Do not initialize nodes that fall outside the key type's domain
          break;
        }
        int right_boundary = left_boundary;
        if (i - n <= in_bounds_new_nodes_start) {
          left_boundary = 0;
        } else {
          left_boundary_value -= domain_size;
          left_boundary = outermost_node->lower_bound(left_boundary_value);
        }
        data_node_type* new_node = bulk_load_leaf_node_from_existing(
            outermost_node, left_boundary, right_boundary, true);
        new_node->level_ = static_cast<short>(root->level_ + 1);
        new_node->duplication_factor_ = new_node_duplication_factor;
        if (next) {
          next->prev_leaf_ = new_node;
        }
        new_node->next_leaf_ = next;
        next = new_node;
        for (int j = i - 1; j >= i - n; j--) {
          root->children_[j] = new_node;
        }
      }
    }
    else {
      T right_boundary_value = istats_.key_domain_max_;
      int right_boundary = outermost_node->lower_bound(right_boundary_value);
      data_node_type* prev = nullptr;
      for (int i = new_nodes_start; i < new_nodes_end; i += n) {
        if (i >= in_bounds_new_nodes_end) {
          // Do not initialize nodes that fall outside the key type's domain
          break;
        }
        int left_boundary = right_boundary;
        if (i + n >= in_bounds_new_nodes_end) {
          right_boundary = outermost_node->data_capacity_;
        } else {
          right_boundary_value += domain_size;
          right_boundary = outermost_node->lower_bound(right_boundary_value);
        }
        data_node_type* new_node = bulk_load_leaf_node_from_existing(
            outermost_node, left_boundary, right_boundary, true);
        new_node->level_ = static_cast<short>(root->level_ + 1);
        new_node->duplication_factor_ = new_node_duplication_factor;
        if (prev) {
          prev->next_leaf_ = new_node;
        }
        new_node->prev_leaf_ = prev;
        prev = new_node;
        for (int j = i; j < i + n; j++) {
          root->children_[j] = new_node;
        }
      }
    }

    // Connect leaf nodes and remove reassigned keys from outermost pre-existing
    // node.
    if (expand_left) {
      outermost_node->erase_range(new_domain_min, istats_.key_domain_min_);
      auto last_new_leaf =
          static_cast<data_node_type*>(root->children_[new_nodes_end - 1]);
      outermost_node->prev_leaf_ = last_new_leaf;
      last_new_leaf->next_leaf_ = outermost_node;
    }
    else {
      outermost_node->erase_range(istats_.key_domain_max_, new_domain_max,
                                  true);
      auto first_new_leaf =
          static_cast<data_node_type*>(root->children_[new_nodes_start]);
      outermost_node->next_leaf_ = first_new_leaf;
      first_new_leaf->prev_leaf_ = outermost_node;
    }

    istats_.key_domain_min_ = new_domain_min;
    istats_.key_domain_max_ = new_domain_max;
  }

  model_node_type* split_downwards_disk(model_node_type* parent, int bucketID, int fanout_tree_depth,
                      std::vector<fanout_tree::FTNode>& used_fanout_tree_nodes,
                      data_node_type *leaf, DataHeaderOnDisk dh, PhyscialAddr *parent_addr,
                      bool reuse_model, int *empty_size) {
    stats_.num_downward_splits++;
    stats_.num_downward_split_keys += leaf->num_keys_;
    int fanout = 1 << fanout_tree_depth;
    auto new_node = new (model_node_allocator().allocate(1))
        model_node_type(leaf->level_, allocator_);
    new_node->duplication_factor_ = leaf->duplication_factor_;
    new_node->num_children_ = fanout;
    if (hybrid_mode == LEAF_DISK)
        new_node->children_ =
            new (pointer_allocator().allocate(fanout)) AlexNode<T, P>*[fanout];
    new_node->childrenAddrs = new PhyscialAddr[fanout];
    // See the identical comment on the bulk-load-path allocation of this same array shape above.
    std::fill_n(new_node->childrenAddrs, fanout, PhyscialAddr{0, kNoAddr, 0, 0});
    new_node->is_leaf = new int[fanout];
    int repeats = 1 << leaf->duplication_factor_;
    int start_bucketID =
        bucketID - (bucketID % repeats);  // first bucket with same child
    int end_bucketID =
        start_bucketID + repeats;  // first bucket with different child
    double left_boundary_value =
        (start_bucketID - parent->model_.b_) / parent->model_.a_;
    double right_boundary_value =
        (end_bucketID - parent->model_.b_) / parent->model_.a_;
    new_node->model_.a_ =
        1.0 / (right_boundary_value - left_boundary_value) * fanout;
    new_node->model_.b_ = -new_node->model_.a_ * left_boundary_value;

    if (used_fanout_tree_nodes.empty()) {
      assert(fanout_tree_depth == 1);
      create_two_new_data_nodes(leaf, new_node, dh, fanout_tree_depth, reuse_model);
    } else {
      create_new_data_nodes(leaf, new_node, dh, fanout_tree_depth,
                            used_fanout_tree_nodes);
    }
    stats_.num_data_nodes--;
    stats_.num_model_nodes++;



    if (hybrid_mode == ALL_DISK) {
        // write new node on disk
        PhyscialAddr n_addr;
        ModelHeaderOnDisk _mhd = write_model_node(new_node, &n_addr);
        *empty_size = _mhd.empty_byte_count;
        for (int i = start_bucketID; i < end_bucketID; i++) {
            parent->childrenAddrs[i] = n_addr;
        }
        //update its parent in place
        write_model_node(parent, parent_addr, true);
        parent_addr->block = n_addr.block;
        parent_addr->offset = n_addr.offset;
    } else {
        for (int i = start_bucketID; i < end_bucketID; i++) {
            parent->children_[i] = new_node;
            parent->is_leaf[i] = 0;
        }
    }
    return new_node;

  }

  // Splits downwards in the manner determined by the fanout tree and updates
  // the pointers of the parent.
  // If no fanout tree is provided, then splits downward in two. Returns the
  // newly created model node.
  model_node_type* split_downwards(
      model_node_type* parent, int bucketID, int fanout_tree_depth,
      std::vector<fanout_tree::FTNode>& used_fanout_tree_nodes,
      bool reuse_model) {
    auto leaf = static_cast<data_node_type*>(parent->children_[bucketID]);
    stats_.num_downward_splits++;
    stats_.num_downward_split_keys += leaf->num_keys_;

    // Create the new model node that will replace the current data node
    int fanout = 1 << fanout_tree_depth;
    auto new_node = new (model_node_allocator().allocate(1))
        model_node_type(leaf->level_, allocator_);
    new_node->duplication_factor_ = leaf->duplication_factor_;
    new_node->num_children_ = fanout;
    new_node->children_ =
        new (pointer_allocator().allocate(fanout)) AlexNode<T, P>*[fanout];

    int repeats = 1 << leaf->duplication_factor_;
    int start_bucketID =
        bucketID - (bucketID % repeats);  // first bucket with same child
    int end_bucketID =
        start_bucketID + repeats;  // first bucket with different child
    double left_boundary_value =
        (start_bucketID - parent->model_.b_) / parent->model_.a_;
    double right_boundary_value =
        (end_bucketID - parent->model_.b_) / parent->model_.a_;
    new_node->model_.a_ =
        1.0 / (right_boundary_value - left_boundary_value) * fanout;
    new_node->model_.b_ = -new_node->model_.a_ * left_boundary_value;

    // Create new data nodes
    if (used_fanout_tree_nodes.empty()) {
      assert(fanout_tree_depth == 1);
      // just for patameter
      DataHeaderOnDisk old_header;
      create_two_new_data_nodes(leaf, new_node, old_header, fanout_tree_depth, reuse_model);
    } else {
      DataHeaderOnDisk old_header;
      create_new_data_nodes(leaf, new_node, old_header, fanout_tree_depth,
                            used_fanout_tree_nodes);
    }

    delete_node(leaf);
    stats_.num_data_nodes--;
    stats_.num_model_nodes++;
    for (int i = start_bucketID; i < end_bucketID; i++) {
      parent->children_[i] = new_node;
    }
    if (parent == superroot_) {
      root_node_ = new_node;
      update_superroot_pointer();
    }

    return new_node;
  }

    void split_sideways_hybrid_disk(model_node_type* parent, int bucketID,
                             int fanout_tree_depth, DataHeaderOnDisk old_header,
                             std::vector<fanout_tree::FTNode>& used_fanout_tree_nodes,
                             bool reuse_model, data_node_type *leaf) {
        stats_.num_sideways_splits++;
        stats_.num_sideways_split_keys += leaf->num_keys_;
        int fanout = 1 << fanout_tree_depth;
        int repeats = 1 << leaf->duplication_factor_;
        bool has_expand = false;
        if (fanout > repeats) {
            // Expand the pointer array in the parent model node if there are not
            // enough redundant pointers
            stats_.num_model_node_expansions++;
            stats_.num_model_node_expansion_pointers += parent->num_children_;
            int expansion_factor =
                    parent->expand(fanout_tree_depth - leaf->duplication_factor_, 1);
            repeats *= expansion_factor;
            bucketID *= expansion_factor;
            has_expand = true;
        }
        int start_bucketID =
                bucketID - (bucketID % repeats);  // first bucket with same child

        if (used_fanout_tree_nodes.empty()) {
            assert(fanout_tree_depth == 1);
#if _Debug
            printf("create_two\n");
#endif
            create_two_new_data_nodes(
                    leaf, parent, old_header,
                    std::max(fanout_tree_depth,
                             static_cast<int>(leaf->duplication_factor_)),
                    reuse_model, start_bucketID);
        } else {
            // Extra duplication factor is required when there are more redundant
            // pointers than necessary
#if _Debug
            printf("create_new\n");
#endif
            int extra_duplication_factor =
                    std::max(0, leaf->duplication_factor_ - fanout_tree_depth);
            create_new_data_nodes(leaf, parent, old_header, fanout_tree_depth,
                                  used_fanout_tree_nodes, start_bucketID,
                                  extra_duplication_factor);
        }
        // re-write parent
        // delete_node(leaf);
        stats_.num_data_nodes--;
    }

  // `pp_block`/`pp_offset` collapsed into one `pp_addr` -- the flat offset, in the
  // grandparent's own allocation, of the parent's own child-pointer slot (matches
  // TraversalPathDisk.addr_in_p.block, see get_leaf_addr). Sentinel fixed: the reference's own
  // `pp_block == 0` "no grandparent, parent is root" check relied on block 0 being permanently
  // reserved for its on-disk MetaNode -- under the new model block 0 is an ordinary valid
  // address, so this must be `pp_addr == kNoAddr` instead (matching get_leaf_addr, which sets
  // addr_in_p to kNoAddr for the root's own traversal_path entry).
  void split_sideways_disk(model_node_type* parent, int bucketID,
                      int fanout_tree_depth, DataHeaderOnDisk old_header,
                      std::vector<fanout_tree::FTNode>& used_fanout_tree_nodes,
                      bool reuse_model, data_node_type *leaf, uint64_t pp_addr,
                      PhyscialAddr *parent_addr, int *empty_size, std::vector<TraversalPathDisk> traversal_path) {
    stats_.num_sideways_splits++;
    stats_.num_sideways_split_keys += leaf->num_keys_;
    int fanout = 1 << fanout_tree_depth;
    int repeats = 1 << leaf->duplication_factor_;
    bool has_expand = false;
    const uint64_t replaced_parent_block = parent_addr->block;
    const int replaced_parent_children = parent->num_children_;
    if (fanout > repeats) {
      // Expand the pointer array in the parent model node if there are not
      // enough redundant pointers
      stats_.num_model_node_expansions++;
      stats_.num_model_node_expansion_pointers += parent->num_children_;
      int expansion_factor =
          parent->expand_disk(fanout_tree_depth - leaf->duplication_factor_);
      repeats *= expansion_factor;
      bucketID *= expansion_factor;
      has_expand = true;
    }
    int start_bucketID =
        bucketID - (bucketID % repeats);  // first bucket with same child

    if (used_fanout_tree_nodes.empty()) {
      assert(fanout_tree_depth == 1);
      #if _Debug
      printf("create_two\n");
      #endif
      create_two_new_data_nodes(
          leaf, parent, old_header,
          std::max(fanout_tree_depth,
                   static_cast<int>(leaf->duplication_factor_)),
          reuse_model, start_bucketID);
    } else {
      // Extra duplication factor is required when there are more redundant
      // pointers than necessary
      #if _Debug
      printf("create_new\n");
      #endif
      int extra_duplication_factor =
          std::max(0, leaf->duplication_factor_ - fanout_tree_depth);
      create_new_data_nodes(leaf, parent, old_header, fanout_tree_depth,
                            used_fanout_tree_nodes, start_bucketID,
                            extra_duplication_factor);
    }
    // re-write parent
    if (has_expand) {
      // PhyscialAddr n_addr;
      ModelHeaderOnDisk _mhd = write_model_node(parent, parent_addr);
      *empty_size = 0;
      if (pp_addr == kNoAddr) {
        metanode.root_block_id = parent_addr->block;
        metanode.root_offset = parent_addr->offset;
        metanode.is_leaf = parent_addr->flag;
        metanode.dup_root = parent_addr->duplication_factor_;
      }
      else
      {
          if (parent_addr->duplication_factor_ == 0)
            modelFile_.write((char*)parent_addr, pp_addr, PhyscialAddrSize);
          else {
              int _size = traversal_path.size();
              assert(_size > 2);
              TraversalPathDisk pparent = traversal_path.at(_size - 2);
              int repeats = 1 << parent_addr->duplication_factor_;
              int start_bucketID = pparent.child_offset - (pparent.child_offset % repeats);
              int end_bucketID = start_bucketID + repeats;
              PhyscialAddr *items = new PhyscialAddr[pparent.header.children_number];
              readChildren(pparent.addr.block, 0, pparent.header.children_number, items);
              auto model_node = new (model_node_allocator().allocate(1))
                      model_node_type(pparent.header.level, allocator_);
              pparent.header.duplication_factor_ = pparent.addr.duplication_factor_;
              init_model_node_from_disk(model_node, pparent.header, items);
              for (int i = start_bucketID; i < end_bucketID; i++) {
                  model_node->childrenAddrs[i] = *parent_addr;
              }
              write_model_node(model_node, &(pparent.addr), true);
              delete []items;
              delete []model_node->childrenAddrs;
              delete_node(model_node);
          }
      }
      freeModelNode(replaced_parent_block, replaced_parent_children);
    } else {
      ModelHeaderOnDisk _mhd = write_model_node(parent, parent_addr, true);
      *empty_size = _mhd.empty_byte_count;
    }
    // delete_node(leaf);
    stats_.num_data_nodes--;
  }
  // Splits data node sideways in the manner determined by the fanout tree.
  // If no fanout tree is provided, then splits sideways in two.
  void split_sideways(model_node_type* parent, int bucketID,
                      int fanout_tree_depth,
                      std::vector<fanout_tree::FTNode>& used_fanout_tree_nodes,
                      bool reuse_model) {
    auto leaf = static_cast<data_node_type*>(parent->children_[bucketID]);
    stats_.num_sideways_splits++;
    stats_.num_sideways_split_keys += leaf->num_keys_;

    int fanout = 1 << fanout_tree_depth;
    int repeats = 1 << leaf->duplication_factor_;
    if (fanout > repeats) {
      // Expand the pointer array in the parent model node if there are not
      // enough redundant pointers
      stats_.num_model_node_expansions++;
      stats_.num_model_node_expansion_pointers += parent->num_children_;
      int expansion_factor =
          parent->expand(fanout_tree_depth - leaf->duplication_factor_, 0);
      repeats *= expansion_factor;
      bucketID *= expansion_factor;
    }
    int start_bucketID =
        bucketID - (bucketID % repeats);  // first bucket with same child

    if (used_fanout_tree_nodes.empty()) {
      assert(fanout_tree_depth == 1);
      DataHeaderOnDisk old_header;
      #if _Debug
        printf("create_two\n");
        #endif
      create_two_new_data_nodes(
          leaf, parent, old_header,
          std::max(fanout_tree_depth,
                   static_cast<int>(leaf->duplication_factor_)),
          reuse_model, start_bucketID);
    } else {
      // Extra duplication factor is required when there are more redundant
      // pointers than necessary
      DataHeaderOnDisk old_header;
      #if _Debug
        printf("create_new\n");
        #endif
      int extra_duplication_factor =
          std::max(0, leaf->duplication_factor_ - fanout_tree_depth);
      create_new_data_nodes(leaf, parent, old_header, fanout_tree_depth,
                            used_fanout_tree_nodes, start_bucketID,
                            extra_duplication_factor);
    }

    delete_node(leaf);
    stats_.num_data_nodes--;
  }

  // Create two new data nodes by equally dividing the key space of the old data
  // node, insert the new
  // nodes as children of the parent model node starting from a given position,
  // and link the new data nodes together.
  // duplication_factor denotes how many child pointer slots were assigned to
  // the old data node.
  void create_two_new_data_nodes(data_node_type* old_node,
                                 model_node_type* parent, DataHeaderOnDisk old_header,
                                 int duplication_factor, bool reuse_model,
                                 int start_bucketID = 0) {
    assert(duplication_factor >= 1);
    int num_buckets = 1 << duplication_factor;
    int end_bucketID = start_bucketID + num_buckets;
    int mid_bucketID = start_bucketID + num_buckets / 2;

    bool append_mostly_right = old_node->is_append_mostly_right();
    int appending_right_bucketID = std::min<int>(
        std::max<int>(parent->model_.predict(old_node->max_key_), 0),
        parent->num_children_ - 1);
    bool append_mostly_left = old_node->is_append_mostly_left();
    int appending_left_bucketID = std::min<int>(
        std::max<int>(parent->model_.predict(old_node->min_key_), 0),
        parent->num_children_ - 1);

    int right_boundary = old_node->lower_bound(
        (mid_bucketID - parent->model_.b_) / parent->model_.a_);
    // Account for off-by-one errors due to floating-point precision issues.
    while (right_boundary < old_node->data_capacity_ &&
           old_node->get_key(right_boundary) != data_node_type::kEndSentinel_ &&
           parent->model_.predict(old_node->get_key(right_boundary)) <
               mid_bucketID) {
      right_boundary = std::min(
          old_node->get_next_filled_position(right_boundary, false) + 1,
          old_node->data_capacity_);
    }
    data_node_type* left_leaf = bulk_load_leaf_node_from_existing(
        old_node, 0, right_boundary, true, nullptr, reuse_model,
        append_mostly_right && start_bucketID <= appending_right_bucketID &&
            appending_right_bucketID < mid_bucketID,
        append_mostly_left && start_bucketID <= appending_left_bucketID &&
            appending_left_bucketID < mid_bucketID);
    data_node_type* right_leaf = bulk_load_leaf_node_from_existing(
        old_node, right_boundary, old_node->data_capacity_, true, nullptr,
        reuse_model,
        append_mostly_right && mid_bucketID <= appending_right_bucketID &&
            appending_right_bucketID < end_bucketID,
        append_mostly_left && mid_bucketID <= appending_left_bucketID &&
            appending_left_bucketID < end_bucketID);
    left_leaf->level_ = static_cast<short>(parent->level_ + 1);
    right_leaf->level_ = static_cast<short>(parent->level_ + 1);
    left_leaf->duplication_factor_ =
        static_cast<uint8_t>(duplication_factor - 1);
    right_leaf->duplication_factor_ =
        static_cast<uint8_t>(duplication_factor - 1);

    #if DiskSetting
    PhyscialAddr l_addr;
    metanode_data_node.last_data_node_block = old_header.pre_leaf_block;
    metanode_data_node.last_data_node_offset = old_header.pre_leaf_offset;
    // Fixed a real bug here: the reference passed literal 0,0 to mean "no next leaf yet" under
    // its own `next_leaf_block > 0` convention (see write_data_node's own header comment) -- now
    // that block 0 is an ordinary valid address, that must be kNoAddr instead, or this
    // corrupts whatever real node happens to already live at address 0 (found via a std::map
    // ground-truth stress test: silently misrouted lookups for the tree's actual leftmost key).
    write_data_node(left_leaf, &l_addr, false, left_leaf->first_key(), left_leaf->last_key(), kNoAddr, 0);
    PhyscialAddr r_addr;
    metanode_data_node.last_data_node_block = l_addr.block;
    metanode_data_node.last_data_node_offset = l_addr.offset;
    write_data_node(right_leaf, &r_addr, false, right_leaf->first_key(), right_leaf->last_key(), old_header.next_leaf_block, old_header.next_leaf_offset);
    #endif

    for (int i = start_bucketID; i < mid_bucketID; i++) {
      #if DiskSetting
        parent->childrenAddrs[i] = l_addr;
        if (hybrid_mode) parent->is_leaf[i] = 1;
      #else
      parent->children_[i] = left_leaf;
      #endif
    }
    for (int i = mid_bucketID; i < end_bucketID; i++) {
      #if DiskSetting
        parent->childrenAddrs[i] = r_addr;
        if (hybrid_mode) parent->is_leaf[i] = 1;
      #else
      parent->children_[i] = right_leaf;
      #endif
    }
    #if !DiskSetting
    link_data_nodes(old_node, left_leaf, right_leaf);
    #else
      delete_node(left_leaf);
      delete_node(right_leaf);
    #endif
  }

  // Create new data nodes from the keys in the old data node according to the
  // fanout tree, insert the new
  // nodes as children of the parent model node starting from a given position,
  // and link the new data nodes together.
  // Helper for splitting when using a fanout tree.
  void create_new_data_nodes(
      const data_node_type* old_node, model_node_type* parent, DataHeaderOnDisk old_header,
      int fanout_tree_depth,
      std::vector<fanout_tree::FTNode>& used_fanout_tree_nodes,
      int start_bucketID = 0, int extra_duplication_factor = 0) {
    bool append_mostly_right = old_node->is_append_mostly_right();
    int appending_right_bucketID = std::min<int>(
        std::max<int>(parent->model_.predict(old_node->max_key_), 0),
        parent->num_children_ - 1);
    bool append_mostly_left = old_node->is_append_mostly_left();
    int appending_left_bucketID = std::min<int>(
        std::max<int>(parent->model_.predict(old_node->min_key_), 0),
        parent->num_children_ - 1);

    // Create the new data nodes
    int cur = start_bucketID;  // first bucket with same child
    int left_boundary = 0;
    int right_boundary = 0;
    // Keys may be re-assigned to an adjacent fanout tree node due to off-by-one
    // errors
    #if DiskSetting
    metanode_data_node.last_data_node_block = old_header.pre_leaf_block;
    metanode_data_node.last_data_node_offset = old_header.pre_leaf_offset;
    #else
     data_node_type* prev_leaf =
        old_node->prev_leaf_;  // used for linking the new data nodes
    #endif
    int num_reassigned_keys = 0;
    int I = 0;
    for (fanout_tree::FTNode& tree_node : used_fanout_tree_nodes) {
      left_boundary = right_boundary;
      auto duplication_factor = static_cast<uint8_t>(
          fanout_tree_depth - tree_node.level + extra_duplication_factor);
      int child_node_repeats = 1 << duplication_factor;
      bool keep_left = append_mostly_right && cur <= appending_right_bucketID &&
                       appending_right_bucketID < cur + child_node_repeats;
      bool keep_right = append_mostly_left && cur <= appending_left_bucketID &&
                        appending_left_bucketID < cur + child_node_repeats;
      right_boundary = tree_node.right_boundary;
      // Account for off-by-one errors due to floating-point precision issues.
      tree_node.num_keys -= num_reassigned_keys;
      num_reassigned_keys = 0;
      while (right_boundary < old_node->data_capacity_ &&
             old_node->get_key(right_boundary) !=
                 data_node_type::kEndSentinel_ &&
             parent->model_.predict(old_node->get_key(right_boundary)) <
                 cur + child_node_repeats) {
        num_reassigned_keys++;
        right_boundary = std::min(
            old_node->get_next_filled_position(right_boundary, false) + 1,
            old_node->data_capacity_);
      }
      tree_node.num_keys += num_reassigned_keys;
      data_node_type* child_node = bulk_load_leaf_node_from_existing(
          old_node, left_boundary, right_boundary, false, &tree_node, false,
          keep_left, keep_right);
      child_node->level_ = static_cast<short>(parent->level_ + 1);
      child_node->cost_ = tree_node.cost;
      child_node->duplication_factor_ = duplication_factor;
      child_node->expected_avg_exp_search_iterations_ =
          tree_node.expected_avg_search_iterations;
      child_node->expected_avg_shifts_ = tree_node.expected_avg_shifts;
      #if DiskSetting
      PhyscialAddr c_addr;
      // Same fix as create_two_new_data_nodes: the reference's literal 0 (relying on the old
      // `next_leaf_block > 0` convention) must be kNoAddr now that block 0 is an ordinary valid
      // address -- see this function's own comment above.
      uint64_t next_block = kNoAddr;
      int next_offset = 0;
      if (I == used_fanout_tree_nodes.size() - 1) {
        next_block = old_header.next_leaf_block;
        next_offset = old_header.next_leaf_offset;
      }

//        DataHeaderOnDisk r =  write_data_node(node, &l_addr, false, node->first_key(), node->last_key(), dh.next_leaf_block, dh.next_leaf_offset);
      write_data_node(child_node, &c_addr, false, child_node->first_key(), child_node->last_key(), next_block, next_offset);
//      metanode_data_node.last_data_node_block = c_addr.block;
//      metanode_data_node.last_data_node_offset = c_addr.offset;
      #else
      child_node->prev_leaf_ = prev_leaf;
      if (prev_leaf != nullptr) {
        prev_leaf->next_leaf_ = child_node;
      }
      #endif
      for (int i = cur; i < cur + child_node_repeats; i++) {
        #if DiskSetting
        parent->childrenAddrs[i] = c_addr;
          if (hybrid_mode) parent->is_leaf[i] = 1;
        #else
        parent->children_[i] = child_node;
        #endif
      }
      cur += child_node_repeats;
      #if DiskSetting
      metanode_data_node.last_data_node_block = c_addr.block;
      metanode_data_node.last_data_node_offset = c_addr.offset;
      delete_node(child_node);
      #else
      prev_leaf = child_node;
      #endif
      I += 1;
    }
    #if !DiskSetting
    prev_leaf->next_leaf_ = old_node->next_leaf_;
    if (old_node->next_leaf_ != nullptr) {
      old_node->next_leaf_->prev_leaf_ = prev_leaf;
    }
    #endif
  }

  data_node_type* split_upwards(
      T key, int stop_propagation_level,
      const std::vector<TraversalNode>& traversal_path, bool reuse_model,
      model_node_type** new_parent, bool verbose = false) {
    assert(stop_propagation_level >= root_node_->level_);
    std::vector<AlexNode<T, P>*> to_delete;  // nodes that need to be deleted

    // Split the data node into two new data nodes
    const TraversalNode& parent_path_node = traversal_path.back();
    model_node_type* parent = parent_path_node.node;
    auto leaf = static_cast<data_node_type*>(
        parent->children_[parent_path_node.bucketID]);
    int leaf_repeats = 1 << (leaf->duplication_factor_);
    int leaf_start_bucketID =
        parent_path_node.bucketID - (parent_path_node.bucketID % leaf_repeats);
    double leaf_mid_bucketID = leaf_start_bucketID + leaf_repeats / 2.0;
    int leaf_end_bucketID =
        leaf_start_bucketID + leaf_repeats;  // first bucket with next child
    stats_.num_sideways_splits++;
    stats_.num_sideways_split_keys += leaf->num_keys_;

    // Determine if either of the two new data nodes will need to adapt to
    // append-mostly behavior
    bool append_mostly_right = leaf->is_append_mostly_right();
    bool left_half_appending_right = false, right_half_appending_right = false;
    if (append_mostly_right) {
      double appending_right_bucketID =
          parent->model_.predict_double(leaf->max_key_);
      if (appending_right_bucketID >= leaf_start_bucketID &&
          appending_right_bucketID < leaf_mid_bucketID) {
        left_half_appending_right = true;
      } else if (appending_right_bucketID >= leaf_mid_bucketID &&
                 appending_right_bucketID < leaf_end_bucketID) {
        right_half_appending_right = true;
      }
    }
    bool append_mostly_left = leaf->is_append_mostly_left();
    bool left_half_appending_left = false, right_half_appending_left = false;
    if (append_mostly_left) {
      double appending_left_bucketID =
          parent->model_.predict_double(leaf->min_key_);
      if (appending_left_bucketID >= leaf_start_bucketID &&
          appending_left_bucketID < leaf_mid_bucketID) {
        left_half_appending_left = true;
      } else if (appending_left_bucketID >= leaf_mid_bucketID &&
                 appending_left_bucketID < leaf_end_bucketID) {
        right_half_appending_left = true;
      }
    }

    int mid_boundary = leaf->lower_bound(
        (leaf_mid_bucketID - parent->model_.b_) / parent->model_.a_);
    data_node_type* left_leaf = bulk_load_leaf_node_from_existing(
        leaf, 0, mid_boundary, true, nullptr, reuse_model,
        append_mostly_right && left_half_appending_right,
        append_mostly_left && left_half_appending_left);
    data_node_type* right_leaf = bulk_load_leaf_node_from_existing(
        leaf, mid_boundary, leaf->data_capacity_, true, nullptr, reuse_model,
        append_mostly_right && right_half_appending_right,
        append_mostly_left && right_half_appending_left);
    // This is the expected duplication factor; it will be correct once we
    // split/expand the parent
    left_leaf->duplication_factor_ = leaf->duplication_factor_;
    right_leaf->duplication_factor_ = leaf->duplication_factor_;
    left_leaf->level_ = leaf->level_;
    right_leaf->level_ = leaf->level_;
    link_data_nodes(leaf, left_leaf, right_leaf);
    to_delete.push_back(leaf);
    stats_.num_data_nodes--;

    if (verbose) {
      std::cout << "[Splitting upwards data node] level " << leaf->level_
                << ", node addr: " << leaf
                << ", node repeats in parent: " << leaf_repeats
                << ", node indexes in parent: [" << leaf_start_bucketID << ", "
                << leaf_end_bucketID << ")"
                << ", left leaf indexes: [0, " << mid_boundary << ")"
                << ", right leaf indexes: [" << mid_boundary << ", "
                << leaf->data_capacity_ << ")"
                << ", new nodes addr: " << left_leaf << "," << right_leaf
                << std::endl;
    }

    // The new data node that the key falls into is the one we return
    data_node_type* new_data_node;
    if (parent->model_.predict_double(key) < leaf_mid_bucketID) {
      new_data_node = left_leaf;
    } else {
      new_data_node = right_leaf;
    }

    // Split all internal nodes from the parent up to the highest node along the
    // traversal path.
    // As this happens, the entries of the traversal path will go stale, which
    // is fine because we no longer use them.
    // Splitting an internal node involves dividing the child pointers into two
    // halves, and doubling the relevant half.
    AlexNode<T, P>* prev_left_split = left_leaf;
    AlexNode<T, P>* prev_right_split = right_leaf;
    int path_idx = static_cast<int>(traversal_path.size()) - 1;
    while (traversal_path[path_idx].node->level_ > stop_propagation_level) {
      // Decide which half to double
      const TraversalNode& path_node = traversal_path[path_idx];
      model_node_type* cur_node = path_node.node;
      stats_.num_model_node_splits++;
      stats_.num_model_node_split_pointers += cur_node->num_children_;
      bool double_left_half = path_node.bucketID < cur_node->num_children_ / 2;
      model_node_type* left_split = nullptr;
      model_node_type* right_split = nullptr;

      // If one of the resulting halves will only have one child pointer, we
      // should "pull up" that child
      bool pull_up_left_child = false, pull_up_right_child = false;
      AlexNode<T, P>* left_half_first_child = cur_node->children_[0];
      AlexNode<T, P>* right_half_first_child =
          cur_node->children_[cur_node->num_children_ / 2];
      if (double_left_half &&
          (1 << right_half_first_child->duplication_factor_) ==
              cur_node->num_children_ / 2) {
        // pull up right child if all children in the right half are the same
        pull_up_right_child = true;
        left_split = new (model_node_allocator().allocate(1))
            model_node_type(cur_node->level_, allocator_);
      } else if (!double_left_half &&
                 (1 << left_half_first_child->duplication_factor_) ==
                     cur_node->num_children_ / 2) {
        // pull up left child if all children in the left half are the same
        pull_up_left_child = true;
        right_split = new (model_node_allocator().allocate(1))
            model_node_type(cur_node->level_, allocator_);
      } else {
        left_split = new (model_node_allocator().allocate(1))
            model_node_type(cur_node->level_, allocator_);
        right_split = new (model_node_allocator().allocate(1))
            model_node_type(cur_node->level_, allocator_);
      }

      // Do the split
      AlexNode<T, P>* next_left_split = nullptr;
      AlexNode<T, P>* next_right_split = nullptr;
      if (double_left_half) {
        // double left half
        assert(left_split != nullptr);
        if (path_idx == static_cast<int>(traversal_path.size()) - 1) {
          *new_parent = left_split;
        }
        left_split->num_children_ = cur_node->num_children_;
        left_split->children_ =
            new (pointer_allocator().allocate(left_split->num_children_))
                AlexNode<T, P>*[left_split->num_children_];
        left_split->model_.a_ = cur_node->model_.a_ * 2;
        left_split->model_.b_ = cur_node->model_.b_ * 2;
        int cur = 0;
        while (cur < cur_node->num_children_ / 2) {
          AlexNode<T, P>* cur_child = cur_node->children_[cur];
          int cur_child_repeats = 1 << cur_child->duplication_factor_;
          for (int i = 2 * cur; i < 2 * (cur + cur_child_repeats); i++) {
            left_split->children_[i] = cur_child;
          }
          cur_child->duplication_factor_++;
          cur += cur_child_repeats;
        }
        assert(cur == cur_node->num_children_ / 2);

        if (pull_up_right_child) {
          next_right_split = cur_node->children_[cur_node->num_children_ / 2];
          next_right_split->level_ = cur_node->level_;
        } else {
          right_split->num_children_ = cur_node->num_children_ / 2;
          right_split->children_ =
              new (pointer_allocator().allocate(right_split->num_children_))
                  AlexNode<T, P>*[right_split->num_children_];
          right_split->model_.a_ = cur_node->model_.a_;
          right_split->model_.b_ =
              cur_node->model_.b_ - cur_node->num_children_ / 2;
          int j = 0;
          for (int i = cur_node->num_children_ / 2; i < cur_node->num_children_;
               i++) {
            right_split->children_[j] = cur_node->children_[i];
            j++;
          }
          next_right_split = right_split;
        }

        int new_bucketID = path_node.bucketID * 2;
        int repeats = 1 << (prev_left_split->duplication_factor_ + 1);
        int start_bucketID =
            new_bucketID -
            (new_bucketID % repeats);  // first bucket with same child
        int mid_bucketID = start_bucketID + repeats / 2;
        int end_bucketID =
            start_bucketID + repeats;  // first bucket with next child
        for (int i = start_bucketID; i < mid_bucketID; i++) {
          left_split->children_[i] = prev_left_split;
        }
        for (int i = mid_bucketID; i < end_bucketID; i++) {
          left_split->children_[i] = prev_right_split;
        }
        next_left_split = left_split;
      } else {
        // double right half
        assert(right_split != nullptr);
        if (path_idx == static_cast<int>(traversal_path.size()) - 1) {
          *new_parent = right_split;
        }
        if (pull_up_left_child) {
          next_left_split = cur_node->children_[0];
          next_left_split->level_ = cur_node->level_;
        } else {
          left_split->num_children_ = cur_node->num_children_ / 2;
          left_split->children_ =
              new (pointer_allocator().allocate(left_split->num_children_))
                  AlexNode<T, P>*[left_split->num_children_];
          left_split->model_.a_ = cur_node->model_.a_;
          left_split->model_.b_ = cur_node->model_.b_;
          int j = 0;
          for (int i = 0; i < cur_node->num_children_ / 2; i++) {
            left_split->children_[j] = cur_node->children_[i];
            j++;
          }
          next_left_split = left_split;
        }

        right_split->num_children_ = cur_node->num_children_;
        right_split->children_ =
            new (pointer_allocator().allocate(right_split->num_children_))
                AlexNode<T, P>*[right_split->num_children_];
        right_split->model_.a_ = cur_node->model_.a_ * 2;
        right_split->model_.b_ =
            (cur_node->model_.b_ - cur_node->num_children_ / 2) * 2;
        int cur = cur_node->num_children_ / 2;
        while (cur < cur_node->num_children_) {
          AlexNode<T, P>* cur_child = cur_node->children_[cur];
          int cur_child_repeats = 1 << cur_child->duplication_factor_;
          int right_child_idx = cur - cur_node->num_children_ / 2;
          for (int i = 2 * right_child_idx;
               i < 2 * (right_child_idx + cur_child_repeats); i++) {
            right_split->children_[i] = cur_child;
          }
          cur_child->duplication_factor_++;
          cur += cur_child_repeats;
        }
        assert(cur == cur_node->num_children_);

        int new_bucketID =
            (path_node.bucketID - cur_node->num_children_ / 2) * 2;
        int repeats = 1 << (prev_left_split->duplication_factor_ + 1);
        int start_bucketID =
            new_bucketID -
            (new_bucketID % repeats);  // first bucket with same child
        int mid_bucketID = start_bucketID + repeats / 2;
        int end_bucketID =
            start_bucketID + repeats;  // first bucket with next child
        for (int i = start_bucketID; i < mid_bucketID; i++) {
          right_split->children_[i] = prev_left_split;
        }
        for (int i = mid_bucketID; i < end_bucketID; i++) {
          right_split->children_[i] = prev_right_split;
        }
        next_right_split = right_split;
      }
      assert(next_left_split != nullptr && next_right_split != nullptr);
      if (verbose) {
        std::cout << "[Splitting upwards through-node] level "
                  << cur_node->level_ << ", node addr: " << path_node.node
                  << ", node children: " << path_node.node->num_children_
                  << ", child index: " << path_node.bucketID
                  << ", child repeats in node: "
                  << (1 << prev_left_split->duplication_factor_)
                  << ", node repeats in parent: "
                  << (1 << path_node.node->duplication_factor_)
                  << ", new nodes addr: " << left_split << "," << right_split
                  << std::endl;
      }
      to_delete.push_back(cur_node);
      if (!pull_up_left_child && !pull_up_right_child) {
        stats_.num_model_nodes++;
      }
      // This is the expected duplication factor; it will be correct once we
      // split/expand the parent
      next_left_split->duplication_factor_ = cur_node->duplication_factor_;
      next_right_split->duplication_factor_ = cur_node->duplication_factor_;
      prev_left_split = next_left_split;
      prev_right_split = next_right_split;
      path_idx--;
    }

    // Insert into the top node
    const TraversalNode& top_path_node = traversal_path[path_idx];
    model_node_type* top_node = top_path_node.node;
    assert(top_node->level_ == stop_propagation_level);
    if (path_idx == static_cast<int>(traversal_path.size()) - 1) {
      *new_parent = top_node;
    }
    int top_bucketID = top_path_node.bucketID;
    int repeats =
        1 << prev_left_split->duplication_factor_;  // this was the duplication
                                                    // factor of the child that
                                                    // was deleted
    if (verbose) {
      std::cout << "[Splitting upwards top node] level "
                << stop_propagation_level << ", node addr: " << top_node
                << ", node children: " << top_node->num_children_
                << ", child index: " << top_bucketID
                << ", child repeats in node: " << repeats
                << ", node repeats in parent: "
                << (1 << top_node->duplication_factor_) << std::endl;
    }

    // Expand the top node if necessary
    if (repeats == 1) {
      stats_.num_model_node_expansions++;
      stats_.num_model_node_expansion_pointers += top_node->num_children_;
      top_node->expand(1, 0);  // double size of top node
      top_bucketID *= 2;
      repeats *= 2;
    } else {
      prev_left_split->duplication_factor_--;
      prev_right_split->duplication_factor_--;
    }

    int start_bucketID =
        top_bucketID -
        (top_bucketID % repeats);  // first bucket with same child
    int mid_bucketID = start_bucketID + repeats / 2;
    int end_bucketID =
        start_bucketID + repeats;  // first bucket with next child
    for (int i = start_bucketID; i < mid_bucketID; i++) {
      top_node->children_[i] = prev_left_split;
    }
    for (int i = mid_bucketID; i < end_bucketID; i++) {
      top_node->children_[i] = prev_right_split;
    }

    for (auto node : to_delete) {
      delete_node(node);
    }

    return new_data_node;
  }

  /*** Delete ***/

 public:
  // Erases the left-most key with the given key value
  int erase_one(const T& key) {
    data_node_type* leaf = get_leaf(key);
    int num_erased = leaf->erase_one(key);
    stats_.num_keys -= num_erased;
    if (leaf->num_keys_ == 0) {
      merge(leaf, key);
    }
    if (key > istats_.key_domain_max_) {
      istats_.num_keys_above_key_domain -= num_erased;
    } else if (key < istats_.key_domain_min_) {
      istats_.num_keys_below_key_domain -= num_erased;
    }
    return num_erased;
  }

  // Erases all keys with a certain key value
  int erase(const T& key) {
    data_node_type* leaf = get_leaf(key);
    int num_erased = leaf->erase(key);
    stats_.num_keys -= num_erased;
    if (leaf->num_keys_ == 0) {
      merge(leaf, key);
    }
    if (key > istats_.key_domain_max_) {
      istats_.num_keys_above_key_domain -= num_erased;
    } else if (key < istats_.key_domain_min_) {
      istats_.num_keys_below_key_domain -= num_erased;
    }
    return num_erased;
  }

  // Erases element pointed to by iterator
  void erase(Iterator it) {
    if (it.is_end()) {
      return;
    }
    T key = it.key();
    it.cur_leaf_->erase_one_at(it.cur_idx_);
    stats_.num_keys--;
    if (it.cur_leaf_->num_keys_ == 0) {
      merge(it.cur_leaf_, key);
    }
    if (key > istats_.key_domain_max_) {
      istats_.num_keys_above_key_domain--;
    } else if (key < istats_.key_domain_min_) {
      istats_.num_keys_below_key_domain--;
    }
  }

  // Removes all elements
  void clear() {
    for (NodeIterator node_it = NodeIterator(this); !node_it.is_end();
         node_it.next()) {
      delete_node(node_it.current());
    }
    auto empty_data_node = new (data_node_allocator().allocate(1))
        data_node_type(key_less_, allocator_);
    empty_data_node->bulk_load(nullptr, 0);
    root_node_ = empty_data_node;
    create_superroot();
    stats_.num_keys = 0;
  }

 private:
  // Try to merge empty leaf, which can be traversed to by looking up key
  // This may cause the parent node to merge up into its own parent
  void merge(data_node_type* leaf, T key) {
    // first save the complete path down to data node
    std::vector<TraversalNode> traversal_path;
    auto leaf_dup = get_leaf(key, &traversal_path);
    // We might need to correct the traversal path in edge cases
    if (leaf_dup != leaf) {
      if (leaf_dup->prev_leaf_ == leaf) {
        correct_traversal_path(leaf, traversal_path, true);
      } else if (leaf_dup->next_leaf_ == leaf) {
        correct_traversal_path(leaf, traversal_path, false);
      } else {
        assert(false);
        return;
      }
    }
    if (traversal_path.size() == 1) {
      return;
    }
    int path_pos = static_cast<int>(traversal_path.size()) - 1;
    TraversalNode tn = traversal_path[path_pos];
    model_node_type* parent = tn.node;
    int bucketID = tn.bucketID;
    int repeats = 1 << leaf->duplication_factor_;

    while (path_pos >= 0) {
      // repeatedly merge leaf with "sibling" leaf by redirecting pointers in
      // the parent
      while (leaf->num_keys_ == 0 && repeats < parent->num_children_) {
        int start_bucketID = bucketID - (bucketID % repeats);
        int end_bucketID = start_bucketID + repeats;
        // determine if the potential sibling leaf is adjacent to the right or
        // left
        bool adjacent_to_right =
            (bucketID % (repeats << 1) == bucketID % repeats);
        data_node_type* adjacent_leaf = nullptr;

        // check if adjacent node is a leaf
        if (adjacent_to_right && parent->children_[end_bucketID]->is_leaf_) {
          adjacent_leaf =
              static_cast<data_node_type*>(parent->children_[end_bucketID]);
        } else if (!adjacent_to_right &&
                   parent->children_[start_bucketID - 1]->is_leaf_) {
          adjacent_leaf = static_cast<data_node_type*>(
              parent->children_[start_bucketID - 1]);
        } else {
          break;  // unable to merge with sibling leaf
        }

        // check if adjacent node is a sibling
        if (leaf->duplication_factor_ != adjacent_leaf->duplication_factor_) {
          break;  // unable to merge with sibling leaf
        }

        // merge with adjacent leaf
        for (int i = start_bucketID; i < end_bucketID; i++) {
          parent->children_[i] = adjacent_leaf;
        }
        if (adjacent_to_right) {
          adjacent_leaf->prev_leaf_ = leaf->prev_leaf_;
          if (leaf->prev_leaf_) {
            leaf->prev_leaf_->next_leaf_ = adjacent_leaf;
          }
        } else {
          adjacent_leaf->next_leaf_ = leaf->next_leaf_;
          if (leaf->next_leaf_) {
            leaf->next_leaf_->prev_leaf_ = adjacent_leaf;
          }
        }
        adjacent_leaf->duplication_factor_++;
        delete_node(leaf);
        stats_.num_data_nodes--;
        leaf = adjacent_leaf;
        repeats = 1 << leaf->duplication_factor_;
      }

      // try to merge up by removing parent and replacing pointers to parent
      // with pointers to leaf in grandparent
      if (repeats == parent->num_children_) {
        leaf->duplication_factor_ = parent->duplication_factor_;
        repeats = 1 << leaf->duplication_factor_;
        bool is_root_node = (parent == root_node_);
        delete_node(parent);
        stats_.num_model_nodes--;

        if (is_root_node) {
          root_node_ = leaf;
          update_superroot_pointer();
          break;
        }

        path_pos--;
        tn = traversal_path[path_pos];
        parent = tn.node;
        bucketID = tn.bucketID;
        int start_bucketID = bucketID - (bucketID % repeats);
        int end_bucketID = start_bucketID + repeats;
        for (int i = start_bucketID; i < end_bucketID; i++) {
          parent->children_[i] = leaf;
        }
      } else {
        break;  // unable to merge up
      }
    }
  }

  /*** Stats ***/

 public:
  // Number of elements
  size_t size() const { return static_cast<size_t>(stats_.num_keys); }

  // True if there are no elements
  bool empty() const { return (size() == 0); }

  // This is just a function required by the STL standard. ALEX can hold more
  // items.
  size_t max_size() const { return size_t(-1); }

  // Size in bytes of all the keys, payloads, and bitmaps stored in this index
  long long data_size() const {
    long long size = 0;
    for (NodeIterator node_it = NodeIterator(this); !node_it.is_end();
         node_it.next()) {
      AlexNode<T, P>* cur = node_it.current();
      if (cur->is_leaf_) {
        size += static_cast<data_node_type*>(cur)->data_size();
      }
    }
    return size;
  }

  // Size in bytes of all the model nodes (including pointers) and metadata in
  // data nodes
  long long model_size() const {
    long long size = 0;
    for (NodeIterator node_it = NodeIterator(this); !node_it.is_end();
         node_it.next()) {
      size += node_it.current()->node_size();
    }
    return size;
  }

  // Total number of nodes in the RMI
  int num_nodes() const {
    return stats_.num_data_nodes + stats_.num_model_nodes;
  };

  // Number of data nodes in the RMI
  int num_leaves() const { return stats_.num_data_nodes; };

  // Return a const reference to the current statistics
  const struct Stats& get_stats() const { return stats_; }

  /*** Debugging ***/

 public:
  // If short_circuit is true, then we stop validating after detecting the first
  // invalid property
  bool validate_structure(bool validate_data_nodes = false,
                          bool short_circuit = false) const {
    bool is_valid = true;
    std::stack<AlexNode<T, P>*> node_stack;
    AlexNode<T, P>* cur;
    node_stack.push(root_node_);

    while (!node_stack.empty()) {
      cur = node_stack.top();
      node_stack.pop();

      if (!cur->is_leaf_) {
        auto node = static_cast<model_node_type*>(cur);
        if (!node->validate_structure(true)) {
          std::cout << "[Model node invalid structure]"
                    << " node addr: " << node
                    << ", node level: " << node->level_ << std::endl;
          if (short_circuit) {
            return false;
          } else {
            is_valid = false;
          }
        }

        node_stack.push(node->children_[node->num_children_ - 1]);
        for (int i = node->num_children_ - 2; i >= 0; i--) {
          if (node->children_[i] != node->children_[i + 1]) {
            node_stack.push(node->children_[i]);
          }
        }
      } else {
        if (validate_data_nodes) {
          auto node = static_cast<data_node_type*>(cur);
          if (!node->validate_structure(true)) {
            std::cout << "[Data node invalid structure]"
                      << " node addr: " << node
                      << ", node level: " << node->level_ << std::endl;
            if (short_circuit) {
              return false;
            } else {
              is_valid = false;
            }
          }
          if (node->num_keys_ > 0) {
            data_node_type* prev_nonempty_leaf = node->prev_leaf_;
            while (prev_nonempty_leaf != nullptr &&
                   prev_nonempty_leaf->num_keys_ == 0) {
              prev_nonempty_leaf = prev_nonempty_leaf->prev_leaf_;
            }
            if (prev_nonempty_leaf) {
              T last_in_prev_leaf = prev_nonempty_leaf->last_key();
              T first_in_cur_leaf = node->first_key();
              if (last_in_prev_leaf >= first_in_cur_leaf) {
                std::cout
                    << "[Data node keys not in sorted order with prev node]"
                    << " node addr: " << node
                    << ", node level: " << node->level_
                    << ", last in prev leaf: " << last_in_prev_leaf
                    << ", first in cur leaf: " << first_in_cur_leaf
                    << std::endl;
                if (short_circuit) {
                  return false;
                } else {
                  is_valid = false;
                }
              }
            }
            data_node_type* next_nonempty_leaf = node->next_leaf_;
            while (next_nonempty_leaf != nullptr &&
                   next_nonempty_leaf->num_keys_ == 0) {
              next_nonempty_leaf = next_nonempty_leaf->next_leaf_;
            }
            if (next_nonempty_leaf) {
              T first_in_next_leaf = next_nonempty_leaf->first_key();
              T last_in_cur_leaf = node->last_key();
              if (last_in_cur_leaf >= first_in_next_leaf) {
                std::cout
                    << "[Data node keys not in sorted order with next node]"
                    << " node addr: " << node
                    << ", node level: " << node->level_
                    << ", last in cur leaf: " << last_in_cur_leaf
                    << ", first in next leaf: " << first_in_next_leaf
                    << std::endl;
                if (short_circuit) {
                  return false;
                } else {
                  is_valid = false;
                }
              }
            }
          }
        }
      }
    }
    return is_valid;
  }

  /*** Iterators ***/

 public:
  class Iterator {
   public:
    data_node_type* cur_leaf_ = nullptr;  // current data node
    int cur_idx_ = 0;         // current position in key/data_slots of data node
    int cur_bitmap_idx_ = 0;  // current position in bitmap
    uint64_t cur_bitmap_data_ = 0;  // caches the relevant data in the current
                                    // bitmap position

    Iterator() {}

    Iterator(data_node_type* leaf, int idx) : cur_leaf_(leaf), cur_idx_(idx) {
      initialize();
    }

    Iterator(const Iterator& other)
        : cur_leaf_(other.cur_leaf_),
          cur_idx_(other.cur_idx_),
          cur_bitmap_idx_(other.cur_bitmap_idx_),
          cur_bitmap_data_(other.cur_bitmap_data_) {}

    Iterator(const ReverseIterator& other)
        : cur_leaf_(other.cur_leaf_), cur_idx_(other.cur_idx_) {
      initialize();
    }

    Iterator& operator=(const Iterator& other) {
      if (this != &other) {
        cur_idx_ = other.cur_idx_;
        cur_leaf_ = other.cur_leaf_;
        cur_bitmap_idx_ = other.cur_bitmap_idx_;
        cur_bitmap_data_ = other.cur_bitmap_data_;
      }
      return *this;
    }

    Iterator& operator++() {
      advance();
      return *this;
    }

    Iterator operator++(int) {
      Iterator tmp = *this;
      advance();
      return tmp;
    }

#if ALEX_DATA_NODE_SEP_ARRAYS
    // Does not return a reference because keys and payloads are stored
    // separately.
    // If possible, use key() and payload() instead.
    V operator*() const {
      return std::make_pair(cur_leaf_->key_slots_[cur_idx_],
                            cur_leaf_->payload_slots_[cur_idx_]);
    }
#else
    // If data node stores key-payload pairs contiguously, return reference to V
    V& operator*() const { return cur_leaf_->data_slots_[cur_idx_]; }
#endif

    const T& key() const { return cur_leaf_->get_key(cur_idx_); }

    P& payload() const { return cur_leaf_->get_payload(cur_idx_); }

    bool is_end() const { return cur_leaf_ == nullptr; }

    bool operator==(const Iterator& rhs) const {
      return cur_idx_ == rhs.cur_idx_ && cur_leaf_ == rhs.cur_leaf_;
    }

    bool operator!=(const Iterator& rhs) const { return !(*this == rhs); };

   private:
    void initialize() {
      if (!cur_leaf_) return;
      assert(cur_idx_ >= 0);
      if (cur_idx_ >= cur_leaf_->data_capacity_) {
        cur_leaf_ = cur_leaf_->next_leaf_;
        cur_idx_ = 0;
        if (!cur_leaf_) return;
      }

      cur_bitmap_idx_ = cur_idx_ >> 6;
      cur_bitmap_data_ = cur_leaf_->bitmap_[cur_bitmap_idx_];

      // Zero out extra bits
      int bit_pos = cur_idx_ - (cur_bitmap_idx_ << 6);
      cur_bitmap_data_ &= ~((1ULL << bit_pos) - 1);

      (*this)++;
    }

    forceinline void advance() {
      while (cur_bitmap_data_ == 0) {
        cur_bitmap_idx_++;
        if (cur_bitmap_idx_ >= cur_leaf_->bitmap_size_) {
          cur_leaf_ = cur_leaf_->next_leaf_;
          cur_idx_ = 0;
          if (cur_leaf_ == nullptr) {
            return;
          }
          cur_bitmap_idx_ = 0;
        }
        cur_bitmap_data_ = cur_leaf_->bitmap_[cur_bitmap_idx_];
      }
      uint64_t bit = extract_rightmost_one(cur_bitmap_data_);
      cur_idx_ = get_offset(cur_bitmap_idx_, bit);
      cur_bitmap_data_ = remove_rightmost_one(cur_bitmap_data_);
    }
  };

  class ConstIterator {
   public:
    const data_node_type* cur_leaf_ = nullptr;  // current data node
    int cur_idx_ = 0;         // current position in key/data_slots of data node
    int cur_bitmap_idx_ = 0;  // current position in bitmap
    uint64_t cur_bitmap_data_ = 0;  // caches the relevant data in the current
                                    // bitmap position

    ConstIterator() {}

    ConstIterator(const data_node_type* leaf, int idx)
        : cur_leaf_(leaf), cur_idx_(idx) {
      initialize();
    }

    ConstIterator(const Iterator& other)
        : cur_leaf_(other.cur_leaf_),
          cur_idx_(other.cur_idx_),
          cur_bitmap_idx_(other.cur_bitmap_idx_),
          cur_bitmap_data_(other.cur_bitmap_data_) {}

    ConstIterator(const ConstIterator& other)
        : cur_leaf_(other.cur_leaf_),
          cur_idx_(other.cur_idx_),
          cur_bitmap_idx_(other.cur_bitmap_idx_),
          cur_bitmap_data_(other.cur_bitmap_data_) {}

    ConstIterator(const ReverseIterator& other)
        : cur_leaf_(other.cur_leaf_), cur_idx_(other.cur_idx_) {
      initialize();
    }

    ConstIterator(const ConstReverseIterator& other)
        : cur_leaf_(other.cur_leaf_), cur_idx_(other.cur_idx_) {
      initialize();
    }

    ConstIterator& operator=(const ConstIterator& other) {
      if (this != &other) {
        cur_idx_ = other.cur_idx_;
        cur_leaf_ = other.cur_leaf_;
        cur_bitmap_idx_ = other.cur_bitmap_idx_;
        cur_bitmap_data_ = other.cur_bitmap_data_;
      }
      return *this;
    }

    ConstIterator& operator++() {
      advance();
      return *this;
    }

    ConstIterator operator++(int) {
      ConstIterator tmp = *this;
      advance();
      return tmp;
    }

#if ALEX_DATA_NODE_SEP_ARRAYS
    // Does not return a reference because keys and payloads are stored
    // separately.
    // If possible, use key() and payload() instead.
    V operator*() const {
      return std::make_pair(cur_leaf_->key_slots_[cur_idx_],
                            cur_leaf_->payload_slots_[cur_idx_]);
    }
#else
    // If data node stores key-payload pairs contiguously, return reference to V
    const V& operator*() const { return cur_leaf_->data_slots_[cur_idx_]; }
#endif

    const T& key() const { return cur_leaf_->get_key(cur_idx_); }

    const P& payload() const { return cur_leaf_->get_payload(cur_idx_); }

    bool is_end() const { return cur_leaf_ == nullptr; }

    bool operator==(const ConstIterator& rhs) const {
      return cur_idx_ == rhs.cur_idx_ && cur_leaf_ == rhs.cur_leaf_;
    }

    bool operator!=(const ConstIterator& rhs) const { return !(*this == rhs); };

   private:
    void initialize() {
      if (!cur_leaf_) return;
      assert(cur_idx_ >= 0);
      if (cur_idx_ >= cur_leaf_->data_capacity_) {
        cur_leaf_ = cur_leaf_->next_leaf_;
        cur_idx_ = 0;
        if (!cur_leaf_) return;
      }

      cur_bitmap_idx_ = cur_idx_ >> 6;
      cur_bitmap_data_ = cur_leaf_->bitmap_[cur_bitmap_idx_];

      // Zero out extra bits
      int bit_pos = cur_idx_ - (cur_bitmap_idx_ << 6);
      cur_bitmap_data_ &= ~((1ULL << bit_pos) - 1);

      (*this)++;
    }

    forceinline void advance() {
      while (cur_bitmap_data_ == 0) {
        cur_bitmap_idx_++;
        if (cur_bitmap_idx_ >= cur_leaf_->bitmap_size_) {
          cur_leaf_ = cur_leaf_->next_leaf_;
          cur_idx_ = 0;
          if (cur_leaf_ == nullptr) {
            return;
          }
          cur_bitmap_idx_ = 0;
        }
        cur_bitmap_data_ = cur_leaf_->bitmap_[cur_bitmap_idx_];
      }
      uint64_t bit = extract_rightmost_one(cur_bitmap_data_);
      cur_idx_ = get_offset(cur_bitmap_idx_, bit);
      cur_bitmap_data_ = remove_rightmost_one(cur_bitmap_data_);
    }
  };

  class ReverseIterator {
   public:
    data_node_type* cur_leaf_ = nullptr;  // current data node
    int cur_idx_ = 0;         // current position in key/data_slots of data node
    int cur_bitmap_idx_ = 0;  // current position in bitmap
    uint64_t cur_bitmap_data_ = 0;  // caches the relevant data in the current
                                    // bitmap position

    ReverseIterator() {}

    ReverseIterator(data_node_type* leaf, int idx)
        : cur_leaf_(leaf), cur_idx_(idx) {
      initialize();
    }

    ReverseIterator(const ReverseIterator& other)
        : cur_leaf_(other.cur_leaf_),
          cur_idx_(other.cur_idx_),
          cur_bitmap_idx_(other.cur_bitmap_idx_),
          cur_bitmap_data_(other.cur_bitmap_data_) {}

    ReverseIterator(const Iterator& other)
        : cur_leaf_(other.cur_leaf_), cur_idx_(other.cur_idx_) {
      initialize();
    }

    ReverseIterator& operator=(const ReverseIterator& other) {
      if (this != &other) {
        cur_idx_ = other.cur_idx_;
        cur_leaf_ = other.cur_leaf_;
        cur_bitmap_idx_ = other.cur_bitmap_idx_;
        cur_bitmap_data_ = other.cur_bitmap_data_;
      }
      return *this;
    }

    ReverseIterator& operator++() {
      advance();
      return *this;
    }

    ReverseIterator operator++(int) {
      ReverseIterator tmp = *this;
      advance();
      return tmp;
    }

#if ALEX_DATA_NODE_SEP_ARRAYS
    // Does not return a reference because keys and payloads are stored
    // separately.
    // If possible, use key() and payload() instead.
    V operator*() const {
      return std::make_pair(cur_leaf_->key_slots_[cur_idx_],
                            cur_leaf_->payload_slots_[cur_idx_]);
    }
#else
    // If data node stores key-payload pairs contiguously, return reference to V
    V& operator*() const { return cur_leaf_->data_slots_[cur_idx_]; }
#endif

    const T& key() const { return cur_leaf_->get_key(cur_idx_); }

    P& payload() const { return cur_leaf_->get_payload(cur_idx_); }

    bool is_end() const { return cur_leaf_ == nullptr; }

    bool operator==(const ReverseIterator& rhs) const {
      return cur_idx_ == rhs.cur_idx_ && cur_leaf_ == rhs.cur_leaf_;
    }

    bool operator!=(const ReverseIterator& rhs) const {
      return !(*this == rhs);
    };

   private:
    void initialize() {
      if (!cur_leaf_) return;
      assert(cur_idx_ >= 0);
      if (cur_idx_ >= cur_leaf_->data_capacity_) {
        cur_leaf_ = cur_leaf_->next_leaf_;
        cur_idx_ = 0;
        if (!cur_leaf_) return;
      }

      cur_bitmap_idx_ = cur_idx_ >> 6;
      cur_bitmap_data_ = cur_leaf_->bitmap_[cur_bitmap_idx_];

      // Zero out extra bits
      int bit_pos = cur_idx_ - (cur_bitmap_idx_ << 6);
      cur_bitmap_data_ &= (1ULL << bit_pos) | ((1ULL << bit_pos) - 1);

      advance();
    }

    forceinline void advance() {
      while (cur_bitmap_data_ == 0) {
        cur_bitmap_idx_--;
        if (cur_bitmap_idx_ < 0) {
          cur_leaf_ = cur_leaf_->prev_leaf_;
          if (cur_leaf_ == nullptr) {
            cur_idx_ = 0;
            return;
          }
          cur_idx_ = cur_leaf_->data_capacity_ - 1;
          cur_bitmap_idx_ = cur_leaf_->bitmap_size_ - 1;
        }
        cur_bitmap_data_ = cur_leaf_->bitmap_[cur_bitmap_idx_];
      }
      assert(cpu_supports_bmi());
      #if M1_Chip
      int bit_pos = static_cast<int>(63 - _nlz(cur_bitmap_data_));
      #else
      int bit_pos = static_cast<int>(63 - _lzcnt_u64(cur_bitmap_data_));
      #endif
      cur_idx_ = (cur_bitmap_idx_ << 6) + bit_pos;
      cur_bitmap_data_ &= ~(1ULL << bit_pos);
    }
  };

  class ConstReverseIterator {
   public:
    const data_node_type* cur_leaf_ = nullptr;  // current data node
    int cur_idx_ = 0;         // current position in key/data_slots of data node
    int cur_bitmap_idx_ = 0;  // current position in bitmap
    uint64_t cur_bitmap_data_ = 0;  // caches the relevant data in the current
                                    // bitmap position

    ConstReverseIterator() {}

    ConstReverseIterator(const data_node_type* leaf, int idx)
        : cur_leaf_(leaf), cur_idx_(idx) {
      initialize();
    }

    ConstReverseIterator(const ConstReverseIterator& other)
        : cur_leaf_(other.cur_leaf_),
          cur_idx_(other.cur_idx_),
          cur_bitmap_idx_(other.cur_bitmap_idx_),
          cur_bitmap_data_(other.cur_bitmap_data_) {}

    ConstReverseIterator(const ReverseIterator& other)
        : cur_leaf_(other.cur_leaf_),
          cur_idx_(other.cur_idx_),
          cur_bitmap_idx_(other.cur_bitmap_idx_),
          cur_bitmap_data_(other.cur_bitmap_data_) {}

    ConstReverseIterator(const Iterator& other)
        : cur_leaf_(other.cur_leaf_), cur_idx_(other.cur_idx_) {
      initialize();
    }

    ConstReverseIterator(const ConstIterator& other)
        : cur_leaf_(other.cur_leaf_), cur_idx_(other.cur_idx_) {
      initialize();
    }

    ConstReverseIterator& operator=(const ConstReverseIterator& other) {
      if (this != &other) {
        cur_idx_ = other.cur_idx_;
        cur_leaf_ = other.cur_leaf_;
        cur_bitmap_idx_ = other.cur_bitmap_idx_;
        cur_bitmap_data_ = other.cur_bitmap_data_;
      }
      return *this;
    }

    ConstReverseIterator& operator++() {
      advance();
      return *this;
    }

    ConstReverseIterator operator++(int) {
      ConstReverseIterator tmp = *this;
      advance();
      return tmp;
    }

#if ALEX_DATA_NODE_SEP_ARRAYS
    // Does not return a reference because keys and payloads are stored
    // separately.
    // If possible, use key() and payload() instead.
    V operator*() const {
      return std::make_pair(cur_leaf_->key_slots_[cur_idx_],
                            cur_leaf_->payload_slots_[cur_idx_]);
    }
#else
    // If data node stores key-payload pairs contiguously, return reference to V
    const V& operator*() const { return cur_leaf_->data_slots_[cur_idx_]; }
#endif

    const T& key() const { return cur_leaf_->get_key(cur_idx_); }

    const P& payload() const { return cur_leaf_->get_payload(cur_idx_); }

    bool is_end() const { return cur_leaf_ == nullptr; }

    bool operator==(const ConstReverseIterator& rhs) const {
      return cur_idx_ == rhs.cur_idx_ && cur_leaf_ == rhs.cur_leaf_;
    }

    bool operator!=(const ConstReverseIterator& rhs) const {
      return !(*this == rhs);
    };

   private:
    void initialize() {
      if (!cur_leaf_) return;
      assert(cur_idx_ >= 0);
      if (cur_idx_ >= cur_leaf_->data_capacity_) {
        cur_leaf_ = cur_leaf_->next_leaf_;
        cur_idx_ = 0;
        if (!cur_leaf_) return;
      }

      cur_bitmap_idx_ = cur_idx_ >> 6;
      cur_bitmap_data_ = cur_leaf_->bitmap_[cur_bitmap_idx_];

      // Zero out extra bits
      int bit_pos = cur_idx_ - (cur_bitmap_idx_ << 6);
      cur_bitmap_data_ &= (1ULL << bit_pos) | ((1ULL << bit_pos) - 1);

      advance();
    }

    forceinline void advance() {
      while (cur_bitmap_data_ == 0) {
        cur_bitmap_idx_--;
        if (cur_bitmap_idx_ < 0) {
          cur_leaf_ = cur_leaf_->prev_leaf_;
          if (cur_leaf_ == nullptr) {
            cur_idx_ = 0;
            return;
          }
          cur_idx_ = cur_leaf_->data_capacity_ - 1;
          cur_bitmap_idx_ = cur_leaf_->bitmap_size_ - 1;
        }
        cur_bitmap_data_ = cur_leaf_->bitmap_[cur_bitmap_idx_];
      }
      assert(cpu_supports_bmi());
      #if M1_Chip
      int bit_pos = static_cast<int>(63 - _nlz(cur_bitmap_data_));
      #else
      int bit_pos = static_cast<int>(63 - _lzcnt_u64(cur_bitmap_data_));
      #endif
      cur_idx_ = (cur_bitmap_idx_ << 6) + bit_pos;
      cur_bitmap_data_ &= ~(1ULL << bit_pos);
    }
  };

  // Iterates through all nodes with pre-order traversal
  class NodeIterator {
   public:
    const self_type* index_;
    AlexNode<T, P>* cur_node_;
    std::stack<AlexNode<T, P>*> node_stack_;  // helps with traversal
    bool is_leaf_disk = false;

    // Start with root as cur and all children of root in stack
    explicit NodeIterator(const self_type* index)
        : index_(index), cur_node_(index->root_node_) {
      if (cur_node_ && !cur_node_->is_leaf_) {
        auto node = static_cast<model_node_type*>(cur_node_);
          if (!is_leaf_disk || is_leaf_disk && node->is_leaf[node->num_children_ - 1] == 0)
            node_stack_.push(node->children_[node->num_children_ - 1]);
        for (int i = node->num_children_ - 2; i >= 0; i--) {
            if (!is_leaf_disk || is_leaf_disk && node->is_leaf[i] == 0)
              if (node->children_[i] != node->children_[i + 1]) {
                node_stack_.push(node->children_[i]);
          }
        }
      }
    }

    AlexNode<T, P>* current() const { return cur_node_; }

    AlexNode<T, P>* next() {
      if (node_stack_.empty()) {
        cur_node_ = nullptr;
        return nullptr;
      }

      cur_node_ = node_stack_.top();
      node_stack_.pop();

      if (!cur_node_->is_leaf_) {
        auto node = static_cast<model_node_type*>(cur_node_);
          if (!is_leaf_disk || is_leaf_disk && node->is_leaf[node->num_children_ - 1] == 0)
            node_stack_.push(node->children_[node->num_children_ - 1]);
        for (int i = node->num_children_ - 2; i >= 0; i--) {
            if (!is_leaf_disk || is_leaf_disk && node->is_leaf[i] == 0)
              if (node->children_[i] != node->children_[i + 1]) {
                node_stack_.push(node->children_[i]);
              }
        }
      }

      return cur_node_;
    }

    bool is_end() const { return cur_node_ == nullptr; }
  };

  // ---------------------------------------------------------------------------------------------
  // Integration-facing API for this repo's index/wrapper.h (Index<K,V>). Disk-native (ALL_DISK)
  // entry points using this repo's own naming convention; `AlexIndex<K,V>` in index/wrapper.h
  // calls these directly.
  // `insert` itself lives above (it replaced the reference's own in-memory-mode overload of the
  // same name, which was dead code here -- see that deletion's own comment). `find`/`print` here
  // are new overloads alongside the reference's own single-argument `find(key)`/no-op `print()`
  // above (different signatures, no conflict); the rest of the names below did not exist in the
  // reference at all.
 public:
  bool find(const T& key, P& value) {
    DataHeaderOnDisk leaf_header;
    int count = 0;
    uint64_t p_addr;
    PhyscialAddr addr = get_leaf_addr_cached(key, &leaf_header, &count, &p_addr, nullptr);
    P* out = get_payload_on_disk_cached(key, addr.block, &count);
    if (out == nullptr) {
      // round_to_bucket can route a key sitting right at a bucket boundary one leaf off: if the
      // key lies outside this leaf's range, try the neighbouring leaf on that side.
      // (leaf_header is addr.block's own header, filled in by get_leaf_addr_cached.)
      if (key < leaf_header.first_key && leaf_header.pre_leaf_block != kNoAddr)
        out = get_payload_on_disk_cached(key, leaf_header.pre_leaf_block, &count);
      else if (key > leaf_header.last_key && leaf_header.next_leaf_block != kNoAddr)
        out = get_payload_on_disk_cached(key, leaf_header.next_leaf_block, &count);
      if (out == nullptr) return false;
    }
    value = *out;
    free(out);
    return true;
  }

  bool remove(const T& /*key*/) {
    assert(false && "alex::Alex ALL_DISK remove is not implemented");
    return false;
  }

  // Walks forward from the leaf containing `key`, position-by-position (gapped-array slot order
  // matches key order, a core ALEX invariant -- verified, not assumed, by how the placement
  // algorithm advances `last_position` monotonically), across `next_leaf_block` as needed. Each
  // visited leaf is fully deserialized (header+bitmap+items) in one shot rather than via the
  // point-lookup primitives above -- simpler and appropriately-batched for a range scan, at the
  // cost of always reading a full leaf even when only its tail is needed; a worthwhile
  // simplification given this repo's other scan() implementations make similar batching
  // trade-offs.
  //
  // Known over-read: this reads ~18x more than a scanRange=100 query needs (the reference seeds
  // its sweep from the model-predicted + exp_search'd position and walks forward one block at a
  // time, instead of materializing a whole leaf). Seeding from exp_search_cached's position and
  // chunking the bitmap/items reads was measured slower: the exponential+binary search costs
  // O(log data_capacity) separate point reads, and many tiny per-chunk bitmap reads lose to one
  // bitmap read. A better fix would be a single reasonably-sized window read anchored at the raw
  // model prediction.
  int scan(const T& key, int num, std::vector<P>& results) {
    results.clear();
    if (num <= 0) return 0;
    DataHeaderOnDisk leaf_header;
    int count = 0;
    uint64_t p_addr;
    PhyscialAddr addr = get_leaf_addr_cached(key, &leaf_header, &count, &p_addr, nullptr);
    uint64_t block = addr.block;
    // Same boundary misroute as find(): start one leaf earlier if the key belongs there.
    if (key < leaf_header.first_key && leaf_header.pre_leaf_block != kNoAddr) {
      DataHeaderOnDisk pre;
      cachedReadDataRange((char*)&pre, leaf_header.pre_leaf_block, DataHeaderOnDiskSize);
      if (pre.last_key >= key) block = leaf_header.pre_leaf_block;
    }
    while (static_cast<int>(results.size()) < num && block != kNoAddr) {
      DataHeaderOnDisk dh;
      cachedReadDataRange((char*)&dh, block, DataHeaderOnDiskSize);
      uint64_t bitmap_offset = block + DataHeaderOnDiskSize;
      std::vector<uint64_t> bitmap(static_cast<size_t>(dh.bitmap_size));
      cachedReadDataRange((char*)bitmap.data(), bitmap_offset, dh.bitmap_size * sizeof(uint64_t));
      uint64_t items_offset = bitmap_offset + static_cast<uint64_t>(dh.bitmap_size) * sizeof(uint64_t);
      std::vector<ItemOnDisk> items(static_cast<size_t>(dh.data_capacity));
      cachedReadDataRange((char*)items.data(), items_offset, dh.data_capacity * ItemOnDiskSize);

      for (int pos = 0; pos < dh.data_capacity && static_cast<int>(results.size()) < num; pos++) {
        bool exists = ((bitmap[static_cast<size_t>(pos >> 6)] >> (pos & 63)) & 1ULL) != 0;
        if (exists && items[static_cast<size_t>(pos)].key >= key)
          results.push_back(items[static_cast<size_t>(pos)].value);
      }
      block = dh.next_leaf_block;
    }
    return static_cast<int>(results.size());
  }

  void bulkLoad(std::vector<std::pair<T, P>>& data) { bulk_load(data.data(), static_cast<int>(data.size())); }

  // Generic node-address walker shared by footprintBreakdown/utilization -- visits every
  // distinct on-disk node reachable from the root exactly once (dedup by address, since a node
  // can be pointed at by many duplicated parent slots), invoking `visitModel`/`visitData` on
  // each. Not shared with height, which only needs one root-to-leaf path, not a full walk.
  template <typename VisitModel, typename VisitData>
  void walkTree(VisitModel visitModel, VisitData visitData) {
    std::set<uint64_t> visited_model, visited_data;
    std::vector<PhyscialAddr> pending;
    pending.push_back(PhyscialAddr{metanode.is_leaf, metanode.root_block_id, 0, metanode.dup_root});
    while (!pending.empty()) {
      PhyscialAddr cur = pending.back();
      pending.pop_back();
      if (cur.flag == ALEXDataType) {
        if (!visited_data.insert(cur.block).second) continue;
        visitData(cur.block);
      } else {
        if (!visited_model.insert(cur.block).second) continue;
        ModelHeaderOnDisk mhd;
        modelFile_.read((char*)&mhd, cur.block, ModelHeaderOnDiskSize);
        visitModel(cur.block, mhd);
        std::vector<PhyscialAddr> children(static_cast<size_t>(mhd.children_number));
        readChildren(cur.block, 0, mhd.children_number, children.data());
        for (auto& c : children) pending.push_back(c);
      }
    }
  }

  FootprintBreakdown footprintBreakdown() {
    FootprintBreakdown result{0, 0};
    walkTree(
        [&](uint64_t block, const ModelHeaderOnDisk& mhd) {
          result.nonLeafBytes += modelLayout(block, mhd.children_number).end - block; },
        [&](uint64_t block) {
          DataHeaderOnDisk dh;
          dataFile_.read((char*)&dh, block, DataHeaderOnDiskSize);
          result.leafBytes += dataNodeEnd(block, dh.bitmap_size, dh.data_capacity) - block; });
    return result;
  }

  uint64_t footprint() {
    auto breakdown = footprintBreakdown();
    return breakdown.leafBytes + breakdown.nonLeafBytes;
  }

  double utilization() {
    uint64_t total_capacity = 0, total_keys = 0;
    walkTree(
        [](uint64_t, const ModelHeaderOnDisk&) {},
        [&](uint64_t block) {
          DataHeaderOnDisk dh;
          dataFile_.read((char*)&dh, block, DataHeaderOnDiskSize);
          total_capacity += static_cast<uint64_t>(dh.data_capacity);
          total_keys += static_cast<uint64_t>(dh.num_keys);
        });
    return total_capacity == 0 ? 0.0 : static_cast<double>(total_keys) / static_cast<double>(total_capacity);
  }

  int height() {
    int levels = 1;
    uint64_t block = metanode.root_block_id;
    bool is_leaf = (metanode.is_leaf == ALEXDataType);
    while (!is_leaf) {
      levels++;
      PhyscialAddr child;
      modelFile_.read((char*)&child, childSlotAddr(block, 0), PhyscialAddrSize);
      block = child.block;
      is_leaf = (child.flag == ALEXDataType);
    }
    return levels;
  }

  void print() {
    std::cout << "alex::Alex (ALL_DISK): root is " << (metanode.is_leaf == ALEXDataType ? "a data node" : "a model node")
              << "\n";
  }

  FileManager::IOStats ioStats() const {
    FileManager::IOStats combined = modelFile_.getIOStats();
    const FileManager::IOStats& d = dataFile_.getIOStats();
    combined.readOps += d.readOps;
    combined.writeOps += d.writeOps;
    combined.readBytes += d.readBytes;
    combined.writeBytes += d.writeBytes;
    for (auto& kv : d.readSizeHistogram) combined.readSizeHistogram[kv.first] += kv.second;
    for (auto& kv : d.writeSizeHistogram) combined.writeSizeHistogram[kv.first] += kv.second;
    return combined;
  }

  void resetIOStats() {
    modelFile_.resetIOStats();
    dataFile_.resetIOStats();
  }
};
}  // namespace alex
