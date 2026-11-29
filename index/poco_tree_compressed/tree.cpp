#include "system/manager.h"
#include "index/poco_tree_compressed/tree.h"
#include "index/poco_tree_compressed/leaf_node.h"
#include "index/poco_tree_compressed/internal_node.h"
#include "index/poco_tree_compressed/root_node.h"
#include "system/file.h"
#include "util/buffer.h"

#include <iostream>
#include <iomanip>
#include <algorithm>
#include <limits>
#include <tuple>
#include <unordered_set>
#include <vector>
#include <queue>
#include <cstdlib>
#include <memory>

namespace PocoTreeCompressed {

namespace {
// Leaf-span read buffer for scan(): one per thread, allocated on first use. Keeping a
// kBlockSize (128 KB) array on the stack instead cost scan ~1 us per call: the compiler's
// stack-clash protection touches every 4 KB page of the frame on entry (~20% of scan time).
char* scanBlockBuffer() {
    thread_local std::unique_ptr<char, decltype(&std::free)> buf(
        static_cast<char*>(std::aligned_alloc(kPageSize, kBlockSize)), &std::free);
    return buf.get();
}
} // namespace
// Caches each ancestor's already-read (BlockInfo, Buffer<K>*) as we descend, so a balance
// cascading upward from a child split/grow can mutate an ancestor already in memory instead of
// re-reading it from disk. Buffer<K>* rather than a bare char* -- internal and root pages now need
// their own decode scratch too (same reason leaf pages did), and the buffer must stay alive as
// long as the pointer into it is on the path.
thread_local std::vector<std::pair<BlockInfo, Buffer<Key>*>> path;

template <typename K, typename V>
BTree<K, V>::BTree(std::string indexFile, bool truncate)
    : sm(indexFile, truncate), rootID(-1), _height(0) {
    init(truncate);
}

template <typename K, typename V>
void BTree<K, V>::init(bool truncate) {
    // dead code (pre-existing, unrelated to compression) -- kept unimplemented, matching the
    // original poco_tree; bulkLoad() is the only real construction path.
}

// bulkLoad builds blocks greedily, never estimating a compression ratio up front: each block
// starts pessimistically sized at kMaxPages, fills pages one at a time (each page trying up to its
// real, safe per-page ceiling -- kFirstPageMaxCap/kPageMaxCap -- and backing off via
// buildPage's own verify loop if that guess was too optimistic), then is reduced to however many
// pages it actually ended up using once entries run out or kMaxPages is reached. This replaced an
// earlier version that pre-planned block/page counts against the nominal, sizeof(ChildEntry<K>)-
// or sizeof(KeyValueType<K,V>)-based kFirstPageCap/kPageCap -- a pre-compression capacity
// assumption so far off from real per-page capacity (roughly 70x for internal nodes, since
// ChildEntry<K> embeds up to kMaxPages keys per entry) that it silently forced far more blocks/
// pages than necessary regardless of how well the actual data compressed.
template <typename K, typename V>
void BTree<K, V>::bulkLoad(std::vector<std::pair<K, V>>& data) {
    if (data.empty())
        return;

    _height = 1;
    // we assume data is already sorted and there is no dupliate key

    // Split into separate key/value arrays once, up front -- matches how they're actually stored
    // (compressed key stream + separate raw V array) and avoids packing/unpacking pairs on every
    // page build below. Same pattern btree_compressed's bulkLoad uses for the same reason.
    std::vector<K> sortedKeys(data.size());
    std::vector<V> sortedValues(data.size());
    for (size_t i = 0; i < data.size(); ++i) {
        sortedKeys[i] = data[i].first;
        sortedValues[i] = data[i].second;
    }

    alignas(kBlockSize) char block[kBlockSize];
    auto scratchBuffer = g_manager->getNextBuffer(); // scratch for key decode/encode during builds
    rootID = alloc(kPageSize);
    assert(rootID != 0);
    auto rootOffset = pageTable.get(rootID);
    assert(rootOffset == 0);

    // ---- Leaf level ----
    // Once a block's greedy page fill runs out of entries to consume, cursor < sortedKeys.size()
    // already tells us whether another block will follow -- so its ID can be reserved right then
    // (a pure ID/free-list pop, no allocation of physical space yet -- see PageTable::
    // getNextPageID) and used to set THIS block's `next` correctly before it's ever written. That
    // reserved ID becomes the actual blockID passed to alloc() once the next iteration learns its
    // real page count. This means every block is written to disk exactly once, with no deferred
    // patch write and no whole-block copy to hold onto in the meantime.
    std::vector<ChildEntry<K>> levelEntries;
    size_t cursor = 0;
    PageID leafID = pageTable.getNextPageID();
    while (cursor < sortedKeys.size()) {
        auto* leaf = new (block) LeafNode<K, V>(kMaxPages, /*next=*/0); // pessimistic; reduced below
        ChildEntry<K> entry;
        int numPagesUsed = 0;
        while (numPagesUsed < static_cast<int>(kMaxPages) && cursor < sortedKeys.size()) {
            const size_t remaining = sortedKeys.size() - cursor;
            const size_t pageMaxCap = (numPagesUsed == 0) ? LeafNode<K, V>::kFirstPageMaxCap : LeafNode<K, V>::kPageMaxCap;
            const int candidate = static_cast<int>(std::min(remaining, pageMaxCap));
            const int accepted = leaf->buildPage(scratchBuffer, numPagesUsed, sortedKeys.data() + cursor, sortedValues.data() + cursor, candidate, &entry.keys[numPagesUsed]);
            cursor += accepted;
            ++numPagesUsed;
        }
        leaf->setNumPages(numPagesUsed); // reduce from the pessimistic kMaxPages to what's really used

        const bool hasMore = cursor < sortedKeys.size();
        const PageID nextLeafID = hasMore ? pageTable.getNextPageID() : 0;
        leaf->setNext(nextLeafID); // set once, correctly, before this block is ever written
        alloc(static_cast<size_t>(numPagesUsed) * kPageSize, leafID);
        write(block, leafID, 0, static_cast<size_t>(numPagesUsed) * kPageSize);

        entry.blockID = leafID;
        entry.childPages = numPagesUsed;
        levelEntries.push_back(entry);
        leafID = nextLeafID; // 0 once the loop is about to end, but then unused
    }
    // Rightmost leaf's `next` is correctly 0 (never assigned a following ID); its last fence key
    // gets the max representable value so lookups past the real max key still route to it.
    levelEntries.back().keys[levelEntries.back().childPages - 1] = std::numeric_limits<K>::max();

    // ---- Internal levels + root ----
    // Try the root directly against the current level; if it doesn't fit (verified, not guessed),
    // build one more internal level from that same level and retry -- rather than deciding "does
    // this need another level" from a capacity estimate.
    using CompressedInternal = InternalNode<K, CompressionType>;
    using CompressedRoot = RootNode<K, CompressionType>;
    int levelGuard = 0;
    while (true) {
        auto* rootNode = new (block) CompressedRoot();
        if (levelEntries.size() <= CompressedRoot::kMaxCap &&
            rootNode->buildFromSortedEntries(scratchBuffer, levelEntries.data(), levelEntries.size())) {
            write(block, rootID, 0, kPageSize);
            break;
        }
        assert(++levelGuard < static_cast<int>(kMaxTreeHeight) && "bulkLoad failed to converge on a root-sized level");

        std::vector<ChildEntry<K>> parentEntries;
        cursor = 0;
        while (cursor < levelEntries.size()) {
            auto* node = new (block) CompressedInternal(kMaxPages); // pessimistic; reduced below
            ChildEntry<K> entry;
            int numPagesUsed = 0;
            while (numPagesUsed < static_cast<int>(kMaxPages) && cursor < levelEntries.size()) {
                const size_t remaining = levelEntries.size() - cursor;
                const size_t pageMaxCap = (numPagesUsed == 0) ? CompressedInternal::kFirstPageMaxCap : CompressedInternal::kPageMaxCap;
                const int candidate = static_cast<int>(std::min(remaining, pageMaxCap));
                const int accepted = node->buildPage(scratchBuffer, numPagesUsed, levelEntries.data() + cursor, candidate, &entry.keys[numPagesUsed]);
                cursor += accepted;
                ++numPagesUsed;
            }
            node->setNumPages(numPagesUsed);
            const PageID pageID = alloc(static_cast<size_t>(numPagesUsed) * kPageSize);
            assert(pageID != 0);
            write(block, pageID, 0, static_cast<size_t>(numPagesUsed) * kPageSize);
            entry.blockID = pageID;
            entry.childPages = numPagesUsed;
            parentEntries.push_back(entry);
        }
        levelEntries.swap(parentEntries);
        _height++;
    }
    _height++;
}

template <typename K, typename V>
bool BTree<K, V>::insert(const K& key, const V& value) {
    path.clear();
    auto buffer = read(rootID, 0, kPageSize);
    char* ptr = buffer->getData();
    auto rootNode = reinterpret_cast<RootNode<K, CompressionType>*>(ptr);
    auto type = rootNode->getType();
    assert(type == NodeType::ROOT);
    BlockInfo info;
    path.push_back({info, buffer}); // pageIndex/blockID here are placeholders (root has no pageIdx
                                     // concept), but entryIndex below is real -- root-level code
                                     // reads it back to splice the root directly on an SMO.
    path.back().first.entryIndex = rootNode->lowerBound(buffer, key, info);

    while (true) { // traverse down the tree
        assert(info.blockID >= 0);
        assert(info.pageIndex >= 0);
        buffer = read(info.blockID, info.pageIndex, kPageSize);
        ptr = buffer->getData();
        type = *reinterpret_cast<NodeType*>(ptr);
        if (type == NodeType::LEAF)
            break;
        assert(type == NodeType::INTERNAL);
        path.push_back({info, buffer});
        path.back().first.entryIndex = InternalNode<K, CompressionType>::lowerBound(ptr, key, info, buffer);
    }

    assert(type == NodeType::LEAF);
    // Fully speculative: LeafNode::insert() only commits to `ptr` once it has verified the exact
    // resulting size fits (see node.h's InsertResult comment) -- NEEDS_BALANCE means the page is
    // still exactly as it was, so it's safe to hand the same key/value to balanceLeafNode, which
    // re-splices them into the page itself via collectData.
    auto result = LeafNode<K, V>::insert(ptr, key, value, info, buffer);
    if (result != InsertResult::NEEDS_BALANCE) {
        write(ptr, info.blockID, info.pageIndex, kPageSize);
        return result == InsertResult::INSERTED;
    }
    // grow, split or redistribute
    balanceLeafNode(buffer, key, value, info);
    return true;
}

template <typename K, typename V>
bool BTree<K, V>::find(const K& key, V& value) {
    alignas(kPageSize) char page[kPageSize];
    read(page, rootID, 0, kPageSize);
    auto* root = reinterpret_cast<RootNode<K, CompressionType>*>(page);
    auto type = root->getType();
    assert(type == NodeType::ROOT);

    // `page` is a local stack array, not backed by a Buffer -- borrow one purely for its
    // decompressed-key scratch vector, same as btree_compressed's own read paths do.
    auto scratchBuffer = g_manager->getCurrentBuffer();
    BlockInfo info;
    root->lowerBound(scratchBuffer, key, info);

    while(true) {
        read(page, info.blockID, info.pageIndex, kPageSize);
        type = *reinterpret_cast<NodeType*>(page);
        if (type == NodeType::LEAF)
            break;
        assert(type == NodeType::INTERNAL);
        InternalNode<K, CompressionType>::lowerBound(page, key, info, scratchBuffer);
    }
    return LeafNode<K, V>::search(page, key, value, info, scratchBuffer);
}

template <typename K, typename V>
int BTree<K, V>::scan(const K& key, int num, std::vector<V>& results) {
    if (num <= 0)
        return 0;
    char* block = scanBlockBuffer();
    auto* root = reinterpret_cast<RootNode<K, CompressionType>*>(block);
    read(block, rootID, 0, kPageSize);
    auto type = root->getType();
    assert(type == NodeType::ROOT);
    auto scratchBuffer = g_manager->getCurrentBuffer();
    int level = getHeight() - 1;
    BlockInfo info;
    ScanHint<K> hint;
    root->lowerBoundScan(scratchBuffer, key, info, hint);

    // Estimate how many consecutive pages are worth fetching in one I/O for `remaining` entries.
    // Unlike the uncompressed poco_tree, a compressed page has no fixed capacity -- real
    // entries/page depends on how well that page's keys happened to compress, knowable only once
    // the page is actually read. So: fall back to the nominal, compression-agnostic capacity
    // (kFirstPageCap/kPageCap -- assumes raw key size, which real compression usually beats, so
    // this tends to under-shoot real capacity and thus over-provision pages -- the safe direction
    // for cutting round-trips, since over-fetched pages are still bounded by pagesRemaining) until
    // at least one page of the CURRENT block has actually been read; after that, use the real
    // observed average entries/page for this block instead (self-corrects to this dataset's real
    // compression ratio, reset whenever a new block is entered since compression ratio can differ
    // block to block).
    long observedEntries = 0;
    int observedPages = 0;
    auto pagesEstimate = [&](int remaining, int startPageIndex) -> int {
        if (observedPages > 0) {
            int avg = std::max(1, static_cast<int>(observedEntries / observedPages));
            return (remaining + avg - 1) / avg;
        }
        if (startPageIndex == 0) {
            if (remaining <= static_cast<int>(LeafNode<K, V>::kFirstPageCap))
                return 1;
            int rest = remaining - static_cast<int>(LeafNode<K, V>::kFirstPageCap);
            return 1 + (rest + static_cast<int>(LeafNode<K, V>::kPageCap) - 1) / static_cast<int>(LeafNode<K, V>::kPageCap);
        }
        return (remaining + static_cast<int>(LeafNode<K, V>::kPageCap) - 1) / static_cast<int>(LeafNode<K, V>::kPageCap);
    };

    int numPagesLoaded = 1;
    while (level > 0) {
        numPagesLoaded = 1;
        if (level == 1) // next read lands on the leaf: size it to the demand estimate
            numPagesLoaded = std::min(pagesEstimate(num, info.pageIndex), info.totalPages - info.pageIndex);
        read(block, info.blockID, info.pageIndex, kPageSize * numPagesLoaded);
        level--;
        type = *reinterpret_cast<NodeType*>(block);
        if (type == NodeType::LEAF)
            break;
        assert(type == NodeType::INTERNAL);
        InternalNode<K, CompressionType>::scan(block, key, info, scratchBuffer, hint);
    }

    type = *reinterpret_cast<NodeType*>(block);
    assert(type == NodeType::LEAF);
    assert(level == 0);
    // if accessing the first page, better to save block metadata for the block to avoid loading the first page again
    if (info.pageIndex == 0 && info.nextBlockID == 0) {
        info.nextBlockID = reinterpret_cast<LeafNode<K, V>*>(block)->getNext();
        if (info.nextBlockID == 0)
            info.rightmostBlock = true;
    }

    int count = 0;
    size_t knownFutureIdx = 0;
    while (true) {
        int cnt = LeafNode<K, V>::scan(block, key, results, num - count, numPagesLoaded, info, scratchBuffer);
        count += cnt;

        // fold the just-loaded pages' real (decoded-header) counts into the running observed
        // average for this block, before info.pageIndex advances past them below.
        for (int i = 0; i < numPagesLoaded; ++i)
            observedEntries += LeafNode<K, V>::pageCountAt(block + i * kPageSize, info.pageIndex + i);
        observedPages += numPagesLoaded;

        if (count == num) break;

        PageID nextID = 0;
        int pagesRemaining = info.totalPages - info.pageIndex - numPagesLoaded;
        int numPagesToLoad = 1;
        if (pagesRemaining > 0) { // next pages exist in this block
            numPagesToLoad = std::min(pagesEstimate(num - count, info.pageIndex + numPagesLoaded), pagesRemaining);
            nextID = info.blockID;
            read(block, nextID, info.pageIndex + numPagesLoaded, kPageSize * numPagesToLoad);

            // update block info for the loaded pages
            info.pageIndex += numPagesLoaded;
        }
        else if (knownFutureIdx < static_cast<size_t>(hint.knownFutureCount)) {
            // Next block's own (blockID, childPages) was already visible on the leaf-adjacent
            // internal page -- size this read directly via the same pagesEstimate instead of a
            // metadata-probe-then-follow-up two-step.
            const auto& nextEntry = hint.knownFutureEntries[knownFutureIdx];
            numPagesToLoad = std::min(pagesEstimate(num - count, 0), nextEntry.childPages);
            nextID = nextEntry.blockID;
            read(block, nextID, 0, kPageSize * numPagesToLoad);

            info.pageIndex = 0;
            info.totalPages = nextEntry.childPages;
            info.blockID = nextID;
            info.nextBlockID = 0;
            info.rightmostBlock = false;
            ++knownFutureIdx;

            // a different block may compress very differently -- don't carry this block's
            // observed ratio into the new one.
            observedEntries = 0;
            observedPages = 0;
        }
        else { // need to scan next block, metadata unknown
            if (info.rightmostBlock) // this is rightmost block
                break;

            if (info.nextBlockID == 0) { // next block ID is not known, need to load metadata to find out
                if (info.pageIndex != 0) // need to load metadata to find out next block ID
                    read(block, info.blockID, 0, kPageSize);
                // else, the accessed page is first page, next block ID is already loaded
                nextID = reinterpret_cast<LeafNode<K, V>*>(block)->getNext();
            }
            else // next block ID is already known
                nextID = info.nextBlockID;

            if (nextID == 0) { // metadata confirms there is no next block after all
                info.rightmostBlock = true;
                break;
            }

            assert(numPagesToLoad == 1); // we load the first page when accessing the next block ID, rest pages will be loaded on demand
            read(block, nextID, 0, kPageSize);

            // update block info for the new block
            info.pageIndex = 0;
            info.totalPages = reinterpret_cast<Node*>(block)->getNumPages();
            info.blockID = nextID;
            info.nextBlockID = reinterpret_cast<LeafNode<K, V>*>(block)->getNext();
            if (info.nextBlockID == 0)
                info.rightmostBlock = true;

            // a different block may compress very differently -- don't carry this block's
            // observed ratio into the new one.
            observedEntries = 0;
            observedPages = 0;
        }
        numPagesLoaded = numPagesToLoad;
    }
    return count;
}

// Range scan bounded by [startKey, endKey] (both inclusive) instead of a record count. Ported
// from index/poco_tree/tree.cpp's own scan(startKey, endKey, ...) -- see that file for the
// original's full derivation; identical mechanism here, just resolved via
// RootNode::lowerBoundRange / InternalNode::scanRange / LeafNode::scanRange (CompressionCodec::seek
// -based, no decode) instead of array binary search.
template <typename K, typename V>
int BTree<K, V>::scan(const K& startKey, const K& endKey, std::vector<V>& results) {
    if (endKey < startKey) return 0;
    char* block = scanBlockBuffer();
    auto* root = reinterpret_cast<RootNode<K, CompressionType>*>(block);
    read(block, rootID, 0, kPageSize);
    auto type = root->getType();
    assert(type == NodeType::ROOT);
    auto scratchBuffer = g_manager->getCurrentBuffer();
    int level = getHeight() - 1;
    BlockInfo info;
    // See RangeBound<K>'s own comment (common.h) for what each field means. bound.knownFutureEntries
    // is refreshed at every level, so only the LAST level's own finding survives to the leaf
    // continuation loop below -- the one whose entries point directly at leaves, exactly the
    // granularity that loop needs. Stack-allocated (RangeBound holds a fixed KnownBlock array, no
    // heap allocation at any point).
    RangeBound<K> bound;
    root->lowerBoundRange(scratchBuffer, startKey, endKey, info, bound);

    int numPagesLoaded = 1;
    while (level > 0) {
        if (level == 1) { // next read lands on the leaf -- size it exactly from bound.endWithinSubtree/
                           // bound.endPageIndex when resolved, or read the rest of this block
                           // outright when not (no estimate needed either way).
            numPagesLoaded = bound.endWithinSubtree
                ? std::min(bound.endPageIndex - info.pageIndex + 1, info.totalPages - info.pageIndex)
                : info.totalPages - info.pageIndex;
        } else {
            numPagesLoaded = 1;
        }
        read(block, info.blockID, info.pageIndex, kPageSize * numPagesLoaded);
        level--;
        type = *reinterpret_cast<NodeType*>(block);
        if (type == NodeType::LEAF)
            break;
        assert(type == NodeType::INTERNAL);
        InternalNode<K, CompressionType>::scanRange(block, startKey, endKey, info, bound, scratchBuffer);
    }

    type = *reinterpret_cast<NodeType*>(block);
    assert(type == NodeType::LEAF);
    assert(level == 0);
    if (info.pageIndex == 0 && info.nextBlockID == 0) {
        info.nextBlockID = reinterpret_cast<LeafNode<K, V>*>(block)->getNext();
        if (info.nextBlockID == 0)
            info.rightmostBlock = true;
    }

    int count = 0;
    bool reachedEnd = false;
    bool firstRead = true;
    bool justProcessedLastKnown = false;
    size_t knownFutureIdx = 0; // next unconsumed entry in bound.knownFutureEntries, if any
    // Whether the block currently being read has a real size hint behind it (start's own block --
    // sized exactly via bound.endWithinSubtree, or known to extend past its own end -- or a
    // knownFutureEntries block, sized exactly via its own already-known childPages). Only in that
    // case is reading the rest of it in one shot (pagesRemaining>0 below) actually justified; a
    // block discovered via next-pointer chaining with no hint at all gets read one page at a time
    // instead, even past its own first page, since we have no information yet about how much of it
    // is actually relevant.
    bool currentBlockHinted = true;
    while (true) {
        int cnt = LeafNode<K, V>::scanRange(block, startKey, endKey, results, numPagesLoaded, info, reachedEnd, scratchBuffer);
        count += cnt;
        if (reachedEnd) break;
        if (firstRead && bound.endWithinSubtree)
            // The descent already proved (from fence keys alone) that this one read covers the
            // whole range -- nothing more can be relevant even though no entry here happened to
            // exceed endKey explicitly (e.g. endKey lands exactly on this block's own last key).
            break;
        if (justProcessedLastKnown)
            // Same reasoning as the firstRead short-circuit above, just for the tail end of a
            // knownFutureEntries chain instead of the very first block.
            break;
        firstRead = false;

        PageID nextID = 0;
        int pagesRemaining = info.totalPages - info.pageIndex - numPagesLoaded;
        int numPagesToLoad = 1;
        justProcessedLastKnown = false;
        if (pagesRemaining > 0) {
            if (currentBlockHinted) {
                numPagesToLoad = pagesRemaining;
            } else {
                numPagesToLoad = 1;
            }
            nextID = info.blockID;
            read(block, nextID, info.pageIndex + numPagesLoaded, kPageSize * numPagesToLoad);
            info.pageIndex += numPagesLoaded;
        }
        else if (knownFutureIdx < static_cast<size_t>(bound.knownFutureCount)) {
            const auto& nextEntry = bound.knownFutureEntries[knownFutureIdx];
            const bool isLastKnown = bound.knownFutureComplete
                && (knownFutureIdx + 1 == static_cast<size_t>(bound.knownFutureCount));
            numPagesToLoad = isLastKnown ? (bound.endPageIndex + 1) : nextEntry.childPages;
            nextID = nextEntry.blockID;
            read(block, nextID, 0, kPageSize * numPagesToLoad);

            info.pageIndex = 0;
            info.totalPages = nextEntry.childPages;
            info.blockID = nextID;
            info.nextBlockID = 0;
            info.rightmostBlock = false;
            ++knownFutureIdx;
            justProcessedLastKnown = isLastKnown;
            currentBlockHinted = true;
        }
        else { // need to scan next block -- metadata unknown, discover adaptively
            if (info.rightmostBlock) break;

            if (info.nextBlockID == 0) {
                if (info.pageIndex != 0) read(block, info.blockID, 0, kPageSize);
                nextID = reinterpret_cast<LeafNode<K, V>*>(block)->getNext();
            } else {
                nextID = info.nextBlockID;
            }

            if (nextID == 0) { info.rightmostBlock = true; break; }

            read(block, nextID, 0, kPageSize);
            int newTotalPages = reinterpret_cast<Node*>(block)->getNumPages();

            info.pageIndex = 0;
            info.totalPages = newTotalPages;
            info.blockID = nextID;
            info.nextBlockID = reinterpret_cast<LeafNode<K, V>*>(block)->getNext();
            if (info.nextBlockID == 0) info.rightmostBlock = true;
            numPagesToLoad = 1;
            currentBlockHinted = false;
        }
        numPagesLoaded = numPagesToLoad;
    }
    return count;
}

template <typename K, typename V>
int BTree<K, V>::height() {
    int levels = 0;
    PageID blockID = rootID;
    alignas(kPageSize) char page[kPageSize];

    ++levels; // count root level
    auto root = reinterpret_cast<RootNode<K, CompressionType>*>(page);
    read(page, blockID, 0, kPageSize);
    if (root->getCount() == 0)
        return levels; // empty tree
    blockID = root->getChild(0); // blockID is always raw -- no decode needed

    while (blockID != 0) {
        ++levels;
        read(page, blockID, 0, kPageSize);
        const auto* node = reinterpret_cast<const Node*>(page);
        if (node->getType() == NodeType::LEAF)
            break;

        const auto* internal = reinterpret_cast<const InternalNode<K, CompressionType>*>(page);
        blockID = internal->getChild(0);
    }

    return levels;
}

template <typename K, typename V>
FootprintBreakdown BTree<K, V>::footprintBreakdown() {
    FootprintBreakdown result{0, kPageSize}; // root page is always non-leaf
    std::queue<PageID> pending;
    alignas(kBlockSize) char block[kBlockSize];

    auto* root = reinterpret_cast<RootNode<K, CompressionType>*>(block);
    read(block, rootID, 0, kPageSize);
    if (root->getCount() == 0)
        return result; // empty tree
    for (int childIdx = 0; childIdx < root->getCount(); ++childIdx)
        pending.push(root->getChild(childIdx));

    while (!pending.empty()) {
        const PageID blockID = pending.front();
        pending.pop();

        read(block, blockID, 0, kPageSize * kMaxPages);
        const auto type = *reinterpret_cast<NodeType*>(block);
        const auto* node = reinterpret_cast<const Node*>(block);
        const uint64_t nodeBytes = static_cast<size_t>(node->getNumPages()) * kPageSize;
        if (type != NodeType::INTERNAL) {
            result.leafBytes += nodeBytes; // leaf -- no children to recurse into
            continue;
        }
        result.nonLeafBytes += nodeBytes;

        const auto* internal = reinterpret_cast<const InternalNode<K, CompressionType>*>(block);
        for (int childIdx = 0; childIdx < internal->getCount(); ++childIdx)
            pending.push(internal->getChild(childIdx));
    }

    return result;
}

// Diagnostic -- see tree.h. Mirrors footprintBreakdown()'s BFS traversal, but instead
// of tallying bytes, dumps every leaf page's raw (count, compressed keySize, compressed key
// bytes) to a file: [uint32_t n][uint32_t keySize][keySize bytes] per page, back to back.
template <typename K, typename V>
void BTree<K, V>::dumpLeafPageShapes(const std::string& filename) {
    using CompressedLeaf = LeafNode<K, V, CompressionType>;
    FILE* f = fopen(filename.c_str(), "wb");
    assert(f && "dumpLeafPageShapes: failed to open output file");
    std::queue<PageID> pending;
    alignas(kBlockSize) char block[kBlockSize];

    auto* root = reinterpret_cast<RootNode<K, CompressionType>*>(block);
    read(block, rootID, 0, kPageSize);
    if (root->getCount() == 0) { fclose(f); return; }
    for (int childIdx = 0; childIdx < root->getCount(); ++childIdx)
        pending.push(root->getChild(childIdx));

    long pagesDumped = 0;
    while (!pending.empty()) {
        const PageID blockID = pending.front();
        pending.pop();
        read(block, blockID, 0, kPageSize * kMaxPages);
        const auto type = *reinterpret_cast<NodeType*>(block);
        if (type == NodeType::INTERNAL) {
            const auto* internal = reinterpret_cast<const InternalNode<K, CompressionType>*>(block);
            for (int childIdx = 0; childIdx < internal->getCount(); ++childIdx)
                pending.push(internal->getChild(childIdx));
            continue;
        }
        const auto* leaf = reinterpret_cast<const CompressedLeaf*>(block);
        const int numPages = leaf->getNumPages();
        for (int pageIdx = 0; pageIdx < numPages; ++pageIdx) {
            // The static pageXxxAt() accessors expect `page` already pointing at pageIdx's own
            // kPageSize-aligned start (same convention as InternalNode/LeafNode's lowerBound/scan
            // callers, which read() exactly one page at a time) -- `block` here holds the whole
            // multi-page block, so pageIdx must be offset in manually; pageIdx==0 happens to work
            // either way since the offset is 0, which is why this only broke for pageIdx>=1.
            char* pagePtr = block + static_cast<size_t>(pageIdx) * kPageSize;
            const int n = CompressedLeaf::pageCountAt(pagePtr, pageIdx);
            if (n <= 2) continue; // too small to be interesting (no tokens to seek through)
            const uint32_t keySize = CompressedLeaf::pageKeySizeAt(pagePtr, pageIdx);
            const V* values = CompressedLeaf::pageValuesAt(pagePtr, pageIdx);
            const std::byte* keysPtr = reinterpret_cast<const std::byte*>(values + n);
            const uint32_t n32 = static_cast<uint32_t>(n);
            fwrite(&n32, sizeof(n32), 1, f);
            fwrite(&keySize, sizeof(keySize), 1, f);
            fwrite(keysPtr, 1, keySize, f);
            ++pagesDumped;
        }
    }
    fclose(f);
    fprintf(stderr, "[dumpLeafPageShapes] dumped %ld leaf pages to %s\n", pagesDumped, filename.c_str());
}

// Diagnostic -- see tree.h. Same traversal and file format as dumpLeafPageShapes
// ([uint32_t n][uint32_t keySize][keySize bytes] per page), but for internal-node pages: n is the
// page's flat fence-key count (pageKeyCountAt, i.e. keyEndOffsets[count-1]), not its ChildEntry
// count, and the compressed bytes are the raw fence-key stream (base + count*sizeof(PageID) +
// count*sizeof(int)), mirroring InternalNode::decodePageKeysAt's own offset computation.
template <typename K, typename V>
void BTree<K, V>::dumpInternalPageShapes(const std::string& filename) {
    using CompressedInternal = InternalNode<K, CompressionType>;
    FILE* f = fopen(filename.c_str(), "wb");
    assert(f && "dumpInternalPageShapes: failed to open output file");
    std::queue<PageID> pending;
    alignas(kBlockSize) char block[kBlockSize];

    auto* root = reinterpret_cast<RootNode<K, CompressionType>*>(block);
    read(block, rootID, 0, kPageSize);
    if (root->getCount() == 0) { fclose(f); return; }
    for (int childIdx = 0; childIdx < root->getCount(); ++childIdx)
        pending.push(root->getChild(childIdx));

    long pagesDumped = 0;
    while (!pending.empty()) {
        const PageID blockID = pending.front();
        pending.pop();
        read(block, blockID, 0, kPageSize * kMaxPages);
        const auto type = *reinterpret_cast<NodeType*>(block);
        if (type != NodeType::INTERNAL)
            continue; // leaf -- not what this dumper wants
        const auto* internal = reinterpret_cast<const CompressedInternal*>(block);
        const int numPages = internal->getNumPages();
        for (int pageIdx = 0; pageIdx < numPages; ++pageIdx) {
            char* pagePtr = block + static_cast<size_t>(pageIdx) * kPageSize;
            const int count = CompressedInternal::pageCountAt(pagePtr, pageIdx);
            if (count <= 2) continue;
            const uint32_t n = CompressedInternal::pageKeyCountAt(pagePtr, pageIdx);
            if (n <= 2) continue;
            const uint32_t keySize = CompressedInternal::pageKeySizeAt(pagePtr, pageIdx);
            const std::byte* keysPtr = reinterpret_cast<const std::byte*>(
                pagePtr + count * sizeof(PageID) + count * sizeof(int));
            fwrite(&n, sizeof(n), 1, f);
            fwrite(&keySize, sizeof(keySize), 1, f);
            fwrite(keysPtr, 1, keySize, f);
            ++pagesDumped;
        }
        // still need to descend through this internal node's children to reach every level --
        // getChild(childIdx) indexes across the whole node's ChildEntry count (all pages), same
        // as the leaf dumper's own INTERNAL-node branch above.
        for (int childIdx = 0; childIdx < internal->getCount(); ++childIdx)
            pending.push(internal->getChild(childIdx));
    }
    fclose(f);
    fprintf(stderr, "[dumpInternalPageShapes] dumped %ld internal pages to %s\n", pagesDumped, filename.c_str());
}

template <typename K, typename V>
uint64_t BTree<K, V>::footprint() {
    const auto breakdown = footprintBreakdown();
    return breakdown.leafBytes + breakdown.nonLeafBytes;
}

template <typename K, typename V>
void BTree<K, V>::printNodeInfo() {
    using CompressedInternal = InternalNode<K, CompressionType>;
    using CompressedRoot = RootNode<K, CompressionType>;
    int len = 30;
    auto printHelper = [&](int indent, const std::string& key, auto value) {
        std::cout << std::string(indent, ' ')
                  << std::setw(len - indent) << std::left
                  << key << value << "\n";
    };
    std::cout << "[Root Node]" << std::endl;
    printHelper(2, "Size (B): ", sizeof(CompressedRoot));
    printHelper(2, "Num Pages per Node: ", "1");
    printHelper(2, "Num Keys per Node: ", CompressedRoot::kPageCap * kMaxPages);
    printHelper(2, "Num Child per Node: ", CompressedRoot::kPageCap);
    printHelper(4, "Entry Size (B): ", sizeof(ChildEntry<K>));
    printHelper(4, "Num Keys per Entry: ", kMaxPages);
    printHelper(4, "Num Values per Entry: ", "1");
    std::cout << "\n";

    std::cout << "[Internal Node]" << std::endl;
    printHelper(2, "Node Size (B): ", sizeof(CompressedInternal));
    printHelper(2, "Num Pages per Node: ", kMaxPages);
    printHelper(2, "Num Keys per Node: ", kMaxPages * CompressedInternal::kFirstPageCap
                                        + kMaxPages * CompressedInternal::kPageCap * kMaxPages * (kMaxPages - 1));
                                        // per_entry * first_page_cap + per_entry * page_cap * number_of_rest_pages
    printHelper(2, "Num Child per Node: ", 1 * CompressedInternal::kFirstPageCap + 1 * CompressedInternal::kPageCap * (kMaxPages - 1));
    printHelper(2, "Page Size (B): ", sizeof(typename CompressedInternal::Page));
    printHelper(2, "Num Keys per Page: ", kMaxPages * CompressedInternal::kPageCap);
    printHelper(2, "Num Child per Page: ", CompressedInternal::kPageCap);
    printHelper(4, "Entry Size (B): ", sizeof(ChildEntry<K>));
    printHelper(4, "Num Keys per Entry: ", kMaxPages);
    printHelper(4, "Num Child per Entry: ", "1");
    std::cout << "\n";

    std::cout << "[Leaf Node]" << std::endl;
    printHelper(2, "Node Size (B): ", sizeof(LeafNode<K, V>));
    printHelper(2, "Num Pages per Node: ", kMaxPages);
    printHelper(2, "Num Keys per Node: ", LeafNode<K, V>::kFirstPageCap + LeafNode<K, V>::kPageCap * (kMaxPages - 1));
    printHelper(2, "Num Values per Node: ", LeafNode<K, V>::kFirstPageCap + LeafNode<K, V>::kPageCap * (kMaxPages - 1));
    printHelper(2, "Page Size (B): ", sizeof(typename LeafNode<K, V>::Page));
    printHelper(2, "Num Keys per Page: ", LeafNode<K, V>::kPageCap);
    printHelper(2, "Num Values per Page: ", LeafNode<K, V>::kPageCap);
    printHelper(4, "Entry Size (B): ", sizeof(KeyValueType<K, V>));
    printHelper(4, "Num Keys per Entry: ", "1");
    printHelper(4, "Num Values per Entry: ", "1");
    std::cout << "\n";
}

template <typename K, typename V>
void BTree<K, V>::print() {
    // printNodeInfo();
    std::cout << "-------------------------BTree Structure-------------------------\n";
    alignas(kBlockSize) char block[kBlockSize];
    read(block, rootID, 0, kPageSize);
    auto* root = reinterpret_cast<RootNode<K, CompressionType>*>(block);
    auto scratchBuffer = g_manager->getCurrentBuffer();
    root->print(scratchBuffer, rootID);
    std::queue<PageID> children;
    for (int childIdx = 0; childIdx < root->getCount(); ++childIdx)
        children.push(root->getChild(childIdx));

    int level = 1;
    while (!children.empty()) {
        int numNodes = static_cast<int>(children.size());
        std::cout << "-------------------------Level " << level << "-------------------------\n";
        for (int i = 0; i < numNodes; ++i) {
            const PageID blockID = children.front();
            children.pop();
            read(block, blockID, 0, kPageSize * kMaxPages);

            const auto* header = reinterpret_cast<const Node*>(block);
            if (header->getType() == NodeType::INTERNAL) {
                auto* internal = reinterpret_cast<InternalNode<K, CompressionType>*>(block);
                internal->print(scratchBuffer, blockID);
                for (int childIdx = 0; childIdx < internal->getCount(); ++childIdx)
                    children.push(internal->getChild(childIdx));
            }
            else {
                auto* leaf = reinterpret_cast<LeafNode<K, V>*>(block);
                leaf->print(scratchBuffer, blockID);
            }
        }
        ++level;
    }
}

template <typename K, typename V>
void BTree<K, V>::insertInternal(const ChildEntry<K>& originalEntry, const ChildEntry<K>& newEntry) {
    auto [info, buffer] = path.back();
    path.pop_back();
    char* ptr = buffer->getData();
    assert(*reinterpret_cast<NodeType*>(ptr) == NodeType::INTERNAL);
    if (InternalNode<K, CompressionType>::updateAndInsert(ptr, originalEntry, newEntry, info.pageIndex, info.entryIndex, buffer)) {
        write(ptr, info.blockID, info.pageIndex, kPageSize);
        return;
    }
    // doesn't fit -- grow, redistribute, or split (page left untouched by the failed attempt)
    balanceInternalNode(buffer, originalEntry, &newEntry, info);
}

template <typename K, typename V>
void BTree<K, V>::updateInternal(const ChildEntry<K>& entry) {
    auto [info, buffer] = path.back();
    path.pop_back();
    char* ptr = buffer->getData();
    assert(*reinterpret_cast<NodeType*>(ptr) == NodeType::INTERNAL);
    if (InternalNode<K, CompressionType>::update(ptr, entry, info.pageIndex, info.entryIndex, buffer) >= 0) {
        write(ptr, info.blockID, info.pageIndex, kPageSize);
        return;
    }
    // Unlike the original uncompressed design (where an in-place, same-size ChildEntry update
    // could never fail), compression means the replacement entry's key run can recompress worse
    // and overflow the page -- balanceInternalNode with a null newEntry handles this as "update in
    // place, no count change", reusing the same grow/redistribute/split machinery.
    balanceInternalNode(buffer, entry, nullptr, info);
}

template <typename K, typename V>
void BTree<K, V>::balanceInternalNode(Buffer<K>* buffer, const ChildEntry<K>& originalEntry, const ChildEntry<K>* newEntry, BlockInfo& info) {
    using CompressedInternal = InternalNode<K, CompressionType>;
    char* page = buffer->getData();
    auto node = reinterpret_cast<CompressedInternal*>(page);
    const int extra = newEntry ? 1 : 0; // a split contributes 2 entries for 1; a plain update contributes 0 more
    // maxPossibleEntries: the real, safe scratch-array bound (see LeafNode's analogous comment --
    // count*kEntryMetaBytes <= budget always holds regardless of compression ratio).
    int maxPossibleEntries = CompressedInternal::kFirstPageMaxCap + CompressedInternal::kPageMaxCap * (info.totalPages - 1) + extra;
    // Heap-backed, not a stack VLA: maxPossibleEntries can reach ~32,000+ when info.totalPages is
    // near kMaxPages, and sizeof(ChildEntry<K>) is ~520 bytes (its fixed keys[kMaxPages] array) --
    // a stack array at that size is ~17MB, enough to overflow the stack (observed at 10M
    // timestamp keys, via insertInternal -> balanceInternalNode).
    std::vector<ChildEntry<K>> entries(maxPossibleEntries);
    NodeStat nodeStat;

    if (info.totalPages < kMaxPages) { // consider growing the node if block has room for more pages
        if (info.totalPages > 1)
            read(page, info.blockID, 0, kPageSize * info.totalPages);
        node->collectData(buffer, nodeStat, entries.data(), originalEntry, newEntry, info.pageIndex, info.entryIndex);
        if constexpr (REBALANCE) {
            double nodeUtilization = node->currentLoadFactor();
            if (nodeUtilization < kNodeRedistributeThreshold) {
                redistributeInternalNode(node, entries.data(), nodeStat, info);
                return;
            }
        }
        // grow as usual
        growInternalNode(node, entries.data(), nodeStat, info);
    }
    else { // node is already at max capacity, need to split
        assert(info.totalPages == kMaxPages);
        read(page, info.blockID, 0, kPageSize * kMaxPages);
        node->collectData(buffer, nodeStat, entries.data(), originalEntry, newEntry, info.pageIndex, info.entryIndex);
        if constexpr (REBALANCE) {
            double nodeUtilization = node->currentLoadFactor();
            if (nodeUtilization < kNodeRedistributeThreshold) {
                redistributeInternalNode(node, entries.data(), nodeStat, info);
                return;
            }
        }
        // split as usual
        splitInternalNode(node, entries.data(), nodeStat, info);
    }
}

template <typename K, typename V>
int BTree<K, V>::computeGrowNumPages(int totalPages, long totalEntries, size_t firstPageCap, size_t pageCap) {
    // Nominal (uncompressed-equivalent) minimum pages the real data would need -- a conservative
    // safety floor, not the growth target. Unlike poco_tree's version of this helper, this
    // isn't a hard guarantee (compression makes real per-page capacity data-dependent) -- if it's
    // still too small, buildFromSortedEntries's own bool-return/split-fallback catches it.
    long firstCap = static_cast<long>(firstPageCap);
    long restCap = static_cast<long>(pageCap);
    int neededPagesFull = (totalEntries <= firstCap)
        ? 1
        : 1 + static_cast<int>((totalEntries - firstCap + restCap - 1) / restCap);

    // Tapered growth factor, as an exact integer fraction (no floating point): generous (2x)
    // while totalPages is small, a single flatter 1.25x beyond that -- see kGrowTaperLow's
    // comment in tree.h for why this is deliberately flatter than poco_tree's 3-tier taper.
    int num, den;
    if (totalPages < static_cast<int>(kGrowTaperLow)) { num = 2; den = 1; } // 2.0x
    else                                               { num = 5; den = 4; } // 1.25x
    int candidate = (totalPages * num + den - 1) / den; // ceil(totalPages * num / den)

    int newNumPages = std::max({candidate, neededPagesFull, totalPages + 1});
    return std::min(newNumPages, static_cast<int>(kMaxPages));
}

template <typename K, typename V>
void BTree<K, V>::growInternalNode(InternalNode<K, CompressionType>* node, const ChildEntry<K>* entries, const NodeStat& nodeStat, BlockInfo& info) {
    int newNumPages = computeGrowNumPages(info.totalPages, nodeStat.totalEntries,
                                           InternalNode<K, CompressionType>::kFirstPageCap,
                                           InternalNode<K, CompressionType>::kPageCap);
    NodeStat newNodeStat(newNumPages, nodeStat.totalEntries);
    adjustPageStats(newNodeStat, false);

    ChildEntry<K> parentEntry;
    auto buffer = g_manager->getSiblingBuffer();
    auto newNode = new (buffer->getData()) InternalNode<K, CompressionType>(newNumPages);
    if (!newNode->buildFromSortedEntries(buffer, entries, parentEntry, newNodeStat)) {
        // Even after in-page redistribution, this data doesn't fit within newNumPages pages --
        // fall back to a full split instead (2x kMaxPages of aggregate capacity). Nothing was
        // allocated or written yet, so there's nothing to undo.
        splitInternalNode(node, entries, nodeStat, info);
        return;
    }
    // childPages may be LESS than newNumPages if this data didn't actually need that many pages
    // (buildFromSortedEntries shrinks numPages in that case) -- allocate/write only what's real.
    assert(parentEntry.childPages <= newNumPages);
    const int actualNumPages = parentEntry.childPages;
    PageID newID = alloc(kPageSize * actualNumPages, info.blockID);
    parentEntry.blockID = newID;
    write(newNode, newID, 0, kPageSize * actualNumPages);

    if (path.size() == 1) // insert in root
        updateRoot(parentEntry);
    else // update the parent internal node to point to the new node
        updateInternal(parentEntry);
}

template <typename K, typename V>
void BTree<K, V>::redistributeInternalNode(InternalNode<K, CompressionType>* node, const ChildEntry<K>* entries, const NodeStat& nodeStat, BlockInfo& info) {
    auto buffer = g_manager->getSiblingBuffer();
    NodeStat newNodeStat(nodeStat.numPages, nodeStat.totalEntries);
    if constexpr (BALANCE_POLICY == BALANCE_ADAPTIVE)
        adjustPageStats(newNodeStat, nodeStat, false);
    else
        adjustPageStats(newNodeStat, false);

    // `node` already holds every page's current on-disk content (read by the caller before
    // deciding to redistribute), so mutate it in place and only touch/write pages that actually
    // change, instead of unconditionally decoding and re-encoding every page the way a full
    // rebuild-from-scratch (buildFromSortedEntries on a fresh node) would.
    ChildEntry<K> parentEntry(info.blockID, info.totalPages);
    int firstChangedPage, lastChangedPage;
    if (node->redistributeInPlace(buffer, entries, parentEntry, nodeStat, newNodeStat, firstChangedPage, lastChangedPage)) {
        write(reinterpret_cast<char*>(node) + firstChangedPage * kPageSize, info.blockID, firstChangedPage,
              (lastChangedPage - firstChangedPage + 1) * kPageSize);
        if (path.size() == 1) // update in root
            updateRoot(parentEntry);
        else // update the parent internal node to point to the new node
            updateInternal(parentEntry);
        return;
    }

    // In-place redistribution couldn't fit some changed page even with a direct re-encode attempt
    // (this data's real compression ratio doesn't cooperate) -- fall back to a full
    // rebuild-from-scratch, which has its own robust carry/recovery machinery across all pages.
    ChildEntry<K> freshParentEntry;
    auto newNode = new (buffer->getData()) InternalNode<K, CompressionType>(info.totalPages);
    if (!newNode->buildFromSortedEntries(buffer, entries, freshParentEntry, newNodeStat)) {
        // Redistribution (same page count) couldn't fit even with recovery -- fall back to
        // whichever of grow/split would have applied without the redistribute optimization.
        if (info.totalPages < kMaxPages)
            growInternalNode(node, entries, nodeStat, info);
        else
            splitInternalNode(node, entries, nodeStat, info);
        return;
    }
    PageID pageID = alloc(kPageSize * info.totalPages, info.blockID);
    freshParentEntry.blockID = pageID;
    write(newNode, pageID, 0, kPageSize * info.totalPages);

    // update parent nodes
    if (path.size() == 1) // update in root
        updateRoot(freshParentEntry);
    else  // update the parent internal node to point to the new node
        updateInternal(freshParentEntry);
}

template <typename K, typename V>
void BTree<K, V>::splitInternalNode(InternalNode<K, CompressionType>* node, const ChildEntry<K>* entries, const NodeStat& nodeStat, BlockInfo& info) {
    ChildEntry<K> parentEntry[2];
    auto leftBuffer = g_manager->getSiblingBuffer();
    auto rightBuffer = g_manager->getSiblingBuffer();

    if constexpr (SPLIT_POLICY == SPLIT_SMALL_MIGRATE) {
        using CompressedInternal = InternalNode<K, CompressionType>;

        // See splitLeafNode's identical comment: build RIGHT via a small, bounded convergence
        // loop, each attempt offering the TRUE tail slice matching the current requested size (so
        // LEFT/RIGHT partition the array contiguously, unlike a single over-offer which would take
        // the wrong end of the slice).
        int requestedRightSize = std::min(nodeStat.totalEntries,
                                           static_cast<int>(kSplitPages * CompressedInternal::kPageMaxCap));
        CompressedInternal* rightNode = nullptr;
        int rightCount = 0;
        bool converged = false;
        for (int attempt = 0; attempt < 8; ++attempt) {
            int start = nodeStat.totalEntries - requestedRightSize;
            rightNode = new (rightBuffer->getData()) CompressedInternal(kSplitPages);
            rightCount = rightNode->buildGreedy(rightBuffer, entries + start, requestedRightSize, parentEntry[1]);
            if (rightCount == requestedRightSize) {
                converged = true;
                break;
            }
            requestedRightSize = rightCount;
        }
        // The loop shrinks the request on every miss but needn't settle within its attempt budget:
        // when a codec's page size depends on the page's whole key range (frame of reference),
        // re-anchoring shifts page boundaries and the fit can keep dropping a few entries per
        // attempt. Exiting then would leave RIGHT built from the previous anchor -- not the true
        // tail -- silently losing the array's last entries. Rebuild it from the exact tail at the
        // final size with kMaxPages of room instead (buildGreedy trims unused pages); a slice that
        // nearly fit kSplitPages always fits that.
        if (!converged) {
            const int start = nodeStat.totalEntries - requestedRightSize;
            rightNode = new (rightBuffer->getData()) CompressedInternal(kMaxPages);
            rightCount = rightNode->buildGreedy(rightBuffer, entries + start, requestedRightSize, parentEntry[1]);
        }
        assert(rightCount == requestedRightSize && "RIGHT must hold exactly the tail slice LEFT doesn't");
        assert(rightCount > 0 && rightCount < nodeStat.totalEntries);

        // LEFT gets everything before that boundary, keeping its full kMaxPages page count via a
        // stat-driven build -- see splitLeafNode's identical comment for the fallback, and for why
        // a residual LEFT shortfall extends RIGHT (unconstrained) rather than asserting.
        const int leftCount = nodeStat.totalEntries - rightCount;
        NodeStat leftStat(kMaxPages, leftCount);
        adjustPageStats(leftStat, false);
        auto leftNode = new (leftBuffer->getData()) CompressedInternal(kMaxPages);
        int leftPlaced = leftCount;
        if (!leftNode->buildFromSortedEntries(leftBuffer, entries, parentEntry[0], leftStat)) {
            leftNode = new (leftBuffer->getData()) CompressedInternal(kMaxPages);
            leftPlaced = leftNode->buildGreedy(leftBuffer, entries, leftCount, parentEntry[0]);
        }
        if (leftPlaced < leftCount) {
            rightNode = new (rightBuffer->getData()) CompressedInternal(kMaxPages);
            rightCount = rightNode->buildGreedy(rightBuffer, entries + leftPlaced, nodeStat.totalEntries - leftPlaced, parentEntry[1]);
            assert(rightCount == nodeStat.totalEntries - leftPlaced && "right has a full kMaxPages of its own capacity -- it must place everything left didn't take");
        }

        const int leftNumPages = parentEntry[0].childPages;
        const int rightNumPages = parentEntry[1].childPages;

        PageID leftID = alloc(kPageSize * leftNumPages, info.blockID);
        PageID rightID = alloc(kPageSize * rightNumPages);
        parentEntry[0].blockID = leftID;
        parentEntry[1].blockID = rightID;
        write(leftNode, leftID, 0, kPageSize * leftNumPages);
        write(rightNode, rightID, 0, kPageSize * rightNumPages);
    }
    else {
        assert(SPLIT_POLICY == SPLIT_FULL);
        int leftCount = nodeStat.totalEntries / 2;
        int rightCount = nodeStat.totalEntries - leftCount;
        NodeStat leftStat(kMaxPages, leftCount), rightStat(kMaxPages, rightCount);
        adjustPageStats(leftStat, false);
        adjustPageStats(rightStat, false);

        auto leftNode = new (leftBuffer->getData()) InternalNode<K, CompressionType>(kMaxPages);
        const bool leftOk = leftNode->buildFromSortedEntries(leftBuffer, entries, parentEntry[0], leftStat);
        auto rightNode = new (rightBuffer->getData()) InternalNode<K, CompressionType>(kMaxPages);
        const bool rightOk = rightNode->buildFromSortedEntries(rightBuffer, entries + leftCount, parentEntry[1], rightStat);
        assert(leftOk && rightOk && "not enough aggregate capacity across two full-size split nodes for this data's actual compression ratio");

        PageID leftID = alloc(kPageSize * kMaxPages, info.blockID);
        PageID rightID = alloc(kPageSize * kMaxPages);
        parentEntry[0].blockID = leftID;
        parentEntry[1].blockID = rightID;
        write(leftNode, leftID, 0, kPageSize * kMaxPages);
        write(rightNode, rightID, 0, kPageSize * kMaxPages);
    }

    // update parent nodes
    if (path.size() == 1) // insert in root
        insertRoot(parentEntry[0], parentEntry[1]);
    else // update the parent internal node
        insertInternal(parentEntry[0], parentEntry[1]);
}

template <typename K, typename V>
void BTree<K, V>::updateRoot(const ChildEntry<K>& entry) {
    auto [info, buffer] = path.back();
    char* ptr = buffer->getData();
    assert(*reinterpret_cast<NodeType*>(ptr) == NodeType::ROOT);
    auto rootPage = reinterpret_cast<RootNode<K, CompressionType>*>(ptr);
    const int idx = rootPage->update(buffer, entry, info.entryIndex);
    if (idx >= 0) {
        write(rootPage, rootID, 0, kPageSize);
        return;
    }
    // A same-count update can still fail to fit if the replacement entry's key run recompresses
    // worse than the one it replaces. That escalates to splitRoot the same way insertRoot's overflow does, just with newEntry=nullptr
    // ("update in place, no count change" -- see splitRoot/collectData's nullable-newEntry
    // convention), reusing the same machinery instead of asserting on a case that is reachable
    // at scale.
    splitRoot(buffer, rootPage, entry, nullptr, info.entryIndex);
}

template <typename K, typename V>
void BTree<K, V>::insertRoot(const ChildEntry<K>& originalEntry, const ChildEntry<K>& newEntry) {
    auto [info, buffer] = path.back();
    char* ptr = buffer->getData();
    assert(*reinterpret_cast<NodeType*>(ptr) == NodeType::ROOT);
    auto rootPage = reinterpret_cast<RootNode<K, CompressionType>*>(ptr);
    if (!rootPage->isFull() && rootPage->updateAndInsert(buffer, originalEntry, newEntry, info.entryIndex)) {
        write(rootPage, rootID, 0, kPageSize);
        return;
    }
    splitRoot(buffer, rootPage, originalEntry, &newEntry, info.entryIndex);
}

template <typename K, typename V>
void BTree<K, V>::splitRoot(Buffer<K>* buffer, RootNode<K, CompressionType>* rootNode, const ChildEntry<K>& originalEntry, const ChildEntry<K>* newEntry, int targetIdx) {
    using CompressedRoot = RootNode<K, CompressionType>;
    ChildEntry<K> entries[CompressedRoot::kMaxCap]; // safe upper bound (see RootNode::kMaxCap)
    int count = rootNode->collectData(buffer, entries, originalEntry, newEntry, targetIdx);
    int leftCount = count / 2;
    int rightCount = count - leftCount;

    auto leftBuffer = g_manager->getSiblingBuffer();
    auto rightBuffer = g_manager->getSiblingBuffer();
    ChildEntry<K> parentEntry[2];
    InternalNode<K, CompressionType>* leftNode = nullptr;
    InternalNode<K, CompressionType>* rightNode = nullptr;
    bool leftOk = false, rightOk = false;
    // Starts at 1 page (the previously-only case, still what almost every real root split needs);
    // escalates (doubling, same shape as splitLeafNode/splitInternalNode's own fallback) only if
    // the data's real compression ratio doesn't let half of root's entries fit in one page --
    // reachable only at large scale with poorly-compressing keys (confirmed crash at
    // n=10,000,000 random keys). The count-driven buildFromSortedEntries overload already
    // supports arbitrary numPages internally (reads getNumPages() from the node); the bug was
    // purely that splitRoot never tried anything beyond numPages=1.
    for (size_t numPages = 1; ; numPages = std::min(numPages * 2, kMaxPages)) {
        leftNode = new (leftBuffer->getData()) InternalNode<K, CompressionType>(numPages);
        leftOk = leftNode->buildFromSortedEntries(leftBuffer, entries, leftCount, parentEntry[0]);
        rightNode = new (rightBuffer->getData()) InternalNode<K, CompressionType>(numPages);
        rightOk = rightNode->buildFromSortedEntries(rightBuffer, entries + leftCount, rightCount, parentEntry[1]);
        if ((leftOk && rightOk) || numPages >= kMaxPages)
            break;
    }
    assert(leftOk && rightOk && "root split's two new internal nodes don't have enough aggregate capacity (up to kMaxPages each) for this data's actual compression ratio");

    const int leftNumPages = parentEntry[0].childPages;
    const int rightNumPages = parentEntry[1].childPages;
    PageID leftID = alloc(kPageSize * leftNumPages);
    PageID rightID = alloc(kPageSize * rightNumPages);
    parentEntry[0].blockID = leftID;
    parentEntry[1].blockID = rightID;
    write(leftNode, leftID, 0, kPageSize * leftNumPages);
    write(rightNode, rightID, 0, kPageSize * rightNumPages);

    PageID newRootID = alloc(kPageSize, rootID);
    auto rootBuffer = g_manager->getSiblingBuffer();
    auto newRoot = new (rootBuffer->getData()) CompressedRoot(rootBuffer, parentEntry[0], parentEntry[1]);
    write(newRoot, newRootID, 0, kPageSize);
    rootID = newRootID;
    _height++;
}


template <typename K, typename V>
void BTree<K, V>::balanceLeafNode(Buffer<K>* buffer, const K& key, const V& value, BlockInfo& info) {
    char* page = buffer->getData();
    auto node = reinterpret_cast<LeafNode<K, V>*>(page);
    // maxPossibleEntries: the real, safe scratch-array bound. kFirstPageCap/kPageCap assume raw,
    // uncompressed per-entry size -- real compression can pack MORE entries per page than that
    // (see leaf_node.h's kFirstPageMaxCap/kPageMaxCap comment: count*sizeof(V) <= budget always
    // holds, regardless of compression ratio, since compressed key bytes can't be negative), so
    // sizing the scratch arrays with the nominal Cap constants could under-allocate and let
    // collectData write out of bounds.
    int maxPossibleEntries = LeafNode<K, V>::kFirstPageMaxCap + LeafNode<K, V>::kPageMaxCap * (info.totalPages - 1) + 1;
    // Heap-backed, not stack VLAs -- same reasoning as balanceInternalNode's entries vector: these
    // are bounded by maxPossibleEntries, which isn't reliably small (see that comment). K/V are
    // only 8 bytes each here (much smaller than ChildEntry<K>'s ~520), so this specific pair was
    // unlikely to overflow on its own, but kept consistent with the same safe-by-construction rule
    // rather than relying on a magnitude estimate that could shift if capacity constants change.
    std::vector<K> keys(maxPossibleEntries);
    std::vector<V> values(maxPossibleEntries);
    NodeStat nodeStat;

    if (info.totalPages < kMaxPages) { // consider growing the node if block has room for more pages
        if (info.totalPages > 1)
            read(page, info.blockID, 0, kPageSize * info.totalPages);
        node->collectData(buffer, nodeStat, keys.data(), values.data(), key, value, info.pageIndex, info.entryIndex);
        if constexpr (REBALANCE) {
            double nodeUtilization = node->currentLoadFactor();
            if (nodeUtilization < kNodeRedistributeThreshold) {
                redistributeLeafNode(node, keys.data(), values.data(), nodeStat, info);
                return;
            }
        }
        // grow as usual
        growLeafNode(node, keys.data(), values.data(), nodeStat, info);
    }
    else { // if the node is already at max capacity, need to split
        assert(info.totalPages == kMaxPages); // should only split when the node is at max capacity
        read(page, info.blockID, 0, kPageSize * kMaxPages);
        node->collectData(buffer, nodeStat, keys.data(), values.data(), key, value, info.pageIndex, info.entryIndex);
        if constexpr (REBALANCE) {
            double nodeUtilization = node->currentLoadFactor();
            if (nodeUtilization < kNodeRedistributeThreshold) {
                redistributeLeafNode(node, keys.data(), values.data(), nodeStat, info);
                return;
            }
        }
        // split as usual
        splitLeafNode(node, keys.data(), values.data(), nodeStat, info);
    }
}

template <typename K, typename V>
void BTree<K, V>::growLeafNode(LeafNode<K, V>* node, const K* keys, const V* values, const NodeStat& nodeStat, BlockInfo& info) {
    PageID nextID = node->getNext();
    int newNumPages = computeGrowNumPages(info.totalPages, nodeStat.totalEntries,
                                           LeafNode<K, V>::kFirstPageCap, LeafNode<K, V>::kPageCap);
    NodeStat newNodeStat(newNumPages, nodeStat.totalEntries);
    adjustPageStats(newNodeStat);
    auto buffer = g_manager->getSiblingBuffer();

    ChildEntry<K> parentEntry;
    auto newNode = new (buffer->getData()) LeafNode<K, V>(newNumPages, nextID);
    if (!newNode->buildFromSortedEntries(buffer, keys, values, parentEntry, newNodeStat)) {
        // Even after in-page redistribution, this data doesn't fit within newNumPages pages --
        // fall back to a full split instead (2x kMaxPages of aggregate capacity) rather than
        // building bespoke "retry with more pages" machinery. Nothing was allocated or written
        // yet, so there's nothing to undo.
        splitLeafNode(node, keys, values, nodeStat, info);
        return;
    }
    // childPages may be LESS than newNumPages if this data didn't actually need that many pages
    // (buildFromSortedEntries shrinks numPages in that case) -- allocate/write only what's real.
    assert(parentEntry.childPages <= newNumPages);
    const int actualNumPages = parentEntry.childPages;
    PageID newID = alloc(kPageSize * actualNumPages, info.blockID);
    parentEntry.blockID = newID;
    if (nextID == 0)
        parentEntry.setMaxKey(std::numeric_limits<K>::max());
    write(newNode, newID, 0, kPageSize * actualNumPages);

    // update parent nodes
    if (path.size() == 1) // update in root
        updateRoot(parentEntry);
    else  // update the parent internal node to point to the new node
        updateInternal(parentEntry);
}

template <typename K, typename V>
void BTree<K, V>::redistributeLeafNode(LeafNode<K, V>* node, const K* keys, const V* values, const NodeStat& nodeStat, BlockInfo& info) {
    PageID nextID = node->getNext();
    auto buffer = g_manager->getSiblingBuffer();
    NodeStat newNodeStat(nodeStat.numPages, nodeStat.totalEntries);
    if constexpr (BALANCE_POLICY == BALANCE_ADAPTIVE)
        adjustPageStats(newNodeStat, nodeStat);
    else
        adjustPageStats(newNodeStat);

    // `node` already holds every page's current on-disk content (read by the caller before
    // deciding to redistribute), so mutate it in place and only touch/write pages that actually
    // change, instead of unconditionally decoding and re-encoding every page the way a full
    // rebuild-from-scratch (buildFromSortedEntries on a fresh node) would.
    ChildEntry<K> parentEntry(info.blockID, info.totalPages);
    int firstChangedPage, lastChangedPage;
    if (node->redistributeInPlace(buffer, keys, values, parentEntry, nodeStat, newNodeStat, firstChangedPage, lastChangedPage)) {
        if (nextID == 0)
            parentEntry.setMaxKey(std::numeric_limits<K>::max());
        write(reinterpret_cast<char*>(node) + firstChangedPage * kPageSize, info.blockID, firstChangedPage,
              (lastChangedPage - firstChangedPage + 1) * kPageSize);
        if (path.size() == 1) // update in root
            updateRoot(parentEntry);
        else // update the parent internal node to point to the new node
            updateInternal(parentEntry);
        return;
    }

    // In-place redistribution couldn't fit some changed page even with a direct re-encode attempt
    // (this data's real compression ratio doesn't cooperate) -- fall back to a full
    // rebuild-from-scratch, which has its own robust carry/recovery machinery across all pages.
    ChildEntry<K> freshParentEntry;
    auto newNode = new (buffer->getData()) LeafNode<K, V>(info.totalPages, nextID);
    if (!newNode->buildFromSortedEntries(buffer, keys, values, freshParentEntry, newNodeStat)) {
        // Redistribution (same page count) couldn't fit even with recovery -- fall back to
        // whichever of grow/split would have applied without the redistribute optimization.
        if (info.totalPages < kMaxPages)
            growLeafNode(node, keys, values, nodeStat, info);
        else
            splitLeafNode(node, keys, values, nodeStat, info);
        return;
    }
    PageID pageID = alloc(kPageSize * info.totalPages, info.blockID);
    freshParentEntry.blockID = pageID;
    assert(pageID == info.blockID); // redistribution should happen within the same block
    if (nextID == 0)
        freshParentEntry.setMaxKey(std::numeric_limits<K>::max());
    write(newNode, pageID, 0, kPageSize * info.totalPages);

    // update parent nodes
    if (path.size() == 1) // update in root
        updateRoot(freshParentEntry);
    else  // update the parent internal node to point to the new node
        updateInternal(freshParentEntry);
}

template <typename K, typename V>
void BTree<K, V>::splitLeafNode(LeafNode<K, V>* node, const K* keys, const V* values, const NodeStat& nodeStat, BlockInfo& info) {
    PageID nextID = node->getNext();
    auto leftBuffer = g_manager->getSiblingBuffer();
    auto rightBuffer = g_manager->getSiblingBuffer();

    ChildEntry<K> parentEntry[2];

    if constexpr (SPLIT_POLICY == SPLIT_SMALL_MIGRATE) {
        // Build RIGHT via a small, bounded convergence loop. buildGreedy fills forward from
        // whatever slice it's given, so to get RIGHT = the true TAIL of the array (required for
        // LEFT/RIGHT to partition it contiguously), each attempt offers exactly the TRUE tail
        // slice matching the current requested size. kPageMaxCap is a proven safe upper bound
        // (count*sizeof(V) <= budget always holds, regardless of compression), so the first
        // request (kSplitPages*kPageMaxCap) is guaranteed to be more than kSplitPages pages could
        // ever hold -- if that exact tail slice doesn't fully fit (anchor-dependent compression
        // can differ slightly by position), shrink the request to whatever DID fit and retry at
        // the new, closer anchor. requestedSize only ever shrinks and is bounded below by 1, so
        // this converges in a handful of iterations -- cheap, since each attempt only rebuilds
        // RIGHT's small kSplitPages pages, not a near-full-size LEFT on every probe.
        int requestedRightSize = std::min(nodeStat.totalEntries,
                                           static_cast<int>(kSplitPages * LeafNode<K, V>::kPageMaxCap));
        LeafNode<K, V>* rightNode = nullptr;
        int rightCount = 0;
        bool converged = false;
        for (int attempt = 0; attempt < 8; ++attempt) {
            int start = nodeStat.totalEntries - requestedRightSize;
            rightNode = new (rightBuffer->getData()) LeafNode<K, V>(kSplitPages, nextID);
            rightCount = rightNode->buildGreedy(rightBuffer, keys + start, values + start, requestedRightSize, parentEntry[1]);
            if (rightCount == requestedRightSize) {
                converged = true;
                break; // exact tail slice fully fit -- converged
            }
            requestedRightSize = rightCount; // shrink to what actually fit, re-anchor, retry
        }
        // The loop shrinks the request on every miss but needn't settle within its attempt budget:
        // when a codec's page size depends on the page's whole key range (frame of reference),
        // re-anchoring shifts page boundaries and the fit can keep dropping a few entries per
        // attempt. Exiting then would leave RIGHT built from the previous anchor -- not the true
        // tail -- silently losing the array's last entries. Rebuild it from the exact tail at the
        // final size with kMaxPages of room instead (buildGreedy trims unused pages); a slice that
        // nearly fit kSplitPages always fits that.
        if (!converged) {
            const int start = nodeStat.totalEntries - requestedRightSize;
            rightNode = new (rightBuffer->getData()) LeafNode<K, V>(kMaxPages, nextID);
            rightCount = rightNode->buildGreedy(rightBuffer, keys + start, values + start, requestedRightSize, parentEntry[1]);
        }
        assert(rightCount == requestedRightSize && "RIGHT must hold exactly the tail slice LEFT doesn't");
        assert(rightCount > 0 && rightCount < nodeStat.totalEntries);

        // LEFT gets everything before that now-exact boundary, keeping its full kMaxPages page
        // count via a stat-driven build (real headroom for future inserts, same as before) --
        // falling back to unconstrained buildGreedy only if this exact-but-still-a-subset count
        // doesn't survive a fresh rebuild (LEFT is being asked to hold a subset via a DIFFERENT
        // algorithm than whatever built the original, which isn't guaranteed to succeed just
        // because the original, larger set fit; a search/escalation loop chasing an exact fit is
        // deliberately avoided here, since it would rebuild LEFT repeatedly).
        const int leftCount = nodeStat.totalEntries - rightCount;
        NodeStat leftStat(kMaxPages, leftCount);
        adjustPageStats(leftStat);
        auto leftNode = new (leftBuffer->getData()) LeafNode<K, V>(kMaxPages, /*next=*/0);
        int leftPlaced = leftCount;
        if (!leftNode->buildFromSortedEntries(leftBuffer, keys, values, parentEntry[0], leftStat)) {
            leftNode = new (leftBuffer->getData()) LeafNode<K, V>(kMaxPages, /*next=*/0);
            leftPlaced = leftNode->buildGreedy(leftBuffer, keys, values, leftCount, parentEntry[0]);
        }
        if (leftPlaced < leftCount) {
            // LEFT couldn't hold its whole assigned remainder even via unconstrained greedy (same
            // data-dependent shortfall risk as always -- being asked to hold a subset via a
            // DIFFERENT algorithm than whatever built the original isn't guaranteed to succeed just
            // because the original, larger set fit). RIGHT was sized for the common case, not a
            // hard cap -- extend it (unconstrained kMaxPages, same guaranteed-success pattern the
            // original code always used) to absorb whatever LEFT didn't take, rather than losing it
            // or asserting. Rare: only when LEFT's own real capacity falls short of totalEntries
            // minus RIGHT's (already minimal) share.
            rightNode = new (rightBuffer->getData()) LeafNode<K, V>(kMaxPages, nextID);
            rightCount = rightNode->buildGreedy(rightBuffer, keys + leftPlaced, values + leftPlaced,
                                                 nodeStat.totalEntries - leftPlaced, parentEntry[1]);
            assert(rightCount == nodeStat.totalEntries - leftPlaced && "right has a full kMaxPages of its own capacity -- it must place everything left didn't take");
        }

        const int leftNumPages = parentEntry[0].childPages;
        const int rightNumPages = parentEntry[1].childPages;

        PageID leftID = alloc(kPageSize * leftNumPages, info.blockID);
        PageID rightID = alloc(kPageSize * rightNumPages);
        assert(leftID != 0 && rightID != 0);
        assert(leftID == info.blockID); // split should happen within the same block
        leftNode->setNext(rightID);
        parentEntry[0].blockID = leftID;
        parentEntry[1].blockID = rightID;
        if (nextID == 0)
            parentEntry[1].setMaxKey(std::numeric_limits<K>::max());
        write(leftNode, leftID, 0, kPageSize * leftNumPages);
        write(rightNode, rightID, 0, kPageSize * rightNumPages);
    }
    else {
        assert(SPLIT_POLICY == SPLIT_FULL);
        // build plan
        int leftCount = nodeStat.totalEntries / 2;
        int rightCount = nodeStat.totalEntries - leftCount;
        NodeStat leftStat(nodeStat.numPages, leftCount);
        NodeStat rightStat(nodeStat.numPages, rightCount);
        adjustPageStats(leftStat);
        adjustPageStats(rightStat);

        // left's `next` is patched in below once rightID is known -- deferring both allocations
        // until after a successful build means nothing gets allocated only to be discarded if this
        // is itself a fallback from a failed grow/redistribute attempt.
        auto leftNode = new (leftBuffer->getData()) LeafNode<K, V>(kMaxPages, /*next=*/0);
        const bool leftOk = leftNode->buildFromSortedEntries(leftBuffer, keys, values, parentEntry[0], leftStat);
        auto rightNode = new (rightBuffer->getData()) LeafNode<K, V>(kMaxPages, nextID);
        const bool rightOk = rightNode->buildFromSortedEntries(rightBuffer, keys + leftCount, values + leftCount, parentEntry[1], rightStat);
        assert(leftOk && rightOk && "not enough aggregate capacity across two full-size split nodes for this data's actual compression ratio");

        PageID leftID = alloc(kPageSize * kMaxPages, info.blockID);
        PageID rightID = alloc(kPageSize * kMaxPages);
        assert(leftID != 0 && rightID != 0);
        assert(leftID == info.blockID); // split should happen within the same block
        leftNode->setNext(rightID);
        parentEntry[0].blockID = leftID;
        parentEntry[1].blockID = rightID;
        if (nextID == 0)
            parentEntry[1].setMaxKey(std::numeric_limits<K>::max());
        write(leftNode, leftID, 0, kPageSize * kMaxPages);
        write(rightNode, rightID, 0, kPageSize * kMaxPages);
    }

    // update parent nodes
    if (path.size() == 1) // insert in root
        insertRoot(parentEntry[0], parentEntry[1]);
    else // update the parent internal node to point to the new nodes
        insertInternal(parentEntry[0], parentEntry[1]);
}

// fair adjustment (newNumPages >= stat.numPages)
template <typename K, typename V>
void BTree<K, V>::adjustPageStats(NodeStat& newStat, bool isLeaf) {
    // Leaf ceiling uses kFirstPageMaxCap/kPageMaxCap, not the nominal kFirstPageCap/kPageCap:
    // this hint must be able to sum to totalEntries even when real compression packs more entries
    // per page than the nominal raw-size assumption allows for (see leaf_node.h's MaxCap comment
    // -- count*sizeof(V) <= budget always holds, regardless of compression ratio, so it's a valid
    // ceiling). buildFromSortedEntries treats this as a starting guess and verifies the real fit,
    // backing off on overflow -- the ceiling just has to be high enough to never structurally fall
    // short across all pages. Internal nodes use the same reasoning now that they're compressed
    // too (kFirstPageMaxCap/kPageMaxCap there, not their own nominal Cap).
    using CompressedInternal = InternalNode<K, CompressionType>;
    int firstPageCap = isLeaf ? LeafNode<K, V>::kFirstPageMaxCap : CompressedInternal::kFirstPageMaxCap;
    int pageCap = isLeaf ? LeafNode<K, V>::kPageMaxCap : CompressedInternal::kPageMaxCap;

    int newNumPages = newStat.numPages;
    int numRemainingEntries = newStat.totalEntries;
    for (int i = 0; i < newNumPages; ++i) {
        int slotLeft = newNumPages - i;
        int target = (numRemainingEntries + slotLeft - 1) / slotLeft; // ceil
        newStat.page[i] = std::min(target, (i == 0) ? firstPageCap : pageCap);
        numRemainingEntries -= newStat.page[i];
    }
    assert(numRemainingEntries == 0);
}

// BALANCE_ADAPTIVE: diffusion-based redistribution toward a locality-packed target, gated by
// kNodeRedistributeThreshold so pages already well-packed are left alone. Ported directly from
// poco_tree's adjustPageStats -- the same count-based NodeStat::page[]/cap model applies here,
// since kFirstPageMaxCap/kPageMaxCap is a safe count ceiling regardless of compression ratio (see
// the FAIR overload's comment above). Unlike the uncompressed version, a target up to cap here is
// only a hint, not a guarantee -- buildFromSortedEntries may still fail to fit it if real
// compressed sizes run larger than assumed, but that risk already exists identically under FAIR
// and is already handled by the grow/split fallback at every call site.
//
// hot = nodeStat.overFlowPage is the page that received the pending insert/update (set in
// collectData); every other page is classified "frozen" (already >= threshold utilized, left
// alone) or "eligible" (greedily packed toward its own cap, reserving a floor of 1 entry each).
// Eligible pages absorb the surplus first; frozen pages act as a fallback spillover only if
// eligible pages can't absorb it all (needed to preserve the same worst-case cap-safety bound as
// a hard freeze would break -- see poco_tree's identical comment for the full argument). The
// hotspot absorbs whatever's left. A convex combination of two values in [0, cap] is itself in
// [0, cap], so newStat.page[i] never needs clamping beyond the min() below.
template <typename K, typename V>
void BTree<K, V>::adjustPageStats(NodeStat& newStat, const NodeStat& nodeStat, bool isLeaf) {
    using CompressedInternal = InternalNode<K, CompressionType>;
    int firstPageCap = isLeaf ? LeafNode<K, V>::kFirstPageMaxCap : CompressedInternal::kFirstPageMaxCap;
    int pageCap = isLeaf ? LeafNode<K, V>::kPageMaxCap : CompressedInternal::kPageMaxCap;
    int numPages = nodeStat.numPages;
    int hot = nodeStat.overFlowPage;
    assert(hot >= 0 && hot < numPages);

    assert(nodeStat.totalEntries >= numPages);
    bool frozen[numPages];
    int target[numPages];
    int sumFrozen = 0, numEligible = 0;
    for (int i = 0; i < numPages; ++i) {
        if (i == hot) { frozen[i] = false; continue; }
        int cap = (i == 0) ? firstPageCap : pageCap;
        frozen[i] = static_cast<float>(nodeStat.page[i]) / cap >= kNodeRedistributeThreshold;
        if (frozen[i]) {
            target[i] = nodeStat.page[i]; // fixed unless the fallback below spills into it
            sumFrozen += nodeStat.page[i];
        } else {
            ++numEligible;
        }
    }

    float frac[numPages];
    int sumFloor = 0;
    int surplus = nodeStat.totalEntries - sumFrozen - 1 - numEligible;
    for (int i = 0; i < numPages; ++i) {
        if (i == hot || frozen[i]) continue;
        int cap = (i == 0) ? firstPageCap : pageCap;
        int extra = std::min(cap - 1, surplus);
        target[i] = 1 + extra;
        surplus -= extra;
        float raw = (1.0f - kAdaptiveRedistributeAlpha) * nodeStat.page[i] + kAdaptiveRedistributeAlpha * target[i];
        int floorVal = std::min(static_cast<int>(raw), cap);
        newStat.page[i] = floorVal;
        frac[i] = (floorVal < cap) ? (raw - floorVal) : -1.0f; // -1: already at cap, excluded from top-up
        sumFloor += floorVal;
    }
    if (surplus > 0) { // fallback: eligible pages couldn't absorb it all, spill into frozen ones
        for (int i = 0; i < numPages; ++i) {
            if (i == hot || !frozen[i]) continue;
            int cap = (i == 0) ? firstPageCap : pageCap;
            int extra = std::min(cap - target[i], surplus);
            target[i] += extra;
            surplus -= extra;
        }
    }
    target[hot] = 1 + surplus;

    for (int i = 0; i < numPages; ++i) {
        if (!(i == hot || frozen[i])) continue; // eligible pages were already finished above
        int cap = (i == 0) ? firstPageCap : pageCap;
        float raw = (1.0f - kAdaptiveRedistributeAlpha) * nodeStat.page[i] + kAdaptiveRedistributeAlpha * target[i];
        int floorVal = std::min(static_cast<int>(raw), cap);
        newStat.page[i] = floorVal;
        frac[i] = (floorVal < cap) ? (raw - floorVal) : -1.0f;
        sumFloor += floorVal;
    }

    // largest-remainder method: pick the `remainder` pages with the largest fractional part via
    // partial_sort, bounded by O(numPages log remainder) regardless of how large remainder gets.
    int remainder = nodeStat.totalEntries - sumFloor;
    if (remainder > 0) {
        int idx[numPages];
        for (int i = 0; i < numPages; ++i) idx[i] = i;
        std::partial_sort(idx, idx + remainder, idx + numPages,
                           [&frac](int a, int b) { return frac[a] > frac[b]; });
        for (int i = 0; i < remainder; ++i) {
            assert(frac[idx[i]] >= 0.0f);
            newStat.page[idx[i]]++;
        }
    }
}

template <typename K, typename V>
void BTree<K, V>::sanityCheck() {
    alignas(kBlockSize) char block[kBlockSize];
    read(block, rootID, 0, kPageSize);
    auto* root = reinterpret_cast<RootNode<K, CompressionType>*>(block);
    assert(root->getType() == NodeType::ROOT);
    auto scratchBuffer = g_manager->getCurrentBuffer();
    root->sanityCheck(scratchBuffer);
    std::queue<PageID> children;
    for (int childIdx = 0; childIdx < root->getCount(); ++childIdx)
        children.push(root->getChild(childIdx));

    bool visitedLeaf = false;
    while (!children.empty()) {
        const PageID blockID = children.front();
        children.pop();
        read(block, blockID, 0, kPageSize * kMaxPages);
        auto type = *reinterpret_cast<NodeType*>(block);
        assert(type == NodeType::INTERNAL || type == NodeType::LEAF);
        if (type == NodeType::INTERNAL) {
            auto* internal = reinterpret_cast<const InternalNode<K, CompressionType>*>(block);
            assert(!visitedLeaf);
            internal->sanityCheck(scratchBuffer);
            for (int childIdx = 0; childIdx < internal->getCount(); ++childIdx)
                children.push(internal->getChild(childIdx));
        }
        else {
            assert(type == NodeType::LEAF);
            auto* leaf = reinterpret_cast<const LeafNode<K, V>*>(block);
            leaf->sanityCheck(scratchBuffer);
            visitedLeaf = true;
        }
    }
}

template <typename K, typename V>
size_t BTree<K, V>::getNodeSize(PageID blockID) {
    return getAllocatedPages(getOffset(blockID)) * kPageSize;
}

template <typename K, typename V>
size_t BTree<K, V>::getAllocatedPages(Offset offset) {
    return sm.getAllocatedPages(offset);
}

template <typename K, typename V>
void BTree<K, V>::write(Node* node, PageID blockID, int pageIdx, size_t size) {
    sm.write(reinterpret_cast<char*>(node), getOffset(blockID) + pageIdx * kPageSize, size);
}

template <typename K, typename V>
void BTree<K, V>::write(char* ptr, PageID blockID, int pageIdx, size_t size) {
    sm.write(ptr, getOffset(blockID) + pageIdx * kPageSize, size);
}

template <typename K, typename V>
void BTree<K, V>::read(char* buffer, PageID blockID, int pageIdx, size_t size) {
    sm.read(buffer, getOffset(blockID) + pageIdx * kPageSize, size);
}

template <typename K, typename V>
Buffer<K>* BTree<K, V>::read(PageID blockID, int pageIdx, size_t size) {
    auto* buffer = g_manager->getNextBuffer();
    sm.read(buffer->getData(), getOffset(blockID) + pageIdx * kPageSize, size);
    return buffer;
}

template <typename K, typename V>
Offset BTree<K, V>::getOffset(PageID blockID) {
    return pageTable.get(blockID);
}

template <typename K, typename V>
PageID BTree<K, V>::alloc(size_t size, PageID blockID) {
    if (blockID == -1)
        blockID = pageTable.getNextPageID();
    Offset offset = pageTable.set(blockID, sm.alloc(size));
    if (offset > 0)
        free(offset);
    return blockID;
}

template <typename K, typename V>
double BTree<K, V>::utilization() {
    // Real, byte-accurate utilization -- sums each page's actual used/budget bytes (via the node
    // types' getByteUsage(), the same real-byte accounting isFull()/currentLoadFactor() use)
    // instead of a nominal, pre-compression entry count. The old version compared usedEntries
    // against a nominal per-page cap (kPageCap/kFirstPageCap/kPageCap, all assuming raw,
    // uncompressed per-entry size) -- wildly wrong once compression is accounted for, and the
    // reason this metric routinely printed >100%.
    std::vector<double> utilizations;
    std::queue<PageID> pending;
    alignas(kBlockSize) char block[kBlockSize];

    uint64_t globalUsedBytes = 0;
    uint64_t globalBudgetBytes = 0;
    pending.push(rootID);
    while (!pending.empty()) {
        uint64_t usedBytes = 0;
        uint64_t budgetBytes = 0;
        std::queue<PageID> temp;
        do {
            PageID blockID = pending.front();
            pending.pop();
            read(block, blockID, 0, kPageSize * kMaxPages);
            auto type = *reinterpret_cast<NodeType*>(block);
            size_t used, budget;
            if (type == NodeType::ROOT) {
                auto* root = reinterpret_cast<RootNode<K, CompressionType>*>(block);
                root->getByteUsage(used, budget);
                usedBytes += used;
                budgetBytes += budget;
                int count = root->getCount();
                for (int childIdx = 0; childIdx < count; ++childIdx)
                    temp.push(root->getChild(childIdx));
            }
            else if (type == NodeType::INTERNAL) {
                auto* internal = reinterpret_cast<InternalNode<K, CompressionType>*>(block);
                internal->getByteUsage(used, budget);
                usedBytes += used;
                budgetBytes += budget;
                int count = internal->getCount();
                for (int childIdx = 0; childIdx < count; ++childIdx)
                    temp.push(internal->getChild(childIdx));
            }
            else {
                auto* leaf = reinterpret_cast<LeafNode<K, V>*>(block);
                leaf->getByteUsage(used, budget);
                usedBytes += used;
                budgetBytes += budget;
            }
        } while(!pending.empty());
        globalUsedBytes += usedBytes;
        globalBudgetBytes += budgetBytes;
        double util = budgetBytes > 0 ? static_cast<double>(usedBytes) / budgetBytes : 0.0;
        utilizations.push_back(util);
        pending = std::move(temp);
    }

    for (int i=0; i<utilizations.size(); ++i)
        std::cout << "Level " << i << " Utilization: " << utilizations[i] * 100 << "%\n";
    return globalBudgetBytes > 0 ? static_cast<double>(globalUsedBytes) / globalBudgetBytes : 0.0;
}

// Diagnostic -- see tree.h. Mirrors utilization()'s BFS traversal, but instead of byte
// usage, tallies pageKeyCountAt() (the flat key count a single seek() call at that page actually
// walks) across every internal/root page visited, per level. Leaves are skipped -- leaves store
// real keys 1:1 in both this tree and btree_compressed, so leaf-level seek() cost isn't part of
// the structural comparison this is measuring.
template <typename K, typename V>
void BTree<K, V>::printSeekKeyStats() {
    std::vector<std::vector<uint32_t>> perLevelKeyCounts;
    std::queue<PageID> pending;
    alignas(kBlockSize) char block[kBlockSize];

    pending.push(rootID);
    while (!pending.empty()) {
        std::queue<PageID> temp;
        std::vector<uint32_t> keyCounts;
        do {
            PageID blockID = pending.front();
            pending.pop();
            read(block, blockID, 0, kPageSize * kMaxPages);
            auto type = *reinterpret_cast<NodeType*>(block);
            if (type == NodeType::ROOT) {
                auto* root = reinterpret_cast<RootNode<K, CompressionType>*>(block);
                keyCounts.push_back(root->getKeyCount()); // RootNode is always exactly one page
                int count = root->getCount();
                for (int childIdx = 0; childIdx < count; ++childIdx)
                    temp.push(root->getChild(childIdx));
            }
            else if (type == NodeType::INTERNAL) {
                auto* internal = reinterpret_cast<InternalNode<K, CompressionType>*>(block);
                for (int p = 0; p < internal->getNumPages(); ++p)
                    keyCounts.push_back(InternalNode<K, CompressionType>::pageKeyCountAt(block, p));
                int count = internal->getCount();
                for (int childIdx = 0; childIdx < count; ++childIdx)
                    temp.push(internal->getChild(childIdx));
            }
            // LEAF: not tallied, see comment above.
        } while (!pending.empty());
        if (!keyCounts.empty())
            perLevelKeyCounts.push_back(std::move(keyCounts));
        pending = std::move(temp);
    }

    for (size_t lvl = 0; lvl < perLevelKeyCounts.size(); ++lvl) {
        auto& v = perLevelKeyCounts[lvl];
        uint64_t sum = 0;
        uint32_t mn = v[0], mx = v[0];
        for (auto x : v) { sum += x; mn = std::min(mn, x); mx = std::max(mx, x); }
        std::cout << "  [seekKeyStats] Level " << lvl << ": pages=" << v.size()
                   << " minKeys=" << mn << " avgKeys=" << (double)sum / v.size()
                   << " maxKeys=" << mx << "\n";
    }
}

template <typename K, typename V>
void BTree<K, V>::free(Offset offset) {
    sm.free(offset);
}

template <typename K, typename V>
std::vector<LevelKeyStats> BTree<K, V>::keyStats() {
    // Same level-by-level BFS as utilization(). The root is always one page; internal and leaf
    // nodes span getNumPages() pages each.
    std::vector<LevelKeyStats> levels;
    std::queue<PageID> pending;
    alignas(kBlockSize) char block[kBlockSize];

    pending.push(rootID);
    while (!pending.empty()) {
        LevelKeyStats level{false, 0, 0, 0};
        std::queue<PageID> temp;
        do {
            PageID blockID = pending.front();
            pending.pop();
            read(block, blockID, 0, kPageSize * kMaxPages);
            auto type = *reinterpret_cast<NodeType*>(block);
            level.nodes++;
            if (type == NodeType::ROOT) {
                auto* root = reinterpret_cast<RootNode<K, CompressionType>*>(block);
                int count = root->getCount();
                level.pages += 1;
                level.entries += count;
                for (int childIdx = 0; childIdx < count; ++childIdx)
                    temp.push(root->getChild(childIdx));
            }
            else if (type == NodeType::INTERNAL) {
                auto* internal = reinterpret_cast<InternalNode<K, CompressionType>*>(block);
                int count = internal->getCount();
                level.pages += internal->getNumPages();
                level.entries += count;
                for (int childIdx = 0; childIdx < count; ++childIdx)
                    temp.push(internal->getChild(childIdx));
            }
            else {
                auto* leaf = reinterpret_cast<LeafNode<K, V>*>(block);
                level.leaf = true;
                level.pages += leaf->getNumPages();
                level.entries += leaf->getCount();
            }
        } while (!pending.empty());
        levels.push_back(level);
        pending = std::move(temp);
    }
    return levels;
}

template class BTree<Key, Value>;

} // namespace PocoTreeCompressed
