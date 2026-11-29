#include "system/manager.h"
#include "index/poco_tree/tree.h"
#include "index/poco_tree/leaf_node.h"
#include "index/poco_tree/internal_node.h"
#include "index/poco_tree/root_node.h"
#include "system/file.h"
#include "system/buffer_pool.h"
#include "util/buffer.h"

#include <iostream>
#include <iomanip>
#include <algorithm>
#include <limits>
#include <tuple>
#include <unordered_set>
#include <vector>

namespace PocoTree {
thread_local std::vector<std::pair<BlockInfo, char*>> path;

#ifdef SMO_STATS
// Entries that keep their page index across a re-layout of the same sorted entry list: old layout
// oldPages[0..oldN), new layout newPages[0..newN) (the new one may cover only a prefix, e.g. a
// split's left half). An entry of rank r stays iff its old and new page index are equal.
static uint64_t smoStayedEntries(const int* oldPages, int oldN, const int* newPages, int newN) {
    uint64_t stayed = 0;
    int o0 = 0, n0 = 0;
    for (int q = 0; q < std::min(oldN, newN); ++q) {
        const int o1 = o0 + oldPages[q], n1 = n0 + newPages[q];
        stayed += std::max(0, std::min(o1, n1) - std::max(o0, n0));
        o0 = o1; n0 = n1;
    }
    return stayed;
}
#endif



template <typename K, typename V>
BTree<K, V>::BTree(std::string indexFile, bool truncate) 
    : sm(indexFile, truncate), rootID(-1), _height(0) {
    init(truncate);
}

template <typename K, typename V>
void BTree<K, V>::init(bool truncate) {
    // alignas(kBlockSize) char block[kBlockSize];
    // // TODO: rebuild page table to recover from existing file if not truncating

    // std::cout << "init new tree" << std::endl;
    // rootID = alloc(kPageSize);
    // auto numLeafPages = kNumInitialPages;
    // const PageID leafID = alloc(numLeafPages * kPageSize);
    // assert(leafID != 0);

    // auto* leafNode = new (block) LeafNode<K, V>(numLeafPages);
    // write(block, leafID, 0, numLeafPages * kPageSize);

    // auto* rootNode = new (block) RootNode<K>(leafID);
    // write(block, rootID, 0, kPageSize);

}

template <typename K, typename V>
void BTree<K, V>::bulkLoad(std::vector<std::pair<K, V>>& data) {
    if (data.empty())
        return;

    _height = 1;
    // we assume data is already sorted and there is no dupliate key
    auto planNodes = [&](size_t totalEntries, 
                         size_t firstTarget, size_t restTarget,
                         size_t firstCap, size_t restCap) {
        std::vector<std::vector<int>> plans;
        if (totalEntries == 0)
            return plans;

        size_t maxTargetPerNode = firstTarget + restTarget * (kMaxPages - 1);
        const size_t nodeCount = std::max<size_t>(1, (totalEntries + maxTargetPerNode - 1) / maxTargetPerNode);
        const size_t baseCount = totalEntries / nodeCount;
        const size_t remainder = totalEntries % nodeCount;
        plans.reserve(nodeCount);

        for (size_t nodeIdx = 0; nodeIdx < nodeCount; ++nodeIdx) {
            const size_t nodeEntries = baseCount + (nodeIdx < remainder ? 1 : 0);
            size_t pages = 1;
            size_t targetCapacity = firstTarget;
            while (pages < kMaxPages && nodeEntries > targetCapacity) {
                ++pages;
                targetCapacity += restTarget;
            }

            std::vector<int> pageCounts(pages, 0);
            size_t remaining = nodeEntries;
            for (size_t pageIdx = 0; pageIdx < pages; ++pageIdx) {
                const size_t pagesLeft = pages - pageIdx;
                const size_t cap = (pageIdx == 0) ? firstCap : restCap;
                size_t take = (remaining + pagesLeft - 1) / pagesLeft;
                take = std::min(take, cap);
                pageCounts[pageIdx] = static_cast<int>(take);
                remaining -= take;
            }
            assert(remaining == 0);
            plans.push_back(std::move(pageCounts));
        }
        return plans;
    };

    auto countPlanEntries = [](const std::vector<int>& pageCounts) -> size_t {
        size_t total = 0;
        for (int cnt : pageCounts)
            total += cnt;
        return total;
    };

    const size_t leafFirstTarget = LeafNode<K, V>::kFirstPageCap * kLoadFactor;
    const size_t leafRestTarget = LeafNode<K, V>::kPageCap * kLoadFactor;
    auto leafPlans = planNodes(data.size(),
                               leafFirstTarget, leafRestTarget, 
                               LeafNode<K, V>::kFirstPageCap, LeafNode<K, V>::kPageCap); 

    alignas(kBlockSize) char block[kBlockSize];
    rootID = alloc(kPageSize);
    assert(rootID != 0);
    auto rootOffset = pageTable.get(rootID);
    assert(rootOffset == 0);

    std::vector<PageID> leafIDs(leafPlans.size());
    for (size_t i = 0; i < leafPlans.size(); ++i) {
        leafIDs[i] = alloc(leafPlans[i].size() * kPageSize);
        assert(leafIDs[i] != 0);
        auto offset = pageTable.get(leafIDs[i]);
        assert(offset != 0);
    }

    std::vector<ChildEntry<K>> levelEntries;
    levelEntries.reserve(leafPlans.size());

    size_t cursor = 0;
    for (size_t i = 0; i < leafPlans.size(); ++i) {
        const uint64_t nextID = (i + 1 < leafIDs.size()) ? leafIDs[i + 1] : 0;
        auto* leaf = new (block) LeafNode<K, V>(leafPlans[i].size(), nextID);
        const size_t nodeEntries = countPlanEntries(leafPlans[i]);
        leaf->buildFromSortedEntries(data.data() + cursor, leafPlans[i]);
        write(block, leafIDs[i], 0, leaf->getNumPages() * kPageSize);
        auto entry = makeChildEntry(leafIDs[i], leaf);
        if (nextID == 0) // rightmost
            entry.keys[entry.childPages - 1] = std::numeric_limits<K>::max();
        levelEntries.push_back(entry);
        cursor += nodeEntries;
    }

    const size_t internalFirstTarget = InternalNode<K>::kFirstPageCap * kLoadFactor;
    const size_t internalRestTarget = InternalNode<K>::kPageCap * kLoadFactor;
    while (levelEntries.size() > InternalNode<K>::kFirstPageCap) {
        auto nodePlans = planNodes(levelEntries.size(),
                                   internalFirstTarget, internalRestTarget,
                                   InternalNode<K>::kFirstPageCap, InternalNode<K>::kPageCap);
        std::vector<PageID> pageIDs(nodePlans.size());
        for (size_t i = 0; i < nodePlans.size(); ++i) {
            pageIDs[i] = alloc(nodePlans[i].size() * kPageSize);
            assert(pageIDs[i] != 0);
        }

        std::vector<ChildEntry<K>> parentEntries;
        parentEntries.reserve(nodePlans.size());
        size_t childCursor = 0;
        for (size_t i = 0; i < nodePlans.size(); ++i) {
            auto* node = new (block) InternalNode<K>(nodePlans[i].size());
            const size_t nodeChildren = countPlanEntries(nodePlans[i]);
            node->buildFromSortedEntries(levelEntries.data() + childCursor, nodePlans[i]);
            write(block, pageIDs[i], 0, node->getNumPages() * kPageSize);
            parentEntries.push_back(makeChildEntry(pageIDs[i], node));
            childCursor += nodeChildren;
        }
        levelEntries.swap(parentEntries);
        _height++;
    }

    assert(levelEntries.size() <= RootNode<K>::kPageCap);
    auto* rootNode = new (block) RootNode<K>();
    rootNode->buildFromSortedEntries(levelEntries.data(), levelEntries.size());
    write(block, rootID, 0, kPageSize);
    _height++;
}

template <typename K, typename V>
bool BTree<K, V>::insert(const K& key, const V& value) {
    path.clear();
    auto ptr = read(rootID, 0, kPageSize);
    auto rootNode = reinterpret_cast<RootNode<K>*>(ptr);
    auto type = rootNode->getType();
    assert(type == NodeType::ROOT);
    BlockInfo info;
    path.push_back({info, ptr});
    path.back().first.entryIndex = rootNode->lowerBound(key, info);

    while (true) { // traverse down the tree
        assert(info.blockID >= 0);
        assert(info.pageIndex >= 0);
        ptr = read(info.blockID, info.pageIndex, kPageSize);
        type = *reinterpret_cast<NodeType*>(ptr);
        if (type == NodeType::LEAF)
            break;
        assert(type == NodeType::INTERNAL);
        path.push_back({info, ptr});
        path.back().first.entryIndex = InternalNode<K>::lowerBound(ptr, key, info);
    }

    assert(type == NodeType::LEAF);
    if (!LeafNode<K, V>::isPageFull(ptr, info.pageIndex)) {
        bool inserted = LeafNode<K, V>::insert(ptr, key, value, info);
        write(ptr, info.blockID, info.pageIndex, kPageSize);
        return inserted;
    }
    // grow, split or redistribute
    // update should have been detected above
    balanceLeafNode(ptr, key, value, info); 
    return true;
}

template <typename K, typename V>
bool BTree<K, V>::find(const K& key, V& value) {
    char* page = cachedRead(rootID, 0);
    auto* root = reinterpret_cast<RootNode<K>*>(page);
    auto type = root->getType();
    assert(type == NodeType::ROOT);

    BlockInfo info;
    root->lowerBound(key, info);

    while(true) {
        page = cachedRead(info.blockID, info.pageIndex);
        type = *reinterpret_cast<NodeType*>(page);
        if (type == NodeType::LEAF)
            break;
        assert(type == NodeType::INTERNAL);
        InternalNode<K>::lowerBound(page, key, info);
    }
    return LeafNode<K, V>::search(page, key, value, info);
}

template <typename K, typename V>
int BTree<K, V>::scan(const K& key, int num, std::vector<V>& results) {
    if (num <= 0) return 0;
    // `block` backs only the freshly-read (cache-miss) pages of the leaf-reading phase now --
    // separate from `current` (the root/internal phase's pointer, which may point into
    // g_bufferPool's own storage) since a cached single-page pointer can't serve a later
    // multi-page leaf read in place. `pages`/`fresh` are gatherLeafPages()'s per-page scatter-
    // gather output for whichever leaf span is currently held (hit pages point into the pool
    // itself, miss pages point into `block`); `curBlockID`/`curPageIdx` track which span that is,
    // purely so the deferred cacheLeafPages() call below knows what to cache.
    alignas(kBlockSize) char block[kBlockSize];
    char* pages[kMaxPages];
    bool fresh[kMaxPages];
    PageID curBlockID = 0;
    int curPageIdx = 0;
    char* current = cachedRead(rootID, 0);
    auto* root = reinterpret_cast<RootNode<K>*>(current);
    auto type = root->getType();
    assert(type == NodeType::ROOT);
    int level = getHeight() - 1;
    BlockInfo info;
    ScanHint<K> hint;
    root->lowerBoundScan(key, info, hint);

    // estimate how many consecutive pages are worth fetching in one I/O for `remaining`
    // entries, given the page we'd start at (page 0 has a smaller capacity than the rest).
    // Uses kLoadFactor to approximate real per-page occupancy instead of raw capacity, so the
    // estimate tracks how full pages actually tend to be rather than their theoretical max.
    const size_t kEffFirstPageCap =
        std::max<size_t>(1, static_cast<size_t>(LeafNode<K, V>::kFirstPageCap * kLoadFactor));
    const size_t kEffPageCap =
        std::max<size_t>(1, static_cast<size_t>(LeafNode<K, V>::kPageCap * kLoadFactor));
    auto pagesEstimate = [kEffFirstPageCap, kEffPageCap](int remaining, int startPageIndex) -> int {
        if (startPageIndex == 0) {
            if (remaining <= static_cast<int>(kEffFirstPageCap))
                return 1;
            int rest = remaining - static_cast<int>(kEffFirstPageCap);
            return 1 + (rest + static_cast<int>(kEffPageCap) - 1) / static_cast<int>(kEffPageCap);
        }
        return (remaining + static_cast<int>(kEffPageCap) - 1) / static_cast<int>(kEffPageCap);
    };

    int numPagesLoaded = 1;
    while (level > 0) {
        if (level == 1) { // next read lands on the leaf: size it to the demand estimate --
                           // cacheable too, via gatherLeafPages's scatter-gather
                           // (read() alone can't represent a multi-page span). `pages` (not
                           // `current`) takes over as the live result from here on.
            numPagesLoaded = std::min(pagesEstimate(num, info.pageIndex), info.totalPages - info.pageIndex);
            gatherLeafPages(pages, fresh, block, info.blockID, info.pageIndex, numPagesLoaded);
            curBlockID = info.blockID;
            curPageIdx = info.pageIndex;
            current = pages[0];
        } else { // internal page, always exactly one page -- cache-eligible
            numPagesLoaded = 1;
            current = cachedRead(info.blockID, info.pageIndex);
        }
        level--;
        type = *reinterpret_cast<NodeType*>(current);
        if (type == NodeType::LEAF)
            break;
        assert(type == NodeType::INTERNAL);
        InternalNode<K>::scan(current, key, info, hint);
    }

    type = *reinterpret_cast<NodeType*>(pages[0]);
    assert(type == NodeType::LEAF);
    assert(level == 0);
    // if accessing the first page, better to save block metadata for the block to avoid loading the first page again
    if (info.pageIndex == 0 && info.nextBlockID == 0) {
        info.nextBlockID = reinterpret_cast<LeafNode<K, V>*>(pages[0])->getNext();
        if (info.nextBlockID == 0)
            info.rightmostBlock = true;
    }

    int count = 0;
    size_t knownFutureIdx = 0;
    while (true) {
        int cnt = LeafNode<K, V>::scan(pages, key, results, num - count, numPagesLoaded, info);
        cacheLeafPages(pages, fresh, curBlockID, curPageIdx, numPagesLoaded); // pages[] fully
            // consumed above -- safe to cache its fresh pages now, before gathering the next span
        count += cnt;
        if (count == num) break;

        PageID nextID = 0;
        int pagesRemaining = info.totalPages - info.pageIndex - numPagesLoaded;
        int numPagesToLoad = 1;
        if (pagesRemaining > 0) { // next pages exist in this block
            numPagesToLoad = std::min(pagesEstimate(num - count, info.pageIndex + numPagesLoaded), pagesRemaining);
            nextID = info.blockID;
            gatherLeafPages(pages, fresh, block, nextID, info.pageIndex + numPagesLoaded, numPagesToLoad);
            curBlockID = nextID;
            curPageIdx = info.pageIndex + numPagesLoaded;

            // update block info for the loaded pages
            info.pageIndex += numPagesLoaded;
        }
        else if (knownFutureIdx < static_cast<size_t>(hint.knownFutureCount)) {
            // Next block's own (blockID, childPages) was already visible on the leaf-adjacent
            // internal page (or root, if there's no internal level) -- size this read directly
            // via the same fill-factor estimate instead of a metadata-probe-then-follow-up
            // two-step.
            const auto& nextEntry = hint.knownFutureEntries[knownFutureIdx];
            numPagesToLoad = std::min(pagesEstimate(num - count, 0), nextEntry.childPages);
            nextID = nextEntry.blockID;
            gatherLeafPages(pages, fresh, block, nextID, 0, numPagesToLoad);
            curBlockID = nextID;
            curPageIdx = 0;

            info.pageIndex = 0;
            info.totalPages = nextEntry.childPages;
            info.blockID = nextID;
            info.nextBlockID = 0;
            info.rightmostBlock = false;
            ++knownFutureIdx;
        }
        else { // need to scan next block, metadata unknown -- fall back to a probe read
            if (info.rightmostBlock) // this is rightmost block
                break;

            if (info.nextBlockID == 0) { // next block ID is not known, need to load metadata to find out
                // Always go through the single-page cachedRead() here, even when info.pageIndex
                // == 0 and pages[0] already happens to hold this exact page: pages[0] can only be
                // trusted up through this span's own cacheLeafPages() call above (which already
                // ran, earlier in this same iteration) -- reusing it here instead would risk
                // reading a pointer into a pool entry that call's own put()s already evicted (and
                // destroyed) in a tight-capacity run. cachedRead() -- single page, immediately
                // consumed, peek-or-read-then-put all in one call -- has no such hazard, and will
                // itself just serve this from the pool (no extra I/O) in the common case where
                // this page is in fact still cached.
                nextID = reinterpret_cast<LeafNode<K, V>*>(cachedRead(info.blockID, 0))->getNext();
            }
            else // next block ID is already known
                nextID = info.nextBlockID;

            if (nextID == 0) { // metadata confirms there is no next block after all
                info.rightmostBlock = true;
                break;
            }

            assert(numPagesToLoad == 1); // we load the first page when accessing the next block ID, rest pages will be loaded on demand
            gatherLeafPages(pages, fresh, block, nextID, 0, 1);
            curBlockID = nextID;
            curPageIdx = 0;

            // update block info for the new block
            info.pageIndex = 0;
            info.totalPages = reinterpret_cast<Node*>(pages[0])->getNumPages();
            info.blockID = nextID;
            info.nextBlockID = reinterpret_cast<LeafNode<K, V>*>(pages[0])->getNext();
            if (info.nextBlockID == 0)
                info.rightmostBlock = true;
        }
        numPagesLoaded = numPagesToLoad;
    }
    return count;
}

template <typename K, typename V>
int BTree<K, V>::scan(const K& startKey, const K& endKey, std::vector<V>& results) {
    if (endKey < startKey) return 0;
    // Same scatter-gather convention as scan() above -- see that function's own comment for what
    // each of `block`/`pages`/`fresh`/`curBlockID`/`curPageIdx` is for.
    alignas(kBlockSize) char block[kBlockSize];
    char* pages[kMaxPages];
    bool fresh[kMaxPages];
    PageID curBlockID = 0;
    int curPageIdx = 0;
    char* current = cachedRead(rootID, 0);
    auto* root = reinterpret_cast<RootNode<K>*>(current);
    auto type = root->getType();
    assert(type == NodeType::ROOT);
    int level = getHeight() - 1;
    BlockInfo info;
    // See RangeBound<K>'s own comment (common.h) for what each field means. bound.knownFutureEntries
    // is refreshed at every level, so only the LAST level's own finding survives to the leaf
    // continuation loop below -- the one whose entries point directly at leaves, exactly the
    // granularity that loop needs. Stack-allocated (RangeBound holds a fixed KnownBlock array, no
    // heap allocation at any point).
    RangeBound<K> bound;
    root->lowerBoundRange(startKey, endKey, info, bound);

    int numPagesLoaded = 1;
    while (level > 0) {
        if (level == 1) { // next read lands on the leaf -- size it exactly from bound.endWithinSubtree/
                           // bound.endPageIndex when resolved, or read the rest of this block
                           // outright when not (no fill-factor guessing either way). Cacheable
                           // too, via gatherLeafPages's scatter-gather, same as scan() above.
            numPagesLoaded = bound.endWithinSubtree
                ? std::min(bound.endPageIndex - info.pageIndex + 1, info.totalPages - info.pageIndex)
                : info.totalPages - info.pageIndex;
            gatherLeafPages(pages, fresh, block, info.blockID, info.pageIndex, numPagesLoaded);
            curBlockID = info.blockID;
            curPageIdx = info.pageIndex;
            current = pages[0];
        } else { // internal page, always exactly one page -- cache-eligible
            numPagesLoaded = 1;
            current = cachedRead(info.blockID, info.pageIndex);
        }
        level--;
        type = *reinterpret_cast<NodeType*>(current);
        if (type == NodeType::LEAF)
            break;
        assert(type == NodeType::INTERNAL);
        InternalNode<K>::scanRange(current, startKey, endKey, info, bound);
    }

    type = *reinterpret_cast<NodeType*>(pages[0]);
    assert(type == NodeType::LEAF);
    assert(level == 0);
    // if accessing the first page, better to save block metadata for the block to avoid loading the first page again
    if (info.pageIndex == 0 && info.nextBlockID == 0) {
        info.nextBlockID = reinterpret_cast<LeafNode<K, V>*>(pages[0])->getNext();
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
        int cnt = LeafNode<K, V>::scanRange(pages, startKey, endKey, results, numPagesLoaded, info, reachedEnd);
        cacheLeafPages(pages, fresh, curBlockID, curPageIdx, numPagesLoaded); // pages[] fully
            // consumed above -- safe to cache its fresh pages now, before gathering the next span
        count += cnt;
        if (reachedEnd) break;
        if (firstRead && bound.endWithinSubtree)
            // The descent already proved (from fence keys alone) that this one read covers the
            // whole range -- nothing more can be relevant even though no entry here happened to
            // exceed endKey explicitly (e.g. endKey lands exactly on this block's own last key).
            break;
        if (justProcessedLastKnown)
            // Same reasoning as the firstRead short-circuit above, just for the tail end of a
            // knownFutureEntries chain instead of the very first block: fence keys already proved
            // this read covers everything relevant, independent of whether reachedEnd also fired.
            break;
        firstRead = false;

        PageID nextID = 0;
        int pagesRemaining = info.totalPages - info.pageIndex - numPagesLoaded;
        int numPagesToLoad = 1;
        justProcessedLastKnown = false;
        if (pagesRemaining > 0) {
            if (currentBlockHinted) {
                // Rest of this block is known-relevant (bound.endWithinSubtree was false, a
                // resolved read's estimate undershot, or this is a knownFutureEntries block whose
                // exact size we already had) -- read all of it in one shot, no guessing.
                numPagesToLoad = pagesRemaining;
            } else {
                // This block was discovered via next-pointer chaining with no size hint at all --
                // even past its own first page, we still don't know how much of it is actually
                // relevant, so keep reading one page at a time rather than assuming the rest.
                numPagesToLoad = 1;
            }
            nextID = info.blockID;
            gatherLeafPages(pages, fresh, block, nextID, info.pageIndex + numPagesLoaded, numPagesToLoad);
            curBlockID = nextID;
            curPageIdx = info.pageIndex + numPagesLoaded;
            info.pageIndex += numPagesLoaded;
        }
        else if (knownFutureIdx < static_cast<size_t>(bound.knownFutureCount)) {
            // The leaf-adjacent internal level already told us exactly which block comes next
            // (and, if bound.knownFutureComplete, up to which page for the last one) from its own
            // sibling entries -- no metadata pre-read needed, just read the whole (or, for a
            // confirmed-final block, partial) block directly by its already-known childPages.
            const auto& nextEntry = bound.knownFutureEntries[knownFutureIdx];
            const bool isLastKnown = bound.knownFutureComplete
                && (knownFutureIdx + 1 == static_cast<size_t>(bound.knownFutureCount));
            numPagesToLoad = isLastKnown ? (bound.endPageIndex + 1) : nextEntry.childPages;
            nextID = nextEntry.blockID;
            gatherLeafPages(pages, fresh, block, nextID, 0, numPagesToLoad);
            curBlockID = nextID;
            curPageIdx = 0;

            info.pageIndex = 0;
            info.totalPages = nextEntry.childPages;
            info.blockID = nextID;
            info.nextBlockID = 0; // only consulted by the chain-continuation fallback below, which
                                    // this path is deliberately bypassing
            info.rightmostBlock = false;
            ++knownFutureIdx;
            justProcessedLastKnown = isLastKnown;
            currentBlockHinted = true; // its exact size came from nextEntry.childPages
        }
        else { // need to scan next block -- metadata unknown, discover adaptively: read just its
               // first page, scan it alone, and only fetch one more page at a time (via the
               // pagesRemaining>0 branch above, never jumping straight to "the rest") if endKey
               // still isn't observed -- we have no hint at all for this block, so avoid ever
               // assuming how much of it is relevant.
            if (info.rightmostBlock) // this is rightmost block
                break;

            if (info.nextBlockID == 0) { // next block ID is not known, need to load metadata to find out
                // Always go through the single-page cachedRead() here -- see scan()'s own comment
                // on the identical branch for why pages[0] can't be safely reused at this point
                // even when info.pageIndex == 0 (this span's own cacheLeafPages() call above
                // already ran this iteration, so any of its pages that were pool hits may since
                // have been evicted by that same call's put()s for the other, fresh pages).
                nextID = reinterpret_cast<LeafNode<K, V>*>(cachedRead(info.blockID, 0))->getNext();
            }
            else // next block ID is already known
                nextID = info.nextBlockID;

            if (nextID == 0) { // metadata confirms there is no next block after all
                info.rightmostBlock = true;
                break;
            }

            gatherLeafPages(pages, fresh, block, nextID, 0, 1);
            curBlockID = nextID;
            curPageIdx = 0;

            // update block info for the new block
            info.pageIndex = 0;
            info.totalPages = reinterpret_cast<Node*>(pages[0])->getNumPages();
            info.blockID = nextID;
            // Cache this new block's own next-pointer now, while its first page (just gathered
            // above, not yet cached) is still guaranteed live -- whether or not this same block
            // turns out to need more than its first page, a LATER block transition (if one is
            // still needed after this one) won't have to re-read page 0 just to learn it.
            info.nextBlockID = reinterpret_cast<LeafNode<K, V>*>(pages[0])->getNext();
            if (info.nextBlockID == 0)
                info.rightmostBlock = true;
            numPagesToLoad = 1; // just the first page for now; pagesRemaining>0 above continues
                                  // one page at a time next iteration if still needed (this block
                                  // has no hint, unlike the branches above)
            currentBlockHinted = false;
        }
        numPagesLoaded = numPagesToLoad;
    }
    return count;
}

template <typename K, typename V>
ChildEntry<K> BTree<K, V>::makeChildEntry(PageID blockID, Node* childNode) const {
    ChildEntry<K> entry;
    entry.blockID = blockID;
    int count = 0;
    if (childNode->getType() == NodeType::LEAF)
        entry.childPages = static_cast<LeafNode<K, V>*>(childNode)->getPageFenceKeys(entry.keys);
    else
        entry.childPages = static_cast<InternalNode<K>*>(childNode)->getPageFenceKeys(entry.keys);

    if (entry.childPages == 0) {
        assert(false);
        entry.childPages = std::max<int>(1, childNode->getNumPages());
        entry.keys[0] = std::numeric_limits<K>::max();
        return entry;
    }

    return entry;
}

template <typename K, typename V>
int BTree<K, V>::height() {
    int levels = 0;
    PageID blockID = rootID;
    alignas(kPageSize) char page[kPageSize];

    ++levels; // count root level
    auto root = reinterpret_cast<RootNode<K>*>(page);
    read(page, blockID, 0, kPageSize);
    if (root->getCount() == 0)
        return levels; // empty tree
    blockID = root->getChild(0);

    while (blockID != 0) {
        ++levels;
        read(page, blockID, 0, kPageSize);
        const auto* node = reinterpret_cast<const Node*>(page);
        if (node->getType() == NodeType::LEAF)
            break;

        const auto* internal = reinterpret_cast<const InternalNode<K>*>(page);
        blockID = internal->getChild(0);
    }

    return levels;
}

template <typename K, typename V>
FootprintBreakdown BTree<K, V>::footprintBreakdown() {
    FootprintBreakdown result{0, kPageSize}; // root page is always non-leaf
    std::queue<PageID> pending;
    alignas(kBlockSize) char block[kBlockSize];

    auto* root = reinterpret_cast<RootNode<K>*>(block);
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
        const size_t nodeBytes = static_cast<size_t>(node->getNumPages()) * kPageSize;
        if (type != NodeType::INTERNAL) {
            result.leafBytes += nodeBytes; // leaf -- no children to recurse into
            continue;
        }

        result.nonLeafBytes += nodeBytes;
        const auto* internal = reinterpret_cast<const InternalNode<K>*>(block);
        for (int childIdx = 0; childIdx < internal->getCount(); ++childIdx)
            pending.push(internal->getChild(childIdx));
    }
    return result;
}

template <typename K, typename V>
uint64_t BTree<K, V>::footprint() {
    const auto breakdown = footprintBreakdown();
    return breakdown.leafBytes + breakdown.nonLeafBytes;
}

template <typename K, typename V>
void BTree<K, V>::printNodeInfo() {
    int len = 30;
    auto printHelper = [&](int indent, const std::string& key, auto value) {
        std::cout << std::string(indent, ' ')
                  << std::setw(len - indent) << std::left 
                  << key << value << "\n";
    };
    std::cout << "[Root Node]" << std::endl;
    printHelper(2, "Size (B): ", sizeof(RootNode<K>));
    printHelper(2, "Num Pages per Node: ", "1");
    printHelper(2, "Num Keys per Node: ", RootNode<K>::kPageCap * kMaxPages);
    printHelper(2, "Num Child per Node: ", RootNode<K>::kPageCap);
    printHelper(4, "Entry Size (B): ", sizeof(ChildEntry<K>));
    printHelper(4, "Num Keys per Entry: ", kMaxPages);
    printHelper(4, "Num Values per Entry: ", "1");
    std::cout << "\n";
    
    std::cout << "[Internal Node]" << std::endl;
    printHelper(2, "Node Size (B): ", sizeof(InternalNode<K>));
    printHelper(2, "Num Pages per Node: ", kMaxPages);
    printHelper(2, "Num Keys per Node: ", kMaxPages * InternalNode<K>::kFirstPageCap 
                                        + kMaxPages * InternalNode<K>::kPageCap * kMaxPages * (kMaxPages - 1));
                                        // per_entry * first_page_cap + per_entry * page_cap * number_of_rest_pages
    printHelper(2, "Num Child per Node: ", 1 * InternalNode<K>::kFirstPageCap + 1 * InternalNode<K>::kPageCap * (kMaxPages - 1));
    printHelper(2, "Page Size (B): ", sizeof(typename InternalNode<K>::Page));
    printHelper(2, "Num Keys per Page: ", kMaxPages * InternalNode<K>::kPageCap);
    printHelper(2, "Num Child per Page: ", InternalNode<K>::kPageCap);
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
    auto* root = reinterpret_cast<RootNode<K>*>(block);
    root->print(rootID);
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
            const size_t nodePages = header->getNumPages();
            if (header->getType() == NodeType::INTERNAL) {
                auto* internal = reinterpret_cast<InternalNode<K>*>(block);
                internal->print(blockID);
                for (int childIdx = 0; childIdx < internal->getCount(); ++childIdx)
                    children.push(internal->getChild(childIdx));
            }
            else {
                auto* leaf = reinterpret_cast<LeafNode<K, V>*>(block);
                leaf->print(blockID);
            }
        }
        ++level;
    }
}

template <typename K, typename V>
void BTree<K, V>::insertInternal(const ChildEntry<K>& originalEntry, const ChildEntry<K>& newEntry) {
    auto [info, ptr] = path.back();
    path.pop_back();
    // read(ptr, info.blockID, info.pageIndex, kPageSize);
    assert(*reinterpret_cast<NodeType*>(ptr) == NodeType::INTERNAL);
    int pageCount = InternalNode<K>::pageCountAt(ptr, info.pageIndex);
    assert(pageCount > 0);
    bool isFull = InternalNode<K>::isPageFull(ptr, info.pageIndex);
    if (!isFull) { // normal insert
        InternalNode<K>::update(ptr, originalEntry, info.pageIndex, info.entryIndex);
        InternalNode<K>::insert(ptr, newEntry, info.pageIndex, info.entryIndex + 1);
        write(ptr, info.blockID, info.pageIndex, kPageSize);
    }
    else // grow, redistribute, or split
        balanceInternalNode(ptr, originalEntry, newEntry, info);
}

template <typename K, typename V>
void BTree<K, V>::updateInternal(const ChildEntry<K>& entry) {
    auto [info, ptr] = path.back();
    path.pop_back();
    // read(ptr, info.blockID, info.pageIndex, kPageSize);
    assert(*reinterpret_cast<NodeType*>(ptr) == NodeType::INTERNAL);
    InternalNode<K>::update(ptr, entry, info.pageIndex, info.entryIndex);
    write(ptr, info.blockID, info.pageIndex, kPageSize);
}


template <typename K, typename V>
void BTree<K, V>::balanceInternalNode(char* page, const ChildEntry<K>& originalEntry, const ChildEntry<K>& newEntry, BlockInfo& info) {
    auto node = reinterpret_cast<InternalNode<K>*>(page);
    int numEntries = InternalNode<K>::kFirstPageCap + InternalNode<K>::kPageCap * (info.totalPages - 1) + 1; // +1 for the new entry to be inserted
    ChildEntry<K> entries[numEntries];
    NodeStat nodeStat;

    if (info.totalPages < kMaxPages) { // consider growing the node if block has room for more pages
        if (info.totalPages > 1)
            read(page, info.blockID, 0, kPageSize * info.totalPages);
        node->collectData(nodeStat, entries, originalEntry, newEntry, info.pageIndex, info.entryIndex);
        if constexpr (REBALANCE) {
            // check utilization of pages
            float nodeUtilization = nodeStat.totalEntries / static_cast<float>(numEntries);
            if (nodeUtilization < kNodeRedistributeThreshold) {
                redistributeInternalNode(node, entries, nodeStat, info);
                return;
            }
        }
        // grow as usual
        growInternalNode(node, entries, nodeStat, info);
    }
    else { // node is already at max capacity, need to split
        assert(info.totalPages == kMaxPages); // should only split when the node is at max capacity
        read(page, info.blockID, 0, kPageSize * kMaxPages);
        node->collectData(nodeStat, entries, originalEntry, newEntry, info.pageIndex, info.entryIndex);
        if constexpr (REBALANCE) {
            // check utilization of pages
            float nodeUtilization = nodeStat.totalEntries / static_cast<float>(numEntries);
            if (nodeUtilization < kNodeRedistributeThreshold) {
                redistributeInternalNode(node, entries, nodeStat, info);
                return;
            }
        }
        // split as usual
        splitInternalNode(node, entries, nodeStat, info);
    }
}

template <typename K, typename V>
int BTree<K, V>::computeGrowNumPages(int totalPages, long totalEntries, size_t firstPageCap, size_t pageCap) {
    // Exact minimum pages the real data needs -- a correctness floor, not the growth target.
    long firstCap = static_cast<long>(firstPageCap);
    long restCap = static_cast<long>(pageCap);
    int neededPagesFull = (totalEntries <= firstCap)
        ? 1
        : 1 + static_cast<int>((totalEntries - firstCap + restCap - 1) / restCap);

    // Tapered growth factor, as an exact integer fraction (no floating point): generous (2x)
    // while totalPages is small, shrinking (1.5x, then 1.25x) as it approaches kMaxPages -- see
    // kGrowTaperLow/kGrowTaperMid in tree.h.
    int num, den;
    if (totalPages < static_cast<int>(kGrowTaperLow))      { num = 2; den = 1; } // 2.0x
    else if (totalPages < static_cast<int>(kGrowTaperMid)) { num = 3; den = 2; } // 1.5x
    else                                                   { num = 5; den = 4; } // 1.25x
    int candidate = (totalPages * num + den - 1) / den; // ceil(totalPages * num / den)

    int newNumPages = std::max({candidate, neededPagesFull, totalPages + 1});
    return std::min(newNumPages, static_cast<int>(kMaxPages));
}

template <typename K, typename V>
void BTree<K, V>::growInternalNode(InternalNode<K>* node, const ChildEntry<K>* entries, const NodeStat& nodeStat, BlockInfo& info) {
    POCO_TREE_COUNT_SMO(internalGrow);
    int newNumPages = computeGrowNumPages(info.totalPages, nodeStat.totalEntries,
                                           InternalNode<K>::kFirstPageCap, InternalNode<K>::kPageCap);
    PageID newID = alloc(kPageSize * newNumPages, info.blockID);
    NodeStat newNodeStat(newNumPages, nodeStat.totalEntries);
    adjustPageStats(newNodeStat, false);

    ChildEntry<K> parentEntry(newID);
    auto buffer = g_manager->getSiblingBuffer()->getData();
    auto newNode = new (buffer) InternalNode<K>(newNumPages);
    newNode->buildFromSortedEntries(entries, parentEntry, newNodeStat);
    assert(parentEntry.childPages == newNumPages);
    write(newNode, newID, 0, kPageSize * newNumPages);
#ifdef SMO_STATS
    {
        const uint64_t moved = nodeStat.totalEntries - smoStayedEntries(nodeStat.page, nodeStat.numPages, newNodeStat.page, newNumPages);
        smo.internalGrowVol.add(moved, moved * sizeof(ChildEntry<K>), newNumPages);
    }
#endif

    if (path.size() == 1) // insert in root
        updateRoot(parentEntry);
    else // update the parent internal node to point to the new node
        updateInternal(parentEntry);
}

template <typename K, typename V>
void BTree<K, V>::redistributeInternalNode(InternalNode<K>* node, const ChildEntry<K>* entries, const NodeStat& nodeStat, BlockInfo& info) {
    POCO_TREE_COUNT_SMO(internalRedistribute);
    // redistribute never changes page count or the block's size, so there's nothing to
    // reallocate -- write in place at the block's existing offset instead of relocating it.
    ChildEntry<K> parentEntry(info.blockID, info.totalPages);
    NodeStat newNodeStat(nodeStat.numPages, nodeStat.totalEntries);
    if constexpr (BALANCE_POLICY == BALANCE_ADAPTIVE)
        adjustPageStats(newNodeStat, nodeStat, false);
    else
        adjustPageStats(newNodeStat, false);

    // `node` already holds every page's current on-disk content (read by the caller before
    // deciding to redistribute), so mutate it in place and only touch pages that actually change
    // (redistributeInPlace returns the [first, last] range it touched). One write() call
    // still covers everything in between -- issuing one I/O per changed *range* measured no better
    // than a single write in the common case, since the changed pages rarely split into more than
    // one contiguous run, and it risks more syscalls in the rare case they do. But a run of
    // untouched pages at either the very start or the very end of the block costs nothing extra to
    // exclude, since the range is already tracked rather than scanned for here.
    auto [firstChanged, lastChanged] = node->redistributeInPlace(entries, parentEntry, nodeStat, newNodeStat);
    if constexpr (kRedistributeRewrite) { // CoW: relocate to a fresh extent (same blockID), write whole block
        alloc(kPageSize * info.totalPages, info.blockID);
        write(node, info.blockID, 0, kPageSize * info.totalPages);
    }
    else
        write(reinterpret_cast<char*>(node) + firstChanged * kPageSize, info.blockID, firstChanged,
              (lastChanged - firstChanged + 1) * kPageSize);
#ifdef SMO_STATS
    {
        const uint64_t moved = nodeStat.totalEntries - smoStayedEntries(nodeStat.page, nodeStat.numPages, newNodeStat.page, newNodeStat.numPages);
        smo.internalRedistributeVol.add(moved, moved * sizeof(ChildEntry<K>),
                                        kRedistributeRewrite ? info.totalPages : lastChanged - firstChanged + 1);
    }
#endif

    // update parent nodes
    if (path.size() == 1) // update in root
        updateRoot(parentEntry);
    else  // update the parent internal node to point to the new node
        updateInternal(parentEntry);
}

template <typename K, typename V>
void BTree<K, V>::splitInternalNode(InternalNode<K>* node, const ChildEntry<K>* entries, const NodeStat& nodeStat, BlockInfo& info) {
    POCO_TREE_COUNT_SMO(internalSplit);
    ChildEntry<K> parentEntry[2];
#ifdef SMO_STATS
    int smoLeftPages[kMaxPages] = {};
    int smoPagesWritten = 0;
#endif
    auto leftBuffer = g_manager->getSiblingBuffer()->getData();
    auto rightBuffer = g_manager->getSiblingBuffer()->getData();

    if constexpr (SPLIT_POLICY == SPLIT_SMALL_MIGRATE) {
        // calculation, not a search.
        int rightCount;
        if constexpr (kMaxPages <= 2) // see splitLeafNode: plain btree half split
            rightCount = nodeStat.totalEntries / 2;
        else
            rightCount = std::min(nodeStat.totalEntries, static_cast<int>(kSplitPages * InternalNode<K>::kPageCap * kLoadFactor));
        int leftCount = nodeStat.totalEntries - rightCount;

        PageID leftID = alloc(kPageSize * kMaxPages, info.blockID);
        PageID rightID = alloc(kPageSize * kSplitPages);
        parentEntry[0].blockID = leftID;
        parentEntry[1].blockID = rightID;

        NodeStat leftStat(kMaxPages, leftCount), rightStat(kSplitPages, rightCount);
        adjustPageStats(leftStat, false);
        adjustPageStats(rightStat, false);
#ifdef SMO_STATS
        std::copy(leftStat.page, leftStat.page + kMaxPages, smoLeftPages);
        smoPagesWritten = leftStat.numPages + rightStat.numPages;
#endif

        auto leftNode = new (leftBuffer) InternalNode<K>(kMaxPages);
        leftNode->buildFromSortedEntries(entries, parentEntry[0], leftStat);
        auto rightNode = new (rightBuffer) InternalNode<K>(kSplitPages);
        rightNode->buildFromSortedEntries(entries + leftCount, parentEntry[1], rightStat);
        write(leftNode, leftID, 0, kPageSize * kMaxPages);
        write(rightNode, rightID, 0, kPageSize * kSplitPages);
    }
    else {
        assert(SPLIT_POLICY == SPLIT_FULL);
        PageID leftID = alloc(kPageSize * kMaxPages, info.blockID);
        PageID rightID = alloc(kPageSize * kMaxPages);
        parentEntry[0].blockID = leftID;
        parentEntry[1].blockID = rightID;

        int leftCount = nodeStat.totalEntries / 2;
        int rightCount = nodeStat.totalEntries - leftCount;
        NodeStat leftStat(kMaxPages, leftCount), rightStat(kMaxPages, rightCount);
        adjustPageStats(leftStat, false);
        adjustPageStats(rightStat, false);
#ifdef SMO_STATS
        std::copy(leftStat.page, leftStat.page + kMaxPages, smoLeftPages);
        smoPagesWritten = leftStat.numPages + rightStat.numPages;
#endif

        auto leftNode = new (leftBuffer) InternalNode<K>(kMaxPages);
        leftNode->buildFromSortedEntries(entries, parentEntry[0], leftStat);
        auto rightNode = new (rightBuffer) InternalNode<K>(kMaxPages);
        rightNode->buildFromSortedEntries(entries + leftCount, parentEntry[1], rightStat);
        write(leftNode, leftID, 0, kPageSize * kMaxPages);
        write(rightNode, rightID, 0, kPageSize * kMaxPages);
    }

#ifdef SMO_STATS
    {
        // left keeps the blockID; with either policy the left layout is leftStat over entries[0..leftCount)
        const uint64_t moved = nodeStat.totalEntries - smoStayedEntries(nodeStat.page, nodeStat.numPages, smoLeftPages, kMaxPages);
        smo.internalSplitVol.add(moved, moved * sizeof(ChildEntry<K>), smoPagesWritten);
    }
#endif
    // update parent nodes
    if (path.size() == 1) // insert in root
        insertRoot(parentEntry[0], parentEntry[1]);
    else // update the parent internal node
        insertInternal(parentEntry[0], parentEntry[1]);
}

template <typename K, typename V>
void BTree<K, V>::updateRoot(const ChildEntry<K>& entry) {
    auto [info, ptr] = path.back();
    // read(ptr, rootID, 0, kPageSize);
    assert(*reinterpret_cast<NodeType*>(ptr) == NodeType::ROOT);
    auto rootPage = reinterpret_cast<RootNode<K>*>(ptr);
    rootPage->update(entry, info.entryIndex);
    write(rootPage, rootID, 0, kPageSize);
}

template <typename K, typename V>
void BTree<K, V>::insertRoot(const ChildEntry<K>& originalEntry, const ChildEntry<K>& newEntry) {
    auto [info, ptr] = path.back();
    // read(ptr, rootID, 0, kPageSize);
    assert(*reinterpret_cast<NodeType*>(ptr) == NodeType::ROOT);
    auto rootPage = reinterpret_cast<RootNode<K>*>(ptr);
    if (!rootPage->isFull()) { // normal insert
        rootPage->updateAndInsert(originalEntry, newEntry, info.entryIndex);
        write(rootPage, rootID, 0, kPageSize);
    }
    else // split root
        splitRoot(rootPage, originalEntry, newEntry, info.entryIndex);

}

template <typename K, typename V>
void BTree<K, V>::splitRoot(RootNode<K>* rootNode, const ChildEntry<K>& originalEntry, const ChildEntry<K>& newEntry, int targetIdx) {
    POCO_TREE_COUNT_SMO(rootSplit);
    ChildEntry<K> entries[RootNode<K>::kPageCap + 1]; // +1 for the new entry to be inserted
    int count = rootNode->collectData(entries, originalEntry, newEntry, targetIdx);
    int leftCount = count / 2;
    int rightCount = count - leftCount;
    int numPages = 1;
    PageID leftID = alloc(kPageSize * numPages);
    PageID rightID = alloc(kPageSize * numPages);

    ChildEntry<K> parentEntry[2];
    parentEntry[0].blockID = leftID;
    parentEntry[1].blockID = rightID;

    auto leftBuffer = g_manager->getSiblingBuffer()->getData();
    auto rightBuffer = g_manager->getSiblingBuffer()->getData();
    auto leftNode = new (leftBuffer) InternalNode<K>(numPages);
    leftNode->buildFromSortedEntries(entries, leftCount, parentEntry[0]);
    auto rightNode = new (rightBuffer) InternalNode<K>(numPages);
    rightNode->buildFromSortedEntries(entries + leftCount, rightCount, parentEntry[1]);
    write(leftNode, leftID, 0, kPageSize * numPages);
    write(rightNode, rightID, 0, kPageSize * numPages);

    PageID newRootID = alloc(kPageSize, rootID);
    auto rootBuffer = g_manager->getSiblingBuffer()->getData();
    auto newRoot = new (rootBuffer) RootNode<K>(parentEntry[0], parentEntry[1]);
    write(newRoot, newRootID, 0, kPageSize);
#ifdef SMO_STATS
    smo.rootSplitVol.add(count, count * sizeof(ChildEntry<K>), 3);
#endif
    rootID = newRootID;
    _height++;
}


template <typename K, typename V>
void BTree<K, V>::balanceLeafNode(char* page, const K& key, const V& value, BlockInfo& info) {
    auto node = reinterpret_cast<LeafNode<K, V>*>(page);
    int numEntries = LeafNode<K, V>::kFirstPageCap + LeafNode<K, V>::kPageCap * (info.totalPages - 1) + 1; // +1 for the new entry to be inserted
    KeyValueType<K, V> entries[numEntries];
    NodeStat nodeStat;

    if (info.totalPages < kMaxPages) { // consider growing the node if block has room for more pages
        if (info.totalPages > 1) 
            read(page, info.blockID, 0, kPageSize * info.totalPages);
        node->collectData(nodeStat, entries, key, value, info.pageIndex);
        if constexpr (REBALANCE) {
            // check utilization of pages
            float nodeUtilization = nodeStat.totalEntries / static_cast<float>(numEntries);
            if (nodeUtilization < kNodeRedistributeThreshold) {
                redistributeLeafNode(node, entries, nodeStat, info);
                return;
            }
        }
        // grow as usual
        growLeafNode(node, entries, nodeStat, info);
    }
    else { // if the node is already at max capacity, need to split
        assert(info.totalPages == kMaxPages); // should only split when the node is at max capacity
        read(page, info.blockID, 0, kPageSize * kMaxPages);
        node->collectData(nodeStat, entries, key, value, info.pageIndex);
        if constexpr (REBALANCE) {
            // check utilization of pages
            float nodeUtilization = nodeStat.totalEntries / static_cast<float>(numEntries);
            if (nodeUtilization < kNodeRedistributeThreshold) {
                redistributeLeafNode(node, entries, nodeStat, info);
                return;
            }
        }
        // split as usual
        splitLeafNode(node, entries, nodeStat, info);
    }
}

template <typename K, typename V>
void BTree<K, V>::growLeafNode(LeafNode<K, V>* node, const KeyValueType<K, V>* entries, const NodeStat& nodeStat, BlockInfo& info) {
    POCO_TREE_COUNT_SMO(leafGrow);
    PageID nextID = node->getNext();
    int newNumPages = computeGrowNumPages(info.totalPages, nodeStat.totalEntries,
                                           LeafNode<K, V>::kFirstPageCap, LeafNode<K, V>::kPageCap);
    NodeStat newNodeStat(newNumPages, nodeStat.totalEntries);
    adjustPageStats(newNodeStat);
    PageID newID = alloc(kPageSize * newNumPages, info.blockID);
    auto buffer = g_manager->getSiblingBuffer()->getData();

    ChildEntry<K> parentEntry(newID);
    auto newNode = new (buffer) LeafNode<K, V>(newNumPages, nextID);
    newNode->buildFromSortedEntries(entries, parentEntry, newNodeStat);
    assert(parentEntry.childPages == newNumPages);
    if (nextID == 0)
        parentEntry.setMaxKey(std::numeric_limits<K>::max());
    write(newNode, newID, 0, kPageSize * newNumPages);
#ifdef SMO_STATS
    {
        const uint64_t moved = nodeStat.totalEntries - smoStayedEntries(nodeStat.page, nodeStat.numPages, newNodeStat.page, newNumPages);
        smo.leafGrowVol.add(moved, moved * sizeof(KeyValueType<K, V>), newNumPages);
    }
#endif

    // update parent nodes
    if (path.size() == 1) // update in root
        updateRoot(parentEntry);
    else  // update the parent internal node to point to the new node
        updateInternal(parentEntry);
}

template <typename K, typename V>
void BTree<K, V>::redistributeLeafNode(LeafNode<K, V>* node, const KeyValueType<K, V>* entries, const NodeStat& nodeStat, BlockInfo& info) {
    POCO_TREE_COUNT_SMO(leafRedistribute);
    // redistribute never changes page count or the block's size, so there's nothing to
    // reallocate -- write in place at the block's existing offset instead of relocating it.
    PageID nextID = node->getNext();
    ChildEntry<K> parentEntry(info.blockID, info.totalPages);
    NodeStat newNodeStat(nodeStat.numPages, nodeStat.totalEntries);
    if constexpr (BALANCE_POLICY == BALANCE_ADAPTIVE)
        adjustPageStats(newNodeStat, nodeStat);
    else { // BALANCE_POLICY == BALANCE_FAIR
        assert(BALANCE_POLICY == BALANCE_FAIR);
        adjustPageStats(newNodeStat);
    }

    // `node` already holds every page's current on-disk content (read by the caller before
    // deciding to redistribute), so mutate it in place and only touch pages that actually change
    // (redistributeInPlace returns the [first, last] range it touched). One write() call
    // still covers everything in between -- issuing one I/O per changed *range* measured no better
    // than a single write in the common case, since the changed pages rarely split into more than
    // one contiguous run, and it risks more syscalls in the rare case they do. But a run of
    // untouched pages at either the very start or the very end of the block costs nothing extra to
    // exclude, since the range is already tracked rather than scanned for here.
    auto [firstChanged, lastChanged] = node->redistributeInPlace(entries, parentEntry, nodeStat, newNodeStat);

    if (nextID == 0)
        parentEntry.setMaxKey(std::numeric_limits<K>::max());
    if constexpr (kRedistributeRewrite) { // CoW: relocate to a fresh extent (same blockID), write whole block
        alloc(kPageSize * info.totalPages, info.blockID);
        write(node, info.blockID, 0, kPageSize * info.totalPages);
    }
    else
        write(reinterpret_cast<char*>(node) + firstChanged * kPageSize, info.blockID, firstChanged,
              (lastChanged - firstChanged + 1) * kPageSize);
#ifdef SMO_STATS
    {
        const uint64_t moved = nodeStat.totalEntries - smoStayedEntries(nodeStat.page, nodeStat.numPages, newNodeStat.page, newNodeStat.numPages);
        smo.leafRedistributeVol.add(moved, moved * sizeof(KeyValueType<K, V>),
                                    kRedistributeRewrite ? info.totalPages : lastChanged - firstChanged + 1);
    }
#endif

    // update parent nodes
    if (path.size() == 1) // update in root
        updateRoot(parentEntry);
    else  // update the parent internal node to point to the new node
        updateInternal(parentEntry);
}

template <typename K, typename V>
void BTree<K, V>::splitLeafNode(LeafNode<K, V>* node, const KeyValueType<K, V>* entries, const NodeStat& nodeStat, BlockInfo& info) {
    POCO_TREE_COUNT_SMO(leafSplit);
#ifdef SMO_STATS
    int smoLeftPages[kMaxPages] = {};
    int smoPagesWritten = 0;
#endif
    PageID nextID = node->getNext();
    auto leftBuffer = g_manager->getSiblingBuffer()->getData();
    auto rightBuffer = g_manager->getSiblingBuffer()->getData();

    ChildEntry<K> parentEntry[2];

    if constexpr (SPLIT_POLICY == SPLIT_SMALL_MIGRATE) {
        // With kMaxPages == 1 the "small" right node is a whole block (kSplitPages == kMaxPages ==
        // 1), so migrating kSplitPages * kPageCap * kLoadFactor entries would move nearly all of
        // them (at fillFactor 1.0: left keeps 1, right gets 255, full) and the next append splits
        // again at every level -- measured: height 3 -> 17 within ~5K appends, overflowing the
        // kMaxTreeHeight-sized insert buffer ring. Migrate half instead, like a btree split.
        // kMaxPages == 2 too: a full page (255) is half the block's capacity, and the adaptive
        // redistribute makes the split fire at ~473 entries, not 511, so moving 255 left the
        // original block at 218/510 (42.7%) -- and under appends it never refills. Half of a
        // 2-page block's entries always fits in the kSplitPages (1) page new block.
        int rightCount;
        if constexpr (kMaxPages <= 2)
            rightCount = nodeStat.totalEntries / 2;
        else
            rightCount = std::min(nodeStat.totalEntries, static_cast<int>(kSplitPages * LeafNode<K, V>::kPageCap * kLoadFactor));
        int leftCount = nodeStat.totalEntries - rightCount;

        PageID leftID = alloc(kPageSize * kMaxPages, info.blockID);
        PageID rightID = alloc(kPageSize * kSplitPages);
        assert(leftID != 0 && rightID != 0);
        assert(leftID == info.blockID); // split should happen within the same block
        parentEntry[0].blockID = leftID;
        parentEntry[1].blockID = rightID;

        NodeStat leftStat(kMaxPages, leftCount);
        NodeStat rightStat(kSplitPages, rightCount);
        adjustPageStats(leftStat);
        adjustPageStats(rightStat);
#ifdef SMO_STATS
        std::copy(leftStat.page, leftStat.page + kMaxPages, smoLeftPages);
        smoPagesWritten = leftStat.numPages + rightStat.numPages;
#endif

        auto leftNode = new (leftBuffer) LeafNode<K, V>(kMaxPages, rightID);
        leftNode->buildFromSortedEntries(entries, parentEntry[0], leftStat);
        auto rightNode = new (rightBuffer) LeafNode<K, V>(kSplitPages, nextID);
        rightNode->buildFromSortedEntries(entries + leftCount, parentEntry[1], rightStat);
        if (nextID == 0)
            parentEntry[1].setMaxKey(std::numeric_limits<K>::max());
        write(leftNode, leftID, 0, kPageSize * kMaxPages);
        write(rightNode, rightID, 0, kPageSize * kSplitPages);
    }
    else { // SPLIT_POLICY == SPLIT_FULL
        assert(SPLIT_POLICY == SPLIT_FULL);
        PageID leftID = alloc(kPageSize * kMaxPages, info.blockID);
        PageID rightID = alloc(kPageSize * kMaxPages);
        assert(leftID != 0 && rightID != 0);
        assert(leftID == info.blockID); // split should happen within the same block
        parentEntry[0].blockID = leftID;
        parentEntry[1].blockID = rightID;

        // build plan
        int leftCount = nodeStat.totalEntries / 2;
        int rightCount = nodeStat.totalEntries - leftCount;
        NodeStat leftStat(nodeStat.numPages, leftCount);
        NodeStat rightStat(nodeStat.numPages, rightCount);
        adjustPageStats(leftStat);
        adjustPageStats(rightStat);
#ifdef SMO_STATS
        std::copy(leftStat.page, leftStat.page + kMaxPages, smoLeftPages);
        smoPagesWritten = leftStat.numPages + rightStat.numPages;
#endif

        auto leftNode = new (leftBuffer) LeafNode<K, V>(kMaxPages, rightID);
        leftNode->buildFromSortedEntries(entries, parentEntry[0], leftStat);
        auto rightNode = new (rightBuffer) LeafNode<K, V>(kMaxPages, nextID);
        rightNode->buildFromSortedEntries(entries + leftCount, parentEntry[1], rightStat);
        if (nextID == 0)
            parentEntry[1].setMaxKey(std::numeric_limits<K>::max());
        write(leftNode, leftID, 0, kPageSize * kMaxPages);
        write(rightNode, rightID, 0, kPageSize * kMaxPages);
    }

#ifdef SMO_STATS
    {
        const uint64_t moved = nodeStat.totalEntries - smoStayedEntries(nodeStat.page, nodeStat.numPages, smoLeftPages, kMaxPages);
        smo.leafSplitVol.add(moved, moved * sizeof(KeyValueType<K, V>), smoPagesWritten);
    }
#endif
    // update parent nodes
    if (path.size() == 1) // insert in root
        insertRoot(parentEntry[0], parentEntry[1]);
    else // update the parent internal node to point to the new nodes
        insertInternal(parentEntry[0], parentEntry[1]);
}

// fair adjustment (newNumPages >= stat.numPages)
template <typename K, typename V>
void BTree<K, V>::adjustPageStats(NodeStat& newStat, bool isLeaf) {
    int firstPageCap = isLeaf ? LeafNode<K, V>::kFirstPageCap : InternalNode<K>::kFirstPageCap;
    int pageCap = isLeaf ? LeafNode<K, V>::kPageCap : InternalNode<K>::kPageCap;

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

// adaptive redistribution: diffuse each page's entry count toward a locality-packed target by
// a fixed rate alpha (convex combination), instead of fair's uniform water-filling. Unlike a
// uniform target (avgUtil*cap[i] for every page), the target here is deliberately skewed: every
// page except the one that just overflowed is greedily packed toward its own cap, and whatever
// entries don't fit get left for the overflowing page. This concentrates all of the node's slack
// onto the one page that's actually receiving inserts right now, instead of spreading it evenly
// -- pages that were hot in the past and are unlikely to be hot again (e.g. every non-tail page
// under sequential/descending inserts) get packed toward full and stay there, while the current
// hotspot keeps whatever room is left. See the diffusion-target design note for the analysis
// (simulated 5x+ fewer redistribute calls under sequential/descending, no change under random, no
// cap violations across an alpha sweep -- this is a change of *target*, not of the
// diffusion/rounding mechanics below, which are unchanged).
//
// A non-hot page already at/above kNodeRedistributeThreshold utilization is left alone --
// excluded from the greedy fill entirely -- instead of being topped up toward cap regardless of
// whether it needed it, so a call doesn't touch pages that are already in good shape (measured:
// roughly halves the average number of pages touched per call, with no change in redistribute
// frequency or final utilization). It's still used as a fallback source if the pages below the
// threshold can't absorb the full surplus themselves -- a hard freeze (no fallback) can leave
// nowhere for the hotspot's overflow to go once utilization is high enough that most non-hot
// pages already qualify as "good", which is exactly the regime redistribute runs in; the fallback
// keeps the worst-case bound identical to the original (every non-hot page's cap is reachable).
template <typename K, typename V>
void BTree<K, V>::adjustPageStats(NodeStat& newStat, const NodeStat& nodeStat, bool isLeaf) {
    int firstPageCap = isLeaf ? LeafNode<K, V>::kFirstPageCap : InternalNode<K>::kFirstPageCap;
    int pageCap = isLeaf ? LeafNode<K, V>::kPageCap : InternalNode<K>::kPageCap;
    int numPages = nodeStat.numPages;
    int hot = nodeStat.overFlowPage;
    assert(hot >= 0 && hot < numPages);

    // Reserve 1 entry for every non-frozen page (including hot) up front; a frozen page reserves
    // its own current count instead, since it isn't touched unless the fallback below kicks in.
    // Without a floor of 1, a page's target can legitimately land at exactly 0 when other pages
    // fully absorb totalEntries between them -- but a zero-count page violates an invariant the
    // rest of the codebase assumes everywhere (e.g. getPageMaxKey() reads data[count-1], which
    // underflows to data[-1] when count is 0). This matches the same "every page holds at least 1
    // entry" invariant FAIR's own ceil-division relies on (assumes totalEntries >= numPages, which
    // always holds here since redistribute only runs on a node whose pages already held real data
    // before the entry that overflowed it).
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

    // Eligible pages' target is final the moment it's assigned here (nothing after this touches
    // it), so raw/floorVal/frac can be computed inline instead of in a separate later pass.
    // Frozen pages and the hotspot can't join this pass: a frozen page's target may still move
    // (the fallback below), and the hotspot's target isn't known until every other page is settled.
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

    // Remaining pass: the hotspot and any frozen page (their target could only just have settled,
    // via the fallback above or the assignment on the previous line).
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
    // partial_sort, bounded by O(numPages log remainder) regardless of how large remainder gets
    // (unlike repeatedly scanning for the single best candidate, whose cost scales with
    // remainder * numPages). Enough headroom is guaranteed to exist because redistribute is only
    // attempted when totalEntries/totalCap < kNodeRedistributeThreshold < 1, so the top `remainder`
    // entries by frac[] are all >= 0 (i.e. some page still below its cap) until remainder reaches 0.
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
    auto* root = reinterpret_cast<RootNode<K>*>(block);
    assert(root->getType() == NodeType::ROOT);
    root->sanityCheck();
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
            auto* internal = reinterpret_cast<const InternalNode<K>*>(block);
            assert(!visitedLeaf);
            internal->sanityCheck();
            for (int childIdx = 0; childIdx < internal->getCount(); ++childIdx)
                children.push(internal->getChild(childIdx));
        }
        else {
            assert(type == NodeType::LEAF);
            auto* leaf = reinterpret_cast<const LeafNode<K, V>*>(block);
            leaf->sanityCheck();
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
char* BTree<K, V>::read(PageID blockID, int pageIdx, size_t size) {
    auto* buffer = g_manager->getNextBuffer();
    sm.read(buffer->getData(), getOffset(blockID) + pageIdx * kPageSize, size);
    return buffer->getData();
}

template <typename K, typename V>
char* BTree<K, V>::cachedRead(PageID blockID, int pageIdx) {
    const Offset offset = getOffset(blockID) + pageIdx * kPageSize;
    if (!g_bufferPool->enabled()) {
        // No peek()/put() bookkeeping at all when disabled -- see index/btree/tree.cpp's
        // cachedRead for why. Still draws from the read ring, not the insert ring.
        auto* dst = g_bufferPool->getNextReadBuffer()->getData();
        sm.read(dst, offset, kPageSize);
        return dst;
    }
    if (const char* cached = g_bufferPool->peek(offset))
        return const_cast<char*>(cached);
    auto* dst = g_bufferPool->getNextReadBuffer()->getData();
    sm.read(dst, offset, kPageSize);
    // Every node type is cache-eligible, leaf included, unless --bufferPoolNonLeafOnly
    if (g_bufferPool->cacheLeaves() || *reinterpret_cast<NodeType*>(dst) != NodeType::LEAF)
        g_bufferPool->put(offset, dst);
    return dst;
}

// Scatter-gather multi-page leaf read used only from scan()'s read-only leaf-reading phase -- see
// leaf_node.h's comment on why
// LeafNode<K,V>::scan/scanRange can take one pointer per page instead of one contiguous buffer.
// Fills pages[i] (i in [0, numPages)) with either a zero-copy peek() pointer straight into
// g_bufferPool's own storage (a hit -- no copy) or a
// pointer into `scratch` for a miss, reading each contiguous run of missed pages in one batched
// read() (a run of length 1 is just a single-page read, no special-casing needed). Every hit page
// costs zero I/O regardless of how many other pages in the same span missed.
// Deliberately never calls BufferPool::put() -- see cacheLeafPages() below and its own comment for
// why that has to wait until the caller is done with every pointer this function handed out.
template <typename K, typename V>
void BTree<K, V>::gatherLeafPages(char** pages, bool* fresh, char* scratch, PageID blockID, int pageIdx, int numPages) {
    if (!g_bufferPool->enabled()) {
        read(scratch, blockID, pageIdx, kPageSize * numPages);
        for (int i = 0; i < numPages; i++) {
            pages[i] = scratch + static_cast<size_t>(i) * kPageSize;
            fresh[i] = false;
        }
        return;
    }
    const Offset base = getOffset(blockID) + pageIdx * kPageSize;
    for (int i = 0; i < numPages; i++) {
        const char* cached = g_bufferPool->peek(base + static_cast<size_t>(i) * kPageSize);
        pages[i] = const_cast<char*>(cached);
        fresh[i] = (cached == nullptr);
    }
    int i = 0;
    while (i < numPages) {
        if (!fresh[i]) {
            i++;
            continue;
        }
        const int runStart = i;
        while (i < numPages && fresh[i])
            i++;
        const int runLen = i - runStart;
        read(scratch + static_cast<size_t>(runStart) * kPageSize, blockID, pageIdx + runStart, kPageSize * runLen);
        for (int j = runStart; j < runStart + runLen; j++)
            pages[j] = scratch + static_cast<size_t>(j) * kPageSize;
    }
}

// Caches every page gatherLeafPages() marked `fresh`. Must only be called after the caller is
// completely done dereferencing every pointer gatherLeafPages() returned for this same span --
// BufferPool::put()'s eviction path (system/buffer_pool.h) actually destroys the evicted list
// node, so calling put() while a peek()-returned pointer from this same still-pending read is
// alive risks evicting (and dangling) that exact pointer before it's been read. Every call site
// below gathers, fully consumes (via LeafNode<K,V>::scan/scanRange), and only then caches -- never
// interleaving a gather for the *next* span with caching the *current* one's still-live pointers.
template <typename K, typename V>
void BTree<K, V>::cacheLeafPages(char* const* pages, const bool* fresh, PageID blockID, int pageIdx, int numPages) {
    if (!g_bufferPool->enabled() || !g_bufferPool->cacheLeaves()) // only ever called on leaf pages
        return;
    const Offset base = getOffset(blockID) + pageIdx * kPageSize;
    for (int i = 0; i < numPages; i++)
        if (fresh[i])
            g_bufferPool->put(base + static_cast<size_t>(i) * kPageSize, pages[i]);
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
    std::vector<double> utilizations;
    std::queue<PageID> pending;
    alignas(kBlockSize) char block[kBlockSize];

    uint64_t globalTotalEntries = 0;
    uint64_t globalUsedEntries = 0;
    pending.push(rootID);
    while (!pending.empty()) {
        uint64_t totalEntries = 0;
        uint64_t usedEntries = 0;
        std::queue<PageID> temp;
        do {
            PageID blockID = pending.front();
            pending.pop();
            read(block, blockID, 0, kPageSize * kMaxPages);
            auto type = *reinterpret_cast<NodeType*>(block);
            if (type == NodeType::ROOT) {
                auto* root = reinterpret_cast<RootNode<K>*>(block);
                int count = root->getCount();
                totalEntries += RootNode<K>::kPageCap;
                usedEntries += count;
                for (int childIdx = 0; childIdx < count; ++childIdx)
                    temp.push(root->getChild(childIdx));
            }
            else if (type == NodeType::INTERNAL) {
                auto* internal = reinterpret_cast<InternalNode<K>*>(block);
                int count = internal->getCount();
                totalEntries += InternalNode<K>::kFirstPageCap + InternalNode<K>::kPageCap * (internal->getNumPages() - 1);
                usedEntries += count;
                for (int childIdx = 0; childIdx < count; ++childIdx)
                    temp.push(internal->getChild(childIdx));
            }
            else {
                auto* leaf = reinterpret_cast<LeafNode<K, V>*>(block);
                int count = leaf->getCount();
                totalEntries += LeafNode<K, V>::kFirstPageCap + LeafNode<K, V>::kPageCap * (leaf->getNumPages() - 1);
                usedEntries += count;
            }
        } while(!pending.empty());
        globalTotalEntries += totalEntries;
        globalUsedEntries += usedEntries;
        double util = static_cast<double>(usedEntries) / totalEntries;
        utilizations.push_back(util);
        pending = std::move(temp);
    }
    
    for (int i=0; i<utilizations.size(); ++i)
        std::cout << "Level " << i << " Utilization: " << utilizations[i] * 100 << "%\n";
    return static_cast<double>(globalUsedEntries) / globalTotalEntries;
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
                auto* root = reinterpret_cast<RootNode<K>*>(block);
                int count = root->getCount();
                level.pages += 1;
                level.entries += count;
                for (int childIdx = 0; childIdx < count; ++childIdx)
                    temp.push(root->getChild(childIdx));
            }
            else if (type == NodeType::INTERNAL) {
                auto* internal = reinterpret_cast<InternalNode<K>*>(block);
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

} // namespace PocoTree 
