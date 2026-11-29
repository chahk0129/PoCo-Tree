#pragma once

#include "system/global.h"
#include <queue>
#include <unordered_map>

static constexpr size_t kNumPageFragments = kMaxPages;

// TODO: support across runs by tracking allocations
//       in a disk-based structure and reusing freed space
class Allocator {
public:
    Allocator() : offset(0) {
        freeList.resize(kNumPageFragments);
    }

    Allocator(Offset initialOffset) : offset(initialOffset) {
        freeList.resize(kNumPageFragments);
    }
    
    bool canAppend(Offset addr) {
        auto it = allocMap.find(addr);
        if (it == allocMap.end())
            return false;
        return offset == addr + it->second;
    }

    bool append(Offset addr, size_t size) {
        if (!canAppend(addr))
            return false;

        allocMap[addr] += size;
        offset += size;
        return true;
    }

    size_t getAllocatedPages(Offset addr) {
        auto it = allocMap.find(addr);
        if (it == allocMap.end()) // may result in errors upon a rerun
            throw std::invalid_argument("Address not allocated: " + std::to_string(addr));
        return it->second / kPageSize;
    }

    Offset alloc(size_t size) {
        size_t numPages = (size + kPageSize - 1) / kPageSize;
        if (numPages > kNumPageFragments)
            throw std::invalid_argument("Alloc size exceeds a block size");

        auto& queue = freeList[numPages - 1];
        if (!queue.empty()) {
            Offset addr = queue.front();
            queue.pop();
            allocMap[addr] = numPages * kPageSize;
            return addr;
        }

        Offset addr = offset;
        offset += numPages * kPageSize;
        allocMap[addr] = numPages * kPageSize;
        return addr;
    }

    void free(Offset addr) {
        auto it = allocMap.find(addr);
        if (it != allocMap.end()) {
            size_t numPages = it->second / kPageSize;
            assert(numPages <= kNumPageFragments);
            freeList[numPages - 1].push(addr);
            allocMap.erase(it);
        }
        // else: free on a previously-run address is ignored for now
        // TODO: make the allocation tracking disk-based to support recovery and reuse of freed space across runs
    }

private:
    Offset offset;
    std::vector<std::queue<Offset>> freeList;
    std::unordered_map<Offset, size_t> allocMap;
};
