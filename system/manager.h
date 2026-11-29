#pragma once

#include <vector>

#include "system/global.h"

template <typename K, typename V> class Index;
template <typename K> class Buffer;

template <typename K, typename V>
class Manager {
public:
    Manager();
    ~Manager();

    // Generic setters/getters if you want other key/value types later.
    void setIndex(Index<K, V>* index) { this->index = reinterpret_cast<void*>(index); }
    Index<K, V>* getIndex() const { return reinterpret_cast<Index<K, V>*>(index); }

    // Forwarded to g_bufferPool (system/buffer_pool.h), which now owns this round-robin ring --
    // see its class comment for why. Kept as pass-through methods with the exact same
    // names/signatures so every existing call site across every module (including the compressed
    // ones this repo's buffer-pool caching feature otherwise never touches) keeps working
    // unchanged.
    Buffer<K>* getBuffer(int idx);
    Buffer<K>* getCurrentBuffer();
    Buffer<K>* getNextBuffer();
    Buffer<K>* getSiblingBuffer();

private:
    void* index = nullptr; // type-erased pointer to avoid templating Manager
    uint32_t siblingIdx = 0; // for round-robin sibling buffer allocation
    std::vector<Buffer<K>*> siblingBuffers; // reusable buffers for sibling nodes during splits --
                                             // a distinct, write-side (split construction) concern
                                             // from the read-side ring moved to BufferPool, so
                                             // stays here
};