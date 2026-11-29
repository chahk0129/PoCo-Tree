#pragma once

#include <cstdint>
#include "system/global.h"

template <typename K>
class Buffer {
public:
    Buffer(size_t size): size(size) {
        void* ptr = nullptr;
        if (posix_memalign(&ptr, kBlockSize, size) != 0)
            throw std::bad_alloc();
        data = static_cast<char*>(ptr);
    }
    ~Buffer() { free(data); }

    char* getData() { return data; }
    size_t getSize() const { return size; }
    std::vector<K>& getDecompressedKeys() { return keys; }
    std::vector<std::byte>& getCompressedKeys() { return compressedKeys; }

     // Disable copy and move semantics to prevent accidental copying of large buffers.
private:
    size_t size;
    char* data;
    std::vector<K> keys;
    std::vector<std::byte> compressedKeys;
};