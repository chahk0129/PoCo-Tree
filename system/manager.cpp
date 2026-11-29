#include "system/global.h"
#include "system/manager.h"
#include "system/buffer_pool.h"
#include "index/wrapper.h"
#include "util/buffer.h"

template <typename K, typename V>
Manager<K, V>::Manager() : index(nullptr) {
    size_t numBuffers = kMaxTreeHeight;
    for (size_t i=0; i<numBuffers; i++)
        siblingBuffers.push_back(new Buffer<K>(kBlockSize));
}

template <typename K, typename V>
Manager<K, V>::~Manager() {
    for (auto buffer : siblingBuffers) delete buffer;
}

// getBuffer()/getCurrentBuffer()/getNextBuffer() forward to g_bufferPool, which now owns this
// ring (see system/buffer_pool.h's class comment). The reinterpret_cast is safe in practice --
// this codebase only ever instantiates Manager<Key, Value> (see this file's own explicit
// instantiation below), so K is always Key here; Buffer<K> and Buffer<Key> are the same type in
// every build that actually exists.
template <typename K, typename V>
Buffer<K>* Manager<K, V>::getBuffer(int idx) {
    return reinterpret_cast<Buffer<K>*>(g_bufferPool->getBuffer(idx));
}

template <typename K, typename V>
Buffer<K>* Manager<K, V>::getCurrentBuffer() {
    return reinterpret_cast<Buffer<K>*>(g_bufferPool->getCurrentBuffer());
}

template <typename K, typename V>
Buffer<K>* Manager<K, V>::getNextBuffer() {
    return reinterpret_cast<Buffer<K>*>(g_bufferPool->getNextBuffer());
}

template <typename K, typename V>
Buffer<K>* Manager<K, V>::getSiblingBuffer() {
    siblingIdx++;
    return siblingBuffers[siblingIdx % siblingBuffers.size()];
}

template class Manager<Key, Value>;