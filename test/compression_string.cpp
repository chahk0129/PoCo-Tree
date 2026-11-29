#include "compression/compression.h"
#include <cassert>
#include <cstring>
#include <iostream>
#include <vector>

// Simplified StringKey-like type for testing
template <size_t KeySize>
class TestStringKey {
public:
    char data[KeySize];
    
    TestStringKey() { memset(data, 0, KeySize); }
    TestStringKey(const TestStringKey& other) { memcpy(data, other.data, KeySize); }
    
    void set_string(const char* str) {
        memset(data, 0, KeySize);
        if (str) {
            size_t len = strlen(str);
            size_t copySize = (len < KeySize) ? len : (KeySize - 1);
            memcpy(data, str, copySize);
        }
    }
    
    bool operator==(const TestStringKey& other) const {
        return memcmp(data, other.data, KeySize) == 0;
    }
    
    bool operator<(const TestStringKey& other) const {
        return strcmp(data, other.data) < 0;
    }
};

// Helper function to compress TestStringKey using byte-level serialization
template <size_t KeySize>
int testkey_encode(const TestStringKey<KeySize>* data, std::size_t n, std::vector<std::byte>& out) {
    if (!data && n != 0)
        return -1;
    out.clear();
    out.reserve(n * KeySize);
    if (n == 0)
        return 0;

    // Store all keys as-is (no compression for now)
    for (std::size_t i = 0; i < n; i++) {
        out.insert(out.end(), reinterpret_cast<const std::byte*>(data[i].data), 
                   reinterpret_cast<const std::byte*>(data[i].data) + KeySize);
    }
    return 0;
}

template <size_t KeySize>
int testkey_decode(const std::byte* data, std::size_t size, std::size_t n, std::vector<TestStringKey<KeySize>>& out) {
    if (!data && size != 0)
        return -1;
    out.clear();
    out.resize(n);
    if (n == 0)
        return 0;

    if (size < n * KeySize)
        return -1;

    std::size_t pos = 0;
    for (std::size_t i = 0; i < n; i++) {
        std::memcpy(out[i].data, data + pos, KeySize);
        pos += KeySize;
    }
    return 0;
}

void test_stringkey_like_compression() {
    std::cout << "Testing StringKey-like compression..." << std::endl;
    
    // Create some TestStringKey objects
    std::vector<TestStringKey<16>> keys(5);
    keys[0].set_string("apple");
    keys[1].set_string("application");
    keys[2].set_string("apply");
    keys[3].set_string("banana");
    keys[4].set_string("bandana");
    
    // Test compression
    std::vector<std::byte> out;
    int result = testkey_encode<16>(keys.data(), 5, out);
    assert(result == 0);
    std::cout << "  Compressed 5 keys to " << out.size() << " bytes" << std::endl;
    
    // Test decompression
    std::vector<TestStringKey<16>> decoded;
    result = testkey_decode<16>(out.data(), out.size(), 5, decoded);
    assert(result == 0);
    assert(decoded.size() == 5);
    
    // Verify all keys are correctly decoded
    for (size_t i = 0; i < 5; i++) {
        assert(decoded[i] == keys[i]);
        std::cout << "  Key " << i << " matches: ✓" << std::endl;
    }
    
    std::cout << "  ✓ StringKey-like compression tests passed" << std::endl;
}

int main() {
    std::cout << "Running StringKey-like compression tests...\n" << std::endl;
    
    test_stringkey_like_compression();
    
    std::cout << "\n✓ All StringKey-like tests passed!" << std::endl;
    return 0;
}
