#include "compression/compression.h"
#include <cassert>
#include <iostream>
#include <vector>

template <typename T>
bool test_encode_decode(std::vector<T>& data, 
                        int (*encode_func)(const T*, std::size_t, std::vector<std::byte>&), 
                        int (*decode_func)(const std::byte*, std::size_t, std::size_t, std::vector<T>&)) {
    std::vector<std::byte> out;
    int result = encode_func(data.data(), data.size(), out);
    if (result != 0) {
        std::cerr << "Encoding failed with error code: " << result << std::endl;
        return false;
    }

    std::vector<T> decoded;
    result = decode_func(out.data(), out.size(), data.size(), decoded);
    if (result != 0) {
        std::cerr << "Decoding failed with error code: " << result << std::endl;
        return false;
    }
    
    if (decoded.size() != data.size()) {
        std::cerr << "Decoded size mismatch: expected " << data.size() << ", got " << decoded.size() << std::endl;
        return false;
    }
    
    for (std::size_t i = 0; i < data.size(); i++) {
        if (decoded[i] != data[i]) {
            std::cerr << "Decoded value mismatch at index " << i << ": expected " << data[i] << ", got " << decoded[i] << std::endl;
            return false;
        }
    }
    
    std::cout << data.size() << " values (" << data.size() * sizeof(T) << " B) encoded into " << out.size() << " bytes" << std::endl;
    return true;
}

void test_varint_encode_decode() {
    std::cout << "Testing varint encoding/decoding..." << std::endl;
    
    // Test int32_t
    {
        using Type = int32_t;
        std::vector<Type> val = {42};
        bool success = test_encode_decode<Type>(val, Compression::delta_encode<Type>, Compression::delta_decode<Type>);
        assert(success);
    }
    
    // Test uint64_t
    {
        using Type = uint64_t;
        std::vector<Type> val = {1000000000ULL};
        bool success = test_encode_decode<Type>(val, Compression::delta_encode<Type>, Compression::delta_decode<Type>);
        assert(success);
    }
    std::cout << "  ✓ varint tests passed" << std::endl;
}

bool test_zigzag_encode_decode() {
    std::cout << "Testing ZigZag encoding/decoding..." << std::endl;
    
    // Test int64_t with a range of positive and negative values
    {
        using Type = int64_t;
        std::vector<Type> val = {0, -1, 1, -2, 2, -100, 100, std::numeric_limits<Type>::min(), std::numeric_limits<Type>::max()};
        // Compression::zigzag_encode/decode operate on single values (not arrays).
        // Encode each value into the output buffer and then decode sequentially.
        std::vector<std::byte> out;
        for (const Type& v : val) {
            Compression::zigzag_encode<Type>(v, out);
        }

        std::vector<Type> decoded;
        std::size_t pos = 0;
        for (std::size_t i = 0; i < val.size(); ++i) {
            Type x{};
            int r = Compression::zigzag_decode<Type>(out.data(), out.size(), pos, x);
            if (r != 0) {
                std::cerr << "ZigZag decoding failed with error code: " << r << std::endl;
                assert(false);
            }
            decoded.push_back(x);
        }

        if (decoded.size() != val.size()) {
            std::cerr << "Decoded size mismatch: expected " << val.size() << ", got " << decoded.size() << std::endl;
            assert(false);
        }
        for (std::size_t i = 0; i < val.size(); i++) {
            if (decoded[i] != val[i]) {
                std::cerr << "Decoded value mismatch at index " << i << ": expected " << val[i] << ", got " << decoded[i] << std::endl;
                assert(false);
            }
        }
    }
    
    std::cout << "  ✓ ZigZag tests passed" << std::endl;
    return true;
}

void test_delta_encode_decode() {
    std::cout << "Testing delta encoding/decoding..." << std::endl;
    
    // Test int64_t
    {
        using Type = int64_t;
        std::vector<Type> data = {100, 110, 115, 120, 130};
        bool success = test_encode_decode<Type>(data, Compression::delta_encode<Type>, Compression::delta_decode<Type>);
        assert(success);
    }
    
    // Test uint32_t
    {
        using Type = uint32_t;
        std::vector<Type> data = {1, 2, 3, 5, 8, 13, 21};
        bool success = test_encode_decode<Type>(data, Compression::delta_encode<Type>, Compression::delta_decode<Type>);
        assert(success);
    }
    
    std::cout << "  ✓ delta tests passed" << std::endl;
}

void test_delta_of_delta_encode_decode() {
    std::cout << "Testing delta-of-delta encoding/decoding..." << std::endl;
    
    // Test int64_t with monotonic increasing deltas
    {
        using Type = int64_t;
        std::vector<Type> data = {100, 110, 121, 133, 146, 160};
        bool success = test_encode_decode<Type>(data, Compression::delta_of_delta_encode<Type>, Compression::delta_of_delta_decode<Type>);
        assert(success);
    }
    
    // Test uint32_t
    {
        using Type = uint32_t;
        std::vector<Type> data = {10, 20, 31, 43, 56, 70};
        bool success = test_encode_decode<Type>(data, Compression::delta_of_delta_encode<Type>, Compression::delta_of_delta_decode<Type>);
        assert(success);
    }
    
    std::cout << "  ✓ delta-of-delta tests passed" << std::endl;
}

void test_delta_of_delta_rle_encode_decode() {
    std::cout << "Testing delta-of-delta RLE encoding/decoding..." << std::endl;
    
    // Test int64_t with runs of constant deltas
    {
        using Type = int64_t;
        std::vector<Type> data = {100, 110, 120, 130, 140, 141, 142, 143, 153, 163};
        bool success = test_encode_decode<Type>(data, Compression::delta_of_delta_rle_encode<Type>, Compression::delta_of_delta_rle_decode<Type>);
        assert(success);
    }
    
    // Test uint32_t
    {
        using Type = uint32_t;
        std::vector<Type> data = {1, 2, 3, 4, 5, 15, 25, 35};
        bool success = test_encode_decode<Type>(data, Compression::delta_of_delta_rle_encode<Type>, Compression::delta_of_delta_rle_decode<Type>);
        assert(success);
    }
    
    std::cout << "  ✓ delta-of-delta RLE tests passed" << std::endl;
}

void test_edge_cases() {
    std::cout << "Testing edge cases..." << std::endl;
    
    // Empty array
    {
        using Type = int32_t;
        std::vector<Type> data = {};
        bool success = test_encode_decode<Type>(data, Compression::delta_of_delta_rle_encode<Type>, Compression::delta_of_delta_rle_decode<Type>);
        assert(success);
    }
    
    // Single element
    {
        using Type = uint64_t;
        std::vector<Type> data = {42};
        bool success = test_encode_decode<Type>(data, Compression::delta_of_delta_rle_encode<Type>, Compression::delta_of_delta_rle_decode<Type>);
        assert(success);
    }
    
    // Two elements
    {
        using Type = int64_t;
        std::vector<Type> data = {100, 200};
        bool success = test_encode_decode<Type>(data, Compression::delta_of_delta_rle_encode<Type>, Compression::delta_of_delta_rle_decode<Type>);
        assert(success);
    }
        
    std::cout << "  ✓ edge case tests passed" << std::endl;
}

int main() {
    std::cout << "Running compression generic template tests...\n" << std::endl;
    
    test_varint_encode_decode();
    test_delta_encode_decode();
    test_delta_of_delta_encode_decode();
    test_delta_of_delta_rle_encode_decode();
    test_edge_cases();
    
    std::cout << "\n✓ All tests passed!" << std::endl;
    return 0;
}
