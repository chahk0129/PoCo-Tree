#pragma once

#include <cstring>
#include <string>

template <size_t KeySize>
class StringKey {
public:
    StringKey() { memset(data, 0, KeySize); }
    StringKey(const StringKey& other) { memcpy(data, other.data, KeySize); }
    StringKey(const std::string& str) {
        memset(data, 0, KeySize);
        size_t copySize = std::min(str.size(), KeySize - 1);
        memcpy(data, str.data(), copySize);
    }

    inline StringKey& operator=(const StringKey& other) {
        memcpy(data, other.data, KeySize);
        return *this;
    }

    inline StringKey(const std::string& str) {
        memset(data, 0, KeySize);
        size_t copySize = std::min(str.size(), KeySize - 1);
        memcpy(data, str.data(), copySize);
    }

    inline bool operator<(const StringKey& other)  const { return strcmp(data, other.data) < 0; }
    inline bool operator>(const StringKey& other)  const { return strcmp(data, other.data) > 0; }
    inline bool operator==(const StringKey& other) const { return strcmp(data, other.data) == 0; }
    inline bool operator<=(const StringKey& other) const { return !(*this > other); }
    inline bool operator>=(const StringKey& other) const { return !(*this < other); }
    inline bool operator!=(const StringKey& other) const { return !(*this == other); }

private:
    char data[KeySize];
};