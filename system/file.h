#pragma once

#include "system/global.h"
#include "system/allocator.h"

#include <cassert>
#include <cerrno>
#include <cstdint>
#include <cstring>
#include <fcntl.h>
#include <map>
#include <unistd.h>

class FileManager {
public:
    struct IOStats {
        uint64_t readOps = 0;
        uint64_t writeOps = 0;
        uint64_t readBytes = 0;
        uint64_t writeBytes = 0;
        std::map<size_t, uint64_t> readSizeHistogram;
        std::map<size_t, uint64_t> writeSizeHistogram;
    };

    // FileManager(const std::string& file, bool truncate=false) { 
    FileManager(const std::string& file, bool truncate=true) { 
        open(file, truncate);
        _allocator = Allocator(tail());
    }

    ~FileManager() { sync(); close(); }

    void open(const std::string& file, bool truncate=false) {
        _file = file;
        int flags = O_RDWR | O_CREAT;
        // #if defined(__linux__)
        // flags |= O_DIRECT;
        // #endif
        if (truncate) flags |= O_TRUNC;
        _fd = ::open(_file.c_str(), flags, 0644);
        if (_fd < 0) throw std::runtime_error("Failed to open file: " + _file);
    }

    void close() {
        if (_fd >= 0) {
            ::close(_fd);
            _fd = -1;
        }
    }

    int getFD() const { return _fd; }

    uint64_t alloc(size_t size) { return _allocator.alloc(size); }
    bool append(uint64_t offset, size_t size) { return _allocator.append(offset, size); }
    void free(uint64_t offset) { _allocator.free(offset); }
    size_t getAllocatedPages(uint64_t offset) const {
        return const_cast<Allocator&>(_allocator).getAllocatedPages(offset);
    }
    void resetIOStats() { _ioStats = IOStats{}; }
    const IOStats& getIOStats() const { return _ioStats; }

    void read(char* buffer, uint64_t offset, size_t size) {
        _ioStats.readOps += 1;
        _ioStats.readBytes += size;
        _ioStats.readSizeHistogram[size] += 1;
        size_t bytes = 0;
        while (bytes < size) {
            ssize_t n = ::pread(_fd, buffer + bytes, size - bytes, static_cast<off_t>(offset + bytes));
            if (n < 0) {
                throw std::runtime_error(
                    "Failed to read from file: " + _file + " (offset=" + std::to_string(offset + bytes) +
                    " size=" + std::to_string(size - bytes) + " errno=" + std::to_string(errno) + ": " +
                    std::string(::strerror(errno)) + ")");
            }
            else if (n == 0) 
                break; // EOF
            bytes += static_cast<size_t>(n);
        }
    }

    void write(char* buffer, uint64_t offset, size_t size) {
        _ioStats.writeOps += 1;
        _ioStats.writeBytes += size;
        _ioStats.writeSizeHistogram[size] += 1;
        size_t bytes = 0;
        while (bytes < size) {
            ssize_t n = ::pwrite(_fd, buffer + bytes, size - bytes, static_cast<off_t>(offset + bytes));
            if (n < 0) {
                throw std::runtime_error(
                    "Failed to write to file: " + _file + " (errno=" + std::to_string(errno) + ": " + std::string(::strerror(errno)) + ")");
            }
            bytes += static_cast<size_t>(n);
        }
    }

    void sync() {
        if (_fd >= 0 && ::fsync(_fd) < 0) {
            throw std::runtime_error(
                "Failed to sync file: " + _file + " (errno=" + std::to_string(errno) + ": " + std::string(::strerror(errno)) + ")");
        }
    }

    uint64_t tail() const { return static_cast<uint64_t>(::lseek(_fd, 0, SEEK_END)); }

private:
    std::string _file;
    int _fd = -1;
    Allocator _allocator;
    IOStats _ioStats;
};
