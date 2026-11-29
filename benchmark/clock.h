#pragma once

#include <chrono>

class Clock {
public:
    Clock() = default;
    void start() { _start = std::chrono::high_resolution_clock::now(); }
    void stop() { _end = std::chrono::high_resolution_clock::now(); }
    double durationSec() const { return std::chrono::duration_cast<std::chrono::duration<double>>(_end - _start).count(); }
    double durationMSec() const { return std::chrono::duration_cast<std::chrono::duration<double, std::milli>>(_end - _start).count(); }
    double durationNSec() const { return std::chrono::duration_cast<std::chrono::duration<double, std::nano>>(_end - _start).count(); }

private:
    std::chrono::high_resolution_clock::time_point _start;
    std::chrono::high_resolution_clock::time_point _end;
};
