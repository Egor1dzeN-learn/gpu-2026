#pragma once

#include "tikicpulib.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <limits>
#include <new>

template <typename T>
class GmBuffer {
public:
    explicit GmBuffer(std::size_t count)
        : values(reinterpret_cast<T *>(AscendC::GmAlloc(count * sizeof(T)))) {
        if (values == nullptr) {
            throw std::bad_alloc();
        }
    }

    ~GmBuffer() { AscendC::GmFree(values); }
    GmBuffer(const GmBuffer &) = delete;
    GmBuffer &operator=(const GmBuffer &) = delete;

    T &operator[](std::size_t index) { return values[index]; }
    GM_ADDR address() const { return reinterpret_cast<GM_ADDR>(values); }

private:
    T *values;
};

struct ReferenceError {
    double max_abs = 0.0;
    double max_rel = 0.0;
    bool passed = true;

    void add(float actual, double expected, double tolerance) {
        if (!std::isfinite(actual)) {
            max_abs = max_rel = std::numeric_limits<double>::infinity();
            passed = false;
            return;
        }
        const double difference = std::abs(actual - expected);
        max_abs = std::max(max_abs, difference);
        max_rel = std::max(max_rel, difference / std::max(std::abs(expected), 1e-7));
        passed = passed && difference <= tolerance;
    }
};

template <typename Run>
double median_debug_ms(Run run) {
    run();
    std::array<double, 3> times{};
    for (double &time : times) {
        const auto start = std::chrono::steady_clock::now();
        run();
        time = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
    }
    std::sort(times.begin(), times.end());
    return times[1];
}
