#pragma once

#include "kernel_operator.h"

constexpr int kElements = 64;

extern "C" __global__ __aicore__ void vector_add(GM_ADDR a, GM_ADDR b, GM_ADDR c);
