#pragma once

#include "kernel_operator.h"

extern "C" __global__ __aicore__ void gelu_naive(GM_ADDR x, GM_ADDR y, GM_ADDR tiling);
extern "C" __global__ __aicore__ void gelu_ub(GM_ADDR x, GM_ADDR y, GM_ADDR tiling);
