#include "vector_add.h"
#include "tikicpulib.h"

#include <cstdio>

int main() {
    constexpr int bytes = kElements * sizeof(float);
    auto *a = reinterpret_cast<float *>(AscendC::GmAlloc(bytes));
    auto *b = reinterpret_cast<float *>(AscendC::GmAlloc(bytes));
    auto *c = reinterpret_cast<float *>(AscendC::GmAlloc(bytes));

    for (int i = 0; i < kElements; ++i) {
        a[i] = static_cast<float>(i);
        b[i] = static_cast<float>(2 * i + 1);
        c[i] = 0.0f;
    }

    AscendC::SetKernelMode(KernelMode::AIV_MODE);
    ICPU_RUN_KF(vector_add, 1, reinterpret_cast<GM_ADDR>(a),
                reinterpret_cast<GM_ADDR>(b), reinterpret_cast<GM_ADDR>(c));

    int errors = 0;
    for (int i = 0; i < kElements; ++i) {
        const float expected = a[i] + b[i];
        if (c[i] != expected) {
            std::fprintf(stderr, "c[%d] = %g, expected %g\n", i, c[i], expected);
            ++errors;
        }
    }

    if (errors == 0) {
        std::printf("PASS: %d sums checked. c[0] = %g, c[%d] = %g\n",
                    kElements, c[0], kElements - 1, c[kElements - 1]);
    }
    AscendC::GmFree(a);
    AscendC::GmFree(b);
    AscendC::GmFree(c);
    return errors == 0 ? 0 : 1;
}
