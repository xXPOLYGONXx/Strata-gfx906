// keeps one card busy with memory traffic for N seconds: enough to see whether DPM ramps sclk/mclk under load
#include <hip/hip_runtime.h>
#include <cstdio>
#include <cstdlib>
#include <chrono>
__global__ void stream(const float* __restrict__ a, float* __restrict__ b, size_t n) {
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t stride = (size_t)gridDim.x * blockDim.x;
    float acc = 0.f;
    for (; i < n; i += stride) acc += a[i] * 1.000001f;
    if (acc == 12345.678f) b[0] = acc;   // never true: keeps the loads alive
}
int main(int argc, char** argv) {
    int secs = argc > 1 ? atoi(argv[1]) : 30;
    size_t n = 512ull * 1024 * 1024;      // 2 GiB of floats
    float *a, *b;
    if (hipMalloc(&a, n * 4) != hipSuccess) { printf("alloc failed\n"); return 1; }
    hipMalloc(&b, 4);
    hipMemset(a, 1, n * 4);
    auto t0 = std::chrono::steady_clock::now();
    long iters = 0;
    while (std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count() < secs) {
        stream<<<2048, 256>>>(a, b, n);
        hipDeviceSynchronize();
        ++iters;
    }
    double el = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    printf("iters=%ld elapsed=%.1fs  %.1f GB/s read\n", iters, el, iters * (double)n * 4 / el / 1e9);
    hipFree(a); hipFree(b);
    return 0;
}
