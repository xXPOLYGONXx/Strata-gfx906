// What does one small kernel launch cost on this card?  Decode issues ~1440 of them per token
// (48 layers x top-10 experts x 3 projections).  Three cases:
//   1. tiny kernels, one sync per batch  - the launch cost a graph/fused path approaches
//   2. tiny kernels, sync after each     - the cost of a dependent chain of small kernels
//   3. a 1x2560x640 product done NAIVELY in ONE block of 640 threads.  This is NOT the engine's kernel and is not a
//      number to quote for it: one block leaves 59 of the card's 60 CUs idle and every thread walks K serially.  It is
//      here to show how badly a small GEMM can go if it is not shaped for the card, nothing more.
#include <hip/hip_runtime.h>
#include <cstdio>
#include <chrono>
__global__ void tiny(float* p) { if (threadIdx.x == 0 && blockIdx.x == 0) p[0] += 1.f; }
__global__ void gemm_like(const float* a, const float* b, float* c, int M, int N, int K) {
    // one 1x2560x640 expert product's shape, done naively: enough to be a real small GEMM, not a no-op
    int n = blockIdx.x * blockDim.x + threadIdx.x;
    if (n >= N) return;
    float acc = 0.f;
    for (int k = 0; k < K; ++k) acc += a[k] * b[(size_t)k * N + n];
    c[n] = acc;
}
int main() {
    float* p; hipMalloc(&p, 4);
    const int L = 1440;                       // launches per decoded token (48 layers x 10 experts x 3)
    // 1. back-to-back tiny launches, one sync at the end (what a fused/graph path would approach)
    for (int w = 0; w < 50; ++w) tiny<<<1, 64>>>(p);
    hipDeviceSynchronize();
    auto t0 = std::chrono::steady_clock::now();
    for (int r = 0; r < 20; ++r) { for (int i = 0; i < L; ++i) tiny<<<1, 64>>>(p); hipDeviceSynchronize(); }
    double el = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    printf("tiny launches, sync per batch : %6.2f us/launch  -> %5.1f ms for %d  (%.0f tok/s ceiling)\n",
           el / (20.0 * L) * 1e6, el / 20 * 1000, L, 20 / el);
    // 2. sync after every launch (what a dependent chain of small kernels costs)
    t0 = std::chrono::steady_clock::now();
    for (int r = 0; r < 5; ++r) { for (int i = 0; i < L; ++i) { tiny<<<1, 64>>>(p); hipDeviceSynchronize(); } }
    el = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    printf("tiny launches, sync each      : %6.2f us/launch  -> %5.1f ms for %d  (%.0f tok/s ceiling)\n",
           el / (5.0 * L) * 1e6, el / 5 * 1000, L, 5 / el);
    // 3. the real shape: 1 x 2560 x 640, one block of 640 threads
    float *a, *b, *c; hipMalloc(&a, 2560 * 4); hipMalloc(&b, 2560 * 640 * 4); hipMalloc(&c, 640 * 4);
    hipMemset(a, 1, 2560 * 4); hipMemset(b, 1, 2560 * 640 * 4);
    for (int w = 0; w < 20; ++w) gemm_like<<<1, 640>>>(a, b, c, 1, 640, 2560);
    hipDeviceSynchronize();
    t0 = std::chrono::steady_clock::now();
    for (int r = 0; r < 5; ++r) { for (int i = 0; i < L; ++i) { gemm_like<<<1, 640>>>(a, b, c, 1, 640, 2560); hipDeviceSynchronize(); } }
    el = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    printf("1x2560x640 GEMM, sync each    : %6.2f us/launch  -> %5.1f ms for %d  (%.0f tok/s ceiling)\n",
           el / (5.0 * L) * 1e6, el / 5 * 1000, L, 5 / el);
    return 0;
}
