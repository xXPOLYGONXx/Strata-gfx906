// bench/gfx906-dot-tops.hip - what gfx906's dot units actually deliver, under the rules that decide it.
//
// gfx906 (Vega 20) has no matrix cores.  Its densest arithmetic is the dot family:
//   v_dot4_i32_i8  (__builtin_amdgcn_sdot4)  - 4 int8 MACs -> int32 per lane per cycle
//   v_dot8_i32_i4  (__builtin_amdgcn_sdot8)  - 8 int4 MACs -> int32
// This measures the ceiling a real expert GEMM can aim at, at two ILP levels, with operands kept in
// REGISTERS for the whole loop.  An LDS load inside the body makes this kernel LDS-latency bound instead
// (measured: ~4% of peak) - the first lesson of the exercise, and the reason the ILP-1 case is here too.
//
//   build: hipcc --offload-arch=gfx906 -O3 gfx906-dot-tops.hip -o gfx906-dot-tops
//   run:   gfx906-dot-tops [workgroups_per_cu=2] [threads=256] [iters=8192]
#include <hip/hip_runtime.h>

#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <vector>

#define CK(x) do { const hipError_t e_ = (x); if (e_ != hipSuccess) { \
    std::fprintf(stderr, "%s:%d %s\n", __FILE__, __LINE__, hipGetErrorString(e_)); std::exit(1); } } while (0)

namespace {

// ILP 8: eight independent accumulator chains, operands kept in registers.
__global__ void __launch_bounds__(256) dot4_ilp8_kernel(const int* __restrict__ src, int iters, int* __restrict__ out) {
    int w[8], x[8], a[8] = {0, 0, 0, 0, 0, 0, 0, 0};
#pragma unroll
    for (int j = 0; j < 8; ++j) { w[j] = src[(threadIdx.x + j * 37) & 1023]; x[j] = src[(threadIdx.x + j * 53) & 1023] | 1; }
    for (int it = 0; it < iters; ++it) {
#pragma unroll
        for (int j = 0; j < 8; ++j) a[j] = __builtin_amdgcn_sdot4(w[j], x[j], a[j], false);
    }
    out[blockIdx.x * blockDim.x + threadIdx.x] = a[0] + a[1] + a[2] + a[3] + a[4] + a[5] + a[6] + a[7];
}

// ILP 1: one dependent chain - the shape a plain GEMV inner loop has.
__global__ void __launch_bounds__(256) dot4_ilp1_kernel(const int* __restrict__ src, int iters, int* __restrict__ out) {
    const int w = src[threadIdx.x & 1023], x = src[(threadIdx.x + 11) & 1023] | 1;
    int a = 0;
    for (int it = 0; it < iters; ++it) a = __builtin_amdgcn_sdot4(w, x, a, false);
    out[blockIdx.x * blockDim.x + threadIdx.x] = a;
}

// ILP 2: two chains interleaved (what most quantized GEMV kernels actually get).
__global__ void __launch_bounds__(256) dot4_ilp2_kernel(const int* __restrict__ src, int iters, int* __restrict__ out) {
    int w0 = src[threadIdx.x & 1023], x0 = src[(threadIdx.x + 11) & 1023] | 1;
    int w1 = src[(threadIdx.x + 23) & 1023], x1 = src[(threadIdx.x + 31) & 1023] | 1;
    int a0 = 0, a1 = 0;
    for (int it = 0; it < iters; ++it) {
        a0 = __builtin_amdgcn_sdot4(w0, x0, a0, false);
        a1 = __builtin_amdgcn_sdot4(w1, x1, a1, false);
    }
    out[blockIdx.x * blockDim.x + threadIdx.x] = a0 + a1;
}

// int4: the same shape with the densest unit the chip has.
__global__ void __launch_bounds__(256) dot8_ilp8_kernel(const int* __restrict__ src, int iters, int* __restrict__ out) {
    int w[8], x[8], a[8] = {0, 0, 0, 0, 0, 0, 0, 0};
#pragma unroll
    for (int j = 0; j < 8; ++j) { w[j] = src[(threadIdx.x + j * 37) & 1023]; x[j] = src[(threadIdx.x + j * 53) & 1023] | 1; }
    for (int it = 0; it < iters; ++it) {
#pragma unroll
        for (int j = 0; j < 8; ++j) a[j] = __builtin_amdgcn_sdot8(w[j], x[j], a[j], false);
    }
    out[blockIdx.x * blockDim.x + threadIdx.x] = a[0] + a[1] + a[2] + a[3] + a[4] + a[5] + a[6] + a[7];
}

double run(void (*k)(const int*, int, int*), const int* d, int iters, int blocks, int threads, int* out) {
    hipEvent_t t0, t1;
    CK(hipEventCreate(&t0));
    CK(hipEventCreate(&t1));
    CK(hipEventRecord(t0));
    k<<<blocks, threads>>>(d, iters, out);
    CK(hipEventRecord(t1));
    CK(hipEventSynchronize(t1));
    CK(hipGetLastError());   // a config the launch_bounds rejects must not be timed as a no-op
    float ms = 0;
    CK(hipEventElapsedTime(&ms, t0, t1));
    CK(hipEventDestroy(t0));
    CK(hipEventDestroy(t1));
    return ms;
}

}  // namespace

int main(int argc, char** argv) {
    const int wg_per_cu = argc > 1 ? std::atoi(argv[1]) : 2;
    int threads = argc > 2 ? std::atoi(argv[2]) : 256;
    if (threads > 256) { std::printf("threads capped at 256 (__launch_bounds__)\n"); threads = 256; }
    const int iters = argc > 3 ? std::atoi(argv[3]) : 8192;

    hipDeviceProp_t p{};
    CK(hipGetDeviceProperties(&p, 0));
    const int cus = p.multiProcessorCount;
    const int blocks = cus * wg_per_cu;
    const double clk = p.clockRate / 1e3;   // MHz (HIP reports kHz)

    std::vector<int> h(1024);
    for (int i = 0; i < 1024; ++i) h[(size_t) i] = (int) (i * 2654435761u) & 0x7F7F7F7F;
    int *d = nullptr, *out = nullptr;
    CK(hipMalloc(&d, h.size() * sizeof(int)));
    CK(hipMemcpy(d, h.data(), h.size() * sizeof(int), hipMemcpyHostToDevice));
    CK(hipMalloc(&out, (size_t) blocks * threads * sizeof(int)));

    std::printf("gfx906 dot-unit ceiling: %s, %d CUs at %.0f MHz, %d WG/CU x %d threads, %d iters\n",
                p.name, cus, clk, wg_per_cu, threads, iters);

    struct Case { const char* what; void (*k)(const int*, int, int*); double macs; double ilp; };  // ilp: dots per loop iteration
    const Case cases[] = {
        {"v_dot4_i32_i8  ILP 8", dot4_ilp8_kernel, 4.0, 8.0},
        {"v_dot4_i32_i8  ILP 2", dot4_ilp2_kernel, 4.0, 2.0},
        {"v_dot4_i32_i8  ILP 1", dot4_ilp1_kernel, 4.0, 1.0},
        {"v_dot8_i32_i4  ILP 8", dot8_ilp8_kernel, 8.0, 8.0},
    };
    for (const Case& c : cases) {
        (void) run(c.k, d, iters, blocks, threads, out);   // warm (clock ramp)
        const double ms = run(c.k, d, iters, blocks, threads, out);
        const double lanes = (double) cus * 64.0;                              // wave64
        const double ops = (double) iters * c.ilp * c.macs * 2.0 * (double) blocks * threads;
        const double tops = ops / (ms * 1e9);
        const double peak = lanes * clk * 1e6 * c.macs * 2.0 / 1e12;            // one dot per lane per cycle
        std::printf("  %-22s %8.3f ms  %6.1f TOPS  (%5.1f%% of %.1f TOPS peak)\n", c.what, ms, tops, tops / peak * 100.0, peak);
    }
    CK(hipFree(d));
    CK(hipFree(out));
    return 0;
}
