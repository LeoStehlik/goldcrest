// Compare Strix Halo prompt-only BF16 projections with rocBLAS on the same
// stream. Include a second call with new inputs, an offset output, padded
// rows and a short case that would have used a different reduction order.
#include <hip/hip_runtime.h>
#include <rocblas/rocblas.h>
#include "strata/prefill/gemm.hpp"
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

#define OK(call)                                                                                                                      \
    do {                                                                                                                              \
        if ((call) != 0) {                                                                                                            \
            std::fprintf(stderr, "%s failed at line %d\n", #call, __LINE__);                                                          \
            return 1;                                                                                                                 \
        }                                                                                                                             \
    } while (0)
int main() {
    hipDeviceProp_t prop{};
    char version[128] = {};
    if (hipGetDeviceProperties(&prop, 0) != hipSuccess || std::strncmp(prop.gcnArchName, "gfx1151", 7) != 0 ||
        rocblas_get_version_string(version, sizeof(version)) != rocblas_status_success || std::strcmp(version, "5.5.0.cd957402"))
        return 77;
    constexpr int K = 2048, max_t = 4096, max_n = 512;
    rocblas_handle h;
    OK(rocblas_create_handle(&h));
    hipStream_t stream{};
    OK(hipStreamCreate(&stream));
    OK(rocblas_set_stream(h, stream));
    uint16_t *x, *w;
    float *ref, *out;
    OK(hipMalloc(&x, size_t(K) * max_t * sizeof(*x)));
    OK(hipMalloc(&w, size_t(max_n) * K * sizeof(*w)));
    OK(hipMalloc(&ref, size_t(max_t) * max_n * sizeof(*ref) + 256));
    OK(hipMalloc(&out, size_t(max_t) * max_n * sizeof(*out) + 256));
    std::mt19937 g(184);
    std::vector<uint16_t> in(max_t * K);
    for (auto& v : in) v = uint16_t(((g() & 1) << 15) | ((112 + g() % 30) << 7) | (g() & 127));
    OK(hipMemcpy(x, in.data(), in.size() * sizeof(*x), hipMemcpyHostToDevice));
    float a = 1, b = 0;
    uint64_t count = 0;
    {
        strata::prefill::Gemm engine;
        std::string err;
        if (!engine.init(stream, 0, err)) {
            std::fprintf(stderr, "%s\n", err.c_str());
            return 1;
        }
        for (int n : {1, 32, 128, 256, 512})
            for (int r : {64, 1023, 1024, 2048, 3072, 4089, 4096})
                for (int turn : {0, 1}) {
                    const int ld = n == 32 ? 64 : n, offset = n == 32 ? turn * 32 : 0;
                    size_t bytes = (size_t(ld) * r + 64) * sizeof(float);
                    std::vector<float> l(bytes / sizeof(float)), got(l.size());
                    OK(hipMemcpyAsync(w, in.data() + 64 + 512 * turn, n * K * sizeof(*w), hipMemcpyHostToDevice, stream));
                    OK(hipMemsetAsync(out, 0x55, bytes, stream));
                    OK(hipMemsetAsync(ref, 0x55, bytes, stream));
                    OK(rocblas_gemm_ex(h, rocblas_operation_transpose, rocblas_operation_none, n, r, K, &a, w, rocblas_datatype_bf16_r,
                                       K, x, rocblas_datatype_bf16_r, K, &b, ref + offset, rocblas_datatype_f32_r, ld, ref + offset,
                                       rocblas_datatype_f32_r, ld, rocblas_datatype_f32_r, rocblas_gemm_algo_standard, 0, 0));
                    engine.bf16(x, w, out + offset, r, n, K, ld, 0.f);
                    OK(hipMemcpyAsync(l.data(), ref, bytes, hipMemcpyDeviceToHost, stream));
                    OK(hipMemcpyAsync(got.data(), out, bytes, hipMemcpyDeviceToHost, stream));
                    OK(hipStreamSynchronize(stream));
                    if (std::memcmp(l.data(), got.data(), bytes)) {
                        std::fprintf(stderr, "mismatch at %d x %d turn %d\n", r, n, turn);
                        return 1;
                    }
                    count += uint64_t(r) * n;
                }
    }
    std::printf("%llu FP32 elements identical, including fallback calls. Padding untouched.\n",
                static_cast<unsigned long long>(count));
    OK(hipFree(x));
    OK(hipFree(w));
    OK(hipFree(ref));
    OK(hipFree(out));
    OK(rocblas_destroy_handle(h));
    OK(hipStreamDestroy(stream));
}
