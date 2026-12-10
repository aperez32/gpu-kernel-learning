// Times launch_add at several block sizes and prints CSV: threads,ms,gbs
#include <cuda_runtime.h>
#include <cstdio>
#include <cstdlib>

#define CUDA_CHECK(call)                                                               \
    do {                                                                               \
        cudaError_t err = (call);                                                      \
        if (err != cudaSuccess) {                                                      \
            fprintf(stderr, "CUDA error %s at %s:%d\n", cudaGetErrorString(err),       \
                    __FILE__, __LINE__);                                               \
            exit(1);                                                                   \
        }                                                                              \
    } while (0)

void launch_add(const float* a, const float* b, float* c, int n, int threads);  // kernel.cu

int main() {
    // 2^26 floats = 256 MiB per array: far bigger than the 36 MiB L2, so we measure DRAM, not cache.
    int n = 1 << 26;
    size_t bytes = (size_t)n * sizeof(float);
    float *a, *b, *c;
    CUDA_CHECK(cudaMalloc(&a, bytes));
    CUDA_CHECK(cudaMalloc(&b, bytes));
    CUDA_CHECK(cudaMalloc(&c, bytes));
    // Values don't matter for timing, but initialize so we never time on garbage/NaN.
    CUDA_CHECK(cudaMemset(a, 0, bytes));
    CUDA_CHECK(cudaMemset(b, 0, bytes));

    // CUDA events are timestamps recorded *on the GPU*, so they measure kernel time,
    // not CPU-side launch overhead.
    cudaEvent_t start, stop;
    CUDA_CHECK(cudaEventCreate(&start));
    CUDA_CHECK(cudaEventCreate(&stop));

    const int reps = 20;
    printf("threads,ms,gbs\n");
    for (int threads = 32; threads <= 1024; threads *= 2) {
        launch_add(a, b, c, n, threads);  // warmup: first launch pays one-time costs
        CUDA_CHECK(cudaGetLastError());

        CUDA_CHECK(cudaEventRecord(start));
        for (int r = 0; r < reps; r++) launch_add(a, b, c, n, threads);
        CUDA_CHECK(cudaEventRecord(stop));
        CUDA_CHECK(cudaEventSynchronize(stop));  // wait until the GPU reaches `stop`
        CUDA_CHECK(cudaGetLastError());

        float total_ms;
        CUDA_CHECK(cudaEventElapsedTime(&total_ms, start, stop));
        float ms = total_ms / reps;
        double gbs = 3.0 * bytes / (ms * 1e-3) / 1e9;  // read a + read b + write c
        printf("%d,%.4f,%.1f\n", threads, ms, gbs);
    }

    CUDA_CHECK(cudaFree(a));
    CUDA_CHECK(cudaFree(b));
    CUDA_CHECK(cudaFree(c));
    return 0;
}
