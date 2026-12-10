// Times launch_add at growing n (threads fixed at 256) until VRAM runs out. CSV: n,total_mib,reps,ms,gbs
#include <cuda_runtime.h>
#include <cstdio>
#include <cstdlib>
#include <algorithm>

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

// Try to allocate all three arrays; on out-of-memory return false instead of crashing.
bool alloc3(float** a, float** b, float** c, size_t bytes) {
    *a = *b = *c = nullptr;
    if (cudaMalloc(a, bytes) == cudaSuccess && cudaMalloc(b, bytes) == cudaSuccess &&
        cudaMalloc(c, bytes) == cudaSuccess)
        return true;
    cudaFree(*a); cudaFree(*b); cudaFree(*c);  // cudaFree(nullptr) is a no-op
    cudaGetLastError();                         // clear the OOM error so later calls don't see it
    return false;
}

int main() {
    size_t free_b, total_b;
    CUDA_CHECK(cudaMemGetInfo(&free_b, &total_b));
    fprintf(stderr, "VRAM free %.0f MiB of %.0f MiB\n", free_b / 1048576.0, total_b / 1048576.0);

    cudaEvent_t start, stop;
    CUDA_CHECK(cudaEventCreate(&start));
    CUDA_CHECK(cudaEventCreate(&stop));

    printf("n,total_mib,reps,ms,gbs\n");
    // Powers of 2 from 2^10, then grow by 10% at a time once past 2^29, until allocation fails.
    for (double nd = 1 << 10;; nd = (nd < (1 << 29)) ? nd * 2 : nd * 1.1) {
        int n = (int)nd;  // int is fine: VRAM runs out (~1e9 floats) before 2^31
        size_t bytes = (size_t)n * sizeof(float);
        float *a, *b, *c;
        if (!alloc3(&a, &b, &c, bytes)) {
            fprintf(stderr, "out of memory at n=%d (3 x %.0f MiB)\n", n, bytes / 1048576.0);
            break;
        }
        CUDA_CHECK(cudaMemset(a, 0, bytes));
        CUDA_CHECK(cudaMemset(b, 0, bytes));

        // Small n finishes in microseconds, so repeat more to get a measurable total.
        int reps = (int)std::clamp((1LL << 28) / n, 10LL, 10000LL);
        launch_add(a, b, c, n, 256);  // warmup
        CUDA_CHECK(cudaGetLastError());
        CUDA_CHECK(cudaEventRecord(start));
        for (int r = 0; r < reps; r++) launch_add(a, b, c, n, 256);
        CUDA_CHECK(cudaEventRecord(stop));
        CUDA_CHECK(cudaEventSynchronize(stop));
        CUDA_CHECK(cudaGetLastError());

        float total_ms;
        CUDA_CHECK(cudaEventElapsedTime(&total_ms, start, stop));
        float ms = total_ms / reps;
        printf("%d,%.1f,%d,%.6f,%.1f\n", n, 3.0 * bytes / 1048576.0, reps, ms,
               3.0 * bytes / (ms * 1e-3) / 1e9);
        fflush(stdout);

        CUDA_CHECK(cudaFree(a));
        CUDA_CHECK(cudaFree(b));
        CUDA_CHECK(cudaFree(c));
    }
    return 0;
}
