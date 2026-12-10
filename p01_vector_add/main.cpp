#include <cuda_runtime.h>
#include <cstdio>
#include <cstdlib>
#include <vector>

// Every CUDA API call returns an error code; this turns a silent failure into a crash with a location.
#define CUDA_CHECK(call)                                                               \
    do {                                                                               \
        cudaError_t err = (call);                                                      \
        if (err != cudaSuccess) {                                                      \
            fprintf(stderr, "CUDA error %s at %s:%d\n", cudaGetErrorString(err),       \
                    __FILE__, __LINE__);                                               \
            exit(1);                                                                   \
        }                                                                              \
    } while (0)

void launch_add(const float* a, const float* b, float* c, int n, int threads);  // defined in kernel.cu

int main() {
    int n = 1000;
    size_t bytes = n * sizeof(float);

    // Host (CPU) arrays.
    std::vector<float> a(n), b(n), c(n);
    for (int i = 0; i < n; i++) { a[i] = i; b[i] = 2 * i; }

    // Device (GPU) arrays: separate memory, the GPU can't read the vectors above.
    float *d_a, *d_b, *d_c;
    CUDA_CHECK(cudaMalloc(&d_a, bytes));
    CUDA_CHECK(cudaMalloc(&d_b, bytes));
    CUDA_CHECK(cudaMalloc(&d_c, bytes));
    CUDA_CHECK(cudaMemcpy(d_a, a.data(), bytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_b, b.data(), bytes, cudaMemcpyHostToDevice));

    int threads = 256;  // threads per block: multiple of 32 (warp size), max 1024
    launch_add(d_a, d_b, d_c, n, threads);
    CUDA_CHECK(cudaGetLastError());       // launch errors (bad config) show up here
    CUDA_CHECK(cudaDeviceSynchronize());  // errors inside the kernel show up here

    CUDA_CHECK(cudaMemcpy(c.data(), d_c, bytes, cudaMemcpyDeviceToHost));

    // Check against the CPU. i + 2i is exact in float at this size, so == is fine.
    for (int i = 0; i < n; i++) {
        if (c[i] != a[i] + b[i]) {
            printf("❌ mismatch at %d: got %f, expected %f\n", i, c[i], a[i] + b[i]);
            return 1;
        }
    }
    printf("✅ n=%d all correct\n", n);

    CUDA_CHECK(cudaFree(d_a));
    CUDA_CHECK(cudaFree(d_b));
    CUDA_CHECK(cudaFree(d_c));
    return 0;
}
