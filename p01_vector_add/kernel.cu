__global__ void add(const float* a, const float* b, float* c, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;  // global index: block offset + position in block
    if (i < n) {                                     // last block may run past the end
        c[i] = a[i] + b[i];
    }
}

// Host-side launcher: main.cpp calls this, since only nvcc understands <<<>>>.
void launch_add(const float* a, const float* b, float* c, int n) {
    int threads = 256;
    int blocks = (n + threads - 1) / threads;  // round up so every element gets a thread
    add<<<blocks, threads>>>(a, b, c, n);
}
