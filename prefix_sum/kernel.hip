#include "main.h"

#define BLOCK_SIZE 1024

// 局部前缀和内核
__global__ void block_scan(const int* input, int* output, int* blockSums, int N) {
    __shared__ int temp[BLOCK_SIZE];
    int tid = threadIdx.x;
    int gid = blockIdx.x * blockDim.x + tid;

    temp[tid] = (gid < N) ? input[gid] : 0;
    __syncthreads();

    // 前缀和（inclusive scan）
    for (int offset = 1; offset < BLOCK_SIZE; offset <<= 1) {
        int val = 0;
        if (tid >= offset)
            val = temp[tid - offset];
        __syncthreads();
        temp[tid] += val;
        __syncthreads();
    }

    if (gid < N)
        output[gid] = temp[tid];
    // 记录每个block的总和
    if (blockSums && tid == BLOCK_SIZE - 1)
        blockSums[blockIdx.x] = temp[tid];
}

// 偏移量加法内核
__global__ void add_offsets(int* output, const int* blockOffsets, int N) {
    int gid = blockIdx.x * blockDim.x + threadIdx.x;
    if (blockIdx.x > 0 && gid < N)
        output[gid] += blockOffsets[blockIdx.x];
}

// CPU端辅助前缀和（exclusive scan）
void cpu_scan(int* arr, int n) {
    int prev = 0;
    for (int i = 0; i < n; ++i) {
        int tmp = arr[i];
        arr[i] = prev;
        prev += tmp;
    }
}

extern "C" void solve(const int* input, int* output, int N) {
    int numBlocks = (N + BLOCK_SIZE - 1) / BLOCK_SIZE;
    int *d_input, *d_output, *d_blockSums, *d_blockOffsets;
    hipMalloc(&d_input, N * sizeof(int));
    hipMalloc(&d_output, N * sizeof(int));
    hipMalloc(&d_blockSums, numBlocks * sizeof(int));
    hipMalloc(&d_blockOffsets, numBlocks * sizeof(int));

    hipMemcpy(d_input, input, N * sizeof(int), hipMemcpyHostToDevice);

    // 1. 局部前缀和
    hipLaunchKernelGGL(block_scan, dim3(numBlocks), dim3(BLOCK_SIZE), 0, 0, d_input, d_output, d_blockSums, N);

    // 2. 块间偏移量（CPU exclusive scan）
    int* h_blockSums = new int[numBlocks];
    hipMemcpy(h_blockSums, d_blockSums, numBlocks * sizeof(int), hipMemcpyDeviceToHost);
    cpu_scan(h_blockSums, numBlocks);
    hipMemcpy(d_blockOffsets, h_blockSums, numBlocks * sizeof(int), hipMemcpyHostToDevice);
    delete[] h_blockSums;

    // 3. 偏移量加法
    hipLaunchKernelGGL(add_offsets, dim3(numBlocks), dim3(BLOCK_SIZE), 0, 0, d_output, d_blockOffsets, N);

    // 4. 拷贝结果回主机
    hipMemcpy(output, d_output, N * sizeof(int), hipMemcpyDeviceToHost);

    hipFree(d_input);
    hipFree(d_output);
    hipFree(d_blockSums);
    hipFree(d_blockOffsets);
}