#include "main.h"

// 检查是否会溢出的宏
#define CHECK_OVERFLOW(a, b) ((a) > INF - (b) ? INF : (a) + (b))

// 标准Floyd-Warshall算法的kernel
__global__ void floydWarshallKernel(int* dist, int V, int k) {
    int i = blockIdx.y * blockDim.y + threadIdx.y;
    int j = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (i < V && j < V) {
        int ij = i * V + j;
        int ik = i * V + k;
        int kj = k * V + j;
        
        // 避免溢出
        int newDist = (dist[ik] == INF || dist[kj] == INF) ? INF : CHECK_OVERFLOW(dist[ik], dist[kj]);
        
        // 原子操作，确保正确更新
        atomicMin(&dist[ij], newDist);
    }
}

// APSP主函数实现
void solve(int* dist, int V) {
    int* d_dist;
    hipError_t status;
    
    // 计算分配所需的内存大小
    size_t size = V * V * sizeof(int);
    
    // 分配设备内存
    status = hipMalloc(&d_dist, size);
    CHECK_HIP_ERROR(status);
    
    // 将距离矩阵复制到设备
    status = hipMemcpy(d_dist, dist, size, hipMemcpyHostToDevice);
    CHECK_HIP_ERROR(status);
    
    // 线程块和网格配置
    dim3 threads(16, 16); // 较小的线程块可能更好
    dim3 grid((V + threads.x - 1) / threads.x, (V + threads.y - 1) / threads.y);
    
    // 执行标准Floyd-Warshall算法
    for (int k = 0; k < V; ++k) {
        floydWarshallKernel<<<grid, threads>>>(d_dist, V, k);
        status = hipGetLastError();
        CHECK_HIP_ERROR(status);
        
        // 每隔一段时间同步一下设备，避免长时间运行导致的超时问题
        if (k % 100 == 0) {
            status = hipDeviceSynchronize();
            CHECK_HIP_ERROR(status);
        }
    }
    
    // 最终同步
    status = hipDeviceSynchronize();
    CHECK_HIP_ERROR(status);
    
    // 将结果复制回主机
    status = hipMemcpy(dist, d_dist, size, hipMemcpyDeviceToHost);
    CHECK_HIP_ERROR(status);
    
    // 释放设备内存
    status = hipFree(d_dist);
    CHECK_HIP_ERROR(status);
}
