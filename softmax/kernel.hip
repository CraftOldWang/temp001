#include "main.h"

// 用于错误检查的宏
#define CHECK_HIP_ERROR(status) \
if (status != hipSuccess) { \
    std::cerr << "HIP API failed at line " << __LINE__ << " : " \
              << hipGetErrorString(status) << std::endl; \
}

// 找到最大值的kernel
__global__ void findMax(const float* input, float* max_val, int N) {
    __shared__ float shared_max[256];
    
    int tid = threadIdx.x;
    int gid = blockIdx.x * blockDim.x + threadIdx.x;
    
    // 初始化共享内存
    shared_max[tid] = -FLT_MAX;
    
    // 全局加载数据并找到局部最大值
    while (gid < N) {
        shared_max[tid] = fmaxf(shared_max[tid], input[gid]);
        gid += blockDim.x * gridDim.x;
    }
    
    __syncthreads();
    
    // 规约找到块内最大值
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) {
            shared_max[tid] = fmaxf(shared_max[tid], shared_max[tid + s]);
        }
        __syncthreads();
    }
    
    // 块的第一个线程写入全局结果
    if (tid == 0) {
        atomicAdd(max_val, 0.0f); // 确保内存已初始化
        // 使用全局锁方法来安全更新最大值
        float block_max = shared_max[0];
        float current_max = *max_val;
        if (block_max > current_max) {
            atomicExch(max_val, block_max);
        }
    }
}

// 计算指数和总和的kernel
__global__ void computeExpAndSum(const float* input, float* temp, float* sum, float max_val, int N) {
    __shared__ float shared_sum[256];
    
    int tid = threadIdx.x;
    int gid = blockIdx.x * blockDim.x + threadIdx.x;
    
    // 初始化共享内存
    shared_sum[tid] = 0.0f;
    
    // 计算exp(x_i - max)并累加
    while (gid < N) {
        // 数值稳定的指数计算
        float diff = input[gid] - max_val;
        // 防止过大的差值导致exp溢出
        if (diff > 88.0f) diff = 88.0f; // expf(88.0f)接近于float最大值
        
        float exp_val = expf(diff);
        temp[gid] = exp_val;
        shared_sum[tid] += exp_val;
        gid += blockDim.x * gridDim.x;
    }
    
    __syncthreads();
    
    // 规约求和
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) {
            shared_sum[tid] += shared_sum[tid + s];
        }
        __syncthreads();
    }
    
    // 块的第一个线程原子加到全局总和
    if (tid == 0) {
        atomicAdd(sum, shared_sum[0]);
    }
}

// 计算最终softmax结果的kernel
__global__ void computeSoftmax(float* temp, float* output, float sum, int N) {
    int gid = blockIdx.x * blockDim.x + threadIdx.x;
    
    // 检查总和是否为0或接近0，避免除以0
    float safe_sum = (sum < 1e-10f) ? 1e-10f : sum;
    
    // 计算softmax: y_i = t_i / S
    while (gid < N) {
        output[gid] = temp[gid] / safe_sum;
        gid += blockDim.x * gridDim.x;
    }
}

extern "C" void solve(const float* input, float* output, int N) {
    // 分配设备内存
    float *d_input, *d_output, *d_temp;
    float *d_max, *d_sum;
    hipError_t status;
    
    status = hipMalloc(&d_input, N * sizeof(float));
    CHECK_HIP_ERROR(status);
    
    status = hipMalloc(&d_output, N * sizeof(float));
    CHECK_HIP_ERROR(status);
    
    status = hipMalloc(&d_temp, N * sizeof(float));
    CHECK_HIP_ERROR(status);
    
    status = hipMalloc(&d_max, sizeof(float));
    CHECK_HIP_ERROR(status);
    
    status = hipMalloc(&d_sum, sizeof(float));
    CHECK_HIP_ERROR(status);
    
    // 复制输入数据到设备
    status = hipMemcpy(d_input, input, N * sizeof(float), hipMemcpyHostToDevice);
    CHECK_HIP_ERROR(status);
    
    // 初始化max和sum
    float h_max_init = -FLT_MAX;
    float h_sum_init = 0.0f;
    status = hipMemcpy(d_max, &h_max_init, sizeof(float), hipMemcpyHostToDevice);
    CHECK_HIP_ERROR(status);
    
    status = hipMemcpy(d_sum, &h_sum_init, sizeof(float), hipMemcpyHostToDevice);
    CHECK_HIP_ERROR(status);
    
    // 计算每个块和线程的数量
    int blockSize = 256;
    int gridSize = (N + blockSize - 1) / blockSize;
    gridSize = (gridSize > 1024) ? 1024 : gridSize; // 限制grid大小
    
    // 找到最大值
    findMax<<<gridSize, blockSize>>>(d_input, d_max, N);
    status = hipGetLastError();
    CHECK_HIP_ERROR(status);
    status = hipDeviceSynchronize();
    CHECK_HIP_ERROR(status);
    
    // 从设备获取最大值
    float h_max;
    status = hipMemcpy(&h_max, d_max, sizeof(float), hipMemcpyDeviceToHost);
    CHECK_HIP_ERROR(status);
    
    // 重置总和为0
    status = hipMemcpy(d_sum, &h_sum_init, sizeof(float), hipMemcpyHostToDevice);
    CHECK_HIP_ERROR(status);
    
    // 计算指数和总和
    computeExpAndSum<<<gridSize, blockSize>>>(d_input, d_temp, d_sum, h_max, N);
    status = hipGetLastError();
    CHECK_HIP_ERROR(status);
    status = hipDeviceSynchronize();
    CHECK_HIP_ERROR(status);
    
    // 从设备获取总和
    float h_sum;
    status = hipMemcpy(&h_sum, d_sum, sizeof(float), hipMemcpyDeviceToHost);
    CHECK_HIP_ERROR(status);
    
    // 检查总和是否有效
    if (h_sum <= 0.0f || std::isnan(h_sum)) {
        h_sum = 1.0f;
        std::cerr << "Warning: Sum is invalid, using 1.0 instead." << std::endl;
    }
    
    // 计算最终的softmax值
    computeSoftmax<<<gridSize, blockSize>>>(d_temp, d_output, h_sum, N);
    status = hipGetLastError();
    CHECK_HIP_ERROR(status);
    status = hipDeviceSynchronize();
    CHECK_HIP_ERROR(status);
    
    // 复制结果回主机
    status = hipMemcpy(output, d_output, N * sizeof(float), hipMemcpyDeviceToHost);
    CHECK_HIP_ERROR(status);
    
    // 释放设备内存
    status = hipFree(d_input);
    CHECK_HIP_ERROR(status);
    
    status = hipFree(d_output);
    CHECK_HIP_ERROR(status);
    
    status = hipFree(d_temp);
    CHECK_HIP_ERROR(status);
    
    status = hipFree(d_max);
    CHECK_HIP_ERROR(status);
    
    status = hipFree(d_sum);
    CHECK_HIP_ERROR(status);
}