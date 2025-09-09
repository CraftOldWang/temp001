#ifndef MAIN_H
#define MAIN_H

#include <iostream>
#include <iomanip>
#include <vector>
#include <hip/hip_runtime.h>
#include <fstream>
#include <algorithm>
#include <climits>
#include <cstdint>

// 无穷大距离的表示，根据README规定为2^30-1
#define INF 1073741823 // 2^30 - 1

// 块大小，可以根据GPU特性调整以获得最佳性能
#define BLOCK_SIZE 32

// 用于错误检查的宏
#define CHECK_HIP_ERROR(status) \
if (status != hipSuccess) { \
    std::cerr << "HIP API failed at line " << __LINE__ << " : " \
              << hipGetErrorString(status) << std::endl; \
    exit(1); \
}

// APSP的核心函数声明
void solve(int* dist, int V);

#endif