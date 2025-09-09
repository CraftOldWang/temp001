#include "main.h"

int main(int argc, char* argv[]) {
    if (argc != 2) {
        std::cerr << "Usage: " << argv[0] << " <input_file>" << std::endl;
        return 1;
    }
    
    std::ifstream input_file(argv[1]);
    if (!input_file.is_open()) {
        std::cerr << "Error: Could not open input file " << argv[1] << std::endl;
        return 1;
    }
    
    // 读取顶点数和边数
    int V, E;
    input_file >> V >> E;
    
    // 初始化距离矩阵，初始值为INF
    std::vector<int> dist(V * V, INF);
    
    // 对角线元素（自己到自己的距离）设为0
    for (int i = 0; i < V; ++i) {
        dist[i * V + i] = 0;
    }
    
    // 读取边的信息
    for (int i = 0; i < E; ++i) {
        int src, dst, weight;
        input_file >> src >> dst >> weight;
        // 设置初始边的权重
        dist[src * V + dst] = weight;
    }
    
    input_file.close();
    
    // 调用APSP求解器
    solve(dist.data(), V);
    
    // 以行优先的顺序输出结果
    for (int i = 0; i < V; ++i) {
        for (int j = 0; j < V; ++j) {
            std::cout << dist[i * V + j];
            if (j < V - 1) {
                std::cout << " ";
            }
        }
        std::cout << std::endl;
    }
    
    return 0;
}