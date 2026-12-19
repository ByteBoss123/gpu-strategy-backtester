// CUDA driver for the strategy parameter sweep: one thread per parameter combination.
// Usage: backtest_gpu backtest <bt_dir> <out.csv> <reps>
#include <cuda_runtime.h>
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>
#include "bt_core.h"

#define CK(x) do { cudaError_t err_ = (x); if (err_ != cudaSuccess) { \
    fprintf(stderr, "CUDA %s at %s:%d\n", cudaGetErrorString(err_), __FILE__, __LINE__); exit(1);} } while (0)

template <class T> static std::vector<T> load(const std::string& p, size_t n) {
    std::vector<T> v(n); FILE* f = fopen(p.c_str(), "rb");
    if (!f || fread(v.data(), sizeof(T), n, f) != n) { fprintf(stderr, "bad read %s\n", p.c_str()); exit(1); }
    fclose(f); return v;
}
static std::vector<int> meta(const std::string& p, int n) {
    std::vector<int> m(n); FILE* f = fopen(p.c_str(), "r");
    for (int i = 0; i < n; ++i) if (fscanf(f, "%d", &m[i]) != 1) { fprintf(stderr, "bad meta\n"); exit(1); }
    fclose(f); return m;
}

__global__ void k_backtest(const float* __restrict__ R, const float* __restrict__ P, int D, int A, int t0, int split,
                           int NC, BtStats* out) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= NC) return;
    Combo c; combo_from_index(i, c);
    out[i] = run_backtest(c, R, P, D, A, t0, split, 5.f);
}

int main(int argc, char** argv) {
    if (argc < 5) { fprintf(stderr, "usage: quant_gpu backtest|portfolio ...\n"); return 1; }
    std::string mode = argv[1], dir = argv[2];
    cudaEvent_t a, b; CK(cudaEventCreate(&a)); CK(cudaEventCreate(&b));
    std::vector<float> times;
    if (mode == "backtest") {
        int reps = atoi(argv[4]);
        auto m = meta(dir + "/meta.txt", 5);
        int D = m[0], A = m[1], t0 = m[2], split = m[3], NC = m[4];
        auto R = load<float>(dir + "/returns.bin", (size_t)D * A);
        auto P = load<float>(dir + "/prefix.bin", (size_t)(D + 1) * A);
        float *dR, *dP; BtStats* dO;
        CK(cudaMalloc(&dR, R.size() * 4)); CK(cudaMalloc(&dP, P.size() * 4)); CK(cudaMalloc(&dO, NC * sizeof(BtStats)));
        CK(cudaMemcpy(dR, R.data(), R.size() * 4, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(dP, P.data(), P.size() * 4, cudaMemcpyHostToDevice));
        for (int r = -1; r < reps; ++r) {
            CK(cudaEventRecord(a));
            k_backtest<<<(NC + 127) / 128, 128>>>(dR, dP, D, A, t0, split, NC, dO);
            CK(cudaGetLastError()); CK(cudaEventRecord(b)); CK(cudaEventSynchronize(b));
            float ms; CK(cudaEventElapsedTime(&ms, a, b)); if (r >= 0) times.push_back(ms);
        }
        std::vector<BtStats> out(NC);
        CK(cudaMemcpy(out.data(), dO, NC * sizeof(BtStats), cudaMemcpyDeviceToHost));
        FILE* f = fopen(argv[3], "w");
        fprintf(f, "idx,L,skip,H,k,dir,is_sharpe,oos_sharpe,oos_ann_ret,oos_maxdd,avg_turnover\n");
        for (int i = 0; i < NC; ++i) { Combo c; combo_from_index(i, c);
            fprintf(f, "%d,%d,%d,%d,%d,%d,%.6f,%.6f,%.6f,%.6f,%.6f\n", i, c.L, c.skip, c.H, c.k, c.dir, out[i].is_sharpe,
                    out[i].oos_sharpe, out[i].oos_ann_ret, out[i].oos_maxdd, out[i].avg_turnover); }
        fclose(f);
        std::sort(times.begin(), times.end());
        printf("{\"engine\":\"gpu\",\"mode\":\"backtest\",\"combos\":%d,\"days\":%d,\"assets\":%d,\"median_ms\":%.4f}\n",
               NC, D, A, times[times.size() / 2]);
    }
    return 0;
}
