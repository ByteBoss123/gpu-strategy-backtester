// OpenMP CPU driver for the strategy parameter sweep (same math as backtest_gpu.cu via bt_core.h).
// Usage: backtest_cpu backtest <bt_dir> <out.csv>
#include <omp.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>
#include "bt_core.h"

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

int main(int argc, char** argv) {
    if (argc < 4) { fprintf(stderr, "usage: quant_cpu backtest|portfolio ...\n"); return 1; }
    std::string mode = argv[1], dir = argv[2];
    if (mode == "backtest") {
        auto m = meta(dir + "/meta.txt", 5);  // D A t0 split ncombo
        int D = m[0], A = m[1], t0 = m[2], split = m[3], NC = m[4];
        auto R = load<float>(dir + "/returns.bin", (size_t)D * A);
        auto P = load<float>(dir + "/prefix.bin", (size_t)(D + 1) * A);
        std::vector<BtStats> out(NC);
        double t = omp_get_wtime();
#pragma omp parallel for schedule(dynamic, 16)
        for (int i = 0; i < NC; ++i) { Combo c; combo_from_index(i, c); out[i] = run_backtest(c, R.data(), P.data(), D, A, t0, split, 5.f); }
        double sec = omp_get_wtime() - t;
        FILE* f = fopen(argv[3], "w");
        fprintf(f, "idx,L,skip,H,k,dir,is_sharpe,oos_sharpe,oos_ann_ret,oos_maxdd,avg_turnover\n");
        for (int i = 0; i < NC; ++i) { Combo c; combo_from_index(i, c);
            fprintf(f, "%d,%d,%d,%d,%d,%d,%.6f,%.6f,%.6f,%.6f,%.6f\n", i, c.L, c.skip, c.H, c.k, c.dir, out[i].is_sharpe,
                    out[i].oos_sharpe, out[i].oos_ann_ret, out[i].oos_maxdd, out[i].avg_turnover); }
        fclose(f);
        printf("{\"engine\":\"cpu_openmp\",\"mode\":\"backtest\",\"threads\":%d,\"combos\":%d,\"days\":%d,\"assets\":%d,\"seconds\":%.4f}\n",
               omp_get_max_threads(), NC, D, A, sec);
    }
    return 0;
}
