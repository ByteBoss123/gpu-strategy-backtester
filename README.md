# GPU Systematic Strategy Backtester (CUDA C++)

Sweeps 12,000 parameterizations of a cross-sectional momentum / short-term reversal strategy over 10 years of real
daily data for 30 ETFs and stocks, one CUDA thread per parameter combination, with an OpenMP CPU driver
that shares the same core code (`src/bt_core.h`). The point is not to find a winning strategy; it is to show how a
fast sweep exposes overfitting.

**Strategy** (decided after the close of day t using only data up to t, no look-ahead): score each asset by its log
return over a lookback window L ending `skip` days ago, go long the top k and short the bottom k (momentum) or the
reverse (reversal), dollar-neutral with gross exposure 1, rebalance every H days, and charge 5 bps on one-way turnover.
Grid: L 5–250 (step 5) x skip {0, 5, 21} x H {1, 5, 10, 21} x k 1–10 x {momentum, reversal}.
In-sample 2018-01-22 to 2022-12-30, out-of-sample 2023-01-03 to 2026-12-18.

**Data:** 30 ETFs and stocks, daily adjusted closes 2016-12-20 to 2026-12-18 (Yahoo Finance via yfinance), in `data/`.

## Results (Kaggle, NVIDIA Tesla T4 vs 4-vCPU Xeon)

| | Time | |
|---|---:|---|
| OpenMP CPU, 4 threads | 2.00 s | |
| CUDA, one thread per combination | **90.8 ms** | **22x** |

CPU and GPU agree to 1e-6 on every Sharpe ratio and drawdown.

**Overfitting analysis:**
- The best in-sample combination (110-day momentum skipping the last 5 days, 1 long / 1 short, rebalanced every 10 days) had in-sample Sharpe
  1.29 and out-of-sample Sharpe **0.14** (3.6% annual return, 46% max drawdown).
- Rank correlation between in-sample and out-of-sample Sharpe across all 12,000 combinations: **0.02**.
- Only 39% of combinations have a positive out-of-sample Sharpe. Median out-of-sample Sharpe is -0.10.
- Momentum looked best in-sample (median Sharpe 0.47) and was worst out of sample (median -0.14). Reversal was the reverse
  (-0.62 in-sample, -0.06 out of sample).

Limitations: constant weights between rebalances (no drift), a single 5 bps cost level, no borrow costs on shorts, and a
30-asset universe chosen today (survivorship bias).

## Run
```bash
python python/prepare_data.py
make ARCH=sm_75
OMP_NUM_THREADS=4 ./bin/backtest_cpu backtest inputs/bt results/bt_cpu.csv
./bin/backtest_gpu backtest inputs/bt results/bt_gpu.csv 5
python python/analyze.py results/bt_cpu.csv results/bt_gpu.csv
```
