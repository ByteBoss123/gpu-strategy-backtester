"""Analyze the strategy sweep: CPU vs GPU agreement and in-sample vs out-of-sample overfitting diagnostics.
  python analyze.py <cpu.csv> <gpu.csv>   -> results/backtest_results.json"""
import sys, json, pathlib, numpy as np, pandas as pd
from scipy.stats import spearmanr

ROOT = pathlib.Path(__file__).resolve().parents[1]
bt_a, bt_b = sys.argv[1:3]
res = {}

# ---------- strategy sweep ----------
a, b = pd.read_csv(bt_a), pd.read_csv(bt_b)
res["backtest_engine_agreement"] = {c: float((a[c] - b[c]).abs().max()) for c in ["is_sharpe", "oos_sharpe", "oos_maxdd"]}
d = a
best = d.loc[d.is_sharpe.idxmax()]
rho = spearmanr(d.is_sharpe, d.oos_sharpe).correlation
top = d.is_sharpe >= d.is_sharpe.quantile(0.9)
res["backtest"] = dict(
    combos=len(d), info=json.load(open(ROOT / "inputs/bt/info.json")),
    is_best=dict(params={k: int(best[k]) for k in ["L", "skip", "H", "k", "dir"]}, is_sharpe=float(best.is_sharpe),
                 oos_sharpe=float(best.oos_sharpe), oos_ann_ret=float(best.oos_ann_ret), oos_maxdd=float(best.oos_maxdd)),
    oos_sharpe_rank_of_is_best_pct=float((d.oos_sharpe < best.oos_sharpe).mean() * 100),
    spearman_is_vs_oos=float(rho),
    share_positive_oos=float((d.oos_sharpe > 0).mean()),
    median_oos_sharpe=float(d.oos_sharpe.median()),
    median_oos_sharpe_top_decile_is=float(d[top].oos_sharpe.median()),
    median_oos_sharpe_other=float(d[~top].oos_sharpe.median()),
    by_family={("momentum" if k == 1 else "reversal"): dict(median_is=float(g.is_sharpe.median()), median_oos=float(g.oos_sharpe.median()))
               for k, g in d.groupby("dir")})

out = ROOT / "results/backtest_results.json"; json.dump(res, open(out, "w"), indent=2, default=float)
print(json.dumps(res, indent=2, default=float))
