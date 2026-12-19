"""Build inputs for the strategy parameter sweep (inputs/bt/) from 10 years of real daily prices for 30 ETFs and
stocks. In-sample before 2023-01-01, out-of-sample from 2023-01-01."""
import json, pathlib, numpy as np, pandas as pd

ROOT = pathlib.Path(__file__).resolve().parents[1]
px = pd.read_csv(ROOT / "data/multi_asset_prices.csv", index_col=0, parse_dates=True)
lr = np.log(px).diff().dropna()
dates, assets = lr.index, list(lr.columns)
D, A = lr.shape
split = int(np.searchsorted(dates, pd.Timestamp("2023-01-01")))

# ---- backtest inputs ----
B = ROOT / "inputs/bt"; B.mkdir(parents=True, exist_ok=True)
simple = np.expm1(lr.values).astype(np.float32)
prefix = np.vstack([np.zeros((1, A)), np.cumsum(lr.values, 0)]).astype(np.float32)
t0 = 250 + 21 + 1                     # longest lookback + skip, so every combo starts on the same day
simple.tofile(B / "returns.bin"); prefix.tofile(B / "prefix.bin")
NC = 12000
(B / "meta.txt").write_text(f"{D} {A} {t0} {split} {NC}\n")
json.dump(dict(assets=assets, first=str(dates[0].date()), last=str(dates[-1].date()), t0_date=str(dates[t0].date()),
               split_date=str(dates[split].date()), days=D, combos=NC, cost_bps=5), open(B / "info.json", "w"), indent=2)

print(f"backtest: D={D} A={A} t0={t0} ({dates[t0].date()}) split={split} ({dates[split].date()})")
