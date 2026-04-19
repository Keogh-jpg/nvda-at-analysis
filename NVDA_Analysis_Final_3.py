#!/usr/bin/env python3
"""
NVDA Market Microstructure Analysis
Algorithmic Trading and Market Quality: A Regime-Dependent Analysis
NVDA on NASDAQ, October 6-10, 2025

University of Edinburgh - Financial Market Microstructure 2025/2026
"""

import warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import matplotlib.ticker as mticker
import statsmodels.api as sm
from datetime import time
from scipy import stats
from statsmodels.tsa.stattools import adfuller, kpss
from statsmodels.stats.stattools import durbin_watson
from statsmodels.stats.diagnostic import acorr_ljungbox, het_breuschpagan
import os
import gc

warnings.filterwarnings("ignore")

# Configuration
FILE_PATH       = "NDVA_week.csv"
WINDOW_MINUTES  = 120          # 2-hour windows
SESSION_START   = time(9, 30)
SESSION_END     = time(16, 0)
BPS_FACTOR      = 10_000

# Change this to "30s" or "5min" to try different panel resolutions
RESAMPLE_FREQ    = "1min"
RESAMPLE_SECONDS = int(pd.Timedelta(RESAMPLE_FREQ).total_seconds())
WINDOW_BARS      = int(WINDOW_MINUTES * 60 / RESAMPLE_SECONDS)

os.makedirs("figures", exist_ok=True)
os.makedirs("tables",  exist_ok=True)

# Plotting style
plt.rcParams.update({
    'figure.facecolor': 'white',
    'axes.facecolor':   'white',
    'axes.grid':        True,
    'grid.alpha':       0.3,
    'grid.linestyle':   '--',
    'font.family':      'serif',
    'font.size':        11,
    'axes.titlesize':   13,
    'axes.labelsize':   11,
    'legend.fontsize':  10,
    'figure.dpi':       150,
    'savefig.dpi':      300,
    'savefig.bbox':     'tight',
    'savefig.pad_inches': 0.2,
})

STRESS_COLOR  = '#c0392b'
CALM_COLOR    = '#27ae60'
AT_COLOR      = '#2980b9'

print("=" * 70)
print("NVDA MARKET MICROSTRUCTURE ANALYSIS — v3")
print("  Excess Quote Intensity + RV control + configurable resolution")
print(f"  Panel resolution : {RESAMPLE_FREQ}  ({WINDOW_BARS} bars per {WINDOW_MINUTES}-min window)")
print("=" * 70)


# SECTION 1: DATA LOADING AND CLEANING
print("\n[1/10] Loading data...")

_USECOLS = ["Date-Time", "Type", "Price", "Volume",
            "Bid Price", "Ask Price", "Bid Size", "Ask Size"]
_DTYPES  = {
    "Type":      "category",
    "Price":     "float32",
    "Volume":    "float32",
    "Bid Price": "float32",
    "Ask Price": "float32",
    "Bid Size":  "float32",
    "Ask Size":  "float32",
}
df_raw = pd.read_csv(FILE_PATH, usecols=_USECOLS, dtype=_DTYPES)
df_raw["Date-Time"] = pd.to_datetime(df_raw["Date-Time"])
df_raw["Time"] = df_raw["Date-Time"].dt.time

in_session = (df_raw["Time"] >= SESSION_START) & (df_raw["Time"] <= SESSION_END)
df = df_raw[in_session].copy()
del df_raw
gc.collect()

print(f"  Total in-session observations: {len(df):,}")

quotes = df[df["Type"] == "Quote"].copy()
trades = df[df["Type"] == "Trade"].copy()

n_crossed = (quotes["Bid Price"] > quotes["Ask Price"]).sum()
quotes = quotes[quotes["Bid Price"] <= quotes["Ask Price"]].copy()
print(f"  Quotes: {len(quotes):,}  (removed {n_crossed:,} crossed)")
print(f"  Trades: {len(trades):,}")

quotes_sorted = quotes.sort_values("Date-Time").reset_index(drop=True)
trades_sorted = trades.sort_values("Date-Time").reset_index(drop=True)

print("  Merging trades with prevailing quotes...")
quote_cols = ["Date-Time", "Bid Price", "Ask Price", "Bid Size", "Ask Size"]
merged = pd.merge_asof(
    trades_sorted,
    quotes_sorted[quote_cols],
    on="Date-Time",
    direction="backward",
    suffixes=("_trade", "_quote"),
)

for col in ["Bid Price", "Ask Price", "Bid Size", "Ask Size"]:
    merged[col] = merged[f"{col}_quote"]

drop_cols = [c for c in merged.columns if c.endswith("_trade") or c.endswith("_quote")]
merged.drop(columns=drop_cols + ["Time"], errors="ignore", inplace=True)

n_before = len(merged)
merged = merged[
    (merged["Price"] >= 0) &
    (merged["Bid Price"] >= 0) &
    (merged["Ask Price"] >= 0) &
    (merged["Bid Price"] <= merged["Ask Price"])
]
n_after = len(merged)
print(f"  Quality filters removed {n_before - n_after:,} trades")

df_final = merged.sort_values("Date-Time").reset_index(drop=True)
del trades_sorted, merged
gc.collect()
print(f"  Cleaned trades ready: {len(df_final):,}")


# SECTION 2: WINDOW IDENTIFICATION
print("\n[2/10] Identifying stress and calm windows...")

qs = quotes_sorted.copy()
qs["Midquote"]   = (qs["Bid Price"] + qs["Ask Price"]) / 2
qs["TradingDay"] = qs["Date-Time"].dt.normalize()

rows = []
for day, day_qs in qs.groupby("TradingDay"):
    day_qs   = day_qs.set_index("Date-Time").sort_index()
    day_1m   = day_qs[["Midquote"]].resample("1min").last()
    full_idx = pd.date_range(
        start=day + pd.Timedelta(hours=9, minutes=30),
        end=day   + pd.Timedelta(hours=16, minutes=0),
        freq="1min", tz=day_qs.index.tz
    )
    day_1m = day_1m.reindex(full_idx).ffill().bfill(limit=1)
    day_1m["TradingDay"] = day
    rows.append(day_1m)

minute_quotes = pd.concat(rows)
minute_quotes.index.name = "Date-Time"
minute_quotes["LogMidquote"]       = np.log(minute_quotes["Midquote"])
minute_quotes["MidquoteReturn_1m"] = (
    minute_quotes.groupby("TradingDay")["LogMidquote"].diff()
)
minute_quotes["RV_1m"]        = minute_quotes["MidquoteReturn_1m"] ** 2
minute_quotes["QuoteChange_1m"] = (
    minute_quotes.groupby("TradingDay")["Midquote"]
    .diff().fillna(0).ne(0).astype(int)
)
minute_quotes = minute_quotes.dropna(subset=["RV_1m"])

tr = df_final.copy()
tr["TradingDay"] = tr["Date-Time"].dt.normalize()

rows = []
for day, day_tr in tr.groupby("TradingDay"):
    day_tr   = day_tr.set_index("Date-Time").sort_index()
    full_idx = pd.date_range(
        start=day + pd.Timedelta(hours=9, minutes=30),
        end=day   + pd.Timedelta(hours=16, minutes=0),
        freq="1min", tz=day_tr.index.tz
    )
    day_1m = pd.DataFrame(index=full_idx)
    day_1m["TradeCount_1m"] = (
        day_tr["Price"].resample("1min").size().reindex(full_idx).fillna(0)
    )
    day_1m["TradingDay"] = day
    rows.append(day_1m)

minute_trades = pd.concat(rows)
minute_state  = minute_quotes.merge(
    minute_trades[["TradeCount_1m"]], left_index=True, right_index=True, how="left"
)
minute_state["TradeCount_1m"] = minute_state["TradeCount_1m"].fillna(0)

rolling_rows = []
for day, day_data in minute_state.groupby("TradingDay"):
    d = day_data.copy()
    d["RollingRV"]           = d["RV_1m"].rolling(WINDOW_MINUTES, min_periods=WINDOW_MINUTES).sum()
    d["RollingTrades"]       = d["TradeCount_1m"].rolling(WINDOW_MINUTES, min_periods=WINDOW_MINUTES).sum()
    d["RollingQuoteChanges"] = d["QuoteChange_1m"].rolling(WINDOW_MINUTES, min_periods=WINDOW_MINUTES).sum()
    rolling_rows.append(d)
minute_state = pd.concat(rolling_rows)

valid     = minute_state.dropna(subset=["RollingRV", "RollingTrades", "RollingQuoteChanges"]).copy()
min_trades = max(1, int(valid["RollingTrades"].quantile(0.10)))
min_quotes = max(1, int(valid["RollingQuoteChanges"].quantile(0.10)))

eligible = valid[
    (valid["RollingRV"] > 0) &
    (valid["RollingTrades"] >= min_trades) &
    (valid["RollingQuoteChanges"] >= min_quotes)
].copy()

stress_end   = eligible["RollingRV"].idxmax()
stress_start = stress_end - pd.Timedelta(minutes=WINDOW_MINUTES - 1)
calm_end     = eligible["RollingRV"].idxmin()
calm_start   = calm_end   - pd.Timedelta(minutes=WINDOW_MINUTES - 1)

print(f"  STRESS window: {stress_start} --> {stress_end}")
print(f"  CALM window:   {calm_start}   --> {calm_end}")
print(f"  Stress day: {stress_start.strftime('%A %B %d, %Y')}")
print(f"  Calm day:   {calm_start.strftime('%A %B %d, %Y')}")


# SECTION 3: COMPUTE MARKET QUALITY METRICS
print(f"\n[3/10] Computing market quality metrics at {RESAMPLE_FREQ} resolution...")

# 3a. Effective Spread
es = df_final.copy().set_index("Date-Time").sort_index()
es["Midpoint"] = (es["Ask Price"] + es["Bid Price"]) / 2

es["q_t"] = np.where(
    es["Price"] > es["Midpoint"],  1,
    np.where(es["Price"] < es["Midpoint"], -1, 0)
)
price_diff  = es["Price"].diff()
tick        = np.where(price_diff > 0, 1, np.where(price_diff < 0, -1, 0))
tick_series = pd.Series(tick, index=es.index).replace(0, np.nan).ffill().fillna(1)
es["q_t"]   = np.where(es["q_t"] != 0, es["q_t"], tick_series.values)

es["EffectiveSpread_bps"] = (
    2 * es["q_t"] * (es["Price"] - es["Midpoint"]) / es["Midpoint"] * BPS_FACTOR
)
es["CurrencyVolume"] = es["Price"] * es["Volume"]

es_resamp = es.resample(RESAMPLE_FREQ).apply(
    lambda x: (x["EffectiveSpread_bps"] * x["CurrencyVolume"]).sum() / x["CurrencyVolume"].sum()
    if x["CurrencyVolume"].sum() > 0 else np.nan
).to_frame(name="VW_EffectiveSpread_bps").dropna()

print(f"  Effective spread: {len(es_resamp)} {RESAMPLE_FREQ}-bars")

# 3b. Quoted Spread and Depth
qs2 = quotes_sorted.copy().set_index("Date-Time").sort_index()
qs2["Midpoint"]        = (qs2["Bid Price"] + qs2["Ask Price"]) / 2
qs2["QuotedSpread_bps"] = ((qs2["Ask Price"] - qs2["Bid Price"]) / qs2["Midpoint"]) * BPS_FACTOR
qs2["Depth"]           = qs2["Bid Size"] + qs2["Ask Size"]

qs2_resamp = qs2.resample(RESAMPLE_FREQ).agg(
    QuotedSpread_bps=("QuotedSpread_bps", "mean"),
    Depth=("Depth", "mean"),
)

# 3c. Price Impact and Realised Spread
print("  Computing price impact and realised spread...")
es_impact = es.copy().sort_index()

quotes_mid = quotes_sorted.copy().set_index("Date-Time").sort_index()
quotes_mid["Midpoint"] = (quotes_mid["Bid Price"] + quotes_mid["Ask Price"]) / 2

future_5s = quotes_mid[["Midpoint"]].copy()
future_5s.index = future_5s.index - pd.Timedelta(seconds=5)
future_5s.columns = ["Midpoint_5s"]

future_1m = quotes_mid[["Midpoint"]].copy()
future_1m.index = future_1m.index - pd.Timedelta(minutes=1)
future_1m.columns = ["Midpoint_1m"]

future_5m = quotes_mid[["Midpoint"]].copy()
future_5m.index = future_5m.index - pd.Timedelta(minutes=5)
future_5m.columns = ["Midpoint_5m"]

for fut in [future_5s, future_1m, future_5m]:
    es_impact = pd.merge_asof(
        es_impact.reset_index(), fut.reset_index(),
        on="Date-Time", direction="forward"
    ).set_index("Date-Time")

es_impact["PI_signed_1m_bps"] = (
    es_impact["q_t"] * (es_impact["Midpoint_1m"] - es_impact["Midpoint"])
    / es_impact["Midpoint"] * BPS_FACTOR
)
es_impact["PI_signed_5m_bps"] = (
    es_impact["q_t"] * (es_impact["Midpoint_5m"] - es_impact["Midpoint"])
    / es_impact["Midpoint"] * BPS_FACTOR
)
es_impact["PI_abs_1m_bps"] = (
    (es_impact["Midpoint_1m"] - es_impact["Midpoint"]).abs()
    / es_impact["Midpoint"] * BPS_FACTOR
)
es_impact["PI_abs_5m_bps"] = (
    (es_impact["Midpoint_5m"] - es_impact["Midpoint"]).abs()
    / es_impact["Midpoint"] * BPS_FACTOR
)
es_impact["RealisedSpread_trade_bps"] = (
    2 * es_impact["q_t"] * (es_impact["Price"] - es_impact["Midpoint_5s"])
    / es_impact["Midpoint"] * BPS_FACTOR
)


def vwap_agg(x):
    denom = x["CurrencyVolume"].sum()
    if denom == 0:
        return pd.Series({
            "PI_1m": np.nan, "PI_5m": np.nan,
            "PI_signed_5m": np.nan, "RealisedSpread_bps": np.nan,
        })
    return pd.Series({
        "PI_1m":         (x["PI_abs_1m_bps"]          * x["CurrencyVolume"]).sum() / denom,
        "PI_5m":         (x["PI_abs_5m_bps"]          * x["CurrencyVolume"]).sum() / denom,
        "PI_signed_5m":  (x["PI_signed_5m_bps"]       * x["CurrencyVolume"]).sum() / denom,
        "RealisedSpread_bps": (x["RealisedSpread_trade_bps"] * x["CurrencyVolume"]).sum() / denom,
    })


pi_resamp = (
    es_impact.resample(RESAMPLE_FREQ).apply(vwap_agg)
    .between_time("09:30", "16:00")
)
print(f"  Price impact (abs 5m): {pi_resamp['PI_5m'].notna().sum()} valid bars")
print(f"  Realised spread:       {pi_resamp['RealisedSpread_bps'].notna().sum()} valid bars")

# 3d. Realised variance at panel resolution (used as regression control)
print(f"  Computing RV at {RESAMPLE_FREQ} resolution for regression control...")
qs_rv = quotes_sorted.copy()
qs_rv["Midquote"]   = (qs_rv["Bid Price"] + qs_rv["Ask Price"]) / 2
qs_rv["TradingDay"] = qs_rv["Date-Time"].dt.normalize()
qs_rv = qs_rv.set_index("Date-Time").sort_index()

rv_rows = []
for day, day_qs in qs_rv.groupby("TradingDay"):
    mq       = day_qs[["Midquote"]].resample(RESAMPLE_FREQ).last()
    full_idx = pd.date_range(
        start=day + pd.Timedelta(hours=9, minutes=30),
        end=day   + pd.Timedelta(hours=16, minutes=0),
        freq=RESAMPLE_FREQ, tz=day_qs.index.tz
    )
    mq       = mq.reindex(full_idx).ffill().bfill(limit=1)
    log_ret  = np.log(mq["Midquote"]).diff()
    rv_rows.append(pd.DataFrame({"RV_resamp": log_ret ** 2}, index=mq.index))

rv_panel = pd.concat(rv_rows)
rv_panel.index.name = "Date-Time"
# scale to avoid ill-conditioning in the regression design matrix
rv_panel["RV_resamp"] = rv_panel["RV_resamp"] * 1e4
print(f"  RV_resamp computed for {rv_panel['RV_resamp'].notna().sum()} bars  (scaled ×1e4)")


# SECTION 4: COMPUTE AT PROXIES
print(f"\n[4/10] Computing algorithmic trading proxies at {RESAMPLE_FREQ}...")

qp = quotes_sorted.copy()
qp["TradingDay"] = qp["Date-Time"].dt.normalize()

qu_rows = []
for day, day_qs in qp.groupby("TradingDay"):
    day_qs = day_qs.sort_values("Date-Time")
    changed = (
        day_qs[["Bid Price", "Ask Price", "Bid Size", "Ask Size"]]
        .ne(day_qs[["Bid Price", "Ask Price", "Bid Size", "Ask Size"]].shift())
        .any(axis=1).astype(int)
    )
    day_qs["BestQuoteUpdate"] = changed
    day_qs.iloc[0, day_qs.columns.get_loc("BestQuoteUpdate")] = 0

    day_qs   = day_qs.set_index("Date-Time").sort_index()
    full_idx = pd.date_range(
        start=day + pd.Timedelta(hours=9, minutes=30),
        end=day   + pd.Timedelta(hours=16, minutes=0),
        freq=RESAMPLE_FREQ, tz=day_qs.index.tz
    )
    day_resamp = pd.DataFrame(index=full_idx)
    day_resamp["QuoteIntensity_1m"] = (
        day_qs["BestQuoteUpdate"].resample(RESAMPLE_FREQ).sum()
        .reindex(full_idx).fillna(0)
    )
    qu_rows.append(day_resamp)

minute_qu = pd.concat(qu_rows)
minute_qu.index.name = "Date-Time"

tp = df_final.copy().sort_values("Date-Time")
tp["TradingDay"]   = tp["Date-Time"].dt.normalize()
tp["DollarVolume"] = tp["Price"] * tp["Volume"]

tr_rows = []
for day, day_tr in tp.groupby("TradingDay"):
    day_tr   = day_tr.set_index("Date-Time").sort_index()
    full_idx = pd.date_range(
        start=day + pd.Timedelta(hours=9, minutes=30),
        end=day   + pd.Timedelta(hours=16, minutes=0),
        freq=RESAMPLE_FREQ, tz=day_tr.index.tz,
    )
    day_resamp = pd.DataFrame(index=full_idx)
    day_resamp["TradeCount_1m"]   = (
        day_tr["Price"].resample(RESAMPLE_FREQ).size().reindex(full_idx).fillna(0)
    )
    day_resamp["DollarVolume_1m"] = (
        day_tr["DollarVolume"].resample(RESAMPLE_FREQ).sum().reindex(full_idx).fillna(0)
    )
    day_resamp["TradingDay"] = day
    tr_rows.append(day_resamp)

minute_tr = pd.concat(tr_rows)
minute_tr.index.name = "Date-Time"

at = minute_qu[["QuoteIntensity_1m"]].merge(
    minute_tr[["TradeCount_1m", "DollarVolume_1m"]],
    left_index=True, right_index=True, how="outer"
).sort_index().fillna(0)

at["Messages_1m"] = at["QuoteIntensity_1m"] + at["TradeCount_1m"]

at["AT_trades_1m"] = np.where(
    at["TradeCount_1m"] > 0,
    at["Messages_1m"] / at["TradeCount_1m"],
    np.nan
)
at["AT_volume_1m"] = np.where(
    at["Messages_1m"] > 0,
    -(at["DollarVolume_1m"] / (100 * at["Messages_1m"])),
    np.nan
)

print(f"  AT proxies computed for {len(at)} {RESAMPLE_FREQ}-bars")


# SECTION 5: BUILD PANEL, SLICE WINDOWS, COMPUTE ExcessQI
print(f"\n[5/10] Building {RESAMPLE_FREQ} panel...")

df_resamp = (
    es_resamp
    .rename(columns={"VW_EffectiveSpread_bps": "EffectiveSpread_bps"})
    .join(qs2_resamp,                               how="left")
    .join(pi_resamp,                                how="left")
    .join(minute_qu[["QuoteIntensity_1m"]],         how="left")
    .join(at[["AT_trades_1m", "AT_volume_1m"]],     how="left")
    .join(minute_tr[["TradeCount_1m",
                      "DollarVolume_1m"]],           how="left")
    .join(rv_panel[["RV_resamp"]],                  how="left")   
)
df_resamp = df_resamp.between_time("09:30", "16:00")

df_resamp["RealisedSpread_accounting"] = (
    df_resamp["EffectiveSpread_bps"] - df_resamp["PI_signed_5m"]
)
df_resamp["AbsMidReturn"] = minute_quotes["MidquoteReturn_1m"].abs()
df_resamp["Amihud"] = (
    df_resamp["AbsMidReturn"] / df_resamp["DollarVolume_1m"].replace(0, np.nan)
) * 1e10

# Slice the two regime windows
stress_1m = df_resamp.loc[stress_start:stress_end].copy()
calm_1m   = df_resamp.loc[calm_start:calm_end].copy()

print(f"  Full panel  : {len(df_resamp)} bars")
print(f"  Stress window: {len(stress_1m)} bars")
print(f"  Calm window  : {len(calm_1m)} bars")

# winsorise effective spread at 1st/99th pct - the stress window is very fat-tailed
for _win in [stress_1m, calm_1m]:
    _lo = _win["EffectiveSpread_bps"].quantile(0.01)
    _hi = _win["EffectiveSpread_bps"].quantile(0.99)
    _win["EffSpread_wins"] = _win["EffectiveSpread_bps"].clip(_lo, _hi)
print(f"  Stress EffSpread 99th pct: {stress_1m['EffSpread_wins'].max():.3f} bps  "
      f"(raw max: {stress_1m['EffectiveSpread_bps'].max():.3f} bps)")
print(f"  Calm   EffSpread 99th pct: {calm_1m['EffSpread_wins'].max():.3f} bps  "
      f"(raw max: {calm_1m['EffectiveSpread_bps'].max():.3f} bps)")

# 5b. Excess Quote Intensity - residualise QI on trade activity and volatility
print("\n   Computing Excess Quote Intensity (ExcessQI)...")

_FS_COLS = ["QuoteIntensity_1m", "TradeCount_1m", "DollarVolume_1m", "RV_resamp"]


def compute_excess_qi(window_df, label):
    data = window_df[_FS_COLS].dropna()
    X_fs = sm.add_constant(data[["TradeCount_1m", "DollarVolume_1m", "RV_resamp"]])
    fs   = sm.OLS(data["QuoteIntensity_1m"], X_fs).fit()
    print(f"    {label} first-stage R²={fs.rsquared:.4f}  "
          f"(TradeCount β={fs.params.get('TradeCount_1m',np.nan):.3f}, "
          f"DolVol β={fs.params.get('DollarVolume_1m',np.nan):.6f}, "
          f"RV β={fs.params.get('RV_resamp',np.nan):.3e})")
    excess = pd.Series(np.nan, index=window_df.index, name="ExcessQI")
    excess.loc[data.index] = fs.resid.values
    return excess, fs


stress_1m["ExcessQI"], _fs_stress = compute_excess_qi(stress_1m, "STRESS")
calm_1m["ExcessQI"],   _fs_calm   = compute_excess_qi(calm_1m,   "CALM")

# scale so coefficients are per 1000 excess quote updates
stress_1m["ExcessQI"] = stress_1m["ExcessQI"] / 1000
calm_1m["ExcessQI"]   = calm_1m["ExcessQI"]   / 1000

# pooled version for the interaction model - include Stress dummy in first stage
_pooled_raw = pd.concat([
    stress_1m.assign(Stress=1),
    calm_1m.assign(Stress=0),
]).sort_index()

_pool_data = _pooled_raw[_FS_COLS + ["Stress"]].dropna()
_X_pool    = sm.add_constant(_pool_data[["TradeCount_1m", "DollarVolume_1m",
                                          "RV_resamp", "Stress"]])
_fs_pool   = sm.OLS(_pool_data["QuoteIntensity_1m"], _X_pool).fit()
_pooled_raw["ExcessQI_pooled"] = np.nan
_pooled_raw.loc[_pool_data.index, "ExcessQI_pooled"] = _fs_pool.resid.values / 1000
print(f"    POOLED  first-stage R²={_fs_pool.rsquared:.4f}")

# keep QI_scaled for robustness checks
stress_1m["QI_scaled"] = stress_1m["QuoteIntensity_1m"] / 1000
calm_1m["QI_scaled"]   = calm_1m["QuoteIntensity_1m"] / 1000


# SECTION 6: DESCRIPTIVE STATISTICS AND SUMMARY TABLE
print("\n[6/10] Generating descriptive statistics...")

metrics = [
    "QuotedSpread_bps", "EffectiveSpread_bps", "Depth",
    "PI_1m", "PI_5m", "RealisedSpread_bps", "Amihud",
    "QuoteIntensity_1m", "ExcessQI", "AT_trades_1m", "AT_volume_1m",
    "RV_resamp",
]

summary_rows = []
for m in metrics:
    if m in stress_1m.columns and m in calm_1m.columns:
        s_vals = stress_1m[m].dropna()
        c_vals = calm_1m[m].dropna()
        if len(s_vals) > 5 and len(c_vals) > 5:
            mw_stat, mw_p = stats.mannwhitneyu(s_vals, c_vals, alternative="two-sided")
            sig = "***" if mw_p < 0.01 else "**" if mw_p < 0.05 else "*" if mw_p < 0.1 else ""
        else:
            mw_p, sig = np.nan, ""
        summary_rows.append({
            "Variable":      m,
            "Stress Mean":   s_vals.mean(),
            "Stress Median": s_vals.median(),
            "Stress Std":    s_vals.std(),
            "Calm Mean":     c_vals.mean(),
            "Calm Median":   c_vals.median(),
            "Calm Std":      c_vals.std(),
            "MW p-value":    mw_p,
            "Sig":           sig,
        })

summary_df = pd.DataFrame(summary_rows).set_index("Variable")
print("\n" + "=" * 80)
print("TABLE 1: DESCRIPTIVE STATISTICS -- STRESS vs CALM WINDOWS")
print("=" * 80)
print(summary_df.round(4).to_string())
summary_df.round(4).to_csv("tables/table1_descriptive_stats.csv")

print("\n--- Accounting Identity Cross-Check ---")
for label, window in [("STRESS", stress_1m), ("CALM", calm_1m)]:
    eff  = window["EffectiveSpread_bps"].mean()
    pi5  = window["PI_signed_5m"].mean()
    rs   = window["RealisedSpread_bps"].mean()
    acct = window["RealisedSpread_accounting"].mean()
    print(f"  {label}: EffSpread={eff:.4f}, PI_signed_5m={pi5:.4f}, "
          f"RS(formula)={rs:.4f}, RS(acctg)={acct:.4f}")


# SECTION 7: STATIONARITY AND COINTEGRATION TESTS
print("\n[7/10] Running stationarity tests...")

stationarity_vars = [
    "QuotedSpread_bps", "EffectiveSpread_bps", "Depth",
    "QuoteIntensity_1m", "ExcessQI", "RV_resamp",
]

stationarity_results = []
for label, window in [("STRESS", stress_1m), ("CALM", calm_1m)]:
    print(f"\n{'=' * 60}")
    print(f"STATIONARITY TESTS -- {label} WINDOW")
    print(f"{'=' * 60}")
    for v in stationarity_vars:
        if v not in window.columns:
            continue
        s = window[v].dropna()
        if len(s) < 10:
            print(f"  [{label}] {v}: insufficient obs ({len(s)}), skipping.")
            continue
        adf_stat, adf_p, *_ = adfuller(s, autolag="AIC")
        kpss_stat, kpss_p, *_ = kpss(s, regression="c", nlags="auto")
        adf_ok  = adf_p <= 0.05
        kpss_ok = kpss_p > 0.05
        if adf_ok and kpss_ok:
            conclusion = "I(0) confirmed stationary"
        elif not adf_ok and not kpss_ok:
            conclusion = "I(1) confirmed non-stationary"
        else:
            conclusion = "Inconclusive (tests conflict) -- follow ADF"
        stationarity_results.append({
            "Window": label, "Variable": v,
            "ADF_stat": adf_stat, "ADF_p": adf_p,
            "KPSS_stat": kpss_stat, "KPSS_p": kpss_p,
            "ADF_conclusion":  "stationary" if adf_ok else "non-stationary",
            "KPSS_conclusion": "stationary" if kpss_ok else "non-stationary",
            "Overall": conclusion,
        })
        print(f"\n  [{label}] {v}")
        print(f"    ADF  stat={adf_stat:8.4f}  p={adf_p:.4f}  "
              f"{'stationary' if adf_ok else 'non-stationary'}")
        print(f"    KPSS stat={kpss_stat:8.4f}  p={kpss_p:.4f}  "
              f"{'stationary' if kpss_ok else 'non-stationary'}")
        print(f"    --> {conclusion}")

stat_df = pd.DataFrame(stationarity_results)
stat_df.to_csv("tables/table2_stationarity_tests.csv", index=False)

print("\n" + "=" * 60)
print("ENGLE-GRANGER COINTEGRATION TESTS  (QS ~ QuoteIntensity)")
print("=" * 60)

eg_results      = []
stress_eg_resid = None
calm_eg_resid   = None

for label, window in [("STRESS", stress_1m), ("CALM", calm_1m)]:
    y       = window["QuotedSpread_bps"].dropna()
    x       = window["QuoteIntensity_1m"].dropna()
    eg_data = pd.concat([y, x], axis=1).dropna()
    eg_data.columns = ["QuotedSpread_bps", "QuoteIntensity_1m"]
    X_eg     = sm.add_constant(eg_data["QuoteIntensity_1m"])
    eg_model = sm.OLS(eg_data["QuotedSpread_bps"], X_eg).fit()
    resid    = eg_model.resid
    adf_stat, adf_p, *_ = adfuller(resid, autolag="AIC")
    eg_crit_1, eg_crit_5, eg_crit_10 = -3.90, -3.34, -3.04
    if adf_stat < eg_crit_1:
        sig = "Cointegrated at 1%"
    elif adf_stat < eg_crit_5:
        sig = "Cointegrated at 5%"
    elif adf_stat < eg_crit_10:
        sig = "Cointegrated at 10%"
    else:
        sig = "NOT cointegrated"
    eg_results.append({
        "Window": label, "ADF_on_residuals": adf_stat, "p_value": adf_p,
        "Conclusion": sig,
        "Cointegrating_coeff": eg_model.params.get("QuoteIntensity_1m", np.nan),
    })
    print(f"\n  {label}: ADF on residuals = {adf_stat:.4f} (p={adf_p:.4f})")
    print(f"    EG critical values: 1%={eg_crit_1}, 5%={eg_crit_5}, 10%={eg_crit_10}")
    print(f"    Conclusion: {sig}")
    if "cointegrated" in sig.lower():
        if label == "STRESS":
            stress_eg_resid = resid
        else:
            calm_eg_resid = resid

pd.DataFrame(eg_results).to_csv("tables/table3_cointegration_tests.csv", index=False)


# SECTION 8: REGRESSION MODELS
print("\n[8/10] Running regression models...")
print("  AT proxy: ExcessQI  |  control: RV_resamp")


def save_regression(model, name, filename):
    print(f"\n{'=' * 60}")
    print(f"MODEL: {name}")
    print(f"{'=' * 60}")
    print(model.summary())
    resid = model.resid
    dw    = durbin_watson(resid)
    lb    = acorr_ljungbox(resid, lags=[5, 10], return_df=True)
    try:
        bp_stat, bp_p, _, _ = het_breuschpagan(resid, model.model.exog)
    except Exception:
        bp_stat, bp_p = np.nan, np.nan
    print(f"\n  DIAGNOSTICS:")
    print(f"    Durbin-Watson:       {dw:.4f}")
    print(f"    Ljung-Box p (lag 5): {lb['lb_pvalue'].values[0]:.4f}")
    print(f"    Ljung-Box p (lag10): {lb['lb_pvalue'].values[1]:.4f}")
    print(f"    Breusch-Pagan p:     {bp_p:.4f}")
    with open(f"tables/{filename}.txt", "w") as f:
        f.write(str(model.summary()))
        f.write("\n\nDiagnostics:\n")
        f.write(f"  Durbin-Watson:       {dw:.4f}\n")
        f.write(f"  Ljung-Box p (lag 5): {lb['lb_pvalue'].values[0]:.4f}\n")
        f.write(f"  Ljung-Box p (lag 10): {lb['lb_pvalue'].values[1]:.4f}\n")
        f.write(f"  Breusch-Pagan p:     {bp_p:.4f}\n")
    return model


def extract_stats(model, model_name, dep_var, window_label, at_col):
    if at_col not in model.params.index:
        return None
    return {
        "Model": model_name, "Dep Var": dep_var, "Window": window_label,
        "AT Proxy": at_col, "AT Coeff": model.params[at_col],
        "HAC t-stat": model.tvalues[at_col], "p-value": model.pvalues[at_col],
        "R-squared": model.rsquared, "N": int(model.nobs),
        "Durbin-Watson": durbin_watson(model.resid),
    }


consolidated_rows = []

# MODEL 1: STRESS -- QuotedSpread
try:
    ecm_data = stress_1m[["QuotedSpread_bps", "ExcessQI",
                            "EffectiveSpread_bps", "Depth", "RV_resamp"]].copy()
    ecm_data["ECT_lag1"]       = stress_eg_resid.shift(1)
    ecm_data["D_QuotedSpread"] = ecm_data["QuotedSpread_bps"].diff()
    ecm_data["D_QS_lag1"]      = ecm_data["D_QuotedSpread"].shift(1)
    ecm_data = ecm_data.dropna()
    y = ecm_data["D_QuotedSpread"]
    X = sm.add_constant(ecm_data[[
        "ExcessQI", "ECT_lag1", "D_QS_lag1",
        "EffectiveSpread_bps", "Depth", "RV_resamp",
    ]])
    model_qs_stress = sm.OLS(y, X).fit(cov_type="HAC", cov_kwds={"maxlags": 5})
    save_regression(model_qs_stress, "STRESS: QuotedSpread ECM",
                    "model1_stress_qs_ecm")
    consolidated_rows.append(extract_stats(
        model_qs_stress, "M1 Stress QS (ECM)", "D_QuotedSpread", "STRESS", "ExcessQI"))
except (NameError, AttributeError):
    ols_data = stress_1m[["QuotedSpread_bps", "ExcessQI",
                            "EffectiveSpread_bps", "Depth", "RV_resamp"]].copy()
    ols_data["D_QuotedSpread"] = ols_data["QuotedSpread_bps"].diff()
    ols_data["D_QS_lag1"]      = ols_data["D_QuotedSpread"].shift(1)
    ols_data = ols_data.dropna()
    y = ols_data["D_QuotedSpread"]
    X = sm.add_constant(ols_data[[
        "ExcessQI", "D_QS_lag1", "EffectiveSpread_bps", "Depth", "RV_resamp",
    ]])
    model_qs_stress = sm.OLS(y, X).fit(cov_type="HAC", cov_kwds={"maxlags": 5})
    save_regression(model_qs_stress, "STRESS: QuotedSpread ADL",
                    "model1_stress_qs_adl")
    consolidated_rows.append(extract_stats(
        model_qs_stress, "M1 Stress QS (ADL)", "D_QuotedSpread", "STRESS", "ExcessQI"))

# MODEL 2: STRESS -- EffectiveSpread (winsorised at 1st/99th pct)
es_data = stress_1m[["EffSpread_wins", "ExcessQI",
                       "QuotedSpread_bps", "Depth", "RV_resamp"]].copy()
es_data["D_QuotedSpread"]  = es_data["QuotedSpread_bps"].diff()
es_data["EffSpread_wins_lag1"] = es_data["EffSpread_wins"].shift(1)
es_data = es_data.dropna()
y = es_data["EffSpread_wins"]
X = sm.add_constant(es_data[[
    "ExcessQI", "D_QuotedSpread", "Depth", "EffSpread_wins_lag1", "RV_resamp",
]])
model_es_stress = sm.OLS(y, X).fit(cov_type="HAC", cov_kwds={"maxlags": 5})
save_regression(model_es_stress, "STRESS: EffectiveSpread (winsorised) OLS ",
                "model2_stress_es")
consolidated_rows.append(extract_stats(
    model_es_stress, "M2 Stress EffSpread (wins)", "EffSpread_wins", "STRESS", "ExcessQI"))

# MODEL 3: STRESS -- Depth
depth_data = stress_1m[["Depth", "ExcessQI",
                          "QuotedSpread_bps", "EffectiveSpread_bps", "RV_resamp"]].copy()
depth_data["D_QuotedSpread"] = depth_data["QuotedSpread_bps"].diff()
depth_data["Depth_lag1"]     = depth_data["Depth"].shift(1)
depth_data = depth_data.dropna()
y = depth_data["Depth"]
X = sm.add_constant(depth_data[[
    "ExcessQI", "D_QuotedSpread", "EffectiveSpread_bps", "Depth_lag1", "RV_resamp",
]])
model_depth_stress = sm.OLS(y, X).fit(cov_type="HAC", cov_kwds={"maxlags": 5})
save_regression(model_depth_stress, "STRESS: Depth OLS ",
                "model3_stress_depth")
consolidated_rows.append(extract_stats(
    model_depth_stress, "M3 Stress Depth", "Depth", "STRESS", "ExcessQI"))

# MODEL 4: CALM -- QuotedSpread  (ADL with 2 lags to clear Ljung-Box)
qs_calm_data = calm_1m[["QuotedSpread_bps", "ExcessQI",
                          "EffectiveSpread_bps", "Depth", "RV_resamp"]].copy()
qs_calm_data["D_QuotedSpread"] = qs_calm_data["QuotedSpread_bps"].diff()
qs_calm_data["D_QS_lag1"]      = qs_calm_data["D_QuotedSpread"].shift(1)
qs_calm_data["D_QS_lag2"]      = qs_calm_data["D_QuotedSpread"].shift(2)  # second lag
qs_calm_data["D_EffSpread"]    = qs_calm_data["EffectiveSpread_bps"].diff()
qs_calm_data["D_Depth"]        = qs_calm_data["Depth"].diff()
qs_calm_data = qs_calm_data.dropna()
y = qs_calm_data["D_QuotedSpread"]
X = sm.add_constant(qs_calm_data[[
    "ExcessQI", "D_QS_lag1", "D_QS_lag2", "D_EffSpread", "D_Depth", "RV_resamp",
]])
model_qs_calm = sm.OLS(y, X).fit(cov_type="HAC", cov_kwds={"maxlags": 5})
save_regression(model_qs_calm, "CALM: QuotedSpread ADL(2) ",
                "model4_calm_qs")
consolidated_rows.append(extract_stats(
    model_qs_calm, "M4 Calm QS (ADL2)", "D_QuotedSpread", "CALM", "ExcessQI"))

# MODEL 5: CALM -- EffectiveSpread (winsorised + 2 lags)
es_calm_data = calm_1m[["EffSpread_wins", "ExcessQI",
                          "QuotedSpread_bps", "Depth", "RV_resamp"]].copy()
es_calm_data["D_EffSpread"]      = es_calm_data["EffSpread_wins"].diff()
es_calm_data["D_EffSpread_lag1"] = es_calm_data["D_EffSpread"].shift(1)
es_calm_data["D_EffSpread_lag2"] = es_calm_data["D_EffSpread"].shift(2)  # second lag
es_calm_data["D_QuotedSpread"]   = es_calm_data["QuotedSpread_bps"].diff()
es_calm_data["D_Depth"]          = es_calm_data["Depth"].diff()
es_calm_data = es_calm_data.dropna()
y = es_calm_data["D_EffSpread"]
X = sm.add_constant(es_calm_data[[
    "ExcessQI", "D_EffSpread_lag1", "D_EffSpread_lag2",
    "D_QuotedSpread", "D_Depth", "RV_resamp",
]])
model_es_calm = sm.OLS(y, X).fit(cov_type="HAC", cov_kwds={"maxlags": 5})
save_regression(model_es_calm, "CALM: EffectiveSpread ADL(2) winsorised ",
                "model5_calm_es")
consolidated_rows.append(extract_stats(
    model_es_calm, "M5 Calm EffSpread (ADL2 wins)", "D_EffSpread", "CALM", "ExcessQI"))

# MODEL 6: CALM -- Depth
depth_calm_data = calm_1m[["Depth", "ExcessQI",
                             "QuotedSpread_bps", "EffectiveSpread_bps", "RV_resamp"]].copy()
depth_calm_data["D_Depth"]        = depth_calm_data["Depth"].diff()
depth_calm_data["D_Depth_lag1"]   = depth_calm_data["D_Depth"].shift(1)
depth_calm_data["D_Depth_lag2"]   = depth_calm_data["D_Depth"].shift(2)
depth_calm_data["D_QuotedSpread"] = depth_calm_data["QuotedSpread_bps"].diff()
depth_calm_data["D_EffSpread"]    = depth_calm_data["EffectiveSpread_bps"].diff()
depth_calm_data = depth_calm_data.dropna()
y = depth_calm_data["D_Depth"]
X = sm.add_constant(depth_calm_data[[
    "ExcessQI", "D_Depth_lag1", "D_Depth_lag2", "D_QuotedSpread", "D_EffSpread", "RV_resamp",
]])
model_depth_calm = sm.OLS(y, X).fit(cov_type="HAC", cov_kwds={"maxlags": 5})
save_regression(model_depth_calm, "CALM: Depth ADL(2) ",
                "model6_calm_depth")
consolidated_rows.append(extract_stats(
    model_depth_calm, "M6 Calm Depth (ADL2)", "D_Depth", "CALM", "ExcessQI"))

# MODEL 7: POOLED INTERACTION
print("\n" + "=" * 60)
print("MODEL 7: POOLED INTERACTION (ExcessQI_pooled x Stress + RV)")
print("=" * 60)

pooled = _pooled_raw.copy()
# Use winsorised EffSpread for the pooled model — the raw series has kurtosis~192
# which makes OLS meaningless.  EffSpread_wins was computed per-window in Section 5.
pooled["ExcessQI_x_Stress"] = pooled["ExcessQI_pooled"] * pooled["Stress"]
pooled["EffSpread_wins_lag1"] = pooled["EffSpread_wins"].shift(1)
pooled = pooled.dropna(subset=[
    "EffSpread_wins", "ExcessQI_pooled", "Stress",
    "ExcessQI_x_Stress", "Depth", "EffSpread_wins_lag1", "RV_resamp",
])
y = pooled["EffSpread_wins"]
X = sm.add_constant(pooled[[
    "ExcessQI_pooled", "Stress", "ExcessQI_x_Stress",
    "Depth", "EffSpread_wins_lag1", "RV_resamp",
]])
model_pooled = sm.OLS(y, X).fit(cov_type="HAC", cov_kwds={"maxlags": 5})
save_regression(model_pooled,
                "POOLED: EffSpread (winsorised) x Stress ",
                "model7_pooled_interaction")
consolidated_rows.append(extract_stats(
    model_pooled, "M7 Pooled EffSpread (Interaction)",
    "EffSpread_wins", "BOTH", "ExcessQI_pooled"))

consolidated_df = pd.DataFrame([r for r in consolidated_rows if r is not None])
consolidated_df["Sig"] = consolidated_df["p-value"].apply(
    lambda p: "***" if p < 0.01 else "**" if p < 0.05 else "*" if p < 0.1 else ""
)
print("\n" + "=" * 80)
print("TABLE 5: CONSOLIDATED REGRESSION RESULTS  (ExcessQI + RV control)")
print("=" * 80)
print(consolidated_df.round(4).to_string(index=False))
consolidated_df.round(4).to_csv("tables/table5_consolidated_regressions_v3.csv", index=False)
print("  Saved table5_consolidated_regressions_v3.csv")


# SECTION 8b: ROBUSTNESS -- ALTERNATIVE AT PROXIES
print("\n" + "=" * 70)
print("ROBUSTNESS: ALTERNATIVE AT PROXIES")
print("=" * 70)


def run_six_models_robustness(stress_w, calm_w, at_col, at_label,
                               stress_ecm_resid_arg=None):
    rows = []
    # M1 Stress QS
    if stress_ecm_resid_arg is not None:
        d = stress_w[["QuotedSpread_bps", at_col,
                       "EffectiveSpread_bps", "Depth", "RV_resamp"]].copy()
        d["ECT_lag1"]       = stress_ecm_resid_arg.shift(1)
        d["D_QuotedSpread"] = d["QuotedSpread_bps"].diff()
        d["D_QS_lag1"]      = d["D_QuotedSpread"].shift(1)
        d = d.dropna()
        y = d["D_QuotedSpread"]
        X = sm.add_constant(d[[at_col, "ECT_lag1", "D_QS_lag1",
                                 "EffectiveSpread_bps", "Depth", "RV_resamp"]])
    else:
        d = stress_w[["QuotedSpread_bps", at_col,
                       "EffectiveSpread_bps", "Depth", "RV_resamp"]].copy()
        d["D_QuotedSpread"] = d["QuotedSpread_bps"].diff()
        d["D_QS_lag1"]      = d["D_QuotedSpread"].shift(1)
        d = d.dropna()
        y = d["D_QuotedSpread"]
        X = sm.add_constant(d[[at_col, "D_QS_lag1",
                                 "EffectiveSpread_bps", "Depth", "RV_resamp"]])
    m = sm.OLS(y, X).fit(cov_type="HAC", cov_kwds={"maxlags": 5})
    r = extract_stats(m, "M1 Stress QS", "D_QuotedSpread", "STRESS", at_col)
    if r: r["AT_label"] = at_label; rows.append(r)

    # M2 Stress EffSpread
    d2 = stress_w[["EffectiveSpread_bps", at_col,
                    "QuotedSpread_bps", "Depth", "RV_resamp"]].copy()
    d2["D_QuotedSpread"] = d2["QuotedSpread_bps"].diff()
    d2["EffSpread_lag1"] = d2["EffectiveSpread_bps"].shift(1)
    d2 = d2.dropna()
    m = sm.OLS(d2["EffectiveSpread_bps"],
               sm.add_constant(d2[[at_col, "D_QuotedSpread", "Depth",
                                    "EffSpread_lag1", "RV_resamp"]])
               ).fit(cov_type="HAC", cov_kwds={"maxlags": 5})
    r = extract_stats(m, "M2 Stress EffSpread", "EffectiveSpread_bps", "STRESS", at_col)
    if r: r["AT_label"] = at_label; rows.append(r)

    # M3 Stress Depth
    d3 = stress_w[["Depth", at_col, "QuotedSpread_bps",
                    "EffectiveSpread_bps", "RV_resamp"]].copy()
    d3["D_QuotedSpread"] = d3["QuotedSpread_bps"].diff()
    d3["Depth_lag1"]     = d3["Depth"].shift(1)
    d3 = d3.dropna()
    m = sm.OLS(d3["Depth"],
               sm.add_constant(d3[[at_col, "D_QuotedSpread",
                                    "EffectiveSpread_bps", "Depth_lag1", "RV_resamp"]])
               ).fit(cov_type="HAC", cov_kwds={"maxlags": 5})
    r = extract_stats(m, "M3 Stress Depth", "Depth", "STRESS", at_col)
    if r: r["AT_label"] = at_label; rows.append(r)

    # M4 Calm QS
    d4 = calm_w[["QuotedSpread_bps", at_col,
                  "EffectiveSpread_bps", "Depth", "RV_resamp"]].copy()
    d4["D_QuotedSpread"] = d4["QuotedSpread_bps"].diff()
    d4["D_QS_lag1"]      = d4["D_QuotedSpread"].shift(1)
    d4["D_EffSpread"]    = d4["EffectiveSpread_bps"].diff()
    d4["D_Depth"]        = d4["Depth"].diff()
    d4 = d4.dropna()
    m = sm.OLS(d4["D_QuotedSpread"],
               sm.add_constant(d4[[at_col, "D_QS_lag1", "D_EffSpread",
                                    "D_Depth", "RV_resamp"]])
               ).fit(cov_type="HAC", cov_kwds={"maxlags": 5})
    r = extract_stats(m, "M4 Calm QS", "D_QuotedSpread", "CALM", at_col)
    if r: r["AT_label"] = at_label; rows.append(r)

    # M5 Calm EffSpread
    d5 = calm_w[["EffectiveSpread_bps", at_col,
                  "QuotedSpread_bps", "Depth", "RV_resamp"]].copy()
    d5["D_EffSpread"]      = d5["EffectiveSpread_bps"].diff()
    d5["D_EffSpread_lag1"] = d5["D_EffSpread"].shift(1)
    d5["D_QuotedSpread"]   = d5["QuotedSpread_bps"].diff()
    d5["D_Depth"]          = d5["Depth"].diff()
    d5 = d5.dropna()
    m = sm.OLS(d5["D_EffSpread"],
               sm.add_constant(d5[[at_col, "D_EffSpread_lag1", "D_QuotedSpread",
                                    "D_Depth", "RV_resamp"]])
               ).fit(cov_type="HAC", cov_kwds={"maxlags": 5})
    r = extract_stats(m, "M5 Calm EffSpread", "D_EffSpread", "CALM", at_col)
    if r: r["AT_label"] = at_label; rows.append(r)

    # M6 Calm Depth
    d6 = calm_w[["Depth", at_col, "QuotedSpread_bps",
                  "EffectiveSpread_bps", "RV_resamp"]].copy()
    d6["D_Depth"]        = d6["Depth"].diff()
    d6["D_Depth_lag1"]   = d6["D_Depth"].shift(1)
    d6["D_QuotedSpread"] = d6["QuotedSpread_bps"].diff()
    d6["D_EffSpread"]    = d6["EffectiveSpread_bps"].diff()
    d6 = d6.dropna()
    m = sm.OLS(d6["D_Depth"],
               sm.add_constant(d6[[at_col, "D_Depth_lag1", "D_QuotedSpread",
                                    "D_EffSpread", "RV_resamp"]])
               ).fit(cov_type="HAC", cov_kwds={"maxlags": 5})
    r = extract_stats(m, "M6 Calm Depth", "D_Depth", "CALM", at_col)
    if r: r["AT_label"] = at_label; rows.append(r)

    return rows


print("\n--- Robustness: AT_trades_1m ---")
rob_trades = run_six_models_robustness(
    stress_1m, calm_1m, at_col="AT_trades_1m",
    at_label="AT_trades (msg/trade)", stress_ecm_resid_arg=stress_eg_resid,
)
print("--- Robustness: AT_volume_1m ---")
rob_volume = run_six_models_robustness(
    stress_1m, calm_1m, at_col="AT_volume_1m",
    at_label="AT_volume (-$vol/100msg)", stress_ecm_resid_arg=stress_eg_resid,
)

main_for_rob = []
for r in consolidated_rows[:6]:
    if r is not None:
        rc = r.copy(); rc["AT_label"] = "ExcessQI"; main_for_rob.append(rc)

all_rob = pd.DataFrame(main_for_rob + rob_trades + rob_volume)


def sign_sig(coef, pval):
    sign = "+" if coef > 0 else "-"
    sig  = "***" if pval < 0.01 else "**" if pval < 0.05 else "*" if pval < 0.1 else "n.s."
    return f"{sign} ({sig})"


model_order  = ["M1 Stress QS", "M2 Stress EffSpread", "M3 Stress Depth",
                "M4 Calm QS",   "M5 Calm EffSpread",   "M6 Calm Depth"]
proxy_labels = ["ExcessQI", "AT_trades (msg/trade)", "AT_volume (-$vol/100msg)"]

rob_wide_rows = []
for mn in model_order:
    row = {"Model": mn}
    for lbl in proxy_labels:
        sub = all_rob[
            (all_rob["Model"].str.startswith(mn)) & (all_rob["AT_label"] == lbl)
        ]
        if len(sub) > 0:
            r = sub.iloc[0]
            row[f"{lbl} coeff"]    = round(r["AT Coeff"], 5)
            row[f"{lbl} sign/sig"] = sign_sig(r["AT Coeff"], r["p-value"])
        else:
            row[f"{lbl} coeff"] = np.nan; row[f"{lbl} sign/sig"] = "---"
    rob_wide_rows.append(row)

rob_wide  = pd.DataFrame(rob_wide_rows)
sign_cols = [c for c in rob_wide.columns if "sign/sig" in c]
print("\n" + "=" * 100)
print("TABLE 6: ROBUSTNESS -- AT COEFFICIENT SIGN AND SIGNIFICANCE ACROSS THREE PROXIES")
print("=" * 100)
print(rob_wide[["Model"] + sign_cols].to_string(index=False))
rob_wide.to_csv("tables/table6_robustness_comparison_v3.csv", index=False)
print("  Saved table6_robustness_comparison_v3.csv")


# SECTION 9: VARIANCE RATIOS
print("\n[9/10] Computing variance ratios...")

quotes_tz = quotes_sorted.copy().set_index("Date-Time").sort_index()
quotes_tz["Midpoint"] = (quotes_tz["Bid Price"] + quotes_tz["Ask Price"]) / 2

quotes_stress = quotes_tz.loc[stress_start:stress_end].copy()
quotes_calm   = quotes_tz.loc[calm_start:calm_end].copy()


def compute_returns(quotes_window, freq_sec):
    mq = quotes_window[["Midpoint"]].resample(f"{freq_sec}s").last().ffill()
    mq["LogReturn"] = np.log(mq["Midpoint"]).diff()
    return mq["LogReturn"].dropna()


freqs    = {"10s": 10, "30s": 30, "60s": 60, "120s": 120, "300s": 300}
r_stress = {k: compute_returns(quotes_stress, v) for k, v in freqs.items()}
r_calm   = {k: compute_returns(quotes_calm,   v) for k, v in freqs.items()}

vr_combos = [
    ("1-min vs 5-min",   "60s",  "300s", 5),
    ("10-sec vs 60-sec", "10s",  "60s",  6),
    ("30-sec vs 2-min",  "30s",  "120s", 4),
]

vr_results = []
for pair_name, base_freq, long_freq, k in vr_combos:
    for wlabel, r_dict in [("STRESS", r_stress), ("CALM", r_calm)]:
        r_base = r_dict[base_freq]
        r_long = r_dict[long_freq]
        vr   = (r_long.var() / (k * r_base.var())) - 1
        n    = len(r_base)
        se   = np.sqrt(2 * (2*k - 1) * (k - 1) / (3 * k * n))
        z    = vr / se if se > 0 else np.nan
        p    = 2 * (1 - stats.norm.cdf(abs(z)))
        sig  = "***" if p < 0.01 else "**" if p < 0.05 else "*" if p < 0.1 else "n.s."
        interp = ("Random walk" if abs(vr) < se
                  else "Mean reversion" if vr < 0
                  else "Momentum")
        vr_results.append({
            "Window": wlabel, "FreqPair": pair_name,
            "VR": vr, "Z_stat": z, "p_value": p, "Sig": sig,
            "Interpretation": interp,
        })

vr_df = pd.DataFrame(vr_results)
print("\n" + vr_df.to_string(index=False))
vr_df.to_csv("tables/table4_variance_ratios.csv", index=False)

# LaTeX output for variance ratios
print("\n  LaTeX snippet — Variance Ratios (Table 4):")
print(r"  \begin{tabular}{llrrrr}")
print(r"  \toprule")
print(r"  Window & Horizon & VR & $z$-stat & $p$-value & Sig \\ \midrule")
for _, r in vr_df.iterrows():
    print(f"  {r['Window']} & {r['FreqPair']} & {r['VR']:+.4f} & "
          f"{r['Z_stat']:+.3f} & {r['p_value']:.4f} & {r['Sig']} \\\\")
print(r"  \bottomrule")
print(r"  \end{tabular}")


# SECTION 9b: RETURN AUTOCORRELATIONS
# First-order autocorrelation of mid-quote returns at multiple horizons.
# Larger |rho| means more deviation from a random walk (less efficient).
print("\n[9b/10] Computing mid-quote return autocorrelations...")

_AC_FREQS = {"1s": 1, "5s": 5, "30s": 30, "60s": 60}

ac_results = []
for freq_label, freq_sec in _AC_FREQS.items():
    for wlabel, quotes_window in [("STRESS", quotes_stress), ("CALM", quotes_calm)]:
        ret = compute_returns(quotes_window, freq_sec)
        if len(ret) < 20:
            continue
        ac  = ret.autocorr(lag=1)
        n   = len(ret)
        se  = 1.0 / np.sqrt(n)          # Bartlett SE under H0: ρ = 0
        z   = ac / se
        p   = 2 * (1 - stats.norm.cdf(abs(z)))
        sig = "***" if p < 0.01 else "**" if p < 0.05 else "*" if p < 0.1 else "n.s."
        ac_results.append({
            "Window":       wlabel,
            "Frequency":    freq_label,
            "Autocorr":     round(ac,      4),
            "Abs_Autocorr": round(abs(ac), 4),
            "N_obs":        n,
            "Z_stat":       round(z,       3),
            "p_value":      round(p,       4),
            "Sig":          sig,
        })

ac_df = pd.DataFrame(ac_results)
print("\n" + ac_df[["Window", "Frequency", "Autocorr", "Abs_Autocorr",
                     "N_obs", "Z_stat", "p_value", "Sig"]].to_string(index=False))
ac_df.to_csv("tables/table5_autocorrelations.csv", index=False)
print("  Saved table5_autocorrelations.csv")

# LaTeX output for autocorrelations
print("\n  LaTeX snippet — Return Autocorrelations (Table 5):")
print(r"  % Requires \usepackage{booktabs}")
print(r"  \begin{tabular}{l rrrr rrrr}")
print(r"  \toprule")
print(r"  & \multicolumn{4}{c}{Stress} & \multicolumn{4}{c}{Calm} \\")
print(r"  \cmidrule(lr){2-5}\cmidrule(lr){6-9}")
print(r"  Frequency & $\hat{\rho}$ & $|\hat{\rho}|$ & $z$ & & $\hat{\rho}$ & $|\hat{\rho}|$ & $z$ & \\ \midrule")
for freq in ["1s", "5s", "30s", "60s"]:
    s = ac_df[(ac_df["Window"] == "STRESS") & (ac_df["Frequency"] == freq)]
    c = ac_df[(ac_df["Window"] == "CALM")   & (ac_df["Frequency"] == freq)]
    if s.empty or c.empty:
        continue
    s, c = s.iloc[0], c.iloc[0]
    print(f"  {freq} & {s['Autocorr']:+.4f} & {s['Abs_Autocorr']:.4f} & "
          f"{s['Z_stat']:+.3f} & {s['Sig']} "
          f"& {c['Autocorr']:+.4f} & {c['Abs_Autocorr']:.4f} & "
          f"{c['Z_stat']:+.3f} & {c['Sig']} \\\\")
print(r"  \bottomrule")
print(r"  \end{tabular}")
print(r"  % Notes: \hat{\rho} = first-order autocorrelation of mid-quote log-returns")
print(r"  % at frequency k. z = \hat{\rho} / (1/\sqrt{N}), Bartlett SE under H_0: \rho=0.")
print(r"  % ***, **, * denote significance at 1\%, 5\%, 10\% respectively.")


# SECTION 10: FIGURES
print("\n[10/10] Generating figures...")


def no_sci(ax, axis="both"):
    fmt = mticker.FuncFormatter(lambda x, _: f"{x:,.2f}")
    if axis in ("x", "both"):
        ax.xaxis.set_major_formatter(fmt)
    if axis in ("y", "both"):
        ax.yaxis.set_major_formatter(fmt)


# FIGURE 1: Full-week RV with window highlights
unique_days = minute_state["TradingDay"].dropna().unique()
fig, axes = plt.subplots(len(unique_days), 1,
                          figsize=(14, 3 * len(unique_days)), sharey=True)
if len(unique_days) == 1:
    axes = [axes]

for ax, day in zip(axes, sorted(unique_days)):
    day_data = minute_state[minute_state["TradingDay"] == day]
    ax.plot(day_data.index, day_data["RV_1m"], linewidth=0.6, color="#34495e")
    ax.set_title(f"{pd.Timestamp(day).strftime('%A %B %d, %Y')}", fontsize=10)
    ax.set_ylabel("RV (1-min squared log-return)")
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%H:%M"))
    ax.yaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f"{x:.2e}"))

    has_legend = False
    if stress_start.normalize() == pd.Timestamp(day):
        ax.axvspan(stress_start, stress_end, alpha=0.2, color=STRESS_COLOR,
                   label=f"Stress ({stress_start.strftime('%H:%M')}-{stress_end.strftime('%H:%M')})")
        has_legend = True
    if calm_start.normalize() == pd.Timestamp(day):
        ax.axvspan(calm_start, calm_end, alpha=0.2, color=CALM_COLOR,
                   label=f"Calm ({calm_start.strftime('%H:%M')}-{calm_end.strftime('%H:%M')})")
        has_legend = True
    if has_legend:
        ax.legend(fontsize=8, loc="upper right")

plt.suptitle("NVDA: 1-Minute Realised Volatility -- Oct 6-10, 2025\n"
             "Stress = highest 2-hr RV; Calm = lowest 2-hr RV",
             fontsize=13, y=1.01)
plt.tight_layout()
plt.savefig("figures/fig1_weekly_rv_windows.png")
plt.close()
print("  Saved fig1_weekly_rv_windows.png")


# FIGURE 2: AT Proxies -- Stress vs Calm
stress_at = at.loc[stress_start:stress_end]
calm_at   = at.loc[calm_start:calm_end]

fig, axes = plt.subplots(3, 2, figsize=(14, 10))
proxy_info = [
    ("QuoteIntensity_1m", "Quote Updates / bar"),
    ("AT_trades_1m",      "Messages / Trade"),
    ("AT_volume_1m",      "-$Vol / (100 x Messages)"),
]

for row, (col_name, ylabel) in enumerate(proxy_info):
    for col_idx, (window, title, color) in enumerate([
        (stress_at, "Stress", STRESS_COLOR),
        (calm_at,   "Calm",   CALM_COLOR),
    ]):
        ax = axes[row, col_idx]
        ax.plot(window.index, window[col_name], linewidth=0.7, color=color)
        ax.set_title(f"{title}: {col_name}", fontsize=10)
        ax.set_ylabel(ylabel)
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%H:%M"))
        no_sci(ax, axis="y")
        mean_val = window[col_name].mean()
        ax.axhline(mean_val, color="black", linewidth=0.8, linestyle="--", alpha=0.6)
        ax.text(0.02, 0.92, f"Mean: {mean_val:.1f}",
                transform=ax.transAxes, fontsize=8, color="black",
                bbox=dict(boxstyle="round,pad=0.2", facecolor="white", alpha=0.6))

plt.suptitle("Algorithmic Trading Proxies: Stress vs Calm Window\n"
             "Dashed line = window mean", fontsize=13)
plt.tight_layout()
plt.savefig("figures/fig2_at_proxies.png")
plt.close()
print("  Saved fig2_at_proxies.png")


# FIGURE 2b : ExcessQI -- Stress vs Calm
fig, axes = plt.subplots(1, 2, figsize=(14, 4))
for ax, (window, label, color) in zip(axes, [
    (stress_1m, "Stress", STRESS_COLOR),
    (calm_1m,   "Calm",   CALM_COLOR),
]):
    eqi = window["ExcessQI"].dropna()
    ax.plot(eqi.index, eqi.values, linewidth=0.7, color=color)
    ax.axhline(0, color="black", linewidth=0.8, linestyle="--")
    ax.set_title(f"{label}: Excess Quote Intensity", fontsize=11)
    ax.set_ylabel("ExcessQI (residualised quote updates / bar)")
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%H:%M"))
    no_sci(ax, axis="y")

plt.suptitle("Excess Quote Intensity: AT signal purged of activity and volatility\n"
             "Dashed line = zero (mean by construction)", fontsize=12)
plt.tight_layout()
plt.savefig("figures/fig2b_excess_qi.png")
plt.close()
print("  Saved fig2b_excess_qi.png")


# FIGURE 3: Market Quality -- Stress vs Calm
mq_metrics = [
    ("QuotedSpread_bps",    "Quoted Spread (bps)"),
    ("EffectiveSpread_bps", "Effective Spread (bps)"),
    ("Depth",               "Depth (shares at touch)"),
]

fig, axes = plt.subplots(len(mq_metrics), 2, figsize=(14, 3.5 * len(mq_metrics)))

for row, (m, ylabel) in enumerate(mq_metrics):
    for col_idx, (window, title, color) in enumerate([
        (stress_1m, "Stress", STRESS_COLOR),
        (calm_1m,   "Calm",   CALM_COLOR),
    ]):
        ax = axes[row, col_idx]
        if m in window.columns:
            ax.plot(window.index, window[m], linewidth=0.7, color=color)
        ax.set_title(f"{title}: {m}", fontsize=10)
        ax.set_ylabel(ylabel)
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%H:%M"))
        no_sci(ax, axis="y")

plt.suptitle("Market Quality Metrics: Stress vs Calm Window", fontsize=13)
plt.tight_layout()
plt.savefig("figures/fig3_market_quality.png")
plt.close()
print("  Saved fig3_market_quality.png")


# FIGURE 4: Spread Decomposition
fig, axes = plt.subplots(1, 2, figsize=(14, 5))

for ax, (window, label, color) in zip(axes, [
    (stress_1m, "Stress", STRESS_COLOR),
    (calm_1m,   "Calm",   CALM_COLOR),
]):
    means      = [window["EffectiveSpread_bps"].mean(),
                  window["PI_signed_5m"].mean(),
                  window["RealisedSpread_bps"].mean()]
    labels_bar = ["Effective\nSpread", "Price Impact\n(signed, 5m)", "Realised\nSpread"]
    colors_bar = [color, "#e67e22", "#3498db"]

    bars = ax.bar(labels_bar, means, color=colors_bar, edgecolor="black", linewidth=0.5)
    ax.set_title(f"{label} Window", fontsize=12)
    ax.set_ylabel("bps")
    ax.axhline(0, color="black", linewidth=0.5)

    for bar, val in zip(bars, means):
        va     = "bottom" if val >= 0 else "top"
        offset = 0.02 if val >= 0 else -0.02
        ax.text(bar.get_x() + bar.get_width()/2, val + offset,
                f"{val:.2f}", ha="center", va=va, fontsize=10, fontweight="bold")
    no_sci(ax, axis="y")

plt.suptitle("Spread Decomposition: EffSpread = Price Impact (5m) + Realised Spread\n"
             "A negative realised spread indicates adverse selection dominates", fontsize=12)
plt.tight_layout()
plt.savefig("figures/fig4_spread_decomposition.png")
plt.close()
print("  Saved fig4_spread_decomposition.png")


# FIGURE 5: Variance Ratios
fig, axes = plt.subplots(1, 2, figsize=(14, 5), sharey=True)

for ax, wlabel, color in zip(axes, ["STRESS", "CALM"], [STRESS_COLOR, CALM_COLOR]):
    res        = vr_df[vr_df["Window"] == wlabel]
    vrs        = res["VR"].values
    pairs      = res["FreqPair"].values
    sigs       = res["Sig"].values
    bar_colors = [STRESS_COLOR if v < 0 else AT_COLOR for v in vrs]

    ax.bar(pairs, vrs, color=bar_colors, edgecolor="black", linewidth=0.7)
    ax.axhline(0, color="black", linewidth=1, linestyle="--")
    ax.set_title(f"Variance Ratios: {wlabel} Window", fontsize=12)
    ax.set_ylabel("VR  (0 = random walk)")
    ax.tick_params(axis="x", rotation=15)
    no_sci(ax, axis="y")

    for i, (v, s) in enumerate(zip(vrs, sigs)):
        offset = 0.005 * np.sign(v) if v != 0 else 0.005
        ax.text(i, v + offset, f"{v:+.3f}\n{s}",
                ha="center", va="bottom" if v >= 0 else "top", fontsize=9)

plt.suptitle("Mid-quote Return Variance Ratios: Informational Efficiency\n"
             "VR < 0 = mean reversion; VR > 0 = momentum; VR ~ 0 = random walk", fontsize=12)
plt.tight_layout()
plt.savefig("figures/fig5_variance_ratios.png")
plt.close()
print("  Saved fig5_variance_ratios.png")


# FIGURE 6: Price Impact Time Series
fig, axes = plt.subplots(2, 2, figsize=(14, 8))

for col_idx, (window, label, color) in enumerate([
    (stress_1m, "Stress", STRESS_COLOR),
    (calm_1m,   "Calm",   CALM_COLOR),
]):
    ax = axes[0, col_idx]
    ax.plot(window.index, window["PI_1m"], linewidth=0.7, color=color)
    ax.axhline(0, color="black", linewidth=0.5, linestyle="--")
    ax.set_title(f"{label}: Price Impact (1-min)", fontsize=10)
    ax.set_ylabel("bps")
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%H:%M"))
    no_sci(ax, axis="y")

    ax = axes[1, col_idx]
    ax.plot(window.index, window["PI_5m"], linewidth=0.7, color=color)
    ax.axhline(0, color="black", linewidth=0.5, linestyle="--")
    ax.set_title(f"{label}: Price Impact (5-min)", fontsize=10)
    ax.set_ylabel("bps")
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%H:%M"))
    no_sci(ax, axis="y")

plt.suptitle("Price Impact at 1-min and 5-min Horizons\n"
             "Permanent component of the effective spread", fontsize=12)
plt.tight_layout()
plt.savefig("figures/fig6_price_impact.png")
plt.close()
print("  Saved fig6_price_impact.png")


# FIGURE 7: Scatter -- ExcessQI vs Effective Spread 
fig, axes = plt.subplots(1, 2, figsize=(14, 5))

for ax, (window, label, color) in zip(axes, [
    (stress_1m, "Stress", STRESS_COLOR),
    (calm_1m,   "Calm",   CALM_COLOR),
]):
    x      = window["ExcessQI"].dropna()
    y      = window["EffectiveSpread_bps"].dropna()
    common = x.index.intersection(y.index)
    ax.scatter(x[common], y[common], alpha=0.5, s=20, color=color)

    z      = np.polyfit(x[common], y[common], 1)
    p_line = np.poly1d(z)
    x_sort = np.sort(x[common])
    ax.plot(x_sort, p_line(x_sort), color="black", linewidth=1.5, linestyle="--")

    ax.set_title(f"{label} Window", fontsize=12)
    ax.set_xlabel("ExcessQI (purified AT signal)")
    ax.set_ylabel("Effective Spread (bps)")
    no_sci(ax, axis="both")
    ax.text(0.97, 0.05, f"slope = {z[0]:+.5f}",
            transform=ax.transAxes, ha="right", fontsize=9,
            bbox=dict(boxstyle="round,pad=0.2", facecolor="white", alpha=0.7))

plt.suptitle("ExcessQI vs Effective Spread (purified AT signal)\n"
             "Dashed line = OLS fit", fontsize=12)
plt.tight_layout()
plt.savefig("figures/fig7_scatter_excessqi_vs_spread.png")
plt.close()
print("  Saved fig7_scatter_excessqi_vs_spread.png")


# FIGURE 8: Scatter -- ExcessQI vs Price Impact 
fig, axes = plt.subplots(1, 2, figsize=(14, 5))

for ax, (window, label, color) in zip(axes, [
    (stress_1m, "Stress", STRESS_COLOR),
    (calm_1m,   "Calm",   CALM_COLOR),
]):
    x      = window["ExcessQI"].dropna()
    y      = window["PI_5m"].dropna()
    common = x.index.intersection(y.index)
    ax.scatter(x[common], y[common], alpha=0.5, s=20, color=color)

    z      = np.polyfit(x[common], y[common], 1)
    p_line = np.poly1d(z)
    x_sort = np.sort(x[common])
    ax.plot(x_sort, p_line(x_sort), color="black", linewidth=1.5, linestyle="--")

    ax.set_title(f"{label} Window", fontsize=12)
    ax.set_xlabel("ExcessQI (purified AT signal)")
    ax.set_ylabel("Price Impact 5-min (bps)")
    no_sci(ax, axis="both")

plt.suptitle("ExcessQI vs Price Impact (5-min)\n"
             "Tests whether purified AT activity drives adverse selection", fontsize=12)
plt.tight_layout()
plt.savefig("figures/fig8_scatter_excessqi_vs_pi.png")
plt.close()
print("  Saved fig8_scatter_excessqi_vs_pi.png")


# FIGURE 9: Regression Coefficient Comparison
model_names_fig9 = [
    "Stress:\nQuotedSpread", "Stress:\nEffSpread", "Stress:\nDepth",
    "Calm:\nQuotedSpread",   "Calm:\nEffSpread",   "Calm:\nDepth",
]
models_list_fig9 = [
    model_qs_stress, model_es_stress, model_depth_stress,
    model_qs_calm,   model_es_calm,   model_depth_calm,
]

coefs    = []
ci_lower = []
ci_upper = []
for m in models_list_fig9:
    if "ExcessQI" in m.params.index:
        c  = m.params["ExcessQI"]
        ci = m.conf_int().loc["ExcessQI"]
        coefs.append(c)
        ci_lower.append(ci[0])
        ci_upper.append(ci[1])
    else:
        coefs.append(np.nan)
        ci_lower.append(np.nan)
        ci_upper.append(np.nan)

fig, ax = plt.subplots(figsize=(12, 5))
x_pos         = np.arange(len(model_names_fig9))
colors_fig9   = [STRESS_COLOR]*3 + [CALM_COLOR]*3
errors_lower  = [c - l for c, l in zip(coefs, ci_lower)]
errors_upper  = [u - c for c, u in zip(coefs, ci_upper)]

ax.bar(x_pos, coefs, color=colors_fig9, edgecolor="black", linewidth=0.5, alpha=0.8)
ax.errorbar(x_pos, coefs, yerr=[errors_lower, errors_upper],
            fmt="none", color="black", capsize=5, linewidth=1.5)
ax.axhline(0, color="black", linewidth=1, linestyle="--")
ax.set_xticks(x_pos)
ax.set_xticklabels(model_names_fig9, fontsize=10)
ax.set_ylabel("Coefficient on ExcessQI (purified AT proxy)")
ax.set_title("Effect of Algorithmic Trading on Market Quality: Stress vs Calm\n"
             "ExcessQI = QuoteIntensity residualised on activity + RV\n"
             "Error bars = 95% HAC confidence intervals", fontsize=12)
no_sci(ax, axis="y")

for i, m in enumerate(models_list_fig9):
    if "ExcessQI" in m.pvalues.index:
        pv   = m.pvalues["ExcessQI"]
        star = "***" if pv < 0.01 else "**" if pv < 0.05 else "*" if pv < 0.1 else ""
        if star and not np.isnan(coefs[i]):
            y_pos = coefs[i] + (errors_upper[i] if coefs[i] >= 0 else -errors_lower[i])
            ax.text(i, y_pos + 0.0002, star, ha="center", fontsize=11, color="black")

plt.tight_layout()
plt.savefig("figures/fig9_coefficient_comparison.png")
plt.close()
print("  Saved fig9_coefficient_comparison.png")


# FIGURE 10: RV Distribution Comparison
stressed_rv = minute_state.loc[stress_start:stress_end]["RV_1m"].dropna()
calm_rv     = minute_state.loc[calm_start:calm_end]["RV_1m"].dropna()

fig, axes = plt.subplots(1, 2, figsize=(14, 5))

ax = axes[0]
ax.hist(stressed_rv, bins=30, alpha=0.6, color=STRESS_COLOR, label="Stress", density=True)
ax.hist(calm_rv,     bins=30, alpha=0.6, color=CALM_COLOR,   label="Calm",   density=True)
ax.set_title("Distribution of 1-min Realised Volatility", fontsize=12)
ax.set_xlabel("RV (1-min squared log-return)")
ax.set_ylabel("Density")
ax.legend()
ax.yaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f"{x:.1e}"))

ax = axes[1]
bp = ax.boxplot([stressed_rv, calm_rv], labels=["Stress", "Calm"],
                patch_artist=True, widths=0.5)
bp["boxes"][0].set_facecolor(STRESS_COLOR); bp["boxes"][0].set_alpha(0.6)
bp["boxes"][1].set_facecolor(CALM_COLOR);   bp["boxes"][1].set_alpha(0.6)
ax.set_title("RV Comparison: Stress vs Calm", fontsize=12)
ax.set_ylabel("RV (1-min squared log-return)")
ax.yaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f"{x:.2e}"))

lev_stat, lev_p = stats.levene(stressed_rv, calm_rv)
mw_stat2, mw_p2 = stats.mannwhitneyu(stressed_rv, calm_rv, alternative="two-sided")
ax.text(0.95, 0.95,
        f"Levene p={lev_p:.4f}\nMann-Whitney p={mw_p2:.4f}",
        transform=ax.transAxes, ha="right", va="top",
        fontsize=9, bbox=dict(boxstyle="round", facecolor="wheat", alpha=0.5))

plt.suptitle("Realised Volatility Distribution: Confirming Window Selection", fontsize=12)
plt.tight_layout()
plt.savefig("figures/fig10_rv_distribution.png")
plt.close()
print("  Saved fig10_rv_distribution.png")


# FIGURE 11: ExcessQI vs EffSpread dual-axis 
fig, axes = plt.subplots(2, 1, figsize=(14, 9))

for ax_main, (window, window_label, qi_color, es_color) in zip(axes, [
    (stress_1m, "Stress", STRESS_COLOR, "#e74c3c"),
    (calm_1m,   "Calm",   CALM_COLOR,   "#1abc9c"),
]):
    qi     = window["ExcessQI"].dropna()
    es_col = window["EffectiveSpread_bps"].dropna()
    common = qi.index.intersection(es_col.index)

    line1, = ax_main.plot(qi[common], linewidth=1.0, color=AT_COLOR,
                          label="ExcessQI (purified AT)", alpha=0.85)
    ax_main.set_ylabel("ExcessQI", color=AT_COLOR)
    ax_main.tick_params(axis="y", labelcolor=AT_COLOR)
    ax_main.yaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f"{x:,.0f}"))

    ax2    = ax_main.twinx()
    line2, = ax2.plot(es_col[common], linewidth=1.0, color=qi_color,
                      label="Effective Spread (bps)", alpha=0.85)
    ax2.set_ylabel("Effective Spread (bps)", color=qi_color)
    ax2.tick_params(axis="y", labelcolor=qi_color)
    ax2.yaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f"{x:.2f}"))

    ax_main.xaxis.set_major_formatter(mdates.DateFormatter("%H:%M"))
    ax_main.set_title(f"{window_label}: ExcessQI vs Effective Spread", fontsize=12)

    lines  = [line1, line2]
    labels = [l.get_label() for l in lines]
    ax_main.legend(lines, labels, loc="upper left", fontsize=9)

    corr = np.corrcoef(qi[common], es_col[common])[0, 1]
    ax_main.text(0.97, 0.93, f"Pearson r = {corr:+.3f}",
                 transform=ax_main.transAxes, ha="right", fontsize=9,
                 bbox=dict(boxstyle="round,pad=0.3", facecolor="white", alpha=0.8))

plt.suptitle("ExcessQI (purified AT proxy) vs Effective Spread\n"
             "Activity and volatility effects removed from the AT signal",
             fontsize=12, y=1.01)
plt.tight_layout()
plt.savefig("figures/fig11_excessqi_vs_spread_dual_axis.png")
plt.close()
print("  Saved fig11_excessqi_vs_spread_dual_axis.png")


# FIGURE 12 : RV_resamp time series in each window
fig, axes = plt.subplots(1, 2, figsize=(14, 4))
for ax, (window, label, color) in zip(axes, [
    (stress_1m, "Stress", STRESS_COLOR),
    (calm_1m,   "Calm",   CALM_COLOR),
]):
    rv = window["RV_resamp"].dropna()
    ax.plot(rv.index, rv.values, linewidth=0.7, color=color)
    ax.set_title(f"{label}: RV at {RESAMPLE_FREQ} resolution", fontsize=11)
    ax.set_ylabel("Squared log-return")
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%H:%M"))
    ax.yaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f"{x:.2e}"))

plt.suptitle(f"Realised Variance Control Variable (RV_resamp at {RESAMPLE_FREQ})\n"
             "Added to every regression to prevent the AT coefficient from "
             "absorbing the mechanical spread-volatility link",
             fontsize=12)
plt.tight_layout()
plt.savefig("figures/fig12_rv_resamp_control.png")
plt.close()
print("  Saved fig12_rv_resamp_control.png")


# FIGURE 13: Return Autocorrelations 
# Grouped bar chart: |autocorrelation| at each frequency for stress and calm.
# Stars are placed above each bar to indicate statistical significance.
fig, axes = plt.subplots(1, 2, figsize=(14, 5), sharey=False)

_freq_order = ["1s", "5s", "30s", "60s"]
x = np.arange(len(_freq_order))
width = 0.35

for ax, wlabel, color in zip(axes, ["STRESS", "CALM"], [STRESS_COLOR, CALM_COLOR]):
    subset = ac_df[ac_df["Window"] == wlabel].set_index("Frequency")

    abs_vals = [subset.loc[f, "Abs_Autocorr"] if f in subset.index else 0
                for f in _freq_order]
    raw_vals = [subset.loc[f, "Autocorr"]     if f in subset.index else 0
                for f in _freq_order]
    sigs     = [subset.loc[f, "Sig"]          if f in subset.index else ""
                for f in _freq_order]

    bar_cols = [color if v >= 0 else "#7f8c8d" for v in raw_vals]
    bars = ax.bar(x, abs_vals, width=0.55, color=bar_cols, edgecolor="black",
                  linewidth=0.6, alpha=0.8)

    # Significance stars above bars
    for i, (v, sig) in enumerate(zip(abs_vals, sigs)):
        if sig != "n.s.":
            ax.text(i, v + 0.003, sig, ha="center", va="bottom", fontsize=11,
                    fontweight="bold")

    ax.set_xticks(x)
    ax.set_xticklabels(_freq_order, fontsize=11)
    ax.set_xlabel("Return horizon (k)")
    ax.set_ylabel(r"$|\hat{\rho}_k|$  (absolute first-order autocorrelation)")
    ax.set_title(f"{wlabel}: Mid-Quote Return Autocorrelations\n"
                 r"Larger $|\hat{\rho}|$ $\Rightarrow$ lower informational efficiency",
                 fontsize=11)
    ax.axhline(0, color="black", linewidth=0.8, linestyle="--")

    # Annotate bars with raw autocorrelation value
    for i, (bar, rv) in enumerate(zip(bars, raw_vals)):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() / 2,
                f"{rv:+.3f}", ha="center", va="center",
                fontsize=9, color="white", fontweight="bold")

plt.suptitle(
    "First-Order Mid-Quote Return Autocorrelations\n"
    r"Bars coloured by regime; $|\hat{\rho}|>0$ deviates from a random walk",
    fontsize=12)
plt.tight_layout()
plt.savefig("figures/fig13_return_autocorrelations.png")
plt.close()
print("  Saved fig13_return_autocorrelations.png")


# FIGURE 14: Autocorrelation comparison — stress vs calm side-by-side
fig, ax = plt.subplots(figsize=(10, 5))

x = np.arange(len(_freq_order))
width = 0.35

stress_vals = []
calm_vals   = []
stress_sigs = []
calm_sigs   = []
for f in _freq_order:
    sr = ac_df[(ac_df["Window"] == "STRESS") & (ac_df["Frequency"] == f)]
    cr = ac_df[(ac_df["Window"] == "CALM")   & (ac_df["Frequency"] == f)]
    stress_vals.append(sr["Abs_Autocorr"].values[0] if not sr.empty else 0)
    calm_vals.append(  cr["Abs_Autocorr"].values[0] if not cr.empty else 0)
    stress_sigs.append(sr["Sig"].values[0]           if not sr.empty else "")
    calm_sigs.append(  cr["Sig"].values[0]            if not cr.empty else "")

bars1 = ax.bar(x - width/2, stress_vals, width, label="Stress",
               color=STRESS_COLOR, edgecolor="black", linewidth=0.6, alpha=0.8)
bars2 = ax.bar(x + width/2, calm_vals,   width, label="Calm",
               color=CALM_COLOR,   edgecolor="black", linewidth=0.6, alpha=0.8)

for i, (v, sig) in enumerate(zip(stress_vals, stress_sigs)):
    if sig != "n.s.":
        ax.text(i - width/2, v + 0.002, sig, ha="center", va="bottom",
                fontsize=10, fontweight="bold", color=STRESS_COLOR)
for i, (v, sig) in enumerate(zip(calm_vals, calm_sigs)):
    if sig != "n.s.":
        ax.text(i + width/2, v + 0.002, sig, ha="center", va="bottom",
                fontsize=10, fontweight="bold", color=CALM_COLOR)

ax.set_xticks(x)
ax.set_xticklabels(_freq_order, fontsize=11)
ax.set_xlabel("Return horizon (k)")
ax.set_ylabel(r"$|\hat{\rho}_k|$  (absolute first-order autocorrelation)")
ax.set_title("Mid-Quote Return Absolute Autocorrelation: Stress vs Calm\n"
             r"$|\hat{\rho}|$ closer to zero $\Rightarrow$ closer to random walk $\Rightarrow$ more efficient",
             fontsize=11)
ax.legend()
ax.axhline(0, color="black", linewidth=0.8, linestyle="--")

plt.tight_layout()
plt.savefig("figures/fig14_autocorr_comparison.png")
plt.close()
print("  Saved fig14_autocorr_comparison.png")


# =====================================================================
# SECTION 11: EXTENSIONS
# =====================================================================
print("\n" + "=" * 70)
print("EXTENSIONS: Panel FE, Aggressor Decomp, Robustness, Granger")
print("=" * 70)


# --- 11-PRE: GRANGER CAUSALITY TESTS --------------------------------
print("\n[EXT-0] Granger causality tests...")
from statsmodels.tsa.api import VAR

gc_results = []
for wlabel, win_df in [("STRESS", stress_1m), ("CALM", calm_1m)]:
    for dep_label, dep_col in [
        ("QuotedSpread", "QuotedSpread_bps"),
        ("EffSpread",    "EffSpread_wins"),
        ("Depth",        "Depth"),
    ]:
        gc_data = win_df[[dep_col, "ExcessQI"]].dropna()
        if len(gc_data) < 30:
            continue

        # Fit VAR and select lag length (max 5, BIC)
        try:
            var_model = VAR(gc_data)
            lag_order = var_model.select_order(maxlags=5)
            opt_lag = max(1, lag_order.bic)
            var_fit = var_model.fit(opt_lag)

            # Test: ExcessQI -> dep_col
            gc_at_to_mq = var_fit.test_causality(
                dep_col, causing="ExcessQI", kind="f")
            # Test: dep_col -> ExcessQI
            gc_mq_to_at = var_fit.test_causality(
                "ExcessQI", causing=dep_col, kind="f")

            gc_results.append({
                "Window":    wlabel,
                "Variable":  dep_label,
                "Lags":      opt_lag,
                "Direction": f"ExcessQI -> {dep_label}",
                "F_stat":    round(gc_at_to_mq.test_statistic, 3),
                "p_value":   round(gc_at_to_mq.pvalue, 4),
                "Sig":       ("***" if gc_at_to_mq.pvalue < 0.01
                              else "**" if gc_at_to_mq.pvalue < 0.05
                              else "*" if gc_at_to_mq.pvalue < 0.1
                              else "n.s."),
            })
            gc_results.append({
                "Window":    wlabel,
                "Variable":  dep_label,
                "Lags":      opt_lag,
                "Direction": f"{dep_label} -> ExcessQI",
                "F_stat":    round(gc_mq_to_at.test_statistic, 3),
                "p_value":   round(gc_mq_to_at.pvalue, 4),
                "Sig":       ("***" if gc_mq_to_at.pvalue < 0.01
                              else "**" if gc_mq_to_at.pvalue < 0.05
                              else "*" if gc_mq_to_at.pvalue < 0.1
                              else "n.s."),
            })
            print(f"  {wlabel} {dep_label}: "
                  f"AT->{dep_label} F={gc_at_to_mq.test_statistic:.3f} "
                  f"(p={gc_at_to_mq.pvalue:.4f})  |  "
                  f"{dep_label}->AT F={gc_mq_to_at.test_statistic:.3f} "
                  f"(p={gc_mq_to_at.pvalue:.4f})")
        except Exception as e:
            print(f"  {wlabel} {dep_label}: Granger test failed -- {e}")

gc_df = pd.DataFrame(gc_results)
if len(gc_df) > 0:
    print("\n  Granger Causality Results:")
    print(gc_df.to_string(index=False))
    gc_df.to_csv("tables/ext_granger_causality.csv", index=False)
    print("  Saved tables/ext_granger_causality.csv")

    # --- FIGURE: Granger causality F-statistics ---
    fig_gc, axes_gc = plt.subplots(1, 2, figsize=(13, 5), sharey=True)

    for ax, wlabel, color in zip(axes_gc, ["STRESS", "CALM"],
                                  [STRESS_COLOR, CALM_COLOR]):
        gc_w = gc_df[gc_df["Window"] == wlabel]
        vars_list = gc_w["Variable"].unique()
        x_gc = np.arange(len(vars_list))
        width = 0.35

        # AT -> MQ
        at_to_mq = gc_w[gc_w["Direction"].str.startswith("ExcessQI")]
        mq_to_at = gc_w[~gc_w["Direction"].str.startswith("ExcessQI")]

        bars1 = ax.bar(x_gc - width/2,
                       at_to_mq["F_stat"].values, width,
                       label=r"ExcessQI $\rightarrow$ MQ",
                       color=color, alpha=0.8, edgecolor='black',
                       linewidth=0.5)
        bars2 = ax.bar(x_gc + width/2,
                       mq_to_at["F_stat"].values, width,
                       label=r"MQ $\rightarrow$ ExcessQI",
                       color='lightgray', alpha=0.8, edgecolor='black',
                       linewidth=0.5)

        # Significance annotations
        for i, (_, r) in enumerate(at_to_mq.iterrows()):
            if r["Sig"] != "n.s.":
                ax.text(x_gc[i] - width/2, r["F_stat"] + 0.1,
                        r["Sig"], ha='center', va='bottom',
                        fontsize=9, fontweight='bold')
        for i, (_, r) in enumerate(mq_to_at.iterrows()):
            if r["Sig"] != "n.s.":
                ax.text(x_gc[i] + width/2, r["F_stat"] + 0.1,
                        r["Sig"], ha='center', va='bottom',
                        fontsize=9, fontweight='bold')

        ax.set_xticks(x_gc)
        ax.set_xticklabels(vars_list, fontsize=10)
        ax.set_title(f"{wlabel} Regime", fontsize=12, color=color)
        ax.set_ylabel("F-statistic")
        ax.legend(fontsize=8)
        ax.axhline(0, color='black', linewidth=0.5)

    plt.suptitle(
        "Granger Causality Tests: Does ExcessQI Predict Market Quality, "
        "or Vice Versa?\n"
        "VAR lag length selected by BIC", fontsize=11)
    plt.tight_layout()
    plt.savefig("figures/fig_ext_granger_causality.png")
    plt.close()
    print("  Saved figures/fig_ext_granger_causality.png")


# --- 11a: PANEL REGRESSION WITH DAY FIXED EFFECTS (FULL WEEK) --------
print("\n[EXT-1] Panel regression with day fixed effects (full week)...")

fw = df_resamp.copy()

# Compute full-week ExcessQI via single first-stage regression
fw_fs_cols = ["QuoteIntensity_1m", "TradeCount_1m", "DollarVolume_1m", "RV_resamp"]
fw_valid = fw[fw_fs_cols].dropna()
X_fw_fs = sm.add_constant(fw_valid[["TradeCount_1m", "DollarVolume_1m", "RV_resamp"]])
fs_fullweek = sm.OLS(fw_valid["QuoteIntensity_1m"], X_fw_fs).fit()
fw["ExcessQI_fw"] = np.nan
fw.loc[fw_valid.index, "ExcessQI_fw"] = fs_fullweek.resid.values / 1000
print(f"  Full-week first-stage R² = {fs_fullweek.rsquared:.4f}, N = {len(fw_valid)}")

# Day fixed effects (drop first day as reference)
fw["TradingDay_dt"] = fw.index.normalize()
unique_days = sorted(fw["TradingDay_dt"].unique())
day_fe_cols = []
for i, d in enumerate(unique_days[1:], start=2):
    col = f"Day{i}"
    fw[col] = (fw["TradingDay_dt"] == d).astype(int)
    day_fe_cols.append(col)

# Winsorise effective spread for the full panel
_lo_fw = fw["EffectiveSpread_bps"].quantile(0.01)
_hi_fw = fw["EffectiveSpread_bps"].quantile(0.99)
fw["EffSpread_wins_fw"] = fw["EffectiveSpread_bps"].clip(_lo_fw, _hi_fw)

# Lagged variables
fw["EffSpread_lag1_fw"] = fw["EffSpread_wins_fw"].shift(1)
fw["D_QS_fw"]           = fw["QuotedSpread_bps"].diff()
fw["D_QS_fw_lag1"]      = fw["D_QS_fw"].shift(1)
fw["Depth_lag1_fw"]     = fw["Depth"].shift(1)

# --- Panel Model A: Effective Spread ---
cols_a = ["EffSpread_wins_fw", "ExcessQI_fw", "Depth",
          "RV_resamp", "EffSpread_lag1_fw"] + day_fe_cols
d_a = fw[cols_a].dropna()
y_a = d_a["EffSpread_wins_fw"]
X_a = sm.add_constant(d_a[["ExcessQI_fw", "Depth", "RV_resamp",
                             "EffSpread_lag1_fw"] + day_fe_cols])
model_fe_es = sm.OLS(y_a, X_a).fit(cov_type="HAC", cov_kwds={"maxlags": 5})
save_regression(model_fe_es, "EXT: Full-Week EffSpread with Day FE",
                "ext_panel_fe_es_v3")

# --- Panel Model B: Quoted Spread (first difference) ---
cols_b = ["D_QS_fw", "ExcessQI_fw", "EffectiveSpread_bps",
          "Depth", "RV_resamp", "D_QS_fw_lag1"] + day_fe_cols
d_b = fw[cols_b].dropna()
y_b = d_b["D_QS_fw"]
X_b = sm.add_constant(d_b[["ExcessQI_fw", "EffectiveSpread_bps",
                             "Depth", "RV_resamp", "D_QS_fw_lag1"] + day_fe_cols])
model_fe_qs = sm.OLS(y_b, X_b).fit(cov_type="HAC", cov_kwds={"maxlags": 5})
save_regression(model_fe_qs, "EXT: Full-Week D(QuotedSpread) with Day FE",
                "ext_panel_fe_qs_v3")

# --- Panel Model C: Depth ---
cols_c = ["Depth", "ExcessQI_fw", "QuotedSpread_bps",
          "EffectiveSpread_bps", "RV_resamp", "Depth_lag1_fw"] + day_fe_cols
d_c = fw[cols_c].dropna()
y_c = d_c["Depth"]
X_c = sm.add_constant(d_c[["ExcessQI_fw", "QuotedSpread_bps",
                             "EffectiveSpread_bps", "RV_resamp",
                             "Depth_lag1_fw"] + day_fe_cols])
model_fe_d = sm.OLS(y_c, X_c).fit(cov_type="HAC", cov_kwds={"maxlags": 5})
save_regression(model_fe_d, "EXT: Full-Week Depth with Day FE",
                "ext_panel_fe_depth_v3")

# Summary table
panel_fe_summary = []
for label, mdl, at_c in [
    ("Panel FE: EffSpread", model_fe_es, "ExcessQI_fw"),
    ("Panel FE: D(QS)",     model_fe_qs, "ExcessQI_fw"),
    ("Panel FE: Depth",     model_fe_d,  "ExcessQI_fw"),
]:
    panel_fe_summary.append({
        "Model": label,
        "AT Coeff":   round(mdl.params[at_c], 5),
        "HAC t-stat": round(mdl.tvalues[at_c], 3),
        "p-value":    round(mdl.pvalues[at_c], 4),
        "R-squared":  round(mdl.rsquared, 4),
        "N":          int(mdl.nobs),
        "DW":         round(durbin_watson(mdl.resid), 3),
    })
panel_fe_df = pd.DataFrame(panel_fe_summary)
print("\n  Panel FE Results:")
print(panel_fe_df.to_string(index=False))
panel_fe_df.to_csv("tables/ext_panel_fe_results.csv", index=False)
print("  Saved tables/ext_panel_fe_results.csv")

# --- FIGURE: Regime-Specific vs Panel FE coefficient comparison ---
fig_fe, ax_fe = plt.subplots(figsize=(11, 6))

fe_labels = [
    "Stress:\nQS (M1)", "Stress:\nES (M2)", "Stress:\nDepth (M3)",
    "Calm:\nQS (M4)", "Calm:\nES (M5)", "Calm:\nDepth (M6)",
    "Panel FE:\nES", "Panel FE:\nΔQS", "Panel FE:\nDepth",
]
fe_coefs = [
    model_qs_stress.params["ExcessQI"],
    model_es_stress.params["ExcessQI"],
    model_depth_stress.params["ExcessQI"],
    model_qs_calm.params["ExcessQI"],
    model_es_calm.params["ExcessQI"],
    model_depth_calm.params["ExcessQI"],
    model_fe_es.params["ExcessQI_fw"],
    model_fe_qs.params["ExcessQI_fw"],
    model_fe_d.params["ExcessQI_fw"],
]
fe_ses = [
    model_qs_stress.bse["ExcessQI"],
    model_es_stress.bse["ExcessQI"],
    model_depth_stress.bse["ExcessQI"],
    model_qs_calm.bse["ExcessQI"],
    model_es_calm.bse["ExcessQI"],
    model_depth_calm.bse["ExcessQI"],
    model_fe_es.bse["ExcessQI_fw"],
    model_fe_qs.bse["ExcessQI_fw"],
    model_fe_d.bse["ExcessQI_fw"],
]
fe_pvals = [
    model_qs_stress.pvalues["ExcessQI"],
    model_es_stress.pvalues["ExcessQI"],
    model_depth_stress.pvalues["ExcessQI"],
    model_qs_calm.pvalues["ExcessQI"],
    model_es_calm.pvalues["ExcessQI"],
    model_depth_calm.pvalues["ExcessQI"],
    model_fe_es.pvalues["ExcessQI_fw"],
    model_fe_qs.pvalues["ExcessQI_fw"],
    model_fe_d.pvalues["ExcessQI_fw"],
]

fe_colors = [STRESS_COLOR]*3 + [CALM_COLOR]*3 + [AT_COLOR]*3
x_fe = np.arange(len(fe_labels))

ax_fe.bar(x_fe, fe_coefs, yerr=[1.96*s for s in fe_ses],
          color=fe_colors, alpha=0.8, capsize=4,
          edgecolor='black', linewidth=0.5)
ax_fe.axhline(0, color='black', linewidth=0.8, linestyle='--')

for i, (c, p, s) in enumerate(zip(fe_coefs, fe_pvals, fe_ses)):
    sig = "***" if p < 0.01 else "**" if p < 0.05 else "*" if p < 0.1 else ""
    if sig:
        offset = 1.96 * s + 0.005
        y_pos = c + offset if c >= 0 else c - offset
        ax_fe.text(i, y_pos, sig, ha='center',
                   va='bottom' if c >= 0 else 'top',
                   fontsize=10, fontweight='bold')

ax_fe.set_xticks(x_fe)
ax_fe.set_xticklabels(fe_labels, fontsize=9)
ax_fe.set_ylabel("ExcessQI Coefficient")
ax_fe.set_title(
    "ExcessQI Coefficients: Regime-Specific Models vs "
    "Full-Week Panel with Day FE\n"
    "Error bars = 95% HAC confidence intervals", fontsize=11)
ax_fe.axvline(5.5, color='gray', linewidth=1, linestyle=':')

plt.tight_layout()
plt.savefig("figures/fig_ext_panel_fe_comparison.png")
plt.close()
print("  Saved figures/fig_ext_panel_fe_comparison.png")


# --- 11b: AGGRESSOR-SIDE SPREAD DECOMPOSITION -----------------------
print("\n[EXT-2] Aggressor-side spread decomposition (drift-purged)...")

ei_stress = es_impact.loc[stress_start:stress_end].copy()
ei_calm   = es_impact.loc[calm_start:calm_end].copy()


def aggressor_decomp(trades_df, label):
    """Compute raw and drift-purged price impact and realised spread.

    Drift-purged = average of buy-side and sell-side VWAP estimates.
    Common drift cancels because it inflates buy PI and deflates sell PI
    by the same amount.
    """
    need = ["PI_signed_5m_bps", "RealisedSpread_trade_bps",
            "EffectiveSpread_bps", "CurrencyVolume", "q_t"]
    df = trades_df.dropna(subset=need).copy()
    buys  = df[df["q_t"] > 0]
    sells = df[df["q_t"] < 0]

    def _vw(sub, col):
        w = sub["CurrencyVolume"]
        return (sub[col] * w).sum() / w.sum() if w.sum() > 0 else np.nan

    raw_es  = _vw(df,    "EffectiveSpread_bps")
    raw_pi  = _vw(df,    "PI_signed_5m_bps")
    raw_rs  = _vw(df,    "RealisedSpread_trade_bps")

    purged_pi = 0.5 * (_vw(buys, "PI_signed_5m_bps")
                      + _vw(sells, "PI_signed_5m_bps"))
    purged_rs = 0.5 * (_vw(buys, "RealisedSpread_trade_bps")
                      + _vw(sells, "RealisedSpread_trade_bps"))

    print(f"\n  {label}:")
    print(f"    N trades: {len(df):,}  "
          f"(buys: {len(buys):,}, sells: {len(sells):,})")
    print(f"    Raw PI (5m):    {raw_pi:+.4f} bps")
    print(f"    Purged PI (5m): {purged_pi:+.4f} bps  "
          f"(drift removed: {raw_pi - purged_pi:+.4f})")
    print(f"    Raw RS:         {raw_rs:+.4f} bps")
    print(f"    Purged RS:      {purged_rs:+.4f} bps")

    return {
        "Window": label,
        "N_trades": len(df), "N_buys": len(buys), "N_sells": len(sells),
        "Raw_ES":  round(raw_es,  4),
        "Raw_PI":  round(raw_pi,  4), "Purged_PI": round(purged_pi, 4),
        "Raw_RS":  round(raw_rs,  4), "Purged_RS": round(purged_rs, 4),
        "Drift_removed_PI": round(raw_pi - purged_pi, 4),
    }


agg_stress = aggressor_decomp(ei_stress, "STRESS")
agg_calm   = aggressor_decomp(ei_calm,   "CALM")

agg_df = pd.DataFrame([agg_stress, agg_calm])
agg_df.to_csv("tables/ext_aggressor_decomposition.csv", index=False)
print("\n  Saved tables/ext_aggressor_decomposition.csv")

# --- FIGURE: Aggressor-side decomposition ---
fig_agg, axes_agg = plt.subplots(1, 2, figsize=(12, 5))

for ax, row, color, label in zip(
    axes_agg,
    [agg_stress, agg_calm],
    [STRESS_COLOR, CALM_COLOR],
    ["Stress Window", "Calm Window"],
):
    cats = ["Effective\nSpread", "Price Impact\n(Raw)",
            "Price Impact\n(Purged)", "Realised Spr.\n(Raw)",
            "Realised Spr.\n(Purged)"]
    vals = [row["Raw_ES"], row["Raw_PI"], row["Purged_PI"],
            row["Raw_RS"], row["Purged_RS"]]
    x_ag = np.arange(len(cats))

    bar_colors = [color, color, 'white', color, 'white']
    bars = ax.bar(x_ag, vals, color=bar_colors,
                  edgecolor=color, linewidth=1.5, alpha=0.8)
    bars[2].set_hatch('///')
    bars[4].set_hatch('///')

    for i, v in enumerate(vals):
        ax.text(i, v + 0.02, f"{v:.2f}", ha='center', va='bottom', fontsize=9)

    ax.set_xticks(x_ag)
    ax.set_xticklabels(cats, fontsize=8)
    ax.set_ylabel("bps")
    ax.set_title(label, fontsize=12, color=color)
    ax.axhline(0, color='black', linewidth=0.5)

plt.suptitle(
    "Spread Decomposition: Raw vs Drift-Purged (Aggressor-Side)\n"
    "Hatched bars = drift-purged estimates", fontsize=12)
plt.tight_layout()
plt.savefig("figures/fig_ext_aggressor_decomposition.png")
plt.close()
print("  Saved figures/fig_ext_aggressor_decomposition.png")


# --- 11c: FULL ROBUSTNESS TABLE ------------------------------------
print("\n[EXT-3] Full robustness table with coefficients, t-stats, R²...")

full_rob_rows = []
for mn in model_order:
    row = {"Model": mn}
    for lbl in proxy_labels:
        sub = all_rob[
            (all_rob["Model"].str.startswith(mn)) & (all_rob["AT_label"] == lbl)
        ]
        if len(sub) > 0:
            r = sub.iloc[0]
            row[f"{lbl}_coeff"]  = round(r["AT Coeff"],   5)
            row[f"{lbl}_tstat"]  = round(r["HAC t-stat"], 3)
            row[f"{lbl}_pval"]   = round(r["p-value"],    4)
            row[f"{lbl}_R2"]     = round(r["R-squared"],  4)
        else:
            for sfx in ["_coeff", "_tstat", "_pval", "_R2"]:
                row[f"{lbl}{sfx}"] = np.nan
    full_rob_rows.append(row)

full_rob_df = pd.DataFrame(full_rob_rows)
print("\n" + "=" * 120)
print("FULL ROBUSTNESS TABLE")
print("=" * 120)
print(full_rob_df.to_string(index=False))
full_rob_df.to_csv("tables/ext_full_robustness_table.csv", index=False)
print("  Saved tables/ext_full_robustness_table.csv")

# --- FIGURE: Robustness coefficient comparison across proxies ---
fig_rob, axes_rob = plt.subplots(1, 2, figsize=(14, 6), sharey=True)
_rob_colors = [AT_COLOR, '#e67e22', '#8e44ad']

for ax, regime, m_list in zip(
    axes_rob, ["Stress", "Calm"],
    [["M1 Stress QS", "M2 Stress EffSpread", "M3 Stress Depth"],
     ["M4 Calm QS",   "M5 Calm EffSpread",   "M6 Calm Depth"]],
):
    x_r   = np.arange(3)
    width = 0.25

    for j, (proxy_lbl, pcolor) in enumerate(zip(proxy_labels, _rob_colors)):
        c_vals, e_vals, p_vals = [], [], []
        for mn in m_list:
            sub = all_rob[
                (all_rob["Model"].str.startswith(mn))
                & (all_rob["AT_label"] == proxy_lbl)
            ]
            if len(sub) > 0:
                r = sub.iloc[0]
                c_vals.append(r["AT Coeff"])
                se = (abs(r["AT Coeff"] / r["HAC t-stat"])
                      if r["HAC t-stat"] != 0 else 0)
                e_vals.append(1.96 * se)
                p_vals.append(r["p-value"])
            else:
                c_vals.append(0); e_vals.append(0); p_vals.append(1)

        ax.bar(x_r + j * width, c_vals, width, yerr=e_vals,
               label=proxy_lbl, color=pcolor, alpha=0.8, capsize=3,
               edgecolor='black', linewidth=0.5)

        for i, (c, p) in enumerate(zip(c_vals, p_vals)):
            sig = ("***" if p < 0.01 else "**" if p < 0.05
                   else "*" if p < 0.1 else "")
            if sig:
                y_pos = (c + e_vals[i] + 0.003 if c >= 0
                         else c - e_vals[i] - 0.003)
                ax.text(x_r[i] + j * width, y_pos, sig, ha='center',
                        va='bottom' if c >= 0 else 'top',
                        fontsize=8, fontweight='bold')

    short = [mn.split()[-1] for mn in m_list]
    ax.set_xticks(x_r + width)
    ax.set_xticklabels(short, fontsize=10)
    ax.set_title(f"{regime} Regime", fontsize=12)
    ax.axhline(0, color='black', linewidth=0.8, linestyle='--')
    ax.set_ylabel("AT Proxy Coefficient")
    ax.legend(fontsize=7, loc='best')

plt.suptitle(
    "Robustness: AT Coefficients Across Three Proxy Measures\n"
    "Error bars = 95% HAC confidence intervals", fontsize=12)
plt.tight_layout()
plt.savefig("figures/fig_ext_robustness_comparison.png")
plt.close()
print("  Saved figures/fig_ext_robustness_comparison.png")


# FINAL SUMMARY
print("\n" + "=" * 70)
print("ANALYSIS COMPLETE -- v3 + EXTENSIONS")
print("=" * 70)
print(f"\nFigures saved to: ./figures/ ({len(os.listdir('figures'))} files)")
print(f"Tables saved to:  ./tables/  ({len(os.listdir('tables'))} files)")

print("\nFigures produced:")
for f in sorted(os.listdir("figures")):
    print(f"  {f}")

print("\nMethodology notes:")
print("  - ExcessQI = QuoteIntensity residualised on TradeCount, DollarVolume, RV")
print("    (per-window first stage; pooled first stage for Model 7)")
print("  - RV_resamp added as control to all regression models")
print(f"  - Panel resolution: {RESAMPLE_FREQ}")
print("  - Extensions: Panel FE (full week), Aggressor decomposition, Full robustness")
