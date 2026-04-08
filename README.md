# nvda-at-analysis
Empirical analysis of algorithmic trading and market quality in NVDA tick data.

Algorithmic Trading and Market Quality: A Regime-Dependent Analysis of NVDA on NASDAQ, October 6–10, 2025.

This project analyses Nvidia (NVDA) intraday tick data to study how algorithmic trading relates to market quality under different market conditions. The analysis identifies a stressed trading window and a calm trading window from the same week, computes several market quality and algorithmic trading proxies, and estimates regressions to test whether the relationship changes by regime.

This work was developed for the **University of Edinburgh – Financial Market Microstructure 2025/2026** course.

## Research focus

The main aim is to test whether the effect of algorithmic trading on market quality is **regime-dependent**.

The script:
- cleans and filters raw quote and trade data
- links trades to prevailing quotes
- identifies a **stress window** and a **calm window** using rolling realised variance
- computes market quality measures such as quoted spread, effective spread, depth, price impact, realised spread, Amihud illiquidity, and variance ratios
- constructs algorithmic trading proxies, including **Quote Intensity**, **AT_trades**, **AT_volume**, and **Excess Quote Intensity**
- runs stationarity, cointegration, and regression tests
- saves tables and figures for use in the report

## Dataset

The script expects a CSV file named:

```bash
NDVA_week.csv
