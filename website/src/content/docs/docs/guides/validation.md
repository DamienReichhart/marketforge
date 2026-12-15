---
title: Validation
description: "The stylized facts every MarketForge instrument is checked against, the bands measured on real data, and how to validate your own files."
---

Realism is not a claim in MarketForge, it is a test. The [validation bands are the realism contract](../../adr/0006-validation-bands-are-the-realism-contract/): a change that pushes any instrument outside them fails CI.

```bash check=static
marketforge validate ./data/crypto/BTCUSD_m1.csv
python scripts/benchmark_realism.py --seeds 123,7 --days 14   # every instrument (from a source checkout)
```

```python check=static
report = mf.validate(data["BTCUSD"]["m1"], "crypto")
print(report.passed)
print(report.summary())
```

```text title="Output"
Validation report (crypto): PASS
  ok   excess_kurtosis = 41.2343  (expected 0 to 1996.5)
  ok   vol_clustering = 0.3463  (expected at least 0.064)
  ok   leverage = -0.0771  (expected at most 0.1139)
  ok   long_memory = 0.2661  (expected at least -0.2135)
  ok   range_efficiency = 1.5711  (expected 1.254 to 1.996)
  ok   spread_bps = 0.0208  (expected 0.012 to 3.892)
  ok   spread_widening = 1.0936  (expected 0.904 to 1.597)
```

## What is measured

The validator takes **`m1` or `D1` candles** and refuses other timeframes. On `m1` it measures open-to-close minute returns (overnight and weekend gaps excluded) against per-market bands:

| Statistic | Stylized fact |
| --- | --- |
| `excess_kurtosis` | **Heavy tails**: excess kurtosis in a realistic range. |
| `vol_clustering` | **Volatility clustering**: the autocorrelation of \|returns\| over the first 20 minutes is significant. |
| `long_memory` | **Long memory**: \|returns\| are still autocorrelated an hour later. |
| `leverage` | **Leverage effect**: returns are not positively correlated with next-period volatility. Looser for forex, where crosses have no natural "down". |
| `range_efficiency` | mean(high − low) / mean(\|close − open\|). A pure random walk gives 2.0; real minutes wander less inside the bar. |
| `spread_bps`, `spread_widening` | When the file has a `spread` column: the median spread in basis points is realistic, and the most turbulent minutes are about as much wider than the median as in real quotes. |
| `return_autocorrelation` | **No easy edge**: minute returns barely autocorrelate (quoted mids revert a little, as MarketForge's microstructure noise makes them). |
| `hourly_kurtosis` | **Aggregational Gaussianity**: hourly returns keep heavier tails than a normal's, but lighter than minutes'. |
| `volume_volatility` | When the file has a `volume` column: big moves trade more volume (correlation of \|r\| and log volume). |
| `gap_variance_share` | When the market closes (stocks overnight, forex at the weekend) and the file holds at least five gaps: the gaps' share of the variance. Provisional. |
| `spell_variation` | When the file has a `regime` column and at least 40 whole spells: the spread of spell lengths, below a Markov chain's 1. A check of MarketForge's own model (real data has no labels). |

On `D1` candles (more than 500 of them: about two years of stock sessions) it measures close-to-close daily returns, gaps included, against the daily facts of real markets. These are what years of history show that a fortnight of minutes cannot:

| Statistic | Stylized fact |
| --- | --- |
| `daily_kurtosis`, `daily_skew` | **Daily tails**: heavier than a normal's, and crashes larger than rallies in stocks and crypto. Forex majors are nearly symmetric. |
| `abs_acf_1d`, `abs_acf_5d`, `abs_acf_20d` | **Volatility memory over weeks**: a turbulent day is followed by turbulent days, a week and a month later. |
| `daily_leverage` | **Leverage over days**: the mean of corr(r_t, \|r_t+k\|) for k = 1 to 5. Falls raise volatility for days in stocks; forex barely shows it. |
| `vol_of_vol` | **Calm and turbulent months**: the standard deviation of the log volatility of 21-day blocks. A constant volatility gives about 0.15 from sampling alone; real markets give 0.2 to 0.5. |

```python check=static
daily = mf.generate("EURUSD", start="2014-01-01", end="2024-01-01", seed=1, timeframes="D1")
print(mf.validate(daily["EURUSD"]["D1"], "forex").summary())
```

## Noise allowances

Heavy tails, long memory and the leverage effect allow two standard errors of sampling noise, **estimated from the sample itself**. The textbook formulas assume independent normal data and are 2.5 times too small on minute returns, which made sound two-week samples fail by chance. See [ADR 0010](../../adr/0010-noise-allowances-use-the-samples-own-standard-errors/).

## Where the bands come from

The bands are anchored on the same statistics measured on real `m1` data.

- **Crypto** minute bands are anchored on Binance 1-minute klines of seven coins (BTC, ETH, SOL, XRP, DOGE, TRX, LINK) in five months from May 2021 to September 2024: 95 two-week windows, of which each band spans the 5th to the 95th percentile, with a margin. One coin-month is left out (TRX in September 2024, whose price sat on its tick so that half its minutes did not move). The spread bands come from Binance USDT-futures best bid/ask for the same coins in February 2024.
- **Forex and stocks** minute bands are **provisional**, for the spread too, until real minute data is measured for them, and their reports say so. No free source of forex or stock minute quotes was reachable when they were calibrated.
- **Daily** bands are anchored for every market: crypto on Binance daily BTC and ETH since 2017, forex on the Federal Reserve's noon rates for six majors since 1990 (46 four-year windows), and stocks on the Nasdaq Composite since 1990, the S&P 500 and the Dow since 2016. The stock bands are measured on indices, so for a single stock they are provisional: earnings make single names fatter-tailed and less clustered than an index.

A band rules out the absurd for one file, but real markets vary so much from one fortnight or one coin to the next that a file can pass while being unlike a typical market. `scripts/realism_scorecard.py` asks the harder question: across seeds and years, is the typical generated statistic where the typical real one is? It also checks what no file-level band sees, such as whether regime labels mean what they say and whether index CFDs track the simulated stock market.

```bash
python scripts/realism_scorecard.py --seeds 1,2,3 --years 12   # from a source checkout, a few minutes
```

With two-week windows and three seeds, all 624 instrument checks pass. Across 30 seeds, 6237 of 6240 pass; the three failures are stock fortnights in which volatility shows no memory at all, which is what that check is there to flag.

## Validate your own data

The validator works on any CSV or Parquet file with `timestamp, open, high, low, close` columns, so you can check real data, another generator, or your own model's output against the same bands:

```bash check=static
marketforge validate ./my_eurusd_m1.csv --market forex
```

To measure a real dataset's statistics, or to help anchor the provisional forex and stock bands, use the measurement script from a source checkout:

```bash
python scripts/measure_real_data.py --name EURUSD ./my_eurusd_m1/*.csv   # timestamp,open,high,low,close[,volume,spread]
python scripts/measure_real_daily.py --name SP500 ./SP500.csv             # daily closes: a FRED CSV or Binance daily klines
```

Contributions of measurements on licensable forex or stock data are welcome. See [Contributing](../../contributing/).
