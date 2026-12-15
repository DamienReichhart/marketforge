# MarketForge
# Copyright (c) 2026 REICHHART Damien
#
# Licensed under the Apache License, Version 2.0.
# See the LICENSE file in the project root for full license information.

"""
Score generated data against what real markets typically look like.

``scripts/benchmark_realism.py`` checks every instrument against the
validation bands, which rule out the absurd for any single file. This script
asks the harder question: across seeds and years, is the *typical* generated
statistic where the typical real one is? It prints each statistic next to
the real minimum, median and maximum (daily facts over four-year windows,
minute facts over two-week windows), and checks the structure no file-level
band sees: whether regime labels mean what they say, whether the index CFDs
track the simulated stock market, and whether instruments differ from one
another as real ones do.

Real figures come from marketforge/validation/reference.py and from the
measurements quoted below (scripts/measure_real_data.py and
scripts/measure_real_daily.py on the files named there).

Usage: python scripts/realism_scorecard.py [--seeds 1,2,3] [--years 12] [--jobs 3]
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

import marketforge as mf
from marketforge.domain.markets import MarketType
from marketforge.validation import stylized_facts as sf
from marketforge.validation.reference import DAILY_REFERENCES

START = 2012
WINDOW_YEARS = 4
CRYPTO = ["BTCUSD", "ETHUSD", "DOGEUSD", "SOLUSD", "XRPUSD", "LINKUSD"]
FOREX = ["EURUSD", "USDJPY", "GBPUSD", "AUDUSD", "USDCAD", "USDCHF"]
BASKET = 20  # the first stocks of the catalog, as an equal-weight index

# Typical minute facts of real crypto: 25th, 50th and 75th percentile over 95
# two-week windows of BTC, ETH, SOL, XRP, DOGE, TRX and LINK (Binance spot,
# five months 2021-2024). "Spread of log kurtosis" is the standard deviation
# of log excess kurtosis across those coins within one window (10th, 50th,
# 90th percentile over windows); "top 0.1% share" is the share of a month's
# minute variance in its 0.1% largest minutes (BTC, ETH and DOGE, five months).
MINUTE_REAL = {
    "excess_kurtosis": (9.5, 35.0, 132.0),
    "hourly_kurtosis": (2.5, 5.1, 9.6),
    "vol_clustering": (0.147, 0.202, 0.245),
    "abs_acf_60": (0.082, 0.120, 0.154),
    "abs_acf_1440": (0.034, 0.044, 0.074),
    "range_efficiency": (1.64, 1.75, 1.92),
    "leverage": (-0.064, -0.023, 0.002),
    "return_autocorrelation": (-0.011, 0.011, 0.041),
    "volume_volatility": (0.441, 0.470, 0.508),
    "log_volume_acf1": (0.471, 0.591, 0.664),
    "zero_return_share": (0.013, 0.049, 0.162),
    "top_0.1%_share": (0.08, 0.19, 0.43),
    "spread_of_log_kurtosis": (0.42, 0.67, 1.00),
}


# Typical daily facts: the 25th, 50th and 75th percentile over the real
# four-year windows of reference.DAILY_REFERENCES (46 forex windows, 10 of US
# indices). Crypto has only four windows (BTC and ETH since 2017): its
# typical range is the reference's minimum to maximum.
DAILY_TYPICAL = {
    "forex": {
        "daily_kurtosis": (1.500, 2.641, 3.725),
        "daily_skew": (-0.410, -0.225, 0.090),
        "abs_acf_1d": (0.052, 0.086, 0.152),
        "abs_acf_5d": (0.060, 0.088, 0.133),
        "abs_acf_20d": (0.038, 0.065, 0.088),
        "daily_leverage": (-0.042, -0.015, 0.002),
        "vol_of_vol": (0.274, 0.319, 0.355),
    },
    "stocks": {
        "daily_kurtosis": (2.456, 4.164, 9.933),
        "daily_skew": (-0.768, -0.511, -0.200),
        "abs_acf_1d": (0.152, 0.193, 0.343),
        "abs_acf_5d": (0.179, 0.229, 0.360),
        "abs_acf_20d": (0.083, 0.114, 0.191),
        "daily_leverage": (-0.121, -0.111, -0.098),
        "vol_of_vol": (0.365, 0.428, 0.465),
    },
}


def _windows(returns: pd.Series, years: int = WINDOW_YEARS) -> list[np.ndarray]:
    group = (returns.index.year - returns.index.year[0]) // years
    return [g.to_numpy() for _, g in returns.groupby(group) if len(g) > 0.8 * 250 * years]


def _daily(seed: int, end: int) -> dict[str, list[dict[str, float]]]:
    """Daily facts over four-year windows: per coin, per pair, the stock basket and SPXUSD."""
    span = {"start": f"{START}-01-01", "end": f"{end}-01-01", "seed": seed, "timeframes": "D1"}
    out: dict[str, list[dict[str, float]]] = {"crypto": [], "forex": [], "stocks": [], "SPXUSD": []}
    crypto = mf.generate(CRYPTO[:2], **span)
    forex = mf.generate([*FOREX, "SPXUSD"], **span)
    stocks = mf.generate(list(mf.instruments("stocks").index[:BASKET]), **span)
    for market, data, symbols in (("crypto", crypto, CRYPTO[:2]), ("forex", forex, FOREX)):
        for symbol in symbols:
            r = np.log(data[symbol]["D1"]["close"]).diff().dropna()
            out[market] += [sf.daily_facts(w) for w in _windows(r)]
    basket = np.log(stocks.panel("close", "D1")).diff().dropna().mean(axis=1)
    spx = np.log(forex["SPXUSD"]["D1"]["close"]).diff().dropna()
    out["stocks"] += [sf.daily_facts(w) for w in _windows(basket)]
    out["SPXUSD"] += [sf.daily_facts(w) for w in _windows(spx)]
    return out


def _minute(seed: int) -> dict[str, list[float]]:
    """Minute facts of a month of six coins, and how much the coins differ."""
    data = mf.generate(CRYPTO, start="2024-02-01", end="2024-03-01", seed=seed)
    out: dict[str, list[float]] = {k: [] for k in MINUTE_REAL}
    kurtosis = []
    for symbol in CRYPTO:
        m1 = data[symbol]["m1"]
        o, c, v = (m1[k].to_numpy(float) for k in ("open", "close", "volume"))
        r = np.log(c / o)
        half = r.size // 2
        for w, vol in ((r[:half], v[:half]), (r[half:], v[half:])):
            facts = {
                "excess_kurtosis": sf.excess_kurtosis(w),
                "hourly_kurtosis": sf.aggregated_kurtosis(w, 60),
                "vol_clustering": sf.volatility_clustering_strength(w),
                "abs_acf_60": sf.abs_autocorrelation(w, 60),
                "abs_acf_1440": sf.abs_autocorrelation(w, 1440),
                "leverage": sf.leverage_correlation(w),
                "return_autocorrelation": sf.return_autocorrelation(w),
                "volume_volatility": sf.volume_volatility_link(w, vol),
                "log_volume_acf1": sf.abs_autocorrelation(np.log(vol), 1),
                "zero_return_share": float(np.mean(w == 0)),
            }
            for k, value in facts.items():
                out[k].append(value)
        h, low = m1["high"].to_numpy(float), m1["low"].to_numpy(float)
        out["range_efficiency"].append(sf.range_efficiency(o, h, low, c))
        top = np.sort(r**2)[::-1]
        out["top_0.1%_share"].append(float(top[: max(1, r.size // 1000)].sum() / top.sum()))
        kurtosis.append(np.log(max(sf.excess_kurtosis(r[:half]), 1e-3)))
    out["spread_of_log_kurtosis"].append(float(np.std(kurtosis)))
    return out


def _spells(frame: pd.DataFrame) -> pd.DataFrame:
    """Every regime spell of an H1 frame: its regime and log return (open to close)."""
    spell = (frame["regime"] != frame["regime"].shift()).cumsum()
    first = np.log(frame["open"]).groupby(spell).first()
    last = np.log(frame["close"]).groupby(spell).last()
    return pd.DataFrame(
        {"regime": frame["regime"].astype(str).groupby(spell).first(), "ret": last - first}
    )


def _structure(seed: int, end: int) -> dict[str, float]:
    """Regime labels, crashes, and the index CFDs against the stock market."""
    span = {"start": f"{START}-01-01", "end": f"{end}-01-01", "seed": seed}
    out: dict[str, float] = {}
    years = end - START
    for symbol in ("BTCUSD", "AAPL", "EURUSD"):
        frame = mf.generate(symbol, timeframes="H1", with_regime=True, **span)[symbol]["H1"]
        spells = _spells(frame)
        hourly = np.log(frame["close"]).diff().std()
        for regime, sign in (("trend_up", 1), ("trend_down", -1), ("crash", -1)):
            ret = spells.loc[spells.regime == regime, "ret"]
            out[f"{symbol} {regime}: share of spells in its direction"] = float(
                (np.sign(ret) == sign).mean()
            )
        crash = spells.loc[spells.regime == "crash", "ret"]
        out[f"{symbol} crash: spells a year"] = len(crash) / years
        out[f"{symbol} crash: mean return, in hourly sds"] = float(crash.mean() / hourly)
        out[f"{symbol} crash: share of time"] = float((frame["regime"] == "crash").mean())
    stocks = mf.generate(list(mf.instruments("stocks").index[:BASKET]), timeframes="m5", **{
        **span, "start": f"{end - 2}-01-01"})  # fmt: skip
    spx = mf.generate("SPXUSD", timeframes="m5", **{**span, "start": f"{end - 2}-01-01"})
    closes = np.log(stocks.panel("close", "m5"))
    session = closes.index.tz_convert("America/New_York").date
    last = closes.groupby(session).tail(1)  # each session's last candle
    basket = last.diff().mean(axis=1)
    index = np.log(spx["SPXUSD"]["m5"]["close"]).reindex(last.index).diff()
    joint = pd.DataFrame({"basket": basket, "index": index}).dropna()
    out["SPXUSD vs stock basket: daily correlation"] = float(joint.corr().iloc[0, 1])
    out["SPXUSD vs stock basket: beta"] = float(np.polyfit(joint["basket"], joint["index"], 1)[0])
    return out


STRUCTURE_TARGET = {
    "share of spells in its direction": (0.65, None),
    "crash: spells a year": (None, 3.0),
    "crash: mean return, in hourly sds": (None, -8.0),
    "crash: share of time": (0.005, 0.03),
    # The S&P 500 against an equal-weight basket of 20 large caps, most of
    # them tech: correlated 0.85-0.95, but the basket is about 1.4 times as
    # volatile, so the index's beta on it is about 0.9 / 1.4.
    "daily correlation": (0.85, None),
    "beta": (0.55, 0.85),
}


def _verdict(value: float, low: float | None, high: float | None) -> str:
    if not np.isfinite(value):
        return "n/a "
    ok = (low is None or value >= low) and (high is None or value <= high)
    return "ok  " if ok else "FAR "


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--seeds", default="1,2,3")
    ap.add_argument("--years", type=int, default=12)
    ap.add_argument("--jobs", type=int, default=3)
    args = ap.parse_args()
    seeds = [int(s) for s in args.seeds.split(",")]
    end = START + args.years
    with ProcessPoolExecutor(args.jobs) as pool:
        daily = list(pool.map(_daily, seeds, [end] * len(seeds)))
        minute = list(pool.map(_minute, seeds))
        structure = list(pool.map(_structure, seeds, [end] * len(seeds)))

    print(f"Daily facts: median over {WINDOW_YEARS}-year windows and seeds {args.seeds}")
    print("  (real: 25th / 50th / 75th percentile of real windows; crypto min / median / max)")
    print("  (stocks: an equal-weight basket of 20 stocks; SPXUSD alone; both against US indices)")
    for market in ("crypto", "forex", "stocks", "SPXUSD"):
        typical = "stocks" if market == "SPXUSD" else market
        ref = DAILY_REFERENCES[MarketType(typical)]
        rows = [w for d in daily for w in d[market]]
        print(f"  {market}: {len(rows)} windows")
        for key in rows[0]:
            value = float(np.nanmedian([w[key] for w in rows]))
            low, mid, high = DAILY_TYPICAL.get(typical, {}).get(key) or getattr(ref, key)
            print(
                f"    {_verdict(value, low, high)}{key:16s} {value:8.3f}"
                f"   real {low:7.3f} / {mid:7.3f} / {high:7.3f}"
            )
    print("\nMinute facts of six coins, February 2024: median over two-week windows")
    for key, (p25, p50, p75) in MINUTE_REAL.items():
        value = float(np.nanmedian([x for m in minute for x in m[key]]))
        print(
            f"    {_verdict(value, p25, p75)}{key:24s} {value:8.3f}"
            f"   real p25 {p25:7.3f} / median {p50:7.3f} / p75 {p75:7.3f}"
        )
    print("\nStructure: median over seeds")
    for key in structure[0]:
        value = float(np.median([s[key] for s in structure]))
        target = next(t for k, t in STRUCTURE_TARGET.items() if key.endswith(k))
        print(f"    {_verdict(value, *target)}{key:52s} {value:8.3f}   target {target}")


if __name__ == "__main__":
    main()
