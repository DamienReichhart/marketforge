# MarketForge
# Copyright (c) 2026 REICHHART Damien
#
# Licensed under the Apache License, Version 2.0.
# See the LICENSE file in the project root for full license information.

"""
Measure daily-horizon stylized facts on real daily closes, as reference for
the daily validation bands and the realism scorecard.

The statistics are those of marketforge.validation.stylized_facts.daily_facts
(close-to-close daily log returns), computed on non-overlapping windows of
``--window-years`` years: the median, minimum and maximum over windows are
printed as JSON. Only these derived numbers are kept in the repository
(marketforge/validation/reference.py); the raw data is not redistributed.

Inputs (one series per invocation, files concatenated in time order):
- FRED graph CSVs (https://fred.stlouisfed.org/graph/fredgraph.csv?id=SP500):
  a date column and a value column, "." for missing days
- Binance daily kline archives (spot/monthly/klines/BTCUSDT/1d/): no header,
  the close in the fifth column

Usage:
    python scripts/measure_real_daily.py --name NASDAQCOM data/NASDAQCOM.csv
    python scripts/measure_real_daily.py --name BTCUSDT data/BTCUSDT-1d-*.zip
"""

from __future__ import annotations

import argparse
import json
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

from marketforge.validation import stylized_facts as sf


def load(path: Path) -> pd.Series:
    """Daily closes of one file, indexed by date."""
    if path.suffix == ".zip":
        with zipfile.ZipFile(path) as z, z.open(z.namelist()[0]) as fh:
            df = pd.read_csv(fh, header=None)
        df = df[pd.to_numeric(df[0], errors="coerce").notna()]
        ms = df[0].astype("int64")
        ms = np.where(ms > 1e14, ms // 1000, ms)  # Binance switched to microseconds in 2025
        return pd.Series(df[4].astype(float).to_numpy(), index=pd.to_datetime(ms, unit="ms"))
    df = pd.read_csv(path, na_values=".").dropna()
    return pd.Series(df.iloc[:, 1].astype(float).to_numpy(), index=pd.to_datetime(df.iloc[:, 0]))


def main() -> None:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("files", nargs="+", type=Path)
    ap.add_argument("--name", required=True)
    ap.add_argument("--window-years", type=int, default=4)
    ap.add_argument(
        "--windows-out",
        type=Path,
        help="also append every window's statistics here (JSON lines), to pool series",
    )
    args = ap.parse_args()

    close = pd.concat([load(p) for p in sorted(args.files)]).sort_index()
    close = close[~close.index.duplicated()]
    close = close[close > 0]
    returns = np.log(close).diff().dropna()
    window = (returns.index.year - returns.index.year[0]) // args.window_years
    stats = [
        sf.daily_facts(group.to_numpy())
        for _, group in returns.groupby(window)
        if len(group) > 0.8 * 250 * args.window_years
    ]
    if args.windows_out:
        with args.windows_out.open("a", encoding="utf-8") as fh:
            for s in stats:
                fh.write(json.dumps({"name": args.name, **s}) + "\n")
    keys = sorted({k for s in stats for k in s})
    print(
        json.dumps(
            {
                "name": args.name,
                "first": str(returns.index[0].date()),
                "last": str(returns.index[-1].date()),
                "days": len(returns),
                "windows": len(stats),
                "window_years": args.window_years,
                "metrics": {
                    k: {
                        "median": float(np.median([s[k] for s in stats])),
                        "min": float(np.min([s[k] for s in stats])),
                        "max": float(np.max([s[k] for s in stats])),
                        "p25": float(np.percentile([s[k] for s in stats], 25)),
                        "p75": float(np.percentile([s[k] for s in stats], 75)),
                    }
                    for k in keys
                },
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
