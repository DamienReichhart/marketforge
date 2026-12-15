# MarketForge
# Copyright (c) 2026 REICHHART Damien
#
# Licensed under the Apache License, Version 2.0.
# See the LICENSE file in the project root for full license information.

"""
Reference statistics measured on real m1 data, and the validation bands
derived from them (docs/adr/0006).

Each entry is the 5th to 95th percentile over instruments and non-overlapping
14-day windows, measured by ``scripts/measure_real_data.py``: over many coins
and months the extremes of single windows are flash crashes and tick-bound
coins, which a band anchored to them could not tell apart from noise.
Only these derived numbers are stored; the raw data is not redistributed.

Markets without a measured reference use explicitly *provisional* bands.
Replace them by measuring real data for that market and adding it here.
"""

from __future__ import annotations

from dataclasses import dataclass, replace

from marketforge.domain.markets import MarketType


@dataclass(frozen=True)
class Reference:
    """Measured 5th to 95th percentile of each statistic for one market."""

    source: str
    excess_kurtosis: tuple[float, float]
    vol_clustering: tuple[float, float]
    leverage: tuple[float, float]
    range_efficiency: tuple[float, float]
    abs_acf_60: tuple[float, float]
    # Quoted spread, where best bid/ask data has been measured.
    spread_source: str = ""
    spread_bps: tuple[float, float] | None = None
    spread_widening: tuple[float, float] | None = None
    # Measured since 5.0 (scripts/measure_real_data.py, same files).
    return_autocorrelation: tuple[float, float] | None = None
    hourly_kurtosis: tuple[float, float] | None = None
    volume_volatility: tuple[float, float] | None = None


REFERENCES: dict[MarketType, Reference] = {
    MarketType.CRYPTO: Reference(
        source=(
            "Binance spot 1m klines BTCUSDT, ETHUSDT, SOLUSDT, XRPUSDT, DOGEUSDT, TRXUSDT, "
            "LINKUSDT in 2021-05, 2022-11, 2023-08, 2024-02 and 2024-09 (data.binance.vision): "
            "95 two-week windows, 5th to 95th percentile (TRXUSDT 2024-09 left out: its price "
            "sat on the tick, half its minutes did not move)"
        ),
        # The median window has a kurtosis of 35; a fortnight of XRP reaches 1810.
        excess_kurtosis=(2.02, 625.4),
        vol_clustering=(0.079, 0.347),
        leverage=(-0.170, 0.070),
        range_efficiency=(1.493, 2.026),
        abs_acf_60=(0.031, 0.238),
        spread_source=(
            "Binance USDT-futures best bid/ask (bookTicker), mean spread per minute: "
            "XRPUSDT, DOGEUSDT, TRXUSDT, LINKUSDT 2024-02-01..2024-02-28 (two 14-day windows "
            "each); BTCUSDT, ETHUSDT, SOLUSDT 2024-02-01 only (one day each)"
        ),
        spread_bps=(0.024, 1.946),
        spread_widening=(1.004, 1.347),
        # Spot klines are trade prices, which bounce off the bid and ask
        # (ETHUSDT -0.118 for a fortnight); MarketForge's are quoted mids.
        return_autocorrelation=(-0.050, 0.102),
        hourly_kurtosis=(0.035, 51.25),
        volume_volatility=(0.375, 0.555),
    ),
}


@dataclass(frozen=True)
class Bands:
    """Validation bands for one market; None = unbounded on that side."""

    excess_kurtosis: tuple[float | None, float | None]
    vol_clustering_min: float
    leverage_max: float
    range_efficiency: tuple[float, float]
    long_memory_min: float
    anchored: bool
    # Spread bands. Without measured quotes they are provisional and only rule
    # out the absurd (docs/adr/0008): a median outside 0.05-40 basis points, or
    # spreads that clearly narrow in the most turbulent minutes. A holiday's
    # thin hours are quiet and wide, which pulls the ratio a little below 1.
    spread_bps: tuple[float, float] = (0.05, 40.0)
    spread_widening: tuple[float, float | None] = (0.85, None)
    spread_anchored: bool = False
    # Since 5.0. Provisional unless measured: minute returns barely
    # autocorrelate, hourly returns keep heavier tails than a normal's (but
    # lighter than minutes'), big moves trade more, gaps hold a share of the
    # variance where markets close, and regime spells last a typical length.
    return_autocorrelation: tuple[float, float] = (-0.25, 0.1)
    hourly_kurtosis: tuple[float, float] = (0.0, 200.0)
    volume_volatility_min: float = 0.1
    gap_variance_share: tuple[float, float] = (0.03, 0.6)
    spell_variation: tuple[float, float] = (0.3, 0.95)
    extra_anchored: bool = False


def _from_reference(ref: Reference) -> Bands:
    """
    Bands with a margin around the real range: generated data must be at least
    half as fat-tailed and clustered as the 5th-percentile real window, at most
    1.5x as fat-tailed as the 95th, and within 0.25 of the measured range
    efficiency. Where quotes were measured, the median spread must be
    within a factor two of the measured range, and spreads must widen in
    turbulence no less than 0.1 below and no more than 0.25 above it.
    """
    bands = Bands(
        excess_kurtosis=(0.5 * ref.excess_kurtosis[0], 1.5 * ref.excess_kurtosis[1]),
        vol_clustering_min=0.5 * ref.vol_clustering[0],
        leverage_max=max(0.02, ref.leverage[1]),
        range_efficiency=(ref.range_efficiency[0] - 0.25, ref.range_efficiency[1] + 0.25),
        long_memory_min=0.5 * ref.abs_acf_60[0],
        anchored=True,
    )
    if ref.return_autocorrelation and ref.hourly_kurtosis and ref.volume_volatility:
        bands = replace(
            bands,
            return_autocorrelation=(
                ref.return_autocorrelation[0] - 0.05,
                ref.return_autocorrelation[1] + 0.03,
            ),
            hourly_kurtosis=(0.5 * ref.hourly_kurtosis[0], 1.5 * ref.hourly_kurtosis[1]),
            volume_volatility_min=0.5 * ref.volume_volatility[0],
            extra_anchored=True,
        )
    if ref.spread_bps is None or ref.spread_widening is None:
        return bands
    return replace(
        bands,
        spread_bps=(0.5 * ref.spread_bps[0], 2.0 * ref.spread_bps[1]),
        spread_widening=(ref.spread_widening[0] - 0.1, ref.spread_widening[1] + 0.25),
        spread_anchored=True,
    )


# Provisional bands for markets without a measured reference. They encode
# qualitative facts (fat tails, clustering, no strong positive leverage) with
# generous margins; FX gets a looser leverage ceiling because crosses have no
# natural "down" (EURAUD rises when AUD sells off).
_PROVISIONAL: dict[MarketType, Bands] = {
    # Forex closes only at the weekend: its gaps hold a sliver of the variance.
    # Its spreads are tightest in its busiest hours (London and New York), which
    # are most of the turbulent tenth of a calm fortnight's minutes: the ratio
    # may sit a little below 1 without anything being wrong.
    MarketType.FOREX: Bands(
        (1.0, 200.0),
        0.02,
        0.08,
        (1.2, 2.5),
        0.01,
        anchored=False,
        spread_widening=(0.7, None),
        gap_variance_share=(0.0, 0.1),
    ),
    MarketType.STOCKS: Bands((1.5, 200.0), 0.02, 0.02, (1.2, 2.5), 0.01, anchored=False),
}


def bands_for(market: MarketType) -> Bands:
    """Validation bands for a market: anchored to real data when available."""
    ref = REFERENCES.get(MarketType(market))
    return _from_reference(ref) if ref is not None else _PROVISIONAL[MarketType(market)]


@dataclass(frozen=True)
class DailyReference:
    """
    Daily-horizon facts measured on real daily closes: [min, median, max] of
    each statistic over non-overlapping four-year windows, produced by
    ``scripts/measure_real_daily.py`` (see :func:`marketforge.validation.
    stylized_facts.daily_facts`).
    """

    source: str
    daily_kurtosis: tuple[float, float, float]
    daily_skew: tuple[float, float, float]
    abs_acf_1d: tuple[float, float, float]
    abs_acf_5d: tuple[float, float, float]
    abs_acf_20d: tuple[float, float, float]
    daily_leverage: tuple[float, float, float]
    vol_of_vol: tuple[float, float, float]
    # Measured on indices, not on single names: a stock's own daily facts
    # (earnings jumps, less clustering) are checked against them provisionally.
    single_names_provisional: bool = False


DAILY_REFERENCES: dict[MarketType, DailyReference] = {
    MarketType.CRYPTO: DailyReference(
        source="Binance spot daily klines BTCUSDT, ETHUSDT, 2017-08..2024-12 (two windows each)",
        daily_kurtosis=(3.46, 10.18, 17.52),
        daily_skew=(-1.39, -0.79, -0.12),
        abs_acf_1d=(0.13, 0.155, 0.19),
        abs_acf_5d=(0.06, 0.12, 0.18),
        abs_acf_20d=(0.02, 0.06, 0.09),
        daily_leverage=(-0.05, -0.04, -0.03),
        vol_of_vol=(0.39, 0.425, 0.48),
    ),
    MarketType.FOREX: DailyReference(
        source=(
            "FRED H.10 noon rates DEXUSEU (1999-2024), DEXJPUS, DEXUSUK, DEXSZUS, DEXUSAL, "
            "DEXCAUS (1990-2024): 46 windows"
        ),
        # The extremes are the 2015 Swiss franc unpegging and the 1992 and
        # 2016 sterling crashes; a typical window has a kurtosis of 2 to 3.
        daily_kurtosis=(0.24, 2.5, 120.4),
        daily_skew=(-6.67, -0.12, 1.87),
        abs_acf_1d=(-0.04, 0.09, 0.30),
        abs_acf_5d=(-0.02, 0.09, 0.29),
        abs_acf_20d=(-0.01, 0.06, 0.28),
        daily_leverage=(-0.12, -0.03, 0.07),
        vol_of_vol=(0.20, 0.32, 0.53),
    ),
    MarketType.STOCKS: DailyReference(
        source=(
            "FRED NASDAQCOM 1990-2024 (8 windows), SP500 and DJIA 2016-2024 (one each): "
            "US indices, not single names"
        ),
        daily_kurtosis=(0.95, 3.6, 19.34),
        daily_skew=(-0.96, -0.5, 0.19),
        abs_acf_1d=(0.14, 0.19, 0.45),
        abs_acf_5d=(0.11, 0.23, 0.40),
        abs_acf_20d=(-0.02, 0.10, 0.27),
        daily_leverage=(-0.13, -0.10, -0.05),
        vol_of_vol=(0.31, 0.42, 0.50),
        single_names_provisional=True,
    ),
}


@dataclass(frozen=True)
class DailyBands:
    """Daily validation bands for one market: (low, high) per statistic, None = open."""

    daily_kurtosis: tuple[float, float]
    daily_skew: tuple[float, float]
    abs_acf_1d_min: float
    abs_acf_5d_min: float
    abs_acf_20d_min: float
    daily_leverage_max: float
    vol_of_vol: tuple[float, float]
    provisional: bool


def daily_bands_for(market: MarketType) -> DailyBands:
    """
    Daily bands around the real range, with the margins of the minute bands
    (:func:`_from_reference`): kurtosis from half the least to 1.5 times the
    most fat-tailed window, skew 0.3 either side, volatility memory at least
    half the least persistent window's, leverage no more positive than the
    most positive window's (and never above 0.05), and the volatility of
    monthly volatility within 0.1 below and 0.15 above the real range. The
    sampling noise of a window comes on top (see :mod:`.report`).
    """
    ref = DAILY_REFERENCES[MarketType(market)]
    return DailyBands(
        daily_kurtosis=(0.5 * ref.daily_kurtosis[0], 1.5 * ref.daily_kurtosis[2]),
        daily_skew=(ref.daily_skew[0] - 0.3, ref.daily_skew[2] + 0.3),
        abs_acf_1d_min=0.5 * ref.abs_acf_1d[0],
        abs_acf_5d_min=0.5 * ref.abs_acf_5d[0],
        abs_acf_20d_min=0.5 * ref.abs_acf_20d[0],
        daily_leverage_max=min(0.05, ref.daily_leverage[2]),
        vol_of_vol=(ref.vol_of_vol[0] - 0.1, ref.vol_of_vol[2] + 0.15),
        provisional=ref.single_names_provisional,
    )
