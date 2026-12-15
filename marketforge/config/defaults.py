# MarketForge
# Copyright (c) 2026 REICHHART Damien
#
# Licensed under the Apache License, Version 2.0.
# See the LICENSE file in the project root for full license information.

"""
Per-market model parameters.

Calibrated so that generated m1 data passes the stylized-fact bands of
:mod:`marketforge.validation.report` across every instrument and seeds; run
``python scripts/benchmark_realism.py`` after changing anything here.
"""

from __future__ import annotations

from dataclasses import dataclass

from marketforge.config.model_params import (
    AnomalyConfig,
    DailyVolatilityParams,
    GARCHParams,
    RegimeParams,
    SpreadParams,
    VolumeParams,
)
from marketforge.domain.markets import MarketType
from marketforge.domain.regimes import RegimeType

# Trend of a spell of each regime, in units of its volatility (see RegimeParams):
# a spell of trend_down falls 0.55 of its own standard deviation on average, a
# crash 0.9, range and high_vol are flat, and trend_up's strength is solved per
# market so that centring (the catalog drift is the long-run drift) moves no
# regime: each label means what it says. A quarter of a standard deviation was
# too weak: a third of the trend_down spells and two in five crashes rose;
# 0.45 still let two in five trend_down spells rise (the shocks' heavy tails
# and the ramp in of each spell cost what a normal model promises).
# Trends must stay weak: at (1.0, -1.4, 0, -0.3, -1.5) they added 0.5-1 times
# the diffusion's variance at a day and 3-6 times at a year, so a coin with a
# 55% volatility moved 1.6 a year and drifted to zero (ADR 0018). Here a
# year's variance is 0.9-1.4 times 252 days' (US indices since 1990: 1.3;
# the Fed's majors: 0.9-1.0): the mild momentum of real markets.
TREND_STRENGTH = {
    MarketType.CRYPTO: (0.474, -0.55, 0.0, 0.0, -0.9),
    MarketType.FOREX: (0.626, -0.55, 0.0, 0.0, -0.9),
    MarketType.STOCKS: (0.425, -0.55, 0.0, 0.0, -0.9),
}


@dataclass(frozen=True)
class MarketDefaults:
    """
    Model parameters for one market.

    Attributes:
        market_type: Market these parameters apply to.
        garch_params: Volatility clustering and leverage.
        regime_params: Market-wide regime chain.
        anomaly_config: Anomaly magnitudes (which ones run is chosen per request).
        innovation_nu: Student-t degrees of freedom of shocks (None = Gaussian).
        volume_params: Volume dynamics shared by the market's instruments.
        spread_params: Quoted spread levels and dynamics (estimates).
        closure_variance_scale, closure_variance_exponent: Price variance
            accumulated over a closure of C minutes, in open-minute variances:
            scale * C ** exponent. Produces overnight and weekend gaps.
        intrabar_volatility_ratio: Fraction of the bar's volatility used for
            the high/low excursion around the open-to-close path.
        intrabar_body_share: Share of the squared body added to that excursion's
            variance, so large moves keep retracement wicks.
    """

    market_type: MarketType
    garch_params: GARCHParams
    regime_params: RegimeParams
    anomaly_config: AnomalyConfig
    innovation_nu: float
    volume_params: VolumeParams
    spread_params: SpreadParams
    closure_variance_scale: float = 0.0
    closure_variance_exponent: float = 0.5
    # Intrabar diffusion relative to the bar's volatility. Real minutes wander
    # less inside the bar than a Brownian path would (range/body ~1.5-1.7
    # instead of 2.0), so high/low are drawn with this fraction of sigma.
    intrabar_volatility_ratio: float = 1.0
    # Share of the squared body added to the bar's variance for its high and
    # low: a minute that moved far was turbulent and retraced, so its biggest
    # moves keep wicks (range ~1.3x the body) instead of bare bodies.
    intrabar_body_share: float = 0.4
    # Chance that a side of a minute has no wick (its high is the open or the
    # close): real minutes often end on their extreme, a Brownian bridge
    # almost never does. The bridge's draw is remapped so this share of it
    # lands on no excursion and the rest keeps the bridge's distribution.
    bare_side: float = 0.0
    # Volume is a count (forex tick volume): emit whole numbers, at least 1.
    integer_volume: bool = False
    # Coupling of the market's global direction to the global shock, calm and
    # stressed (ADR 0016): the share of its main factor the world drives.
    global_coupling: tuple[float, float] = (0.0, 0.0)
    # Microstructure noise of the quoted mid, in units of the minute's
    # volatility: quotes jitter around the efficient price, so minute returns
    # revert slightly (lag-1 autocorrelation about -k^2 / (1 + 2 k^2)) and
    # minute correlations are lower than daily ones (the Epps effect).
    microstructure_noise: float = 0.0
    # Trading activity of a minute, idiosyncratic: each instrument's minute
    # variance is multiplied by (1 - w) + w * E with E exponential of mean 1,
    # so the volatility is kept and a share w of it comes in bursts. Quiet
    # minutes barely move and busy ones move far (a Laplace mixture at w=1).
    minute_activity: float = 0.0
    # Jumps of one instrument's minute: (rate per minute, share of the
    # variance). A jump minute's variance is multiplied by share / rate times
    # an exponential draw, the others by 1 - share: rare minutes move ten or
    # twenty times as far, as real ones do, and the volatility is kept.
    minute_jumps: tuple[float, float] = (0.0, 0.0)
    # The market's daily volatility, shared by its instruments, which reacts
    # to the market's own days (DailyVolatilityParams). None: no such layer.
    daily_volatility: DailyVolatilityParams | None = None
    # Slow volatility of each factor of its own: its log volatility wanders
    # as a daily AR(1) with this stationary standard deviation and half-life
    # (days), so that names do not all have their calm and turbulent years
    # together. Its mean square is 1: the catalog's volatility is kept.
    slow_volatility: float = 0.15
    slow_volatility_days: float = 60.0

    def __post_init__(self) -> None:
        rate, share = self.minute_jumps
        if not 0.0 <= rate < 1.0 or share < 0.0 or (share > 0.0 and rate == 0.0):
            raise ValueError(
                f"minute_jumps must be (rate in [0, 1), share >= 0), got {self.minute_jumps}"
            )
        if not 0.0 <= self.bare_side < 1.0:
            raise ValueError(f"bare_side must be in [0, 1), got {self.bare_side}")
        if self.minute_activity < 0.0 or self.minute_activity + share >= 1.0:
            raise ValueError("minute_activity and the jump share must be >= 0 and sum below 1")


CRYPTO_DEFAULTS = MarketDefaults(
    market_type=MarketType.CRYPTO,
    garch_params=GARCHParams(alpha=0.03, beta=0.84, gamma=0.16),
    regime_params=RegimeParams(
        transition_matrix=(
            (0.85, 0.04, 0.07, 0.0395, 0.0005),
            (0.08, 0.74, 0.10, 0.079, 0.001),
            (0.16, 0.10, 0.65, 0.0895, 0.0005),
            (0.08, 0.10, 0.16, 0.658, 0.002),
            (0.06, 0.01, 0.02, 0.03, 0.88),
        ),
        trend_strength=TREND_STRENGTH[MarketType.CRYPTO],
        volatility_multipliers=(0.9, 0.9, 0.7, 1.8, 3.0),
        initial_regime=RegimeType.RANGE,
        # Calibrated on Binance BTC/ETH/SOL m1 (Feb 2024): trends last ~1.7
        # days and crashes ~13 h, reproducing |r| autocorrelation out to a day.
        minutes_per_step=480,
    ),
    # Coins move with stocks, more in sell-offs: BTC-S&P daily correlation
    # ~0.2-0.3 in calm years, ~0.4-0.5 in 2022.
    global_coupling=(0.45, 0.65),
    # Binance klines are trade prices, which bounce off the bid and ask, yet
    # their minute returns autocorrelate slightly positively (median 0.011):
    # the mids barely jitter.
    microstructure_noise=0.05,
    # Binance m1, Feb 2024 (six coins, two-week windows): minute excess
    # kurtosis 35 at the median, 0.19 of the variance in the 0.1% largest
    # minutes, coins' kurtosis spread over a factor two. A jump in one coin's
    # minute about once a day carries 8% of its variance, and 30% comes in
    # bursts of activity; volume follows both and clusters a little less.
    minute_activity=0.3,
    minute_jumps=(0.001, 0.08),
    anomaly_config=AnomalyConfig(
        spike_probability=0.001,
        spike_magnitude_range=(0.03, 0.15),
        flash_crash_probability=0.002,
        flash_crash_magnitude=0.20,
        flash_crash_recovery_candles=20,
    ),
    # The Student-t mixing variable is shared by every crypto instrument (tail
    # dependence), so a rare draw hits the whole market at once. With nu=5 that
    # produced 20-80 sigma minutes and sample kurtosis in the thousands on some
    # seeds; nu=6 keeps median m1 excess kurtosis ~10 without the blow-ups.
    innovation_nu=6.0,
    volume_params=VolumeParams(phi=0.42, lam=0.4, kappa=0.4),
    # Fitted to Binance USDT-futures best bid/ask, Feb 2024 (see
    # validation/reference.py): spreads sit on the tick, which is 0.02 bp of
    # the price for BTC and 1-2 bp for coins under a dollar, and barely move
    # with volatility (the most turbulent minutes are 0-35% wider) or with the
    # price (a tick is a fixed price increment).
    spread_params=SpreadParams(
        reference_bps=0.6,
        reference_volatility=1.0,
        volatility_exponent=0.0,
        price_exponent=-0.30,
        minimum_bps=0.015,
        fixed_scale=True,
        turbulence_exponent=0.1,
        liquidity_exponent=0.05,
        noise=0.05,
    ),
    # Binance m1, Feb 2024 (six coins): a quarter to a half of the minutes
    # have no upper wick (BTC 0.30, XRP 0.51), and the range is 1.75 times
    # what the close-to-close variance implies. A quarter of the sides are
    # bare, and the wicks that remain wander a little more.
    intrabar_volatility_ratio=0.78,
    bare_side=0.25,
    # Binance BTC and ETH daily since 2017: |r| autocorrelation 0.15 at a
    # day, 0.12 at a week, 0.06 at a month; leverage over days only -0.04;
    # a month's volatility varies by 0.39-0.48 in log, which takes the noise;
    # GARCH and the regimes already make big days cluster, so no response.
    daily_volatility=DailyVolatilityParams(
        half_life_days=30.0, response=0.0, leverage=0.025, noise=0.058
    ),
)


FOREX_DEFAULTS = MarketDefaults(
    market_type=MarketType.FOREX,
    # The index CFDs are the stock market: nearly all of their common move
    # is the world's; the commodity currencies and havens follow.
    global_coupling=(0.97, 0.99),
    microstructure_noise=0.25,
    garch_params=GARCHParams(alpha=0.03, beta=0.91, gamma=0.08),
    regime_params=RegimeParams(
        transition_matrix=(
            (0.88, 0.02, 0.08, 0.0198, 0.0002),
            (0.02, 0.88, 0.08, 0.0198, 0.0002),
            (0.08, 0.08, 0.78, 0.0598, 0.0002),
            (0.06, 0.06, 0.18, 0.698, 0.002),
            (0.05, 0.05, 0.03, 0.037, 0.833),
        ),
        trend_strength=TREND_STRENGTH[MarketType.FOREX],
        # Close together: a market's calm and turbulent months are the daily
        # volatility's (below), which lasts. Levels as far apart as 0.5 and
        # 1.8 changed every few days, and made daily tails twice as heavy as
        # the majors' (excess kurtosis 5.7 against 1.5-3.7).
        volatility_multipliers=(0.95, 0.95, 0.85, 1.25, 2.0),
        initial_regime=RegimeType.RANGE,
        # Provisional (no real FX m1 reference yet): trends last ~2.8 days.
        minutes_per_step=480,
    ),
    anomaly_config=AnomalyConfig(
        spike_probability=0.0003,
        spike_magnitude_range=(0.01, 0.05),
        flash_crash_probability=0.0002,
        flash_crash_magnitude=0.08,
        flash_crash_recovery_candles=60,
    ),
    innovation_nu=10.0,
    volume_params=VolumeParams(phi=0.45, lam=0.25, kappa=0.4),
    # Estimate: ~0.6 pip on EURUSD, several bp on exotics, metals and CFDs;
    # five times wider when the week opens, back to normal within the hour.
    spread_params=SpreadParams(
        reference_bps=0.55,
        reference_volatility=0.065,
        volatility_exponent=2.5,
        minimum_bps=0.2,
        reopen_widening=4.0,
        reopen_minutes=15.0,
    ),
    intrabar_volatility_ratio=0.7,  # provisional
    integer_volume=True,  # tick volume
    # The Fed's noon rates of six majors since 1990: calm and turbulent
    # months that last (|r| autocorrelation 0.09 at a day, a week and still
    # 0.065 at a month; the volatility of monthly volatility 0.27-0.36), but
    # nearly no leverage over days (-0.04 to 0.00), and thin daily tails.
    daily_volatility=DailyVolatilityParams(
        half_life_days=90.0, response=0.01, leverage=0.0, noise=0.04
    ),
    # Weekend (2880 min) gap ~ sqrt(80) ~ 9 open-minute stds: ~10 pips std
    # on EURUSD, with Student-t tails for the occasional 50-pip gap.
    closure_variance_scale=1.5,
    closure_variance_exponent=0.5,
)


STOCKS_DEFAULTS = MarketDefaults(
    market_type=MarketType.STOCKS,
    # US large caps' market factor is most of what the world calls risk.
    global_coupling=(0.95, 0.98),
    microstructure_noise=0.25,
    # v2 used alpha=0.04, gamma=0.16: on minute data a run of negative
    # Student-t shocks compounded variance to ~260x its mean (37-sigma
    # minutes, excess kurtosis in the hundreds). gamma=0.08 keeps a clearly
    # negative leverage correlation without the blow-ups.
    garch_params=GARCHParams(alpha=0.05, beta=0.88, gamma=0.08),
    regime_params=RegimeParams(
        transition_matrix=(
            (0.89, 0.02, 0.06, 0.0297, 0.0003),
            (0.07, 0.78, 0.08, 0.0685, 0.0015),
            (0.14, 0.08, 0.70, 0.0797, 0.0003),
            (0.07, 0.10, 0.15, 0.675, 0.005),
            (0.08, 0.01, 0.02, 0.044, 0.846),
        ),
        trend_strength=TREND_STRENGTH[MarketType.STOCKS],
        # A crash is the most volatile regime, as in every market (3.x had it
        # calmer than high_volatility, 1.5 against 1.8).
        # Close together, as in forex: the stock market's turbulent months are
        # its daily volatility's, which falls raise (below). With 0.6 to 1.8
        # every few days, the volatility of monthly volatility was 0.50 and
        # most of it unrelated to what the market had done.
        volatility_multipliers=(0.95, 0.95, 0.85, 1.25, 2.2),
        initial_regime=RegimeType.RANGE,
        # Provisional (no real equity m1 reference yet): trends last ~4
        # sessions, crashes ~1 session.
        minutes_per_step=240,
    ),
    anomaly_config=AnomalyConfig(
        spike_probability=0.0004,
        spike_magnitude_range=(0.02, 0.08),
        flash_crash_probability=0.0005,
        flash_crash_magnitude=0.10,
        flash_crash_recovery_candles=45,
    ),
    innovation_nu=10.0,
    volume_params=VolumeParams(phi=0.45, lam=0.3, kappa=0.4),
    # Estimate: large caps quote one cent wide most of the day, and several
    # cents for the first minutes after the open.
    spread_params=SpreadParams(
        reference_bps=0.5,
        reference_volatility=0.25,
        volatility_exponent=1.0,
        minimum_bps=0.2,
        tick=0.01,
        reopen_widening=3.0,
        reopen_minutes=5.0,
    ),
    intrabar_volatility_ratio=0.7,  # provisional
    integer_volume=True,  # whole shares
    # US indices since 1990: |r| autocorrelation 0.19 at a day, 0.23 at a
    # week and 0.11 at a month, and falls raise volatility for days (leverage
    # -0.10 to -0.12 over five days): what makes 2008 and 2020 last months.
    # Falls alone drive it: a symmetric response made the day after any big
    # move too turbulent (|r| autocorrelation 0.3 at a day) for what it added.
    daily_volatility=DailyVolatilityParams(
        half_life_days=60.0, response=0.0, leverage=0.08, noise=0.02
    ),
    # Overnight (1050 min) variance ~ 0.3 of a 390-minute session; a weekend
    # adds ~40% more, in line with empirical overnight/weekend ratios.
    closure_variance_scale=20.0,
    closure_variance_exponent=0.25,
)


_MARKET_DEFAULTS: dict[MarketType, MarketDefaults] = {
    MarketType.CRYPTO: CRYPTO_DEFAULTS,
    MarketType.FOREX: FOREX_DEFAULTS,
    MarketType.STOCKS: STOCKS_DEFAULTS,
}


def get_market_defaults(market_type: MarketType) -> MarketDefaults:
    """Model parameters for a market."""
    return _MARKET_DEFAULTS[MarketType(market_type)]
