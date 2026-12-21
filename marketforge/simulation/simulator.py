# MarketForge
# Copyright (c) 2026 REICHHART Damien
#
# Licensed under the Apache License, Version 2.0.
# See the LICENSE file in the project root for full license information.

"""
Whole-market, day-by-day simulator.

A :class:`MarketSimulator` simulates one market jointly, walking time one UTC
day at a time and carrying its state (prices, GARCH variance, regime, volume
memory) from day to day (see docs/adr/0001). Random draws always cover the
whole market; the computation after them covers only the requested
instruments and their factors, which is bit-identical (see docs/adr/0007).

Per open minute t and simulated factor f:

    z_t        correlated, unit-variance Student-t shocks (shared mixing => tail dependence)
    h_t        GJR-GARCH(1,1) variance multiplier (unconditional mean 1)
    g_t, d_t   market-wide regime volatility multiplier / trend strength (docs/adr/0013)
    s_t        intraday seasonality (mean square 1 over a year)
    lambda_f   sigma_f * the factor's loading on the market's main factor
    sigma_t  = sigma_f * sqrt(h_t) * g_t * s_t
    r_t      = mu_f + lambda_f * d_t + sigma_t * z_t      (open -> close log return)

After a closure of C minutes the next open gaps from the last close by a
shock with variance sigma_f^2 * h * g^2 * k * C^p (k, p per market).

Instruments are signed sums of factors (identity except for forex crosses);
intrabar high/low are exact Brownian-bridge extremes; volume is a log-AR(1)
driven by the standardised move, the volatility level and seasonality.

Every random number used for a UTC day comes from a generator seeded by
(seed, market, day) with fixed shapes indexed by minute-of-day, so output is
independent of which instruments are written and of the end of the range.
"""

from __future__ import annotations

import functools
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, NamedTuple

import numpy as np

from marketforge.calendars.trading_calendar import TradingCalendar, get_calendar
from marketforge.config.defaults import get_market_defaults
from marketforge.config.model_params import DailyVolatilityParams
from marketforge.domain.bars import Bars
from marketforge.domain.markets import MarketType
from marketforge.domain.time import MINUTES_PER_DAY, SECONDS_PER_DAY
from marketforge.simulation import daily_volatility
from marketforge.simulation.annualisation import closure_variance, effective_minutes_per_year
from marketforge.simulation.anomalies import inject_anomalies
from marketforge.simulation.chain import ChainState, RegimeChain
from marketforge.simulation.daily_volatility import STRESS_LOADING
from marketforge.simulation.earnings import (
    BOOST_HORIZON,
    EARNINGS_MOVE_DAYS,
    EARNINGS_NU,
    diffusion_scale,
    reports_between,
    volatility_boost,
)
from marketforge.simulation.innovations import correlated_shocks, stressed_shocks
from marketforge.simulation.kernels import (
    bar_arguments,
    factor_paths,
    finish_bars,
    gjr_garch,
    pull_to_pegs,
)
from marketforge.simulation.macro import (
    STRESSED,
    closure_shock,
    global_mixing,
    global_shocks,
    global_stress_shocks,
    macro_state,
    macro_trends,
    stock_market_shocks,
    stock_market_stress_shocks,
)
from marketforge.simulation.pegs import market_pegs, peg_factors
from marketforge.simulation.projection import Projection, SessionShape
from marketforge.simulation.regimes import (
    dollar_portfolio,
    forex_risk_direction,
    main_factor_loadings,
    stock_market_shares,
)
from marketforge.simulation.seasonality import get_seasonality
from marketforge.simulation.spec import MarketSpec, tick_grid
from marketforge.simulation.spread import minutes_since_reopen, quoted_spread

# Stable per-market stream identifiers (part of the reproducibility contract).
_MARKET_STREAM = {MarketType.CRYPTO: 1, MarketType.FOREX: 2, MarketType.STOCKS: 3}
# Max session opens (gaps) a calendar can produce within one UTC day.
_MAX_GAPS_PER_DAY = 4
# Below 1, pulls weakly exposed series towards that loading too: in a crash
# even a loosely correlated coin moves with BTC.
STRESS_COMPRESSION = 0.3
# Open minutes in a typical day of each market (the regimes' macro clock).
_OPEN_MINUTES_PER_DAY = {MarketType.CRYPTO: 1440, MarketType.FOREX: 1440, MarketType.STOCKS: 390}
_MEAN_ABS_Z = float(np.sqrt(2.0 / np.pi))
_UNIT_UNIFORM = float(np.sqrt(12.0))  # scales U(-1/2, 1/2) to unit variance
_VAR_ABS_Z = 1.0 - 2.0 / np.pi
_Z_CLIP = 10.0
# An index CFD's correlation with the stock market's common move, by its
# share of it (the S&P 500's: 1).
_INDEX_TRACKING = 0.97
# Its share of a weekday's variance in NYSE hours (the S&P 500: about 0.7,
# the rest overnight), and the volatility multipliers that give it: the
# stocks' 390 minutes then hold 0.7 of the forex day's 1440, the other
# 1050 the rest.
_INDEX_SESSION_SHARE = 0.7
_INDEX_SESSION = float(np.sqrt(_INDEX_SESSION_SHARE * 1440 / 390))
_INDEX_NIGHT = float(np.sqrt((1.0 - _INDEX_SESSION_SHARE) * 1440 / 1050))


def _market_rng(seed: int, market: MarketType, day: int, stream: int) -> np.random.Generator:
    seq = np.random.SeedSequence([seed, _MARKET_STREAM[market], day, stream])
    return np.random.Generator(np.random.PCG64(seq))


class _StockDay(NamedTuple):
    """The stock market's day, minute by minute, as the forex market follows it."""

    trend: np.ndarray  # its regime's trend multiplier
    level: np.ndarray  # its regime's volatility multiplier
    open: np.ndarray  # NYSE open
    stress: np.ndarray  # its regime's stress share
    multiplier: float  # its daily volatility
    direction: np.ndarray  # its common move (unit variance)
    common: np.ndarray  # its stress shock


@dataclass
class _State:
    log_price: np.ndarray  # (Fa,) log close of each active factor
    garch_variance: np.ndarray  # (Fa,)
    garch_shock: np.ndarray  # (Fa,)
    regime: int
    drift_mult: float
    vol_mult: float
    volume_memory: np.ndarray  # (I,) one per selected instrument
    last_timestamp: int | None = None
    spell_left: float = 0.0  # open minutes left in the current regime spell
    noise: np.ndarray | None = None  # (Fa,) microstructure noise of the last close
    slow: np.ndarray | None = None  # (Fa,) log slow volatility of each active factor
    daily: float = 0.0  # the market's daily log volatility
    daily_signal: float | None = None  # the last simulated day's standardised move
    # The stock market's daily volatility, which index CFDs follow (forex).
    stock_daily: float = 0.0
    stock_daily_signal: float | None = None
    stock_last_timestamp: int | None = None  # its last open minute


class MarketSimulator:
    """
    Stateful, day-by-day simulator for one market.

    Every random number is drawn for the whole market with fixed shapes, so an
    instrument's candles never depend on which other instruments are requested.
    The work after the draws is done only for ``instruments`` (default: every
    instrument of the market) and the factors they are built from, and the
    columns of each :class:`Bars` follow the order of ``instruments``.
    """

    def __init__(
        self,
        spec: MarketSpec,
        seed: int,
        instruments: Sequence[str] | None = None,
        spread: bool = False,
    ) -> None:
        if seed < 0:
            raise ValueError(f"seed must be a non-negative integer, got {seed}")
        self.spec = spec
        self.seed = int(seed)
        d = spec.defaults
        self.calendar: TradingCalendar = get_calendar(spec.market)
        self.seasonality = get_seasonality(spec.market)

        structure = spec.structure
        symbols = structure.instruments
        selected = list(symbols) if instruments is None else list(instruments)
        unknown = [s for s in selected if s not in symbols]
        if unknown:
            raise ValueError(f"Not instruments of the {spec.market.value} market: {unknown}")
        if len(set(selected)) != len(selected):
            raise ValueError(f"Duplicate instruments requested: {selected}")
        if not selected:
            raise ValueError("At least one instrument is required")
        self.instruments: tuple[str, ...] = tuple(selected)
        inst = np.array([symbols.index(s) for s in selected], dtype=np.intp)

        self._n_factors = len(structure.factors)
        self._n_instruments = len(symbols)
        by_symbol = {a.symbol: a for a in spec.instruments}
        factors = [by_symbol[s] for s in structure.factors]

        minutes_per_year = effective_minutes_per_year(
            spec.market, d.closure_variance_scale, d.closure_variance_exponent
        )
        sigma = np.array([a.volatility for a in factors]) / np.sqrt(minutes_per_year)
        mu = np.array([a.drift for a in factors]) / minutes_per_year
        self._cholesky = np.linalg.cholesky(spec.factor_correlation)
        self._nu = float(d.innovation_nu) if d.innovation_nu else None

        g = d.garch_params
        self._garch = (1.0 - g.persistence, g.alpha, g.beta, g.gamma)

        rp = d.regime_params
        self._chain = RegimeChain(
            rp, _MARKET_STREAM[spec.market], _OPEN_MINUTES_PER_DAY[spec.market], self.seed
        )

        # ---- active subset: the selected instruments and their factors ----
        pegs = market_pegs(spec)
        self._projection = Projection.build(
            structure, inst, spec.factor_correlation, extra=lambda needed: peg_factors(pegs, needed)
        )
        fa = self._projection.factors
        self._factors = fa
        self._all_factors = fa.size == self._n_factors and bool(np.all(fa == np.arange(fa.size)))
        self._inst = inst
        self._all_instruments = inst.size == self._n_instruments and bool(
            np.all(inst == np.arange(inst.size))
        )
        self._sigma = sigma[fa]
        self._mu = mu[fa]
        # The pegs whose currency is simulated, in active-factor positions.
        position = {int(f): k for k, f in enumerate(fa)}
        live = [peg for peg in pegs if peg.held in position]
        self._pegs = (
            np.array([position[peg.held] for peg in live], dtype=np.int64),
            np.array([peg.vector[fa] for peg in live]).reshape(len(live), fa.size),
            np.array([peg.centre for peg in live]),
            np.array([peg.half_width for peg in live]),
            np.array([peg.pull for peg in live]),
        )
        # A trend moves the market's main factor: each series by its volatility
        # times its loading on that factor (ADR 0013).
        # In forex the main factor is the dollar: trend_up is the dollar falling.
        portfolio = dollar_portfolio(structure.factors) if spec.market == MarketType.FOREX else None
        loadings = main_factor_loadings(spec.factor_correlation, portfolio)
        trends = [(sigma * loadings)[fa]]
        # Index CFDs also follow the stock market's own regime: the forex
        # simulator runs the stock market's regime chain, which gives the same
        # path as the stock simulator's, and during NYSE hours each index
        # trends as the stock market's main factor does and is as volatile as
        # the stocks are (ADR 0016).
        self._stocks: RegimeChain | None = None
        self._stocks_state: ChainState | None = None
        # The stock market's common move is drawn from shared streams, so the
        # forex market can move its index CFDs with it (and replay its daily
        # volatility): see _stock_market.
        self._shares_stock_moves = spec.market == MarketType.STOCKS
        self._stock_daily: DailyVolatilityParams | None = None
        self._vol_of = np.zeros(fa.size, dtype=np.int64)  # every factor: the market's regime
        if spec.market == MarketType.FOREX:
            shares = stock_market_shares(structure.factors)[fa]
            if shares.any():
                stocks = get_market_defaults(MarketType.STOCKS)
                per_stock_minute = np.sqrt(
                    effective_minutes_per_year(
                        MarketType.STOCKS,
                        stocks.closure_variance_scale,
                        stocks.closure_variance_exponent,
                    )
                )
                annual = np.array([a.volatility for a in factors])[fa]
                trends.append(shares * annual / per_stock_minute)
                self._vol_of = (shares != 0).astype(np.int64)  # and the stock regime's volatility
                self._index_factors = np.flatnonzero(shares)
                self._stocks_stress = np.asarray(stocks.regime_params.stress, dtype=float)
                # Loaded on the stress shock as the stocks most exposed to it are.
                held = shares[self._index_factors]
                self._index_stress_loading = (
                    STRESS_LOADING * np.sign(held) * np.abs(held) ** STRESS_COMPRESSION
                )
                self._stocks = RegimeChain(
                    stocks.regime_params,
                    _MARKET_STREAM[MarketType.STOCKS],
                    _OPEN_MINUTES_PER_DAY[MarketType.STOCKS],
                    self.seed,
                )
                self._stocks_state = self._stocks.initial
                self._stocks_calendar = get_calendar(MarketType.STOCKS)
                self._stocks_defaults = stocks
                self._stocks_seasonality = get_seasonality(MarketType.STOCKS)
                self._stocks_mixing = global_mixing(
                    np.eye(1), np.ones(1), stocks.global_coupling
                )  # only its coupling is used: the direction is a unit shock
                self._index_tracking = _INDEX_TRACKING * np.clip(held, -1.0, 1.0)
                self._stock_daily = stocks.daily_volatility
                if self._stock_daily is not None:
                    self._stock_offset = daily_volatility.offset(self._stock_daily)
        self._trend = np.array(trends)  # (K, Fa): the market's trend, then the stock market's
        # Stress pulls shocks onto the same factor, with loadings stretched
        # towards 0.95 for every series: co-movement intensifies.
        self._stress = np.asarray(rp.stress, dtype=float)
        relative = loadings / np.max(np.abs(loadings))
        self._stress_loading = (
            STRESS_LOADING * np.sign(relative) * np.abs(relative) ** STRESS_COMPRESSION
        )[fa]
        # The world: the market's global direction tied to the global shock
        # (ADR 0016), its main factor for coins and stocks, risk for forex.
        direction = (
            forex_risk_direction(structure.factors) if spec.market == MarketType.FOREX else loadings
        )
        self._mixing = global_mixing(spec.factor_correlation, direction, d.global_coupling)
        self._noise = float(d.microstructure_noise)
        self._activity = float(d.minute_activity)
        self._bare_side = float(d.bare_side)
        self._jump_rate, self._jump_share = (float(x) for x in d.minute_jumps)
        self._slow_std = float(d.slow_volatility)
        self._daily = d.daily_volatility
        self._daily_offset = 0.0 if self._daily is None else daily_volatility.offset(self._daily)
        self._slow_phi = 0.5 ** (1.0 / float(d.slow_volatility_days))
        # The world's bull and bear markets move each factor along its share
        # of the global direction, by as much as the market is coupled to it.
        calm, bear = macro_trends(_OPEN_MINUTES_PER_DAY[spec.market])
        along = sigma * self._mixing.covariance * d.global_coupling[0]
        self._macro_mu = (along * calm)[fa], (along * bear)[fa]
        # Earnings events (stocks): the jump of each active factor's reports.
        self._reports = spec.market == MarketType.STOCKS
        daily = np.array([a.volatility for a in factors]) / np.sqrt(252.0)
        moves = np.array(
            [
                EARNINGS_MOVE_DAYS * v if a.earnings_move is None else a.earnings_move
                for a, v in zip(factors, daily, strict=True)
            ]
        )
        if self._reports:  # the reports' variance is part of the catalog's volatility
            self._sigma = self._sigma * np.array(
                [diffusion_scale(factors[f].volatility, float(moves[f])) for f in fa]
            )
        self._report_symbols = [structure.factors[i] for i in fa]
        self._report_days: dict[tuple[str, int], np.ndarray] = {}
        self._report_moves = moves[fa]
        # Unconditional per-minute sigma of each selected instrument.
        self._sigma_ref = self._projection.sigma(self._sigma[None, :])[0]

        vp = d.volume_params
        self._volume = (vp.phi, vp.lam, vp.kappa)
        # volume_volatility is the stationary std of the noise part of log-volume;
        # the AR(1) innovation that produces it is smaller by sqrt(1 - phi^2).
        noise = np.array([by_symbol[s].volume_volatility for s in symbols]) * np.sqrt(
            1.0 - vp.phi**2
        )
        var_u = vp.lam**2 * _VAR_ABS_Z + noise**2 + self.seasonality.log_variance
        self._volume_noise = noise[inst]
        self._volume_log_correction = (0.5 * var_u / (1.0 - vp.phi**2))[inst]
        self._base_volume = np.array([by_symbol[s].volume_base for s in symbols])[inst]

        # Typical spread of each selected instrument, as a fraction of its price:
        # its own catalog value, else the market's rule from its annual volatility
        # and its price.
        self._spread = spread
        sp = d.spread_params
        # The catalog's volatility, reports included (not the diffusion's).
        annual = self._projection.sigma(sigma[fa][None, :])[0] * np.sqrt(minutes_per_year)
        self._spread_scale = (
            np.array([by_symbol[s].start_price for s in selected]) if sp.fixed_scale else None
        )
        self._spread_base = 1e-4 * np.array(
            [
                by_symbol[s].spread_bps or sp.default_bps(float(v), by_symbol[s].start_price)
                for s, v in zip(selected, annual, strict=True)
            ]
        )

        # Prices are published on each instrument's tick.
        self.ticks = tick_grid(spec, selected)

        first = self._chain.initial
        self._state = _State(
            log_price=np.log([a.start_price for a in factors])[fa],
            garch_variance=np.ones(fa.size),
            garch_shock=np.zeros(fa.size),
            regime=first.regime,
            drift_mult=first.drift_mult,
            vol_mult=first.vol_mult,
            volume_memory=np.zeros(inst.size),
            spell_left=first.spell_left,
        )

    # ---------------------------------------------------------- checkpoint
    def snapshot(self) -> dict[str, Any]:
        """
        The simulator's state between two days, as plain JSON-serialisable values.

        A simulator of the same market, seed and instruments that is given this
        state with :meth:`restore` continues exactly as this one would (floats
        survive JSON unchanged).
        """
        st = self._state
        return {
            "log_price": st.log_price.tolist(),
            "garch_variance": st.garch_variance.tolist(),
            "garch_shock": st.garch_shock.tolist(),
            "regime": int(st.regime),
            "drift_mult": float(st.drift_mult),
            "vol_mult": float(st.vol_mult),
            "volume_memory": st.volume_memory.tolist(),
            "last_timestamp": st.last_timestamp,
            "spell_left": float(st.spell_left),
            "noise": None if st.noise is None else st.noise.tolist(),
            "slow": None if st.slow is None else st.slow.tolist(),
            "daily": float(st.daily),
            "daily_signal": st.daily_signal,
            "stock_daily": float(st.stock_daily),
            "stock_daily_signal": st.stock_daily_signal,
            "stock_last_timestamp": st.stock_last_timestamp,
            # The stock market's regime chain, which index CFDs follow (forex).
            "stock_regime": None if self._stocks_state is None else list(self._stocks_state),
        }

    def restore(self, snapshot: dict[str, Any]) -> None:
        """Continue from a state saved by :meth:`snapshot`."""
        st = self._state
        if self._stocks_state is not None:
            saved = snapshot.get("stock_regime")
            if saved is None:
                raise ValueError(
                    "checkpoint lacks the stock market's regime, which index CFDs follow"
                )
            self._stocks_state = ChainState(int(saved[0]), *map(float, saved[1:]))
        arrays = {
            name: np.asarray(snapshot[name], dtype=float)
            for name in ("log_price", "garch_variance", "garch_shock", "volume_memory")
        }
        for name, values in arrays.items():
            if values.shape != getattr(st, name).shape:
                raise ValueError(
                    f"checkpoint does not match the instruments of this simulator ({name})"
                )
        self._state = _State(
            regime=int(snapshot["regime"]),
            drift_mult=float(snapshot["drift_mult"]),
            vol_mult=float(snapshot["vol_mult"]),
            last_timestamp=snapshot["last_timestamp"],
            spell_left=float(snapshot["spell_left"]),
            noise=None
            if snapshot.get("noise") is None
            else np.asarray(snapshot["noise"], dtype=float),
            slow=None
            if snapshot.get("slow") is None
            else np.asarray(snapshot["slow"], dtype=float),
            daily=float(snapshot.get("daily", 0.0)),
            daily_signal=snapshot.get("daily_signal"),
            stock_daily=float(snapshot.get("stock_daily", 0.0)),
            stock_daily_signal=snapshot.get("stock_daily_signal"),
            stock_last_timestamp=snapshot.get("stock_last_timestamp"),
            **arrays,
        )

    # ------------------------------------------------------------- helpers
    def _correlated(
        self,
        z: np.ndarray,
        chi2: np.ndarray,
        world: np.ndarray,
        stressed: bool,
        market: np.ndarray | None = None,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Correlated shocks of the active factors, tied to the global shock ``world``,
        the market's shock along its global direction (unit variance), row by row,
        and the active factors' correlated shocks before that tie.

        With ``market``, the direction's part not the world's is that shared
        shock (the stock market's). Always computed market-wide, then the
        active factors are taken.
        """
        raw = correlated_shocks(z, chi2, self._cholesky, self._nu)
        calm_or_not = np.full(world.shape, stressed)
        full = self._mixing.apply(raw, world, calm_or_not, market)
        if market is None:
            direction = np.sum(full * self._mixing.weights, axis=1)  # no BLAS: any row count
        else:  # exactly what the forex market computes for its index CFDs
            direction = self._mixing.direction(world, calm_or_not, market)
        if self._all_factors:
            return full, direction, raw
        return (
            np.ascontiguousarray(full[:, self._factors]),
            direction,
            np.ascontiguousarray(raw[:, self._factors]),
        )

    def _select_factors(self, draws: np.ndarray, rows: np.ndarray) -> np.ndarray:
        """Rows ``rows`` and the active factors' columns of a market-wide draw."""
        if self._all_factors:
            return np.asarray(draws[rows])
        return np.asarray(draws[np.ix_(rows, self._factors)])

    def _select(self, draws: np.ndarray, rows: np.ndarray) -> np.ndarray:
        """Rows ``rows`` and the selected instruments' columns of a market-wide draw."""
        if self._all_instruments:
            return np.asarray(draws[rows])
        return np.asarray(draws[np.ix_(rows, self._inst)])

    def _log_excursion(self, u: np.ndarray) -> np.ndarray:
        """
        log(1 - u) for the Brownian-bridge extreme of a uniform ``u``.

        With ``bare_side`` q, ``1 - u`` above 1 - q maps to 1 (no excursion
        past the body: a bare side), and below it is stretched back onto
        (0, 1], so the wicks that remain keep the bridge's distribution.
        """
        q = self._bare_side
        v = 1.0 - u
        if q > 0.0:
            v = np.minimum(v / (1.0 - q), 1.0)
        return np.asarray(np.log(v))

    def _minute_variance(self, day: int, rows: np.ndarray) -> np.ndarray:
        """
        Each instrument's minute variance multiplier, of mean 1: activity and jumps.

        One float32 uniform u per factor and minute (a cheap draw, as for the
        quote jitter). Below the jump rate p, the minute jumps: its variance
        is multiplied by ``share / p`` times an exponential of mean 1 (from
        ``u / p``); otherwise ``activity`` of it comes in bursts, an
        exponential from ``(u - p) / (1 - p)``. The rest, ``1 - activity -
        share``, is the GARCH variance as it was. GARCH carries on from the
        shocks, not from these: a jump does not raise the next minute's
        volatility by itself.
        """
        p, share, w = self._jump_rate, self._jump_share, self._activity
        u = self._select_factors(
            self._day_rng(day, 8).random((MINUTES_PER_DAY, self._n_factors), np.float32), rows
        ).astype(np.float64)
        rest = 1.0 - w - share
        # Above p: -log(1 - (u - p) / (1 - p)) = -log(1 - u) + log(1 - p), one
        # logarithm for every minute; the few jumps are redone on their own.
        out: np.ndarray = np.log1p(-u)
        out *= -w / (1.0 - p)
        out += rest + w * np.log1p(-p) / (1.0 - p)
        if p > 0.0:
            jump = np.nonzero(u < p)
            out[jump] = rest - (share / p) * np.log1p(-u[jump] / p)
        return out

    def _day_rng(self, day: int, stream: int) -> np.random.Generator:
        return _market_rng(self.seed, self.spec.market, day, stream)

    def _earnings(
        self,
        day: int,
        ts: np.ndarray,
        gap_rows: np.ndarray,
        gap: np.ndarray,
        prev_close_day: int | None,
    ) -> tuple[np.ndarray, np.ndarray]:
        """The day's volatility and gaps with earnings events: a jump at the
        first open after a report, and raised volatility for a few days."""
        today = int(self.calendar.local_minutes(ts[:1])[0] // 1440)
        boost = np.ones(self._sigma.size)
        jumps = np.zeros(self._sigma.size)
        draws = None
        for f, (symbol, move) in enumerate(
            zip(self._report_symbols, self._report_moves, strict=True)
        ):
            if move <= 0.0:
                continue
            last = self._last_report(symbol, today)
            if last is None:
                continue
            recent = [last]
            opened = self._next_session(recent[-1])
            boost[f] = float(volatility_boost(np.array([today - opened]))[0])
            if prev_close_day is not None and gap_rows.size and prev_close_day <= recent[-1]:
                if draws is None:  # one t draw per market factor, fixed shape
                    t = self._day_rng(day, 3).standard_t(EARNINGS_NU, self._n_factors)
                    draws = t[self._factors] * np.sqrt((EARNINGS_NU - 2.0) / EARNINGS_NU)
                jumps[f] = move * draws[f]
        if jumps.any():
            gap = gap.copy()
            gap[0] += jumps  # the session's first open is its first gap
        return boost, gap

    def _daily_multiplier(self, day: int) -> float:
        """Advance the market's daily log volatility past the last simulated day; its multiplier."""
        st = self._state
        if self._daily is None:
            return 1.0
        if st.daily_signal is not None:
            eta = float(self._day_rng(day, 7).standard_normal())
            st.daily = daily_volatility.advance(self._daily, st.daily, st.daily_signal, eta)
            st.daily_signal = None
        return float(np.exp(st.daily - self._daily_offset))

    def _slow_volatility(self, day: int) -> np.ndarray:
        """Advance each factor's slow log volatility by a day; its multiplier, of mean square 1."""
        st = self._state
        if self._slow_std == 0.0:
            return np.ones(self._sigma.size)
        shock = self._day_rng(day, 5).standard_normal(self._n_factors)[self._factors]
        x = np.zeros(self._sigma.size) if st.slow is None else st.slow
        x = self._slow_phi * x + np.sqrt(1.0 - self._slow_phi**2) * self._slow_std * shock
        st.slow = x
        return np.asarray(np.exp(x - self._slow_std**2))

    def _stock_market(self, day: int, day_ts: np.ndarray, start: int, end: int) -> _StockDay | None:
        """The stock market's day, as the forex market sees it, or None when no
        active factor follows it.

        Its regime chain, run over the same minutes as the stock simulator's
        (its open minutes within the range), its common move and stress shock
        from the shared streams, and its daily volatility, replayed exactly:
        the signal of each session from those, the day's draw from the stock
        market's own stream.
        """
        if self._stocks is None or self._stocks_state is None:
            return None
        st = self._state
        open_ = self._stocks_calendar.open_mask(day_ts) & (day_ts >= start) & (day_ts < end)
        rows = np.nonzero(open_)[0]
        stressed = macro_state(self.seed, day) == STRESSED
        regimes, drift, vol, self._stocks_state = self._stocks.advance(
            day, rows, stressed, self._stocks_state
        )
        trend, level = np.zeros(MINUTES_PER_DAY), np.ones(MINUTES_PER_DAY)
        share = np.zeros(MINUTES_PER_DAY)
        trend[rows], level[rows], share[rows] = drift, vol, self._stocks_stress[regimes]
        calm_or_not = np.full(MINUTES_PER_DAY, stressed)
        mixing = self._stocks_mixing
        direction = mixing.direction(
            global_shocks(self.seed, day), calm_or_not, stock_market_shocks(self.seed, day)
        )
        common = mixing.direction(
            global_stress_shocks(self.seed, day),
            calm_or_not,
            stock_market_stress_shocks(self.seed, day),
        )
        multiplier = 1.0
        if self._stock_daily is not None:
            if rows.size and st.stock_daily_signal is not None:
                eta = float(_market_rng(self.seed, MarketType.STOCKS, day, 7).standard_normal())
                st.stock_daily = daily_volatility.advance(
                    self._stock_daily, st.stock_daily, st.stock_daily_signal, eta
                )
                st.stock_daily_signal = None
            multiplier = float(np.exp(st.stock_daily - self._stock_offset))
            if rows.size:
                st.stock_daily_signal = self._stock_signal(
                    day_ts[rows], vol, share[rows], direction[rows], common[rows], stressed
                )
        if rows.size:
            st.stock_last_timestamp = int(day_ts[rows[-1]])
        return _StockDay(trend, level, open_, share, multiplier, direction, common)

    def _index_level(
        self,
        ts: np.ndarray,
        season: np.ndarray,
        vol_m: np.ndarray,
        stock: _StockDay,
        rows: np.ndarray,
    ) -> np.ndarray:
        """The volatility of the index CFDs, relative to the forex seasonality ``season``.

        In NYSE hours the stock market's regime and intraday shape, and
        :data:`_INDEX_SESSION_SHARE` of a day's variance; out of them, flat,
        with the forex regime. A weekday's variance is what the forex
        seasonality gives it, so the catalog volatility holds.
        """
        nyse = stock.open[rows]
        level = _INDEX_NIGHT / season * vol_m
        if nyse.any():
            shape = self._stocks_seasonality.factor_and_volume_log(ts[nyse])[0]
            level[nyse] = _INDEX_SESSION * shape / season[nyse] * stock.level[rows[nyse]]
        return np.asarray(level)

    def _stock_signal(
        self,
        ts: np.ndarray,
        vol: np.ndarray,
        stress: np.ndarray,
        direction: np.ndarray,
        common: np.ndarray,
        stressed: bool,
    ) -> float:
        """The stock market's day signal, as the stock simulator computes it."""
        st = self._state
        weight = self._stocks_seasonality.factor_and_volume_log(ts)[0] * vol
        gap_weight, gap_direction = np.empty(0), np.empty(0)
        last = st.stock_last_timestamp
        closed = 0 if last is None else int((int(ts[0]) - last) // 60 - 1)
        if closed > 0 and last is not None:
            first, final = last // 60 + 1, int(ts[0]) // 60 - 1
            var_units = closure_variance(np.array([closed]), self._stocks_defaults)
            gap_weight = vol[:1] * np.sqrt(var_units)
            gap_direction = self._stocks_mixing.direction(
                np.array([closure_shock(self.seed, first, final)]),
                np.array([stressed]),
                np.array([closure_shock(self.seed, first, final, stocks=True)]),
            )
        return daily_volatility.day_signal(
            weight, direction, stress, common, gap_weight, gap_direction
        )

    def _last_report(self, symbol: str, today: int) -> int | None:
        """The latest report of ``symbol`` in the days before ``today`` whose effects last."""
        year = (today - 365) // 365
        key = (symbol, year)
        days = self._report_days.get(key)
        if days is None:  # three years of reports around this one, once
            first = (year * 365) - 400
            days = np.array(reports_between(symbol, first, first + 1600, self.calendar))
            self._report_days[key] = days
        k = int(np.searchsorted(days, today, side="left")) - 1
        if k < 0 or days[k] < today - BOOST_HORIZON - 4:
            return None
        return int(days[k])

    @functools.cache  # noqa: B019 - one simulator per market and run
    def _next_session(self, local_day: int) -> int:
        """The local day of the first session after ``local_day``."""
        nxt = local_day + 1
        while self.calendar.session_close_minute(np.array([nxt]))[0] == 0:
            nxt += 1
        return nxt

    # ---------------------------------------------------------------- core
    def simulate_day(self, day: int, start: int, end: int) -> Bars | None:
        """Simulate the open minutes of UTC day `day` that fall within [start, end)."""
        day_ts = day * SECONDS_PER_DAY + 60 * np.arange(MINUTES_PER_DAY, dtype=np.int64)
        session_mask = self.calendar.open_mask(day_ts)
        rows = np.nonzero(session_mask & (day_ts >= start) & (day_ts < end))[0]
        stock = self._stock_market(day, day_ts, start, end)  # even on a day this market is shut
        if rows.size == 0:
            return None
        # Matrix products go through BLAS, and some BLAS builds (Accelerate on
        # macOS 15) round a row differently depending on how many rows the
        # matrix has. So a day cut short by the range is computed in the shape
        # of the whole session (its rows at their own positions), exactly like
        # the full day, and extending a range never changes earlier candles.
        # Whole days are unaffected: there, rows *is* the session.
        session = SessionShape.of(np.nonzero(session_mask)[0], rows)
        ts = day_ts[rows]
        st = self._state
        n_f = self._n_factors
        n_i = self._n_instruments
        nu = self._nu if self._nu is not None else 5.0

        # Fixed-shape, market-wide draws in a fixed order (reproducibility contract).
        rng = self._day_rng(day, 0)
        z_all = rng.standard_normal((MINUTES_PER_DAY, n_f))
        chi_all = rng.chisquare(nu, MINUTES_PER_DAY)
        z_gap = rng.standard_normal((_MAX_GAPS_PER_DAY, n_f))
        chi_gap = rng.chisquare(nu, _MAX_GAPS_PER_DAY)
        u_high = rng.random((MINUTES_PER_DAY, n_i))
        u_low = rng.random((MINUTES_PER_DAY, n_i))
        e_volume = rng.standard_normal((MINUTES_PER_DAY, n_i))
        m_stress = rng.standard_normal(MINUTES_PER_DAY)

        stressed = macro_state(self.seed, day) == STRESSED
        world = global_shocks(self.seed, day)
        market_shock = None
        if self._shares_stock_moves:
            # The stock market's common move and stress shock are shared draws.
            market_shock = stock_market_shocks(self.seed, day)[session.rows]
            m_stress = stock_market_stress_shocks(self.seed, day)
        z_session, direction_session, raw_session = self._correlated(
            z_all[session.rows], chi_all[session.rows], world[session.rows], stressed, market_shock
        )
        z = session.rows_of(z_session)
        direction = session.rows_of(direction_session[:, None])[:, 0]

        regimes, drift_m, vol_m, after = self._chain.advance(
            day, rows, stressed, ChainState(st.regime, st.spell_left, st.drift_mult, st.vol_mult)
        )
        st.regime, st.spell_left, st.drift_mult, st.vol_mult = after
        season, volume_season = self.seasonality.factor_and_volume_log(ts)
        if stock is None:
            trend_m, level_m = drift_m[:, None], vol_m[:, None]
        else:
            trend_m = np.column_stack((drift_m, stock.trend[rows]))
            level_m = np.column_stack((vol_m, self._index_level(ts, season, vol_m, stock, rows)))
        stress = self._stress[regimes]
        common = np.zeros(rows.size)
        nyse_rows = None if stock is None else stock.open[rows]
        index_stress = (
            None if stock is None else np.where(stock.open[rows], stock.stress[rows], 0.0)
        )
        if stock is not None:
            # An index CFD moves with the stocks round the clock: their common
            # move, by its share of it, and a part of its own. Out of NYSE
            # hours it is what their next open's gap adds up (closure_shock).
            # Its own part is its correlated shock before the world's tie (the
            # stocks' move already holds the world's), so the fitted matrix
            # still ties it to the other indices and to currencies, and its
            # variance stays 1.
            idx = self._index_factors
            rho = self._index_tracking
            own = session.rows_of(raw_session)[:, idx]
            z[:, idx] = rho * stock.direction[rows, None] + np.sqrt(1.0 - rho * rho) * own
        if stress.any() or (index_stress is not None and index_stress.any()):
            # A day of calm regimes needs no stress shocks at all.
            scale = (
                np.sqrt((nu - 2.0) / nu) / np.sqrt(chi_all[rows] / nu)
                if self._nu is not None
                else np.ones(rows.size)
            )
            # The stress shock is the world's as much as the market's own: in
            # a sell-off, every market's common move is partly the same move.
            c = self._mixing.coupling[STRESSED if stressed else 0]
            shared = global_stress_shocks(self.seed, day)[rows]
            common = c * shared + np.sqrt(1.0 - c * c) * m_stress[rows]
            calm = z
            z = stressed_shocks(z, stress, scale, common, self._stress_loading)
            if stock is not None:  # index CFDs: the stock market's stress only
                z[:, self._index_factors] = calm[:, self._index_factors]
            if (
                stock is not None
                and nyse_rows is not None
                and index_stress is not None
                and index_stress.any()
            ):
                # During NYSE hours an index CFD is stressed when the stocks
                # are, onto their stress shock.
                nyse = np.nonzero(nyse_rows)[0]
                idx = self._index_factors
                z[np.ix_(nyse, idx)] = stressed_shocks(
                    calm[np.ix_(nyse, idx)],
                    index_stress[nyse],
                    scale[nyse],
                    stock.common[rows[nyse]],
                    self._index_stress_loading,
                )
        h, st.garch_variance, st.garch_shock = gjr_garch(
            z, *self._garch, st.garch_variance, st.garch_shock
        )
        if self._activity > 0.0 or self._jump_share > 0.0:
            h = h * self._minute_variance(day, rows)
        # The day's volatility: each factor's own slow volatility, times the
        # market's daily volatility, set by the days before this one.
        slow = self._slow_volatility(day)
        day_scale = slow * self._daily_multiplier(day)
        if stock is not None:  # index CFDs: the stock market's daily volatility
            idx = self._index_factors
            day_scale[idx] = slow[idx] * stock.multiplier

        # Gaps after closures: at most a few rows a day.
        # intp, not int64: it is what np.nonzero returns below, so both paths
        # hand factor_paths the same dtype. The explicit annotation keeps mypy
        # from pinning the narrower type inferred from this placeholder.
        gap_rows: np.ndarray = np.empty(0, dtype=np.intp)
        gap = np.empty((0, self._sigma.size))
        gap_weight = np.empty(0)
        gap_direction = np.empty(0)
        prev_close_day = (
            None
            if st.last_timestamp is None
            else int(self.calendar.local_minutes(np.array([st.last_timestamp]))[0] // 1440)
        )
        if st.last_timestamp is not None:
            prev = np.concatenate(([st.last_timestamp], ts[:-1]))
            closed = (ts - prev) // 60 - 1
            gap_rows = np.nonzero(closed > 0)[0]
            if gap_rows.size > _MAX_GAPS_PER_DAY:
                raise RuntimeError("calendar produced more session opens in a day than supported")
            if gap_rows.size:
                k = gap_rows.size
                # What the world did while the market was shut reaches its gap.
                closed_world = np.array(
                    [
                        closure_shock(self.seed, int(p // 60) + 1, int(t // 60) - 1)
                        for p, t in zip(prev[gap_rows], ts[gap_rows], strict=True)
                    ]
                )
                closed_market = None
                if self._shares_stock_moves:
                    closed_market = np.array(
                        [
                            closure_shock(self.seed, int(p // 60) + 1, int(t // 60) - 1, True)
                            for p, t in zip(prev[gap_rows], ts[gap_rows], strict=True)
                        ]
                    )
                zg, gap_direction, zg_raw = self._correlated(
                    z_gap[:k], chi_gap[:k], closed_world, stressed, closed_market
                )
                if stock is not None:
                    # An index CFD's gap is what the stocks did meanwhile.
                    moved = self._stocks_mixing.direction(
                        closed_world,
                        np.full(k, stressed),
                        np.array(
                            [
                                closure_shock(self.seed, int(p // 60) + 1, int(t // 60) - 1, True)
                                for p, t in zip(prev[gap_rows], ts[gap_rows], strict=True)
                            ]
                        ),
                    )
                    idx = self._index_factors
                    rho = self._index_tracking
                    zg[:, idx] = rho * moved[:, None] + np.sqrt(1.0 - rho * rho) * zg_raw[:, idx]
                var_units = closure_variance(closed[gap_rows], self.spec.defaults)
                level = np.sqrt(h[gap_rows]) * vol_m[gap_rows, None]
                gap = (
                    self._sigma * day_scale * level * np.sqrt(var_units)[:, None] * zg
                    + self._mu * var_units[:, None]
                )
                gap_weight = vol_m[gap_rows] * np.sqrt(var_units)

        start_log_price = st.log_price
        sigma = self._sigma * day_scale
        if self._daily is not None:
            # The market's day along its global direction (market-wide
            # quantities only, see daily_volatility.day_signal).
            st.daily_signal = daily_volatility.day_signal(
                season * vol_m, direction, stress, common, gap_weight, gap_direction
            )
        if self._reports:
            boost, gap = self._earnings(day, ts, gap_rows, gap, prev_close_day)
            sigma = sigma * boost
        # Factor paths, then instruments.
        sigma_f, returns_f, log_open_f, log_close_f = factor_paths(
            h,
            level_m,
            self._vol_of,
            trend_m,
            season,
            z,
            sigma,
            self._mu + self._macro_mu[int(stressed)],
            self._trend,
            gap_rows,
            gap,
            st.log_price,
        )
        if self._pegs[0].size:
            pull_to_pegs(log_open_f, log_close_f, returns_f, start_log_price, *self._pegs)
        st.log_price = log_close_f[-1].copy()  # the efficient price carries on
        if self._noise > 0.0:
            # Quotes jitter around the efficient price; each open is still
            # the previous close (plus any gap).
            # Uniform of unit variance, in float32: a quote's jitter needs no
            # normal tail nor double precision, and this costs a tenth of a
            # market-wide day of normals.
            draw = self._day_rng(day, 4).random((MINUTES_PER_DAY, self._n_factors), np.float32)
            eta = (self._noise * _UNIT_UNIFORM) * sigma_f * (self._select_factors(draw, rows) - 0.5)
            before = np.empty_like(eta)
            before[0] = 0.0 if st.noise is None else st.noise
            before[1:] = eta[:-1]
            log_close_f = log_close_f + eta
            log_open_f = log_open_f + before
            returns_f = returns_f + (eta - before)
            st.noise = eta[-1].copy()
        st.last_timestamp = int(ts[-1])
        proj = self._projection
        if proj.kind == "matrix":  # the only projection that goes through BLAS
            log_open = session.apply(proj.apply, log_open_f)
            log_close = session.apply(proj.apply, log_close_f)
            body = session.apply(proj.apply, returns_f)
        else:
            log_open = proj.apply(log_open_f)
            log_close = proj.apply(log_close_f)
            body = proj.apply(returns_f)
        sigma_i = session.apply(proj.sigma, sigma_f) if proj.crosses else proj.sigma(sigma_f)

        # Intrabar extremes, prices and volume. Transcendentals stay in NumPy
        # (bit-exactness, see docs/adr/0007); everything else is fused.
        n, m = body.shape
        prices = np.empty((4, n, m))
        level_i = np.empty((n, m))
        bar_arguments(
            log_open,
            log_close,
            body,
            sigma_i,
            self.spec.defaults.intrabar_volatility_ratio,
            self.spec.defaults.intrabar_body_share,
            self._log_excursion(self._select(u_high, rows)),
            self._log_excursion(self._select(u_low, rows)),
            self._sigma_ref,
            season,
            prices,
            level_i,
        )
        np.exp(prices, out=prices)  # open, close, bridge high, bridge low
        log_volume_season = np.log(season) + volume_season
        np.log(level_i, out=level_i)
        phi, lam, kappa = self._volume
        high, low, volume = finish_bars(
            prices,
            body,
            sigma_i,
            level_i,
            log_volume_season,
            self._volume_noise,
            self._select(e_volume, rows),
            lam,
            kappa,
            phi,
            _Z_CLIP,
            _MEAN_ABS_Z,
            self._volume_log_correction,
            st.volume_memory,
        )
        np.exp(volume, out=volume)
        volume *= self._base_volume  # base * exp(.) == exp(.) * base

        result = Bars(ts, prices[0], high, low, prices[1], volume, regimes)
        if self.spec.anomaly.types:
            inject_anomalies(
                self.spec.anomaly,
                self._day_rng(day, 1),
                result,
                n_market_instruments=self._n_instruments,
                selected=self._inst,
                select=lambda draws: self._select(draws, rows),
                session_size=session.rows.size,
                positions=(
                    np.arange(rows.size) if session.positions is None else session.positions
                ),
            )
        # On the tick grid: rounding is monotone, so high and low still bound
        # open and close, and each open still equals the previous close.
        for name in ("open", "high", "low", "close"):
            setattr(result, name, self.ticks.round(getattr(result, name)))
        if self.spec.defaults.integer_volume:
            result.volume = np.maximum(np.rint(result.volume), 1.0)
        if self._spread:
            # Its own random stream: asking for spreads changes no candle.
            noise = self._day_rng(day, 2).standard_normal((MINUTES_PER_DAY, n_i))
            spread = quoted_spread(
                self.spec.defaults.spread_params,
                self._spread_base,
                result.close if self._spread_scale is None else self._spread_scale,
                level_i,  # holds the log of the turbulence by now
                season,
                minutes_since_reopen(self.calendar, day)[rows],
                self._select(noise, rows),
            )
            # No book quotes inside a tick: at least one of each instrument's.
            result.spread = np.maximum(spread, self.ticks.size(result.close))
        return result
