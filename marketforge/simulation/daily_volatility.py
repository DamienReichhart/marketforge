# MarketForge
# Copyright (c) 2026 REICHHART Damien
#
# Licensed under the Apache License, Version 2.0.
# See the LICENSE file in the project root for full license information.

"""
A market's daily volatility: a daily EGARCH(1,1) on its log volatility.

    x' = phi * x + response * (|S| - E|S|) - leverage * S + noise * eta

S is the market's day along its main factor, standardised (computed by the
simulator from market-wide quantities only, so that it never depends on which
instruments are requested), and eta a standard normal of the market's own.
The multiplier ``exp(x - offset)`` has a mean square of 1 over the long run,
so the catalog volatility holds (ADR 0018). x is a sum of independent drives,
x = sum_k phi^k d_k, so E[exp(2x)] is the product of their moment generating
functions at 2 phi^k, in closed form for a standard normal S: the offset is
exact, where a simulation of the recursion carried percent-level noise into
every market's volatility.
"""

from __future__ import annotations

import math
from functools import lru_cache

import numpy as np

from marketforge.config.model_params import DailyVolatilityParams

MEAN_ABS_NORMAL = math.sqrt(2.0 / math.pi)
# A stressed minute's loading on the stress shock (the simulator's).
STRESS_LOADING = 0.95


def advance(params: DailyVolatilityParams, x: float, signal: float, eta: float) -> float:
    """The log volatility of the next trading day, after a day of standardised move ``signal``."""
    return float(
        params.persistence * x
        + params.response * (abs(signal) - MEAN_ABS_NORMAL)
        - params.leverage * signal
        + params.noise * eta
    )


def day_signal(
    weight: np.ndarray,
    direction: np.ndarray,
    stress: np.ndarray,
    common: np.ndarray,
    gap_weight: np.ndarray,
    gap_direction: np.ndarray,
) -> float:
    """The market's day along its global direction, in units of its standard deviation.

    Each minute's direction shock (unit variance) and its stress shock
    (``STRESS_LOADING * sqrt(stress) * common``) are weighted by the minute's
    volatility ``weight``; each gap's by its own. Shocks alone, not the
    regime's trend: the signal must be centred and of unit variance, for a
    persistent volatility turns the smallest bias in its drive into a large
    one in its level. The Student-t scale of stressed minutes is left out, so
    the signal is a function of the market's direction and stress shocks
    only: the forex market computes the stock market's from shared streams.
    """
    loading = STRESS_LOADING * np.sqrt(stress)
    moved = np.sum(weight * (direction + loading * common)) + np.sum(gap_weight * gap_direction)
    variance = np.sum(weight * weight * (1.0 + loading * loading)) + np.sum(gap_weight * gap_weight)
    return float(moved / np.sqrt(variance))


def _log_mgf(params: DailyVolatilityParams, t: float) -> float:
    """log E[exp(t d)] of one drive d = response (|S| - E|S|) - leverage S + noise eta."""
    a, b = t * params.response, -t * params.leverage
    # E[exp(a|S| + bS)] for S standard normal: each half-line in closed form.
    folded = math.exp(0.5 * (a + b) ** 2) * _normal_cdf(a + b) + math.exp(
        0.5 * (a - b) ** 2
    ) * _normal_cdf(a - b)
    return 0.5 * (t * params.noise) ** 2 - a * MEAN_ABS_NORMAL + math.log(folded)


def _normal_cdf(z: float) -> float:
    return 0.5 * math.erfc(-z / math.sqrt(2.0))


@lru_cache(maxsize=16)
def offset(params: DailyVolatilityParams) -> float:
    """The constant c for which exp(x - c) has a long-run mean square of 1."""
    phi, weight, total = params.persistence, 1.0, 0.0
    while weight > 1e-9:  # the terms fall as weight**2
        total += _log_mgf(params, 2.0 * weight)
        weight *= phi
    return 0.5 * total
