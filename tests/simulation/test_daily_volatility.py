import numpy as np
import pytest

import marketforge as mf
from marketforge.config.loader import load_catalog
from marketforge.config.model_params import DailyVolatilityParams
from marketforge.domain.markets import MarketType
from marketforge.simulation import daily_volatility
from marketforge.simulation.simulator import MarketSimulator
from marketforge.simulation.spec import build_market_spec
from marketforge.validation import stylized_facts as sf
from tests.support import simulate_days

PARAMS = DailyVolatilityParams(half_life_days=30.0, response=0.03, leverage=0.07, noise=0.02)


def test_the_multiplier_keeps_the_catalog_volatility_over_the_long_run():
    rng = np.random.default_rng(7)
    x, square = 0.0, []
    for signal, eta in rng.standard_normal((200_000, 2)):
        x = daily_volatility.advance(PARAMS, x, float(signal), float(eta))
        square.append(np.exp(2.0 * (x - daily_volatility.offset(PARAMS))))
    assert np.mean(square[20_000:]) == pytest.approx(1.0, abs=0.05)


def test_a_fall_raises_volatility_more_than_a_rise():
    after_fall = daily_volatility.advance(PARAMS, 0.0, -2.0, 0.0)
    after_rise = daily_volatility.advance(PARAMS, 0.0, 2.0, 0.0)
    assert after_fall > 0.0 > after_rise  # rallies calm a stock market
    # Without news, the volatility returns halfway in a half-life.
    calm = DailyVolatilityParams(half_life_days=30.0)
    x = 1.0
    for _ in range(30):
        x = daily_volatility.advance(calm, x, -3.0, 0.0)
    assert x == pytest.approx(0.5, rel=1e-9)


@pytest.mark.parametrize("params", [{"half_life_days": 0.0}, {"noise": -0.1}, {"response": -1}])
def test_daily_volatility_parameters_are_checked(params):
    with pytest.raises(ValueError):
        DailyVolatilityParams(**params)


def test_falls_in_the_stock_market_raise_its_volatility_for_days():
    # US indices: a fall raises the next five days' volatility (-0.10 to
    # -0.12). One seed's decade is noisy (-0.04 to -0.23): judge three.
    names = list(mf.instruments("stocks").index[:8])
    leverage, memory = [], []
    for seed in (1, 2, 3):
        data = mf.generate(names, start="2010-01-01", end="2020-01-01", seed=seed, timeframes="D1")
        basket = np.log(data.panel("close", "D1")).diff().dropna().mean(axis=1).to_numpy()
        facts = sf.daily_facts(basket)
        leverage.append(facts["daily_leverage"])
        memory.append(facts["abs_acf_20d"])
    assert np.median(leverage) < -0.06  # 4.x and 5.0: -0.03
    assert min(memory) > 0.08  # calm and turbulent months last (5.0: 0.04 at most)


def test_index_cfds_replay_the_stock_markets_daily_volatility_exactly():
    catalog = load_catalog()
    stocks = build_market_spec(catalog[MarketType.STOCKS])
    forex = build_market_spec(catalog[MarketType.FOREX])
    start = 1_704_067_200  # 2024-01-01
    # Whole days, and a range that ends mid-session.
    for end in (start + 40 * 86400, start + 9 * 86400 + 3600 * 15):
        a, b = MarketSimulator(stocks, 4, ["AAPL"]), MarketSimulator(forex, 4, ["SPXUSD"])
        simulate_days(a, start, end)
        simulate_days(b, start, end)
        assert b.snapshot()["stock_daily"] == a.snapshot()["daily"] != 0.0
        assert b.snapshot()["stock_daily_signal"] == a.snapshot()["daily_signal"]
