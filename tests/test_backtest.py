import numpy as np
import pytest

from agent.analysis import backtest


def test_buy_and_hold_like_strategy_matches_market(prices):
    df = prices(np.linspace(100, 200, 400))
    r = backtest.run(df, "sma_cross", {"fast": 5, "slow": 20}, fee_bps=0)
    assert r["buy_hold_return"] == pytest.approx(100, abs=0.01)
    # in the market from bar 20 on, so it misses only the first stretch
    assert 80 < r["total_return"] < 100
    assert r["trades"] == 1 and r["open_trade"]
    assert r["max_drawdown"] == 0


def test_no_lookahead(prices):
    # a single +50 % jump: a strategy can't hold it on the jump bar unless it was already long
    closes = np.full(100, 100.0)
    closes[60:] = 150
    r = backtest.run(prices(closes), "breakout", {"entry": 20, "exit": 10}, fee_bps=0)
    assert r["total_return"] == 0  # breakout signal fires AT the jump close, earns nothing after


def test_fees_reduce_returns(prices):
    rng = np.random.default_rng(1)
    df = prices(100 * np.cumprod(1 + rng.normal(0, 0.02, 500)))
    free = backtest.run(df, "macd", fee_bps=0)
    paid = backtest.run(df, "macd", fee_bps=50)
    assert paid["total_return"] < free["total_return"]
    assert free["trades"] > 5
    assert len(free["curve"]["dates"]) == len(free["curve"]["strategy"]) <= 402


def test_rsi_reversion_is_stateful(prices):
    closes = np.concatenate([np.linspace(100, 60, 40), np.linspace(60, 140, 60)])
    pos = backtest.positions(prices(closes), "rsi_reversion", {"low": 30, "high": 70})
    first_in = pos.idxmax()
    assert pos.loc[first_in:].iloc[:5].all()  # held after entry until an exit signal


def test_unknown_strategy(prices):
    with pytest.raises((ValueError, KeyError)):
        backtest.run(prices(np.linspace(1, 2, 100)), "astrology")
