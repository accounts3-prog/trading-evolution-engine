"""Indicators, strategy genomes and signals: causality (no look-ahead), validation, evolution ops."""
import random
from datetime import date

import numpy as np
import pandas as pd
import pytest

from engine import indicators as ind
from engine.backtesting_engine import build_panel
from engine.market_data import SyntheticMarketData
from engine.strategy_engine import (EXIT_SPACE, FAMILIES, TEMPLATES, GenomeError, compute_weights, crossover,
                                    fingerprint, mutate, random_genome, validate_genome)

SYMS = ["SPY", "AAPL", "MSFT", "XLE"]


@pytest.fixture(scope="module")
def bars():
    return SyntheticMarketData(seed=3, n_days=900).get_daily_bars(SYMS, date(2000, 1, 1), date(2100, 1, 1))


def _perturb_after(bars, cut):
    out = {}
    rng = np.random.default_rng(0)
    for s, df in bars.items():
        d = df.copy()
        mask = d.index > cut
        d.loc[mask, ["open", "high", "low", "close"]] *= rng.uniform(0.5, 1.5, (mask.sum(), 1))
        d.loc[mask, "volume"] *= rng.uniform(0.1, 5, mask.sum())
        out[s] = d
    return out


def test_indicators_are_causal(bars):
    p = build_panel(bars, "SPY")
    cut = p["close"].index[600]
    q = build_panel(_perturb_after(bars, cut), "SPY")
    fns = [lambda x: ind.sma(x["close"], 50), lambda x: ind.ema(x["close"], 20), lambda x: ind.rsi(x["close"], 14),
           lambda x: ind.atr(x["high"], x["low"], x["close"], 14), lambda x: ind.bollinger(x["close"])[1],
           lambda x: ind.donchian_prior(x["high"], x["low"], 20)[0], lambda x: ind.volume_ratio(x["volume"]),
           lambda x: ind.zscore(x["close"], 20), lambda x: ind.rolling_percentile(x["close"], 100)]
    for f in fns:
        a, b = f(p).loc[:cut], f(q).loc[:cut]
        pd.testing.assert_frame_equal(a, b)


@pytest.mark.parametrize("family", FAMILIES + ["composite"])
def test_strategy_weights_do_not_use_future_data(bars, family):
    rng = random.Random(5)
    if family == "composite":
        g = crossover(random_genome(rng, "momentum"), random_genome(rng, "mean_reversion"), rng)
        assert g["family"] == "composite"
    else:
        g = random_genome(rng, family)
    if family == "ml_assisted":
        g["params"].update(retrain_every=63, min_train=300)
    p = build_panel(bars, "SPY")
    cut = p["close"].index[650]
    w1 = compute_weights(g, p).loc[:cut]
    w2 = compute_weights(g, build_panel(_perturb_after(bars, cut), "SPY")).loc[:cut]
    pd.testing.assert_frame_equal(w1, w2)


def test_weights_respect_sizing(bars):
    g = random_genome(random.Random(9), "moving_average")
    g["sizing"].update(max_weight=0.1, max_positions=2)
    w = compute_weights(validate_genome(g), build_panel(bars, "SPY"))
    assert (w <= 0.1 + 1e-9).all().all()
    assert ((w > 0).sum(axis=1) <= 2).all()
    assert (w.sum(axis=1) <= 1 + 1e-9).all()


def test_genome_validation_rejects_injection():
    good = random_genome(random.Random(1), "momentum")
    validate_genome(good)
    bad = dict(good, code="__import__('os').system('rm -rf /')")
    with pytest.raises(GenomeError):
        validate_genome(bad)
    with pytest.raises(GenomeError):
        validate_genome(dict(good, family="exec"))
    with pytest.raises(GenomeError):
        validate_genome(dict(good, params={**good["params"], "lookback": "os.system('x')"}))
    with pytest.raises(GenomeError):
        validate_genome(dict(good, params={**good["params"], "extra": 1}))
    with pytest.raises(GenomeError):
        validate_genome(dict(good, params={**good["params"], "lookback": float("nan")}))
    with pytest.raises(GenomeError):
        validate_genome({"family": "composite", "components": [good, good], "exits": good["exits"],
                         "sizing": good["sizing"]})


def test_out_of_range_values_are_clipped():
    g = random_genome(random.Random(1), "momentum")
    g["params"]["lookback"] = 10_000
    g["exits"]["stop_loss_pct"] = -5
    v = validate_genome(g)
    assert v["params"]["lookback"] == TEMPLATES["momentum"].params["lookback"].high
    assert v["exits"]["stop_loss_pct"] == EXIT_SPACE["stop_loss_pct"].low


def test_mutation_stays_in_bounds_and_repairs_ordering():
    rng = random.Random(2)
    g = random_genome(rng, "trend_following")
    for _ in range(200):
        g = mutate(g, rng, strength=0.5, rate=1.0)
        p = g["params"]
        assert p["fast"] + 10 <= p["slow"]
        for k, spec in TEMPLATES["trend_following"].params.items():
            assert spec.low <= p[k] <= spec.high or k == "slow"


def test_fingerprint_treats_near_identical_as_same():
    g = random_genome(random.Random(4), "breakout")
    h = validate_genome({**g, "params": {**g["params"], "min_volume_ratio": g["params"]["min_volume_ratio"] + 1e-4}})
    assert fingerprint(g) == fingerprint(h)
    other = validate_genome({**g, "params": {**g["params"], "entry_window": g["params"]["entry_window"] + 7}})
    assert fingerprint(g) != fingerprint(other)
