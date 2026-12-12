"""Strategy templates and the constrained strategy representation ("genome").

A strategy is DATA, never code:

    {
      "family": "momentum" | ... | "composite",
      "params":  {name: number, ...}          # bounded by the template's ParamSpec
      "components": [{"family","params"}, ...] # composite only (2 non-composite cores)
      "exits":   {"stop_loss_pct", "take_profit_pct", "max_hold_days"},
      "sizing":  {"method": "equal"|"vol_target", "max_weight", "max_positions"},
      "regime_filter": "none" | "not_bear" | "bull_only",
    }

``validate_genome`` rejects anything that is not exactly this shape with in-range values,
so neither an AI model nor a corrupted record can inject executable logic.
Signals are computed from completed bars only; a position decided at close t is held from
the next session's open (enforced in the backtester and the execution engine).
"""
from __future__ import annotations

import hashlib
import json
import math
import random
from dataclasses import dataclass
from typing import Callable, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from engine import indicators as ind

Panel = Dict[str, pd.DataFrame]   # keys: open, high, low, close, volume (+ optional "benchmark_close")


@dataclass(frozen=True)
class ParamSpec:
    kind: str     # "int" | "float"
    low: float
    high: float

    def sample(self, rng: random.Random) -> float:
        v = rng.uniform(self.low, self.high)
        return int(round(v)) if self.kind == "int" else round(v, 4)

    def clip(self, v: float) -> float:
        v = min(max(float(v), self.low), self.high)
        return int(round(v)) if self.kind == "int" else round(v, 4)


SignalFn = Callable[[Panel, dict], Tuple[pd.DataFrame, pd.DataFrame]]


@dataclass(frozen=True)
class Template:
    family: str
    params: Dict[str, ParamSpec]
    entry_desc: str
    exit_desc: str
    signal_fn: SignalFn
    repair: Optional[Callable[[dict], dict]] = None


# --------------------------------------------------------------------------- signal fns
def _momentum(p: Panel, a: dict):
    c = p["close"]
    r = ind.roc(c, a["lookback"])
    trend = c > ind.sma(c, a["trend_sma"])
    return (r > a["entry_threshold"]) & trend, (r < a["exit_threshold"]) | ~trend


def _mean_reversion(p: Panel, a: dict):
    c = p["close"]
    r = ind.rsi(c, a["rsi_period"])
    trend_ok = c > ind.sma(c, a["trend_sma"]) * (1 - a["trend_tolerance"])
    return (r < a["oversold"]) & trend_ok, (r > a["exit_rsi"])


def _trend_following(p: Panel, a: dict):
    c = p["close"]
    fast, slow = ind.ema(c, a["fast"]), ind.ema(c, a["slow"])
    spread = fast / slow - 1
    return spread > a["min_spread"], spread < 0


def _breakout(p: Panel, a: dict):
    c = p["close"]
    hi, _ = ind.donchian_prior(p["high"], p["low"], a["entry_window"])
    _, lo = ind.donchian_prior(p["high"], p["low"], a["exit_window"])
    vol_ok = ind.volume_ratio(p["volume"], 20) > a["min_volume_ratio"]
    return (c > hi) & vol_ok, c < lo


def _moving_average(p: Panel, a: dict):
    c = p["close"]
    m = ind.sma(c, a["sma"])
    return c > m * (1 + a["band"]), c < m * (1 - a["band"])


def _volume(p: Panel, a: dict):
    c = p["close"]
    vr = ind.volume_ratio(p["volume"], a["vol_window"])
    up = ind.roc(c, 1) > a["min_up_move"]
    return (vr > a["vol_multiple"]) & up & (c > ind.sma(c, a["trend_sma"])), c < ind.sma(c, a["exit_sma"])


def _volatility(p: Panel, a: dict):
    c = p["close"]
    mid, upper, lower = ind.bollinger(c, a["bb_period"], a["bb_k"])
    width = (upper - lower) / mid
    squeeze = ind.rolling_percentile(width, a["squeeze_lookback"]).shift(1) < a["squeeze_pct"]
    return (c > upper) & squeeze, c < mid


def _ml_features(p: Panel) -> Dict[str, pd.DataFrame]:
    c = p["close"]
    mid, up, lo = ind.bollinger(c, 20, 2.0)
    return {
        "roc5": ind.roc(c, 5), "roc20": ind.roc(c, 20), "rsi14": ind.rsi(c, 14) / 100.0,
        "volr": np.log(ind.volume_ratio(p["volume"], 20).clip(lower=1e-3)),
        "pctb": (c - lo) / (up - lo).replace(0, np.nan), "dist50": c / ind.sma(c, 50) - 1,
        "rvol": ind.realized_vol(c, 20),
    }


def _ml_assisted(p: Panel, a: dict):
    """Pooled cross-sectional logistic regression, retrained walk-forward.

    At decision time t the model has only been fit on rows i with i + horizon <= t_fit,
    where t_fit <= t is the last retrain date - the label of every training row was fully
    observable when the model was trained. Predictions at t use features of row t only.
    """
    from sklearn.linear_model import LogisticRegression

    c = p["close"]
    feats = _ml_features(p)
    names = sorted(feats)
    h = int(a["horizon"])
    future = c.shift(-h)
    fwd = ((future / c - 1) > 0).astype(float).where(future.notna() & c.notna())  # label; only matured rows used
    T = len(c.index)
    X = np.stack([feats[n].to_numpy(dtype=float) for n in names], axis=-1)   # T x S x F
    Y = fwd.to_numpy(dtype=float)
    label_known = np.arange(T)               # row i's label is known at time i + h
    prob = np.full(c.shape, np.nan)
    min_train, step = int(a["min_train"]), int(a["retrain_every"])
    for t0 in range(min_train, T, step):
        rows = np.where(label_known + h <= t0)[0]
        Xtr, Ytr = X[rows].reshape(-1, len(names)), Y[rows].reshape(-1)
        ok = np.isfinite(Xtr).all(axis=1) & np.isfinite(Ytr)
        if ok.sum() < 200 or len(np.unique(Ytr[ok])) < 2:
            continue
        mu, sd = Xtr[ok].mean(0), Xtr[ok].std(0) + 1e-9
        model = LogisticRegression(alpha=1.0 / a["reg_c"], max_iter=300)
        model.fit((Xtr[ok] - mu) / sd, Ytr[ok])
        t1 = min(T, t0 + step)
        Xp = X[t0:t1].reshape(-1, len(names))
        okp = np.isfinite(Xp).all(axis=1)
        out = np.full(Xp.shape[0], np.nan)
        if okp.any():
            out[okp] = model.predict_proba((Xp[okp] - mu) / sd)[:, 1]
        prob[t0:t1] = out.reshape(t1 - t0, -1)
    pr = pd.DataFrame(prob, index=c.index, columns=c.columns)
    return pr > a["p_enter"], pr < a["p_exit"]


def _fix_order(lo_key: str, hi_key: str, gap: float = 1):
    def repair(params: dict) -> dict:
        if params[lo_key] + gap > params[hi_key]:
            params[lo_key], params[hi_key] = min(params[lo_key], params[hi_key]), max(params[lo_key], params[hi_key])
            if params[lo_key] + gap > params[hi_key]:
                params[hi_key] = params[lo_key] + gap
        return params
    return repair


def _fix_ml(params: dict) -> dict:
    if params["p_exit"] >= params["p_enter"]:
        params["p_exit"] = round(params["p_enter"] - 0.05, 4)
    return params


TEMPLATES: Dict[str, Template] = {t.family: t for t in [
    Template("momentum",
             {"lookback": ParamSpec("int", 10, 126), "entry_threshold": ParamSpec("float", 0.0, 0.15),
              "exit_threshold": ParamSpec("float", -0.10, 0.02), "trend_sma": ParamSpec("int", 50, 200)},
             "{lookback}-day rate of change > {entry_threshold:.2%} and close > SMA({trend_sma})",
             "{lookback}-day ROC < {exit_threshold:.2%} or close < SMA({trend_sma})", _momentum),
    Template("mean_reversion",
             {"rsi_period": ParamSpec("int", 2, 14), "oversold": ParamSpec("float", 5, 35),
              "exit_rsi": ParamSpec("float", 45, 80), "trend_sma": ParamSpec("int", 100, 250),
              "trend_tolerance": ParamSpec("float", 0.0, 0.10)},
             "RSI({rsi_period}) < {oversold:.0f} while close is within {trend_tolerance:.0%} below SMA({trend_sma}) or above",
             "RSI({rsi_period}) > {exit_rsi:.0f}", _mean_reversion),
    Template("trend_following",
             {"fast": ParamSpec("int", 5, 60), "slow": ParamSpec("int", 30, 250),
              "min_spread": ParamSpec("float", 0.0, 0.03)},
             "EMA({fast}) above EMA({slow}) by more than {min_spread:.2%}", "EMA({fast}) crosses below EMA({slow})",
             _trend_following, _fix_order("fast", "slow", 10)),
    Template("breakout",
             {"entry_window": ParamSpec("int", 20, 120), "exit_window": ParamSpec("int", 5, 60),
              "min_volume_ratio": ParamSpec("float", 0.8, 2.0)},
             "close breaks the prior {entry_window}-day high with volume > {min_volume_ratio:.1f}x average",
             "close breaks the prior {exit_window}-day low", _breakout, _fix_order("exit_window", "entry_window", 5)),
    Template("moving_average",
             {"sma": ParamSpec("int", 20, 250), "band": ParamSpec("float", 0.0, 0.04)},
             "close > SMA({sma}) by {band:.2%}", "close < SMA({sma}) by {band:.2%}", _moving_average),
    Template("volume",
             {"vol_window": ParamSpec("int", 10, 60), "vol_multiple": ParamSpec("float", 1.3, 3.5),
              "min_up_move": ParamSpec("float", 0.0, 0.03), "trend_sma": ParamSpec("int", 20, 200),
              "exit_sma": ParamSpec("int", 5, 50)},
             "volume > {vol_multiple:.1f}x {vol_window}-day average on an up day > {min_up_move:.2%}, above SMA({trend_sma})",
             "close < SMA({exit_sma})", _volume),
    Template("volatility",
             {"bb_period": ParamSpec("int", 10, 50), "bb_k": ParamSpec("float", 1.5, 3.0),
              "squeeze_lookback": ParamSpec("int", 60, 250), "squeeze_pct": ParamSpec("float", 0.1, 0.5)},
             "Bollinger({bb_period},{bb_k:.1f}) upper-band breakout after band width in bottom {squeeze_pct:.0%} of {squeeze_lookback} days",
             "close < Bollinger middle band", _volatility),
    Template("ml_assisted",
             {"horizon": ParamSpec("int", 3, 15), "retrain_every": ParamSpec("int", 21, 63),
              "min_train": ParamSpec("int", 250, 400), "p_enter": ParamSpec("float", 0.52, 0.65),
              "p_exit": ParamSpec("float", 0.40, 0.50), "reg_c": ParamSpec("float", 0.01, 1.0)},
             "walk-forward logistic model P(up over {horizon}d) > {p_enter:.2f}",
             "model probability < {p_exit:.2f}", _ml_assisted, _fix_ml),
]}

FAMILIES = list(TEMPLATES)

EXIT_SPACE = {"stop_loss_pct": ParamSpec("float", 0.02, 0.15), "take_profit_pct": ParamSpec("float", 0.0, 0.40),
              "max_hold_days": ParamSpec("int", 5, 120)}
SIZING_SPACE = {"max_weight": ParamSpec("float", 0.05, 0.25), "max_positions": ParamSpec("int", 2, 10)}
SIZING_METHODS = ("equal", "vol_target")
REGIME_FILTERS = ("none", "not_bear", "bull_only")


# --------------------------------------------------------------------------- genome ops
class GenomeError(ValueError):
    pass


def _validate_core(core: dict, strict: bool = False) -> dict:
    if not isinstance(core, dict):
        raise GenomeError("strategy core must be an object")
    if strict and set(core) - {"family", "params"}:
        raise GenomeError(f"composite component has unexpected keys {sorted(set(core) - {'family', 'params'})}")
    fam = core.get("family")
    if fam not in TEMPLATES:
        raise GenomeError(f"unknown family {fam!r}")
    tpl = TEMPLATES[fam]
    params = core.get("params")
    if not isinstance(params, dict) or set(params) != set(tpl.params):
        raise GenomeError(f"{fam}: params must be exactly {sorted(tpl.params)}")
    clean = {}
    for k, spec in tpl.params.items():
        v = params[k]
        if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v):
            raise GenomeError(f"{fam}.{k} must be a finite number")
        clean[k] = spec.clip(v)
    if tpl.repair:
        clean = tpl.repair(clean)
    return {"family": fam, "params": clean}


def validate_genome(g: dict) -> dict:
    """Return a normalised copy or raise GenomeError. Unknown keys are rejected."""
    if not isinstance(g, dict):
        raise GenomeError("genome must be an object")
    allowed = {"family", "params", "components", "exits", "sizing", "regime_filter"}
    extra = set(g) - allowed
    if extra:
        raise GenomeError(f"unknown genome keys {sorted(extra)}")
    out: dict = {}
    if g.get("family") == "composite":
        comps = g.get("components")
        if not isinstance(comps, list) or len(comps) != 2:
            raise GenomeError("composite needs exactly 2 components")
        cores = [_validate_core(c, strict=True) for c in comps]
        if any(c["family"] == "composite" for c in cores):
            raise GenomeError("nested composites are not allowed")
        out.update(family="composite", params={}, components=cores)
    else:
        out.update(_validate_core(g))
    ex = g.get("exits", {})
    if not isinstance(ex, dict) or set(ex) != set(EXIT_SPACE):
        raise GenomeError(f"exits must be exactly {sorted(EXIT_SPACE)}")
    out["exits"] = {k: spec.clip(ex[k]) for k, spec in EXIT_SPACE.items()}
    sz = g.get("sizing", {})
    if not isinstance(sz, dict) or sz.get("method") not in SIZING_METHODS or set(sz) != {"method", *SIZING_SPACE}:
        raise GenomeError("sizing must be {method, max_weight, max_positions}")
    out["sizing"] = {"method": sz["method"], **{k: spec.clip(sz[k]) for k, spec in SIZING_SPACE.items()}}
    rf = g.get("regime_filter", "none")
    if rf not in REGIME_FILTERS:
        raise GenomeError(f"regime_filter must be one of {REGIME_FILTERS}")
    out["regime_filter"] = rf
    return out


def _sig(v: float) -> str:
    if isinstance(v, int):
        return str(v)
    return f"{v:.2g}"


def fingerprint(g: dict) -> str:
    """Hash of the genome with floats rounded to 2 significant digits, so substantially
    identical strategies collide and are not re-tested."""
    def canon(o):
        if isinstance(o, dict):
            return {k: canon(o[k]) for k in sorted(o)}
        if isinstance(o, list):
            return [canon(x) for x in o]
        if isinstance(o, float):
            return _sig(o)
        return o
    return hashlib.sha256(json.dumps(canon(g), sort_keys=True).encode()).hexdigest()


def random_core(family: str, rng: random.Random) -> dict:
    tpl = TEMPLATES[family]
    params = {k: s.sample(rng) for k, s in tpl.params.items()}
    return _validate_core({"family": family, "params": params})


def random_genome(rng: random.Random, family: Optional[str] = None) -> dict:
    family = family or rng.choice(FAMILIES)
    g = random_core(family, rng)
    g["exits"] = {k: s.sample(rng) for k, s in EXIT_SPACE.items()}
    if rng.random() < 0.3:
        g["exits"]["take_profit_pct"] = 0.0   # no take-profit
    g["sizing"] = {"method": rng.choice(SIZING_METHODS), **{k: s.sample(rng) for k, s in SIZING_SPACE.items()}}
    g["regime_filter"] = rng.choice(REGIME_FILTERS)
    return validate_genome(g)


def mutate(g: dict, rng: random.Random, strength: float = 0.15, rate: float = 0.4) -> dict:
    g = json.loads(json.dumps(g))

    def jitter(params: dict, space: Dict[str, ParamSpec]):
        for k, spec in space.items():
            if rng.random() < rate:
                params[k] = spec.clip(params[k] + rng.gauss(0, strength * (spec.high - spec.low)))

    if g["family"] == "composite":
        for c in g["components"]:
            jitter(c["params"], TEMPLATES[c["family"]].params)
    else:
        jitter(g["params"], TEMPLATES[g["family"]].params)
    jitter(g["exits"], EXIT_SPACE)
    jitter(g["sizing"], SIZING_SPACE)
    if rng.random() < 0.1:
        g["sizing"]["method"] = rng.choice(SIZING_METHODS)
    if rng.random() < 0.1:
        g["regime_filter"] = rng.choice(REGIME_FILTERS)
    return validate_genome(g)


def crossover(a: dict, b: dict, rng: random.Random) -> dict:
    """Same family: uniform parameter crossover. Different families: AND-composite of both cores."""
    pick = lambda x, y: x if rng.random() < 0.5 else y  # noqa: E731
    child: dict = {}
    if a["family"] == b["family"] and a["family"] != "composite":
        child["family"] = a["family"]
        child["params"] = {k: pick(a["params"][k], b["params"][k]) for k in a["params"]}
    else:
        core_a = a["components"][0] if a["family"] == "composite" else {"family": a["family"], "params": a["params"]}
        core_b = b["components"][-1] if b["family"] == "composite" else {"family": b["family"], "params": b["params"]}
        if core_a["family"] == core_b["family"]:
            child = {"family": core_a["family"], "params": dict(core_a["params"])}
        else:
            child = {"family": "composite", "params": {}, "components": [core_a, core_b]}
    child["exits"] = {k: pick(a["exits"][k], b["exits"][k]) for k in EXIT_SPACE}
    child["sizing"] = {k: pick(a["sizing"][k], b["sizing"][k]) for k in ("method", *SIZING_SPACE)}
    child["regime_filter"] = pick(a["regime_filter"], b["regime_filter"])
    return validate_genome(child)


def describe(g: dict) -> Tuple[str, str, str]:
    """(description, entry text, exit text)."""
    def core_text(c):
        t = TEMPLATES[c["family"]]
        return t.entry_desc.format(**c["params"]), t.exit_desc.format(**c["params"])
    if g["family"] == "composite":
        parts = [core_text(c) for c in g["components"]]
        entry = " AND ".join(f"({e})" for e, _ in parts)
        exit_ = " OR ".join(f"({x})" for _, x in parts)
        fam = " + ".join(c["family"] for c in g["components"])
    else:
        entry, exit_ = core_text(g)
        fam = g["family"]
    ex = g["exits"]
    risk = f"stop {ex['stop_loss_pct']:.1%}"
    if ex["take_profit_pct"] > 0:
        risk += f", target {ex['take_profit_pct']:.1%}"
    risk += f", max hold {ex['max_hold_days']}d"
    exit_full = f"{exit_}; or {risk}"
    sz = g["sizing"]
    desc = (f"{fam} long-only strategy; {sz['method']} sizing up to {sz['max_weight']:.0%} per name, "
            f"max {sz['max_positions']} positions; regime filter: {g['regime_filter']}")
    return desc, entry, exit_full


def indicators_used(g: dict) -> List[str]:
    fams = [c["family"] for c in g["components"]] if g["family"] == "composite" else [g["family"]]
    table = {"momentum": ["ROC", "SMA"], "mean_reversion": ["RSI", "SMA"], "trend_following": ["EMA"],
             "breakout": ["Donchian", "Volume ratio"], "moving_average": ["SMA"],
             "volume": ["Volume ratio", "ROC", "SMA"], "volatility": ["Bollinger", "Band-width percentile"],
             "ml_assisted": ["Logistic regression", "ROC", "RSI", "Bollinger %b", "Realized vol"]}
    return sorted({x for f in fams for x in table[f]})


def make_strategy_id(g: dict, generation: int) -> str:
    fam = "COMP" if g["family"] == "composite" else g["family"][:4].upper()
    return f"G{generation:03d}-{fam}-{fingerprint(g)[:8]}"


# --------------------------------------------------------------------------- signals
def raw_signals(g: dict, panel: Panel) -> Tuple[pd.DataFrame, pd.DataFrame]:
    if g["family"] == "composite":
        ents, exts = zip(*(TEMPLATES[c["family"]].signal_fn(panel, c["params"]) for c in g["components"]))
        entry = ents[0].fillna(False).astype(bool) & ents[1].fillna(False).astype(bool)
        exit_ = exts[0].fillna(False).astype(bool) | exts[1].fillna(False).astype(bool)
    else:
        entry, exit_ = TEMPLATES[g["family"]].signal_fn(panel, g["params"])
    entry = entry.fillna(False).astype(bool)
    exit_ = exit_.fillna(False).astype(bool)
    rf = g.get("regime_filter", "none")
    if rf != "none" and "benchmark_close" in panel:
        b = panel["benchmark_close"]
        s200 = b.rolling(200, min_periods=200).mean()
        s50 = b.rolling(50, min_periods=50).mean()
        allowed = (b > s200) & (s50 > s200) if rf == "bull_only" else ~((b < s200) & (s50 < s200))
        entry = entry.mul(allowed.reindex(entry.index).fillna(False).astype(bool), axis=0)
    return entry, exit_


def positions_from_signals(entry: pd.DataFrame, exit_: pd.DataFrame, close: pd.DataFrame,
                           exits: dict) -> pd.DataFrame:
    """Stateful long/flat position per symbol, decided at each close (1 = hold into next session)."""
    E, X, C = entry.to_numpy(bool), exit_.to_numpy(bool), close.to_numpy(float)
    T, S = C.shape
    pos = np.zeros((T, S))
    stop, tp, max_hold = exits["stop_loss_pct"], exits["take_profit_pct"], exits["max_hold_days"]
    for j in range(S):
        inpos, entry_px, held = False, 0.0, 0
        for t in range(T):
            px = C[t, j]
            if not np.isfinite(px):
                inpos = False
                continue
            if inpos:
                held += 1
                r = px / entry_px - 1
                if X[t, j] or r <= -stop or (tp > 0 and r >= tp) or held >= max_hold:
                    inpos = False
            elif E[t, j]:
                inpos, entry_px, held = True, px, 0
            pos[t, j] = 1.0 if inpos else 0.0
    return pd.DataFrame(pos, index=close.index, columns=close.columns)


def target_weights(pos: pd.DataFrame, panel: Panel, sizing: dict) -> pd.DataFrame:
    """Convert 0/1 positions into portfolio weights, respecting max_weight and max_positions.
    When more names signal than max_positions, the strongest recent momentum names are kept."""
    max_w, max_n = sizing["max_weight"], int(sizing["max_positions"])
    if sizing["method"] == "vol_target":
        vol = ind.realized_vol(panel["close"], 20).reindex_like(pos)
        raw = pos / vol.clip(lower=0.05)
    else:
        raw = pos.copy()
    rank_key = ind.roc(panel["close"], 20).reindex_like(pos).fillna(-1e9)
    keep = (rank_key.where(pos > 0)).rank(axis=1, ascending=False, method="first") <= max_n
    raw = raw.where(keep, 0.0).fillna(0.0)
    tot = raw.sum(axis=1)
    w = raw.div(tot.replace(0, np.nan), axis=0).fillna(0.0)
    n_active = (raw > 0).sum(axis=1)
    # scale so the portfolio is fully invested only when max_positions names are held
    gross = (n_active.clip(upper=max_n) * max_w).clip(upper=1.0)
    w = w.mul(gross, axis=0)
    return w.clip(upper=max_w)


def compute_weights(g: dict, panel: Panel) -> pd.DataFrame:
    entry, exit_ = raw_signals(g, panel)
    pos = positions_from_signals(entry, exit_, panel["close"], g["exits"])
    return target_weights(pos, panel, g["sizing"])
