"""Evaluation and evolution logic (deterministic). The agents in agents/ orchestrate these.

* StrategyEvaluator  - independent scoring: research backtests, holdout gate, forward (paper)
                       performance. Used only by the Evaluation Agent.
* EvolutionEngine    - population management: parent selection, generation planning,
                       elimination of consistently failing strategies, champion/challenger.
Neither class touches risk limits or submits orders.
"""
from __future__ import annotations

import logging
import math
import random
from dataclasses import dataclass
from datetime import date
from typing import Dict, List, Optional, Tuple

from config.settings import AppConfig
from database.models import Strategy, StrategyStatus as SS
from engine import metrics as M
from engine.backtesting_engine import BacktestResult, CostModel, run_backtest
from engine.strategy_engine import FAMILIES, Panel
from engine.strategy_repository import StrategyRepository
from engine.validation_engine import (Splits, holdout_gate, research_fitness, research_gate,
                                      walk_forward)

log = logging.getLogger(__name__)


class BacktestCache:
    """Per-cycle cache so one strategy is backtested once per data snapshot."""

    def __init__(self, data_id: str):
        self.data_id = data_id
        self._d: Dict[str, BacktestResult] = {}

    def get(self, st: Strategy, panel: Panel, costs: CostModel) -> BacktestResult:
        if st.id not in self._d:
            self._d[st.id] = run_backtest(st.config["genome"], panel, costs)
        return self._d[st.id]


# =========================================================================== evaluator
class StrategyEvaluator:
    AGENT = "evaluation"

    def __init__(self, repo: StrategyRepository, cfg: AppConfig):
        self.repo = repo
        self.cfg = cfg
        self.costs = CostModel(cfg.backtest.commission_bps, cfg.backtest.slippage_bps)

    def _experiment(self, splits: Splits, data_id: str) -> dict:
        return {"data_hash": data_id, "splits": splits.as_dict(),
                "cost_model": {"commission_bps": self.costs.commission_bps, "slippage_bps": self.costs.slippage_bps},
                "execution": "signal at close t, fill at open t+1"}

    def find_duplicate(self, st: Strategy, panel: Panel, splits: Splits,
                       cache: BacktestCache) -> Optional[Tuple[str, float]]:
        """Closest tracked strategy that trades (almost) identically to `st`, if any.

        Fingerprints only catch equal settings; different settings can still produce the same trades.
        Uses the research window only, so nothing about the test holdout leaks out.
        """
        a, b = splits.train[0], splits.validation[1]
        mine = cache.get(st, panel, self.costs).window(a, b).returns
        best: Optional[Tuple[str, float]] = None
        for other in self.repo.by_status(SS.VALIDATION, *SS.ACTIVE):
            if other.id == st.id:
                continue
            try:
                theirs = cache.get(other, panel, self.costs).window(a, b).returns
            except Exception as exc:  # noqa: BLE001 - one bad strategy must not block the others
                log.warning("duplicate check skipped %s: %s", other.id, exc)
                continue
            if mine.std() == 0 or theirs.std() == 0:
                continue
            c = float(mine.corr(theirs))
            if math.isfinite(c) and c >= self.cfg.evolution.duplicate_correlation and (best is None or c > best[1]):
                best = (other.id, c)
        return best

    def evaluate_research(self, st: Strategy, panel: Panel, splits: Splits, cache: BacktestCache) -> dict:
        """GENERATED -> BACKTESTING -> VALIDATION -> PAPER_TRADING (or ELIMINATED)."""
        self.repo.transition(st.id, SS.BACKTESTING, self.AGENT)
        try:
            res = cache.get(st, panel, self.costs)
        except Exception as exc:  # noqa: BLE001
            self.repo.transition(st.id, SS.ELIMINATED, self.AGENT, reason=f"backtest error: {exc}"[:300])
            return {"passed": False, "reasons": [str(exc)]}
        exp = self._experiment(splits, cache.data_id)
        windows = {"train": splits.train, "validation": splits.validation}
        m = {}
        for kind, (a, b) in windows.items():
            w = res.window(a, b)
            m[kind] = w.metrics()
            self.repo.record_run(st.id, kind, a, b, m[kind], w.equity_curve(), exp)
        wf = walk_forward(res, splits.train[0], splits.validation[1], self.cfg.validation.walk_forward_folds)
        self.repo.record_run(st.id, "walk_forward", splits.train[0], splits.validation[1], wf, [], exp)
        fitness = research_fitness(m["train"], m["validation"], wf)
        gate = research_gate(m["train"], m["validation"], wf, self.cfg.validation)
        self.repo.update(st.id, backtest_metrics=m["train"], fitness=fitness,
                         validation_metrics={"validation": m["validation"], "walk_forward": wf,
                                             "research_passed": gate.passed, "research_reasons": gate.reasons})
        if not gate.passed:
            self.repo.transition(st.id, SS.ELIMINATED, self.AGENT, reason="; ".join(gate.reasons))
            return {"passed": False, "stage": "research", "reasons": gate.reasons, "fitness": fitness}
        dup = self.find_duplicate(st, panel, splits, cache)
        if dup:
            reason = f"duplicate: trades like {dup[0]} (correlation {dup[1]:.3f})"
            self.repo.update(st.id, validation_metrics={**self.repo.get(st.id).validation_metrics,
                                                        "duplicate_of": dup[0]})
            self.repo.transition(st.id, SS.ELIMINATED, self.AGENT, reason=reason)
            return {"passed": False, "stage": "duplicate", "reasons": [reason], "fitness": fitness}
        self.repo.transition(st.id, SS.VALIDATION, self.AGENT, detail={"fitness": fitness})
        # Final holdout - read here only, never returned to the generator as a score.
        a, b = splits.test
        tw = res.window(a, b)
        test = tw.metrics()
        self.repo.record_run(st.id, "test", a, b, test, tw.equity_curve(), exp)
        hg = holdout_gate(test, self.cfg.validation)
        vm = dict(self.repo.get(st.id).validation_metrics)
        vm.update(test=test, holdout_passed=hg.passed, holdout_reasons=hg.reasons)
        self.repo.update(st.id, validation_metrics=vm)
        if not hg.passed:
            self.repo.transition(st.id, SS.ELIMINATED, self.AGENT, reason="holdout: " + "; ".join(hg.reasons))
            return {"passed": False, "stage": "holdout", "reasons": hg.reasons, "fitness": fitness}
        return {"passed": True, "stage": "validated", "fitness": fitness}

    def forward_metrics(self, st: Strategy, panel: Panel, start: date, end: date,
                        cache: BacktestCache) -> dict:
        res = cache.get(st, panel, self.costs).window(start, end)
        m = res.metrics()
        m["score"] = round(M.score(m), 4)
        return m

    def is_qualified(self, m: dict) -> Tuple[bool, List[str]]:
        p = self.cfg.paper_trading
        r = []
        if m["days"] < p.min_forward_days:
            r.append(f"forward days {m['days']} < {p.min_forward_days}")
        if m["num_trades"] < p.min_forward_trades:
            r.append(f"forward trades {m['num_trades']} < {p.min_forward_trades}")
        if m["sharpe"] < p.min_forward_sharpe:
            r.append(f"forward sharpe {m['sharpe']:.2f} < {p.min_forward_sharpe}")
        if m["max_drawdown"] > p.max_forward_drawdown:
            r.append(f"forward drawdown {m['max_drawdown']:.1%} > {p.max_forward_drawdown:.0%}")
        return not r, r

    @staticmethod
    def is_failing(m: dict, max_dd: float) -> bool:
        """A failing evaluation (one data point toward elimination - never sufficient alone)."""
        if m["days"] < 10:
            return False
        return m["sharpe"] < 0 or m["max_drawdown"] > max_dd or m["total_return"] < -0.05

    def evaluate_forward(self, st: Strategy, panel: Panel, as_of: date, cache: BacktestCache) -> dict:
        m = self.forward_metrics(st, panel, st.paper_start, as_of, cache)
        ok, reasons = self.is_qualified(m)
        failing = self.is_failing(m, self.cfg.paper_trading.max_forward_drawdown)
        fail_streak = st.fail_streak + 1 if failing else 0
        self.repo.update(st.id, paper_metrics={**m, "qualified": ok, "qualification_gaps": reasons,
                                               "failing": failing, "as_of": str(as_of)},
                         fail_streak=fail_streak)
        if st.status == SS.PAPER_TRADING and m["days"] >= self.cfg.paper_trading.min_forward_days:
            self.repo.transition(st.id, SS.PERFORMANCE_EVALUATION, self.AGENT,
                                 detail={"forward_days": m["days"]})
        return {"metrics": m, "qualified": ok, "failing": failing, "fail_streak": fail_streak}


# =========================================================================== evolution
@dataclass
class GenerationRequest:
    op: str                    # random | mutation | crossover | regime
    parents: List[Strategy]
    family: Optional[str] = None


class EvolutionEngine:
    AGENT = "evolution"

    def __init__(self, repo: StrategyRepository, cfg: AppConfig):
        self.repo = repo
        self.cfg = cfg

    # ---------------------------------------------------------------- planning
    def elites(self) -> List[Strategy]:
        """Best strategies by research fitness that passed the research gate (any status), so
        successful characteristics are preserved even after the strategy itself is retired."""
        pool = [s for s in self.repo.all()
                if s.fitness is not None and (s.validation_metrics or {}).get("research_passed")
                and not s.validation_metrics.get("duplicate_of")]
        pool.sort(key=lambda s: s.fitness, reverse=True)
        return pool[: self.cfg.evolution.elite_count]

    def family_weights(self, regime: str) -> Dict[str, float]:
        """Families that passed validation more often under the current regime get more draws."""
        summary = self.repo.learning_summary()["by_regime_family"]
        w = {}
        for fam in FAMILIES:
            d = summary.get(f"{regime}|{fam}")
            w[fam] = 1.0 + (4.0 * d["pass_rate"] if d and d["total"] >= 3 else 0.5)
        return w

    def plan(self, regime: str, rng: random.Random, n: Optional[int] = None) -> List[GenerationRequest]:
        n = n or self.cfg.evolution.population_size
        e = self.cfg.evolution
        elites = self.elites()
        weights = self.family_weights(regime)
        fams, wts = list(weights), list(weights.values())
        reqs: List[GenerationRequest] = []
        for _ in range(n):
            x = rng.random()
            if elites and x < e.mutation_rate:
                reqs.append(GenerationRequest("mutation", [rng.choice(elites)]))
            elif len(elites) >= 2 and x < e.mutation_rate + e.crossover_rate:
                reqs.append(GenerationRequest("crossover", rng.sample(elites, 2)))
            elif x < e.mutation_rate + e.crossover_rate + e.random_rate:
                reqs.append(GenerationRequest("random", [], rng.choice(FAMILIES)))
            else:
                reqs.append(GenerationRequest("regime", [], rng.choices(fams, wts)[0]))
        return reqs

    def next_generation(self) -> int:
        st = self.repo.db.get_state("generation") or {"n": 0}
        n = int(st["n"]) + 1
        self.repo.db.set_state("generation", {"n": n})
        return n

    def challenger_capacity(self) -> int:
        active = self.repo.by_status(SS.PAPER_TRADING, SS.PERFORMANCE_EVALUATION)
        return max(0, self.cfg.evolution.max_challengers - len(active))

    def admit_validated(self, as_of: date) -> List[str]:
        """Move validated strategies into paper trading, best research fitness first, up to capacity."""
        queue = sorted(self.repo.by_status(SS.VALIDATION), key=lambda s: s.fitness or -99, reverse=True)
        admitted = []
        for st in queue[: self.challenger_capacity()]:
            self.repo.update(st.id, paper_start=as_of)
            self.repo.transition(st.id, SS.PAPER_TRADING, self.AGENT, detail={"paper_start": str(as_of)})
            admitted.append(st.id)
        return admitted

    # ---------------------------------------------------------------- elimination
    def eliminate_failing(self, as_of: date) -> List[Tuple[str, str]]:
        p = self.cfg.paper_trading
        out = []
        for st in self.repo.by_status(SS.PAPER_TRADING, SS.PERFORMANCE_EVALUATION):
            pm = st.paper_metrics or {}
            days = (as_of - st.paper_start).days if st.paper_start else 0
            hard = pm.get("days", 0) >= 10 and pm.get("max_drawdown", 0) > 2 * p.max_forward_drawdown
            consistent = st.fail_streak >= p.elimination_fail_streak and days >= p.min_days_before_elimination
            if hard or consistent:
                why = (f"forward drawdown {pm.get('max_drawdown', 0):.1%} exceeded 2x limit" if hard else
                       f"failed {st.fail_streak} consecutive forward evaluations over {days} days "
                       f"(sharpe {pm.get('sharpe', 0):.2f}, return {pm.get('total_return', 0):.2%})")
                self.repo.transition(st.id, SS.ELIMINATED, self.AGENT, reason=why, detail={"paper_metrics": pm})
                out.append((st.id, why))
        return out

    # ---------------------------------------------------------------- champion
    def select_champion(self, panel: Panel, as_of: date, evaluator: StrategyEvaluator,
                        cache: BacktestCache) -> Dict[str, object]:
        p = self.cfg.paper_trading
        decision: Dict[str, object] = {"action": "hold", "champion": None, "notes": []}
        champ = self.repo.champion()

        # 1) champion deterioration -> hold cash until a qualified replacement exists
        if champ is not None:
            recent_start = champ.paper_start
            cm = evaluator.forward_metrics(champ, panel, recent_start, as_of, cache)
            self.repo.update(champ.id, paper_metrics={**(champ.paper_metrics or {}), "champion_forward": cm})
            if cm["days"] >= 10 and cm["max_drawdown"] > p.champion_max_drawdown:
                self.repo.transition(champ.id, SS.RETIRED, self.AGENT,
                                     reason=f"champion drawdown {cm['max_drawdown']:.1%} > {p.champion_max_drawdown:.0%}")
                decision["notes"].append(f"champion {champ.id} retired for drawdown; holding cash")
                decision["action"] = "demoted"
                champ = None

        # 2) challengers compete on the SAME forward window as the champion
        best: Optional[Tuple[float, Strategy]] = None
        for st in self.repo.by_status(SS.PERFORMANCE_EVALUATION):
            if st.suspended:
                continue
            m = evaluator.forward_metrics(st, panel, st.paper_start, as_of, cache)
            ok, _ = evaluator.is_qualified(m)
            if champ is not None:
                cm = evaluator.forward_metrics(champ, panel, st.paper_start, as_of, cache)
                bar = cm["score"] + p.champion_margin * max(abs(cm["score"]), 1.0)
            else:
                bar = p.champion_margin  # must beat holding cash (score 0) by the margin
            beats = ok and m["score"] > bar
            streak = st.win_streak + 1 if beats else 0
            self.repo.update(st.id, win_streak=streak)
            if beats and streak >= p.confirmations_required and (best is None or m["score"] > best[0]):
                best = (m["score"], st)

        if best is not None:
            new = best[1]
            if champ is not None:
                self.repo.transition(champ.id, SS.RETIRED, self.AGENT, reason=f"replaced by {new.id}")
            self.repo.transition(new.id, SS.CHAMPION, self.AGENT, detail={"score": best[0]})
            self.repo.update(new.id, win_streak=0)
            decision.update(action="promoted", champion=new.id, previous=champ.id if champ else None,
                            score=best[0])
        else:
            decision["champion"] = champ.id if champ else None
            if champ is None:
                decision["notes"].append("no qualified strategy - holding cash")
        return decision
