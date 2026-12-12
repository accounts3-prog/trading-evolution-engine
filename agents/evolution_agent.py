"""AGENT 5 - Evolution. Coordinates the strategy population and champion/challenger contest.

It never touches risk infrastructure: it has no RiskManager reference and does not import
the risk package (asserted by tests/test_agent_isolation.py).
"""
from __future__ import annotations

import random
from datetime import date
from typing import Dict

from agents.base import BaseAgent
from agents.strategy_generation_agent import StrategyGenerationAgent
from config.settings import AppConfig
from database.database import Database
from database.models import ResearchReport
from engine.evolution_engine import BacktestCache, EvolutionEngine, StrategyEvaluator
from engine.strategy_engine import Panel
from engine.strategy_repository import StrategyRepository


class EvolutionAgent(BaseAgent):
    name = "evolution"

    def __init__(self, db: Database, repo: StrategyRepository, cfg: AppConfig,
                 generator: StrategyGenerationAgent, evaluator: StrategyEvaluator, notifier):
        super().__init__(db)
        self.repo = repo
        self.cfg = cfg
        self.engine = EvolutionEngine(repo, cfg)
        self.generator = generator
        self.evaluator = evaluator
        self.notifier = notifier

    def manage_population(self, panel: Panel, as_of: date, cache: BacktestCache) -> Dict[str, object]:
        def work():
            eliminated = self.engine.eliminate_failing(as_of)
            for sid, why in eliminated:
                self.notifier.notify("info", "elimination", f"Strategy {sid} eliminated: {why}")
            decision = self.engine.select_champion(panel, as_of, self.evaluator, cache)
            if decision["action"] == "promoted":
                self.notifier.notify("warning", "champion",
                                     f"New champion {decision['champion']} (score {decision['score']:.2f}); "
                                     f"previous: {decision.get('previous') or 'cash'}")
            elif decision["action"] == "demoted":
                self.notifier.notify("warning", "performance", "; ".join(decision["notes"]))
            admitted = self.engine.admit_validated(as_of)
            self.decide(f"population managed: {len(eliminated)} eliminated, champion action={decision['action']}, "
                        f"{len(admitted)} admitted to paper trading",
                        {"eliminated": eliminated, "champion": decision, "admitted": admitted})
            return {"eliminated": eliminated, "champion": decision, "admitted": admitted}
        return self.run("manage population", work) or {}

    def breed(self, regime: str, rng: random.Random) -> Dict[str, object]:
        def work():
            reqs = self.engine.plan(regime, rng)
            gen = self.engine.next_generation()
            created = self.generator.generate(reqs, gen, regime, rng)
            ops = {}
            for r in reqs:
                ops[r.op] = ops.get(r.op, 0) + 1
            self.decide(f"generation {gen}: requested {len(reqs)} ({ops}), created {len(created)}",
                        {"generation": gen, "ops": ops, "created": created})
            return {"generation": gen, "created": created, "ops": ops}
        return self.run("breed new generation", work) or {}

    def admit(self, as_of: date):
        return self.run("admit validated", self.engine.admit_validated, as_of) or []

    def learning_report(self, as_of: date, regime: str) -> dict:
        summary = self.repo.learning_summary()
        fams = summary["by_family"]
        best = sorted(((v["pass_rate"], k) for k, v in fams.items() if v["total"] >= 3), reverse=True)
        worked = [f"{k} ({r:.0%} pass rate)" for r, k in best[:3] if r > 0]
        failed = sorted(summary["top_failure_reasons"].items(), key=lambda kv: -kv[1])[:5]
        text = (f"As of {as_of} (regime {regime}). Worked best: {', '.join(worked) or 'nothing yet'}. "
                f"Most common failure reasons: " + "; ".join(f"{k} x{n}" for k, n in failed))
        with self.db.session() as s:
            s.add(ResearchReport(kind="evolution", title=f"Evolution learning summary {as_of}", summary=text,
                                 regime=regime, payload={**summary, "counts": self.repo.counts()}))
        return summary
