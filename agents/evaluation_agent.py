"""AGENT 3 - Strategy Evaluation. Independent of generation: it alone reads the test holdout."""
from __future__ import annotations

from datetime import date
from typing import Dict, List

from agents.base import BaseAgent
from config.settings import AppConfig
from database.database import Database
from database.models import ResearchReport, StrategyStatus as SS
from engine.evolution_engine import BacktestCache, StrategyEvaluator
from engine.strategy_engine import Panel
from engine.strategy_repository import StrategyRepository
from engine.validation_engine import Splits


class EvaluationAgent(BaseAgent):
    name = "evaluation"

    def __init__(self, db: Database, repo: StrategyRepository, cfg: AppConfig):
        super().__init__(db)
        self.repo = repo
        self.evaluator = StrategyEvaluator(repo, cfg)

    def evaluate_candidates(self, panel: Panel, splits: Splits, cache: BacktestCache) -> Dict[str, list]:
        def work():
            passed, failed = [], []
            for st in self.repo.by_status(SS.GENERATED):
                self.heartbeat()
                r = self.evaluator.evaluate_research(st, panel, splits, cache)
                (passed if r["passed"] else failed).append({"id": st.id, **r})
            if passed or failed:
                summary = f"Evaluated {len(passed) + len(failed)} candidates: {len(passed)} validated, {len(failed)} eliminated."
                with self.db.session() as s:
                    s.add(ResearchReport(kind="evaluation", title="Candidate evaluation", summary=summary,
                                         payload={"passed": passed, "failed": failed[:50], "splits": splits.as_dict()}))
                self.decide(summary, {"passed": [p["id"] for p in passed]})
            return {"passed": passed, "failed": failed}
        return self.run("evaluate candidates", work) or {"passed": [], "failed": []}

    def evaluate_paper(self, panel: Panel, as_of: date, cache: BacktestCache) -> List[dict]:
        def work():
            out = []
            for st in self.repo.by_status(SS.PAPER_TRADING, SS.PERFORMANCE_EVALUATION):
                self.heartbeat()
                r = self.evaluator.evaluate_forward(st, panel, as_of, cache)
                out.append({"id": st.id, "qualified": r["qualified"], "failing": r["failing"],
                            "fail_streak": r["fail_streak"], "days": r["metrics"]["days"],
                            "sharpe": r["metrics"]["sharpe"], "return": r["metrics"]["total_return"]})
            if out:
                self.decide(f"forward-evaluated {len(out)} paper strategies",
                            {"qualified": [x["id"] for x in out if x["qualified"]]})
            return out
        return self.run("evaluate paper trading", work) or []
