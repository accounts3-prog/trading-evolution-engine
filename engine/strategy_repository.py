"""Persistent research memory for strategies: creation, lifecycle transitions, history."""
from __future__ import annotations

import logging
from datetime import date
from typing import Dict, Iterable, List, Optional

from sqlalchemy import func, select

from database.database import Database
from database.models import BacktestRun, Strategy, StrategyEvent, StrategyStatus as SS, utcnow
from engine.strategy_engine import (describe, fingerprint, indicators_used, make_strategy_id,
                                    validate_genome)

log = logging.getLogger(__name__)

# Allowed lifecycle transitions. Anything else is a programming error and is refused.
TRANSITIONS: Dict[str, set] = {
    SS.GENERATED: {SS.BACKTESTING, SS.ELIMINATED},
    SS.BACKTESTING: {SS.VALIDATION, SS.ELIMINATED},
    SS.VALIDATION: {SS.PAPER_TRADING, SS.ELIMINATED},
    SS.PAPER_TRADING: {SS.PERFORMANCE_EVALUATION, SS.ELIMINATED},
    SS.PERFORMANCE_EVALUATION: {SS.CHAMPION, SS.ELIMINATED, SS.PAPER_TRADING},
    SS.CHAMPION: {SS.RETIRED},
    SS.RETIRED: set(),
    SS.ELIMINATED: set(),
}


class StrategyRepository:
    def __init__(self, db: Database):
        self.db = db

    # ------------------------------------------------------------------ create
    def exists_blocking(self, fp: str, regime: str) -> bool:
        """True if an identical (to 2 significant digits) strategy is already being tracked, or
        has already failed under the same market regime."""
        with self.db.session() as s:
            rows = s.execute(select(Strategy.status, Strategy.regime_at_creation)
                             .where(Strategy.fingerprint == fp)).all()
        for status, reg in rows:
            if status != SS.ELIMINATED or reg == regime:
                return True
        return False

    def add(self, genome: dict, generation: int, parents: List[str], origin: str, regime: str,
            agent: str = "strategy_generation") -> Optional[Strategy]:
        g = validate_genome(genome)
        fp = fingerprint(g)
        if self.exists_blocking(fp, regime):
            return None
        sid = make_strategy_id(g, generation)
        desc, entry, exit_ = describe(g)
        config = {"genome": g, "entry_conditions": entry, "exit_conditions": exit_,
                  "indicators": indicators_used(g), "position_sizing": g["sizing"]}
        with self.db.session() as s:
            if s.get(Strategy, sid):
                return None
            st = Strategy(id=sid, generation=generation, parent_ids=list(parents), family=g["family"],
                          origin=origin, description=desc, config=config, fingerprint=fp,
                          status=SS.GENERATED, regime_at_creation=regime)
            s.add(st)
            s.flush()
            s.add(StrategyEvent(strategy_id=sid, event="generated", to_status=SS.GENERATED, agent=agent,
                                detail={"origin": origin, "parents": parents, "regime": regime}))
        return st

    # ------------------------------------------------------------------ read
    def get(self, sid: str) -> Optional[Strategy]:
        with self.db.session() as s:
            return s.get(Strategy, sid)

    def by_status(self, *statuses: str) -> List[Strategy]:
        with self.db.session() as s:
            return list(s.execute(select(Strategy).where(Strategy.status.in_(statuses))
                                  .order_by(Strategy.created_at)).scalars())

    def all(self) -> List[Strategy]:
        with self.db.session() as s:
            return list(s.execute(select(Strategy)).scalars())

    def counts(self) -> Dict[str, int]:
        with self.db.session() as s:
            return dict(s.execute(select(Strategy.status, func.count()).group_by(Strategy.status)).all())

    def champion(self) -> Optional[Strategy]:
        rows = self.by_status(SS.CHAMPION)
        return rows[0] if rows else None

    # ------------------------------------------------------------------ write
    def transition(self, sid: str, to: str, agent: str, detail: Optional[dict] = None,
                   reason: Optional[str] = None) -> None:
        with self.db.session() as s:
            st = s.get(Strategy, sid)
            if st is None:
                raise KeyError(sid)
            if to not in TRANSITIONS[st.status]:
                raise ValueError(f"illegal transition {st.status} -> {to} for {sid}")
            frm = st.status
            st.status = to
            if to == SS.ELIMINATED:
                st.elimination_reason = reason or "unspecified"
            if to == SS.RETIRED:
                st.elimination_reason = reason
            st.updated_at = utcnow()
            s.add(StrategyEvent(strategy_id=sid, event=to.lower(), from_status=frm, to_status=to,
                                agent=agent, detail={**(detail or {}), **({"reason": reason} if reason else {})}))
        log.info("strategy %s: %s -> %s %s", sid, frm, to, f"({reason})" if reason else "")

    def update(self, sid: str, **fields) -> None:
        with self.db.session() as s:
            st = s.get(Strategy, sid)
            for k, v in fields.items():
                setattr(st, k, v)

    def event(self, sid: str, event: str, agent: str, detail: Optional[dict] = None) -> None:
        with self.db.session() as s:
            s.add(StrategyEvent(strategy_id=sid, event=event, agent=agent, detail=detail or {}))

    def record_run(self, sid: str, kind: str, start: date, end: date, metrics: dict,
                   equity_curve: list, experiment: dict) -> None:
        with self.db.session() as s:
            s.add(BacktestRun(strategy_id=sid, kind=kind, start=start, end=end, metrics=metrics,
                              equity_curve=equity_curve, experiment=experiment))

    def set_suspended(self, sid: str, suspended: bool, agent: str) -> None:
        self.update(sid, suspended=suspended)
        self.event(sid, "suspended" if suspended else "unsuspended", agent)

    def learning_summary(self) -> Dict[str, dict]:
        """What worked and what failed, by family / origin / creation regime."""
        rows = self.all()
        out: Dict[str, dict] = {"by_family": {}, "by_origin": {}, "by_regime_family": {}, "top_failure_reasons": {}}

        def bump(table: dict, key: str, st: Strategy):
            d = table.setdefault(key, {"total": 0, "passed_validation": 0, "eliminated": 0, "fitness_sum": 0.0,
                                       "fitness_n": 0})
            d["total"] += 1
            if st.status in (SS.PAPER_TRADING, SS.PERFORMANCE_EVALUATION, SS.CHAMPION, SS.RETIRED) or st.paper_start:
                d["passed_validation"] += 1
            if st.status == SS.ELIMINATED:
                d["eliminated"] += 1
            if st.fitness is not None:
                d["fitness_sum"] += st.fitness
                d["fitness_n"] += 1

        for st in rows:
            if not (st.validation_metrics or {}).get("duplicate_of"):   # a copy says nothing about its family
                bump(out["by_family"], st.family, st)
                bump(out["by_origin"], st.origin, st)
                bump(out["by_regime_family"], f"{st.regime_at_creation}|{st.family}", st)
            if st.status == SS.ELIMINATED and st.elimination_reason:
                key = st.elimination_reason.split(";")[0].split(":")[0][:60]
                key = "".join(ch for ch in key if not ch.isdigit()).strip()
                out["top_failure_reasons"][key] = out["top_failure_reasons"].get(key, 0) + 1
        for table in ("by_family", "by_origin", "by_regime_family"):
            for d in out[table].values():
                d["pass_rate"] = round(d["passed_validation"] / d["total"], 3) if d["total"] else 0.0
                d["mean_fitness"] = round(d["fitness_sum"] / d["fitness_n"], 3) if d["fitness_n"] else None
                del d["fitness_sum"], d["fitness_n"]
        return out


def ids(rows: Iterable[Strategy]) -> List[str]:
    return [r.id for r in rows]
