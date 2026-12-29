"""Wires all components together and runs them on a schedule (paper) or a simulated clock.

Paper mode    : AlpacaPaperBroker + AlpacaMarketData, APScheduler cron jobs in US/Eastern.
Simulation    : SimulatedBroker + SyntheticMarketData, deterministic day-by-day loop. Used for
                offline verification of the whole pipeline without credentials.
"""
from __future__ import annotations

import functools
import hashlib
import logging
import random
import signal
import threading
import time
from datetime import date, datetime, time as dtime, timedelta, timezone
from typing import Dict, List, Optional
from zoneinfo import ZoneInfo

from agents.evaluation_agent import EvaluationAgent
from agents.evolution_agent import EvolutionAgent
from agents.llm import LLMAdvisor
from agents.market_research_agent import MarketResearchAgent
from agents.risk_agent import RiskAgent
from agents.strategy_generation_agent import StrategyGenerationAgent
from agents.supervisor_agent import SupervisorAgent
from config.settings import DATA_DIR, RISK_FILES, US, AppConfig, Secrets, check_separate_credentials
from database.database import Database
from database.models import AgentStatus, ResearchReport, StrategyStatus as SS
from engine.backtesting_engine import build_panel
from engine.broker import AlpacaPaperBroker, Broker, ClockInfo, SimulatedBroker, connect_paper_broker
from engine.evolution_engine import BacktestCache
from engine.execution_engine import ExecutionEngine
from engine.market_data import (AlpacaCryptoData, AlpacaMarketData, MarketDataProvider, MarketDataStore,
                                SyntheticMarketData, check_quality, data_hash)
from engine.strategy_repository import StrategyRepository
from engine.universe import select_universe
from engine.validation_engine import make_splits
from notifications.notifier import Notifier
from risk.risk_manager import RiskManager

log = logging.getLogger(__name__)
ET = ZoneInfo("America/New_York")
BAR_COMPLETE = dtime(16, 15)     # US/Eastern; regular close plus settling time
CRYPTO_SETTLE = timedelta(minutes=5)   # crypto days end at midnight UTC
CATCH_UP_SECONDS = 120
CATCH_UP_GRACE = 6               # minutes after a scheduled time before a job counts as missed (scheduler grace is 5)
LAST_LATE_EXECUTION = {"us_equity": dtime(15, 45), "crypto": dtime(23, 0)}   # in the bot's own time zone


def _exclusive(fn):
    """Daily jobs never overlap, so a scheduled run and a catch-up run cannot both do the same work."""
    @functools.wraps(fn)
    def wrapped(self, *a, **k):
        with self._daily_lock:
            return fn(self, *a, **k)
    return wrapped


class TradingEvolutionEngine:
    def __init__(self, cfg: AppConfig, secrets: Secrets, db: Database, broker: Broker,
                 provider: MarketDataProvider, risk: Optional[RiskManager] = None,
                 notifier: Optional[Notifier] = None, seed: int = 42,
                 clock_fn=lambda: datetime.now(timezone.utc), kill_switch=None):
        self.cfg, self.secrets, self.db = cfg, secrets, db
        self.broker, self.provider = broker, provider
        self.clock_fn = clock_fn
        self.tz = timezone.utc if cfg.is_crypto else ET      # defines what "today" is
        self._claim_database()
        self.mode = broker.mode
        self.notifier = notifier or Notifier(db, secrets)
        self.store = MarketDataStore(db, provider)
        self.now_naive = lambda: clock_fn().astimezone(timezone.utc).replace(tzinfo=None)
        if risk is None:
            ks = kill_switch or DATA_DIR / ("EMERGENCY_STOP_SIM" if broker.mode == "simulation" else "EMERGENCY_STOP")
            risk = RiskManager(db, limits_path=RISK_FILES[cfg.asset_class], kill_switch=ks, now_fn=self.now_naive)
        if risk.limits.asset_class != cfg.asset_class:
            raise RuntimeError("risk limits file is for a different market")
        self.risk = risk
        self.repo = StrategyRepository(db)
        self.rng = random.Random(seed)
        llm = LLMAdvisor(cfg.agents, secrets) if cfg.agents.llm_enabled else None

        self.execution = ExecutionEngine(db, broker, self.risk, self.store, cfg, self.notifier, self.universe,
                                         now_fn=self.now_naive)
        # --- the six agents ---
        self.research = MarketResearchAgent(db, cfg, llm)
        self.generator = StrategyGenerationAgent(db, self.repo, llm)
        self.evaluation = EvaluationAgent(db, self.repo, cfg)
        self.risk_agent = RiskAgent(db, self.risk, broker, self.notifier,
                                    on_emergency=lambda why: self.execution.cancel_all_open_orders(why))
        self.evolution = EvolutionAgent(db, self.repo, cfg, self.generator, self.evaluation.evaluator, self.notifier)
        self.supervisor = SupervisorAgent(db, broker, self.risk, self.notifier,
                                          lambda: self.store.last_day(cfg.universe.benchmark),
                                          restart_hook=self._ensure_jobs, clock_fn=clock_fn)
        self.scheduler = None
        self._stop = threading.Event()
        self._daily_lock = threading.RLock()
        self._retry_at: Dict[str, datetime] = {}
        self._last_snapshot = 0.0
        db.set_state("engine", {"mode": self.mode, "risk_limits_sha256": self.risk.limits_hash,
                                "started": datetime.now(timezone.utc).isoformat()})

    # ------------------------------------------------------------------ factories
    @classmethod
    def for_paper(cls, cfg: AppConfig, secrets: Secrets, db: Database) -> "TradingEvolutionEngine":
        check_separate_credentials(secrets)
        broker = connect_paper_broker(cfg, secrets)           # verifies paper account or raises
        key, sec = secrets.alpaca_api_key.get_secret_value(), secrets.alpaca_secret_key.get_secret_value()
        provider = AlpacaCryptoData(key, sec) if cfg.is_crypto else AlpacaMarketData(key, sec, cfg.data.feed)
        engine = cls(cfg, secrets, db, broker, provider)
        engine._reserve_excess_capital()
        return engine

    # ------------------------------------------------------------------ helpers
    def _reserve_excess_capital(self) -> None:
        """Fix, once per database, how much of the paper account is ignored. It is tied to the account:
        applying it to another one, or on top of full-balance history, would look like a huge loss or gain."""
        limit = self.cfg.execution.capital_limit_usd
        rec = self.db.get_state("capital")
        if not limit and not rec:
            return
        acct = self.broker.get_account()
        ident = hashlib.sha256(acct.account_number.encode()).hexdigest()[:12]
        if rec is None:
            reserved = max(0.0, acct.equity - limit)
            if reserved and self.db.get_state("initial_equity"):
                raise RuntimeError("this database already has history for the full account balance. Rename the "
                                   f"folder {DATA_DIR} and start again with a fresh record.")
            rec = {"account": ident, "limit": limit, "reserved": reserved}
            self.db.set_state("capital", rec)
        if rec["account"] != ident or rec["limit"] != limit:
            raise RuntimeError("the Alpaca account or capital_limit_usd changed since this database was created. "
                               f"Rename the folder {DATA_DIR} and start again with a fresh record.")
        self.broker.reserved_cash = float(rec["reserved"])
        if rec["reserved"]:
            log.info("using $%.0f of the account; $%.0f is ignored", limit, rec["reserved"])

    def _claim_database(self) -> None:
        """One database belongs to one market for good, so the two bots can never mix state."""
        owner = (self.db.get_state("market") or {}).get("asset_class")
        if owner is None and self.db.get_state("engine"):
            owner = US                                        # created before the crypto bot existed
        if owner not in (None, self.cfg.asset_class):
            raise RuntimeError(f"this database belongs to the {owner} bot - check DATABASE_URL")
        self.db.set_state("market", {"asset_class": self.cfg.asset_class})

    def universe(self) -> List[str]:
        u = self.db.get_state("universe")
        return list(u["symbols"]) if u and u.get("symbols") else list(self.cfg.universe.candidates)

    def last_closed_day(self) -> date:
        """Latest date whose daily bar can be complete. Before the close, today's bar is still forming:
        using it would feed partial prices to research and make the evening cycle look already done."""
        if self.cfg.is_crypto:
            return (self.clock_fn().astimezone(timezone.utc) - CRYPTO_SETTLE).date() - timedelta(days=1)
        now = self.clock_fn().astimezone(ET)
        return now.date() if now.time() >= BAR_COMPLETE else now.date() - timedelta(days=1)

    def _load(self, as_of: date):
        return self.store.load(self.universe(), start=as_of - timedelta(days=self.cfg.universe.history_days * 2),
                               end=as_of)

    # ------------------------------------------------------------------ jobs
    @_exclusive
    def job_data_refresh(self, as_of: Optional[date] = None) -> dict:
        as_of = as_of or self.last_closed_day()
        self.store.refresh(self.cfg.universe.candidates, as_of, self.cfg.universe.history_days)
        bars = self.store.load(self.cfg.universe.candidates, end=as_of)
        tradable = None
        if isinstance(self.broker, AlpacaPaperBroker):
            try:
                tradable = self.broker.get_tradable_assets()
            except Exception as exc:  # noqa: BLE001
                log.warning("asset list unavailable (%s); skipping tradability filter", type(exc).__name__)
        sel = select_universe(self.cfg.universe, bars, tradable)
        q = check_quality({s: bars[s] for s in sel.symbols if s in bars}, as_of,
                          self.risk.limits.max_bar_age_days, self.cfg.universe.benchmark)
        self.db.set_state("universe", {"symbols": sel.symbols, "rejected": sel.rejected, "as_of": str(as_of),
                                       "quality_ok": q.ok, "quality_issues": q.issues[:20]})
        if not q.ok:
            self.notifier.notify("warning", "system_failure", "Data quality issues: " + "; ".join(q.issues[:5]))
        return {"symbols": sel.symbols, "quality_ok": q.ok}

    @_exclusive
    def job_research_cycle(self, as_of: Optional[date] = None, force: bool = False) -> dict:
        as_of = as_of or self.last_closed_day()
        bars = self._load(as_of)
        bench = self.cfg.universe.benchmark
        if bench not in bars:
            log.warning("research skipped: no benchmark data")
            return {"skipped": "no data"}
        last_bar = bars[bench].index.max()
        prev = (self.db.get_state("last_research") or {}).get("bar")
        if not force and prev == str(last_bar):
            return {"skipped": "no new bar since last research cycle"}
        t0 = time.time()
        panel = build_panel(bars, bench)
        splits = make_splits(panel["close"].index, self.cfg.validation)
        cache = BacktestCache(data_hash(bars))
        market = self.research.run_cycle(bars, last_bar) or {}
        regime = market.get("regime", "unknown")
        fwd = self.evaluation.evaluate_paper(panel, last_bar, cache)
        pop = self.evolution.manage_population(panel, last_bar, cache)
        bred = self.evolution.breed(regime, self.rng)
        ev = self.evaluation.evaluate_candidates(panel, splits, cache)
        admitted = self.evolution.admit(last_bar)
        self.evolution.learning_report(last_bar, regime)
        self.db.set_state("last_research", {"bar": str(last_bar), "ts": datetime.now(timezone.utc).isoformat(),
                                            "seconds": round(time.time() - t0, 1)})
        return {"regime": regime, "forward": len(fwd), "population": pop, "generation": bred.get("generation"),
                "created": len(bred.get("created", [])), "validated": len(ev["passed"]),
                "admitted": len(admitted) + len(pop.get("admitted", []))}

    def execution_blocked(self) -> Optional[str]:
        sus = self.db.get_state("execution_suspended") or {}
        if sus.get("active"):
            return "supervisor suspension: " + "; ".join(sus.get("reasons", []))
        if self.risk.is_emergency():
            return "emergency stop engaged"
        return None

    @_exclusive
    def job_execution(self, now: Optional[datetime] = None) -> dict:
        now = now or self.clock_fn()
        session = str(now.astimezone(self.tz).date())
        if (self.db.get_state("last_execution") or {}).get("session") == session:
            # at most one rebalance per trading session, even across restarts
            return {"skipped": f"already executed for session {session}"}
        blocked = self.execution_blocked()
        if blocked:
            # Risk halts (non-emergency) still let the rebalance try risk-reducing sells; the
            # risk manager rejects everything else. Supervisor suspensions skip entirely.
            log.warning("execution skipped: %s", blocked)
            return {"skipped": blocked}
        champ = self.repo.champion()
        s = self.execution.rebalance(champ, now)
        if s.error is None:
            self.db.set_state("last_execution", {"session": session, "champion": s.champion,
                                                 "submitted": len(s.submitted), "rejected": len(s.rejected)})
        result = {"champion": s.champion, "submitted": len(s.submitted), "rejected": len(s.rejected),
                  "targets": s.targets, "error": s.error}
        log.info("execution: %s", result)
        return result

    def job_risk_monitor(self) -> Optional[dict]:
        m = self.risk_agent.monitor()
        if time.time() - self._last_snapshot > 300 or self.mode == "simulation":
            self.execution.snapshot()
            self._last_snapshot = time.time()
        return m

    def job_order_monitor(self) -> dict:
        return self.execution.monitor_orders()

    def job_supervisor(self) -> dict:
        return self.supervisor.check()

    @_exclusive
    def job_daily_report(self, as_of: Optional[date] = None) -> dict:
        as_of = as_of or self.clock_fn().astimezone(self.tz).date()
        a = self.broker.get_account()
        champ = self.repo.champion()
        counts = self.repo.counts()
        daily = a.equity / self.risk.daily_base(a) - 1 if a.equity > 0 else 0.0
        start_eq = (self.db.get_state("initial_equity") or {}).get("value", a.equity)
        with self.db.session() as s:
            from database.models import OrderRecord
            day0 = datetime.combine(as_of, datetime.min.time())
            todays = s.query(OrderRecord).filter(OrderRecord.created_at >= day0,
                                                 OrderRecord.created_at < day0 + timedelta(days=1)).all()
            orders = [{"symbol": o.symbol, "side": o.side, "qty": o.qty, "status": o.status} for o in todays]
        payload = {"equity": a.equity, "cash": a.cash, "daily_pnl_pct": daily, "total_pnl": a.equity - start_eq,
                   "champion": champ.id if champ else None, "strategy_counts": counts, "orders": orders,
                   "halt": self.risk.halt_status(), "health": self.db.get_state("health")}
        text = (f"{as_of}: equity ${a.equity:,.2f} ({daily:+.2%} today, ${a.equity - start_eq:+,.2f} total). "
                f"Champion: {champ.id if champ else 'none (cash)'}. Orders today: {len(orders)}. "
                f"Strategies: {counts}.")
        with self.db.session() as s:
            s.add(ResearchReport(kind="daily", title=f"Daily performance report {as_of}", summary=text, payload=payload))
        self.notifier.notify("info", "daily_summary", text)
        if abs(daily) > 0.015:
            self.notifier.notify("warning", "performance", f"Large daily move {daily:+.2%}")
        self._backup()
        return payload

    def _backup(self) -> None:
        if self.db.is_sqlite and self.mode != "simulation":
            self.db.backup(DATA_DIR / "backups")
            self.db.set_state("last_backup", {"ts": self.clock_fn().isoformat()})

    # ------------------------------------------------------------------ catch-up after sleep or downtime
    def job_catch_up(self) -> List[str]:
        """Do the daily work that was missed while the computer slept. Runs every two minutes and normally
        finds nothing to do. It calls the same jobs as the schedule, so every risk check, the emergency stop
        and the one-rebalance-per-session rule apply unchanged. Returns what it did."""
        with self._daily_lock:
            now = self.clock_fn()
            local = now.astimezone(ZoneInfo(self.cfg.schedule.timezone))
            done: List[str] = []
            if self._near_daily_jobs(local):
                return done                                  # the schedule is about to do it, or doing it
            bench = self.cfg.universe.benchmark
            due = self.last_closed_day()
            while not self.cfg.is_crypto and due.weekday() >= 5:
                due -= timedelta(days=1)
            last = self.store.last_day(bench)
            if (last is None or last < due) and self._may_try("data", now, minutes=5):
                self.job_data_refresh()                      # raises while offline; tried again in 5 minutes
                if self.store.last_day(bench) == last:       # holiday, or not published yet
                    self._retry_at["data"] = now + timedelta(hours=1)
                else:
                    done.append("data")
                    self.job_supervisor()                    # lifts a "stale data" suspension straight away
            last = self.store.last_day(bench)
            if last and (self.db.get_state("last_research") or {}).get("bar") != str(last) \
                    and self._may_try("research", now, minutes=30):
                self.job_research_cycle()
                done.append("research")
            if self._execution_missed(local) and self._may_try("execution", now, minutes=5):
                if "skipped" not in self.job_execution(now):
                    done.append("execution")
            backup = (self.db.get_state("last_backup") or {}).get("ts")
            if (backup is None or now - datetime.fromisoformat(backup) > timedelta(hours=25)) \
                    and self._may_try("backup", now, minutes=60):
                self._backup()
                done.append("backup")
            if done:
                log.info("caught up on missed work: %s", ", ".join(done))
            return done

    def _may_try(self, what: str, now: datetime, minutes: int) -> bool:
        if now < self._retry_at.get(what, now):
            return False
        self._retry_at[what] = now + timedelta(minutes=minutes)
        return True

    def _near_daily_jobs(self, local: datetime) -> bool:
        """From shortly before the scheduled data refresh until the research after it has had its turn. Also
        keeps research away from a daily bar that has closed but is not final yet."""
        def minutes(hhmm: str) -> int:
            h, m = hhmm.split(":")
            return int(h) * 60 + int(m)
        start = minutes(self.cfg.schedule.data_refresh) - 20
        length = minutes(self.cfg.schedule.evolution) + CATCH_UP_GRACE - start
        return (local.hour * 60 + local.minute - start) % 1440 < length

    def _execution_missed(self, local: datetime) -> bool:
        """Today's rebalance has not happened, its time has passed, and it is not too late to do it."""
        h, m = map(int, self.cfg.schedule.execution.split(":"))
        first = local.replace(hour=h, minute=m, second=0, microsecond=0) + timedelta(minutes=CATCH_UP_GRACE)
        if local < first or local.time() >= LAST_LATE_EXECUTION[self.cfg.asset_class]:
            return False
        session = local.date()
        if (self.db.get_state("last_execution") or {}).get("session") == str(session) or self.execution_blocked():
            return False
        if self.execution.has_orders_for(session):           # it was interrupted half-way: leave it for tomorrow
            return False
        return self.broker.get_clock().is_open               # also covers weekends, holidays and half days

    # ------------------------------------------------------------------ live scheduling
    def _job_specs(self):
        from apscheduler.triggers.cron import CronTrigger
        from apscheduler.triggers.interval import IntervalTrigger
        sc = self.cfg.schedule
        tz = ZoneInfo(sc.timezone)

        def cron(hhmm):
            h, m = hhmm.split(":")
            return CronTrigger(day_of_week="*" if self.cfg.is_crypto else "mon-fri", hour=int(h), minute=int(m), timezone=tz)
        return [
            ("data_refresh", self._safe(self.job_data_refresh), cron(sc.data_refresh)),
            ("research_cycle", self._safe(self.job_research_cycle), cron(sc.evolution)),
            ("execution", self._safe(self.job_execution), cron(sc.execution)),
            ("daily_report", self._safe(self.job_daily_report), cron(sc.daily_report)),
            ("risk_monitor", self._safe(self.job_risk_monitor), IntervalTrigger(seconds=sc.risk_monitor_seconds)),
            ("order_monitor", self._safe(self.job_order_monitor), IntervalTrigger(seconds=sc.order_monitor_seconds)),
            ("supervisor", self._safe(self.job_supervisor), IntervalTrigger(seconds=sc.supervisor_seconds)),
            ("catch_up", self._safe(self.job_catch_up), IntervalTrigger(seconds=CATCH_UP_SECONDS)),
        ]

    def _safe(self, fn):
        def wrapped(*a, **k):
            try:
                return fn(*a, **k)
            except Exception as exc:  # noqa: BLE001 - the supervisor sees agent errors in the DB
                log.exception("job %s failed: %s", fn.__name__, exc)
                from engine.broker import PaperVerificationError
                if isinstance(exc, PaperVerificationError):
                    self.notifier.notify("critical", "emergency", f"Paper account verification failed: {exc}")
                    from risk.emergency_shutdown import engage_emergency_stop
                    engage_emergency_stop(self.risk, f"paper verification failed: {exc}", "orchestrator")
                    self.stop()
        wrapped.__name__ = fn.__name__
        return wrapped

    def _ensure_jobs(self) -> List[str]:
        """Supervisor hook: re-add any scheduled job that disappeared."""
        if self.scheduler is None or not self.scheduler.running:
            return []
        present = {j.id for j in self.scheduler.get_jobs()}
        restarted = []
        for jid, fn, trig in self._job_specs():
            if jid not in present:
                self.scheduler.add_job(fn, trig, id=jid, coalesce=True, max_instances=1, misfire_grace_time=300)
                restarted.append(jid)
        return restarted

    def start(self, block: bool = True) -> None:
        from apscheduler.schedulers.background import BackgroundScheduler
        log.info("starting engine in %s mode", self.mode)
        acct = self.broker.get_account()
        if not self.db.get_state("initial_equity"):
            self.db.set_state("initial_equity", {"value": acct.equity, "ts": datetime.now(timezone.utc).isoformat()})
        self._recover()
        self.scheduler = BackgroundScheduler(timezone=ZoneInfo(self.cfg.schedule.timezone),
                                             job_defaults={"coalesce": True, "max_instances": 1,
                                                           "misfire_grace_time": 300})
        for jid, fn, trig in self._job_specs():
            self.scheduler.add_job(fn, trig, id=jid)
        self.scheduler.start()
        self.notifier.notify("info", "info", f"Engine started ({self.mode}); equity ${acct.equity:,.2f}")
        if not block:
            return
        for sig in (signal.SIGINT, signal.SIGTERM):
            try:
                signal.signal(sig, lambda *_: self.stop())
            except ValueError:
                pass
        while not self._stop.is_set():
            self._stop.wait(1.0)
        self._shutdown()

    def _recover(self) -> None:
        """After a restart: sync order statuses, refresh stale data, catch up a missed research cycle."""
        try:
            self.job_order_monitor()
        except Exception as exc:  # noqa: BLE001
            log.warning("order sync on startup failed: %s", exc)
        as_of = self.last_closed_day()
        last = self.store.last_day(self.cfg.universe.benchmark)
        if last is None or (as_of - last).days >= 1:
            self._safe(self.job_data_refresh)()
        self._safe(self.job_supervisor)()
        if not self.db.get_state("last_research") or self.store.last_day(self.cfg.universe.benchmark) and \
                (self.db.get_state("last_research") or {}).get("bar") != str(self.store.last_day(self.cfg.universe.benchmark)):
            threading.Thread(target=self._safe(self.job_research_cycle), daemon=True, name="catchup-research").start()

    def stop(self) -> None:
        self._stop.set()

    def _shutdown(self) -> None:
        log.info("graceful shutdown: waiting for running jobs")
        if self.scheduler:
            self.scheduler.shutdown(wait=True)
        with self.db.session() as s:
            for row in s.query(AgentStatus):
                row.status = "stopped"
                row.current_task = ""
        self.notifier.notify("info", "info", "Engine stopped gracefully")


# =========================================================================== simulation
class Simulation:
    """Day-by-day replay over synthetic data. Each simulated session:
         09:45 ET  execution at the day's open price
         16:00 ET  risk monitoring at the close, broker marks the close
         16:30 ET  data refresh (adds today's bar), research/evolution cycle, daily report
       Crypto: 00:30 UTC execution, 23:50 UTC monitoring, 00:05 UTC next day refresh/research.
    """

    def __init__(self, cfg: AppConfig, secrets: Secrets, db: Database, days: int = 60, seed: int = 7,
                 total_days: int = 1500, research_every: int = 1, kill_switch=None,
                 notifier: Optional[Notifier] = None):
        self.cfg = cfg
        self.provider = SyntheticMarketData(seed=seed, n_days=total_days, crypto=cfg.is_crypto)
        cal = list(self.provider.calendar)
        self.calendar = cal
        self.start_idx = len(cal) - days
        self.i = self.start_idx
        self.phase = "open"
        self.research_every = max(1, research_every)
        self.broker = SimulatedBroker(cfg.backtest.initial_capital, self._price, self._clock,
                                      cfg.backtest.slippage_bps,
                                      fee_bps=cfg.backtest.commission_bps if cfg.is_crypto else 0.0)
        self.engine = TradingEvolutionEngine(cfg, secrets, db, self.broker, self.provider, notifier=notifier,
                                             seed=seed, clock_fn=self._now, kill_switch=kill_switch)

    @property
    def today(self) -> date:
        return self.calendar[self.i]

    def _now(self) -> datetime:
        if self.cfg.is_crypto:
            midnight = datetime(self.today.year, self.today.month, self.today.day, tzinfo=timezone.utc)
            return midnight + {"open": timedelta(minutes=30), "close": timedelta(hours=23, minutes=50),
                               "after": timedelta(days=1, minutes=5)}[self.phase]
        hh, mm = (9, 45) if self.phase == "open" else (16, 30)
        return datetime(self.today.year, self.today.month, self.today.day, hh, mm, tzinfo=ET).astimezone(timezone.utc)

    def _clock(self) -> ClockInfo:
        return ClockInfo(is_open=self.phase in ("open", "close"), timestamp=self._now())

    def _price(self, symbol: str):
        df = self.provider._series(symbol)
        row = df.loc[self.today]
        return (float(row["open"]) if self.phase == "open" else float(row["close"])), self._now()

    def run(self, progress: bool = True) -> List[dict]:
        e = self.engine
        # seed history up to the day before the simulation starts
        self.phase = "after"
        e.store.refresh(self.cfg.universe.candidates, self.calendar[self.i - 1], self.cfg.universe.history_days)
        e.job_data_refresh(self.calendar[self.i - 1])
        e.db.set_state("initial_equity", {"value": self.cfg.backtest.initial_capital})
        e.job_research_cycle(self.calendar[self.i - 1], force=True)
        log_rows = []
        for n, self.i in enumerate(range(self.start_idx, len(self.calendar))):
            self.phase = "open"
            e.job_supervisor()
            if self.cfg.is_crypto:
                e.job_risk_monitor()            # fixes the day's starting equity
            ex = e.job_execution(self._now())
            e.job_order_monitor()
            self.phase = "close"
            e.job_risk_monitor()
            self.phase = "after"
            e.job_data_refresh(self.today)
            rc = e.job_research_cycle(self.today) if n % self.research_every == 0 else {}
            rep = e.job_daily_report(self.today)
            self.broker.mark_close()
            row = {"day": str(self.today), "equity": round(rep["equity"], 2), "champion": rep["champion"],
                   "orders": ex.get("submitted", 0), "rejected": ex.get("rejected", 0),
                   "skipped": ex.get("skipped"), "counts": rep["strategy_counts"],
                   "generation": rc.get("generation")}
            log_rows.append(row)
            if progress:
                print(f"{row['day']} equity={row['equity']:>11,.2f} champion={row['champion'] or '-':24s} "
                      f"orders={row['orders']} rejected={row['rejected']} gen={row['generation']} "
                      f"active={sum(v for k, v in row['counts'].items() if k in SS.ACTIVE)}", flush=True)
        return log_rows
