"""Turns the engine's internal terms into everyday words. Pure functions, no database, no Streamlit."""
from __future__ import annotations

import re
from datetime import datetime, timedelta, timezone
from typing import List, Optional
from zoneinfo import ZoneInfo

STYLES = {
    "momentum": ("Follow the winners", "Buys what has been rising recently and sells when it fades."),
    "mean_reversion": ("Buy the dip", "Buys after a sharp drop, expecting a bounce back."),
    "trend_following": ("Ride the trend", "Buys when the short-term trend moves above the long-term one."),
    "breakout": ("Buy new highs", "Buys when the price passes its highest point in recent weeks."),
    "moving_average": ("Above average", "Holds while the price stays above its own average."),
    "volume": ("Busy days", "Buys when trading is much busier than usual and the price is rising."),
    "volatility": ("Calm, then move", "Waits for a quiet spell and buys when the price starts to move."),
    "ml_assisted": ("Learned pattern", "A small learning model estimates the chance of a rise."),
    "composite": ("Combination", "Two approaches combined: both must agree before it buys."),
}
STATUSES = {"GENERATED": "Being checked", "BACKTESTING": "Being checked", "VALIDATION": "Passed, waiting for a slot",
            "PAPER_TRADING": "On trial", "PERFORMANCE_EVALUATION": "Trial done, competing",
            "CHAMPION": "Trading now", "RETIRED": "Replaced by a better one", "ELIMINATED": "Rejected"}
AGENTS = {
    "market_research": ("Market watcher", "Reads prices each day and works out the mood of the market."),
    "strategy_generation": ("Idea maker", "Creates new trading strategies to try."),
    "evaluation": ("Examiner", "Tests each strategy on past prices and rejects the weak ones."),
    "evolution": ("Coach", "Improves the better strategies and picks which one may trade."),
    "risk": ("Safety guard", "Checks every order and stops trading if losses reach the limit."),
    "supervisor": ("Caretaker", "Checks that the bot, the data and the Alpaca connection are healthy."),
}
TREND = {"bull": "Rising", "bear": "Falling", "sideways": "Moving sideways"}
SWING = {"highvol": "with bigger swings than usual", "normalvol": "with normal swings", "lowvol": "and calm"}
ORDER_STATUS = {"filled": "Done", "rejected_risk": "Blocked by safety rules", "rejected": "Refused by Alpaca",
                "canceled": "Cancelled", "expired": "Expired", "error": "Failed", "pending_submit": "Sending",
                "partially_filled": "Partly done"}


def style(family: str) -> str:
    return STYLES.get(family, (family.replace("_", " ").capitalize(), ""))[0]


def style_help(family: str) -> str:
    return STYLES.get(family, ("", ""))[1]


def name(strategy_id: str, family: str) -> str:
    """'Buy the dip #9649': readable, and the tail still finds the exact strategy."""
    return f"{style(family)} #{strategy_id.rsplit('-', 1)[-1][:4]}"


def mood(regime: Optional[str]) -> str:
    trend, _, swing = (regime or "").partition("_")
    return f"{TREND[trend]} {SWING.get(swing, '')}".strip() if trend in TREND else "Not known yet"


def why_rejected(reason: Optional[str]) -> str:
    """One everyday sentence for an elimination reason: the latest, most decisive check that failed."""
    reason = reason if isinstance(reason, str) else ""      # pandas turns an empty column into NaN
    r = reason.lower()
    if r.startswith("duplicate"):
        return "Copy of a strategy already being tracked"
    if r.startswith("holdout"):
        return "Failed the final test on prices it had never seen"
    if re.search(r"(?<!walk-)forward", r):
        return "Did badly during its live trial"
    if re.search(r"(train|validation) trades", r):
        return "Traded too rarely to judge"
    if re.search(r"train (sharpe|profit)", r):
        return "Weak even on the prices it was built on"
    if "drawdown" in r:
        return "Lost too much at its worst point"
    if "overfit" in r or "validation" in r or "walk-forward" in r:
        return "Worked on old prices but not on newer ones"
    return (reason or "Not recorded").split(";")[0].capitalize()


def trial(metrics: Optional[dict], rules) -> dict:
    """Progress of a strategy through its live trial. ``rules`` is the paper_trading section of the settings."""
    m = metrics or {}
    days, trades = int(m.get("days", 0)), int(m.get("num_trades", 0))
    todo: List[str] = []
    if days < rules.min_forward_days:
        n = rules.min_forward_days - days
        todo.append(f"{n} more day{'s' if n != 1 else ''}")
    if trades < rules.min_forward_trades:
        n = rules.min_forward_trades - trades
        todo.append(f"{n} more trade{'s' if n != 1 else ''}")
    if not todo and m.get("sharpe", 0) < rules.min_forward_sharpe:
        todo.append("steadier profits")
    if m.get("max_drawdown", 0) > rules.max_forward_drawdown:
        todo.append("smaller losses")
    label = f"Trial day {days} of {rules.min_forward_days}" if days < rules.min_forward_days else \
        f"{days} days followed so far"
    return {"days": days, "label": label, "needed": rules.min_forward_days, "trades": trades,
            "progress": min(1.0, days / rules.min_forward_days), "todo": todo,
            "result": m.get("total_return"), "market": m.get("benchmark_return")}


def next_run(hhmm: str, tz: str, every_day: bool, now: Optional[datetime] = None) -> datetime:
    """Next scheduled time, in this computer's own time zone. US market holidays are not considered."""
    zone = ZoneInfo(tz)
    now = (now or datetime.now(timezone.utc)).astimezone(zone)
    h, m = map(int, hhmm.split(":"))
    for d in range(8):
        day = now.date() + timedelta(days=d)
        t = datetime(day.year, day.month, day.day, h, m, tzinfo=zone)
        if t > now and (every_day or day.weekday() < 5):
            return t.astimezone()
    raise ValueError("no run in the next week")


def when(t: datetime, now: Optional[datetime] = None) -> str:
    """'today 6:45 PM', 'tomorrow 4:30 AM', 'Mon 14 Dec 2:00 AM' in local time. Naive times are UTC."""
    t = (t if t.tzinfo else t.replace(tzinfo=timezone.utc)).astimezone()
    today = (now or datetime.now(timezone.utc)).astimezone().date()
    clock = f"{t.hour % 12 or 12}:{t:%M %p}"
    day = {0: "today", 1: "tomorrow", -1: "yesterday"}.get((t.date() - today).days, f"{t:%a} {t.day} {t:%b}")
    return f"{day} {clock}"


def age_minutes(iso: Optional[str], now: Optional[datetime] = None) -> Optional[float]:
    if not iso:
        return None
    t = datetime.fromisoformat(iso)
    t = t if t.tzinfo else t.replace(tzinfo=timezone.utc)
    return ((now or datetime.now(timezone.utc)) - t).total_seconds() / 60


def bot_state(health: dict, halt: dict, stop_file: bool, suspended: dict, has_champion: bool,
              simulation: bool = False, now: Optional[datetime] = None) -> tuple:
    """(level, headline, explanation). level: good | warning | critical. Worst news first."""
    age = age_minutes((health or {}).get("ts"), now)
    if stop_file or (halt.get("active") and halt.get("kind") == "emergency"):
        return "critical", "Emergency stop is on", "No orders can be placed until you clear it yourself (see Safety)."
    if halt.get("active"):
        return ("critical", "Trading is paused by the safety rules",
                f"{str(halt.get('reason', '')).capitalize()}. It stays paused until you clear it (see Safety).")
    if not simulation and (age is None or age > 5):
        seen = "It has not been started yet." if age is None else \
            f"It was last active {when(datetime.fromisoformat(health['ts']), now)}."
        return "critical", "The bot is not running", f"{seen} Start it from its own window to continue."
    if suspended.get("active"):
        return ("warning", "Waiting for a problem to clear",
                f"{'; '.join(suspended.get('reasons', [])).capitalize()}. It resumes by itself.")
    if has_champion:
        return "good", "Working and trading", "A strategy passed every test and now decides what to buy and sell."
    return "good", "Working, not trading yet", \
        "It is still looking for a strategy good enough to trust, so all the money stays in cash."
