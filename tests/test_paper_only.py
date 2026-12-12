"""Paper-only guarantees and agent isolation, checked against the source itself."""
import ast
import re
from pathlib import Path

import pytest

from engine.broker import (LIVE_TRADING_URL, PAPER_TRADING_URL, AccountInfo, AlpacaPaperBroker,
                           PaperAccountGuard, PaperVerificationError)

ROOT = Path(__file__).resolve().parent.parent
SOURCES = [p for p in ROOT.rglob("*.py") if ".venv" not in p.parts and "tests" not in p.parts]


def acct(number="PA3XYZ", status="AccountStatus.ACTIVE"):
    return AccountInfo(number, status, 1, 1, 1, 1, 0)


def test_guard_rejects_live_endpoint_and_keys():
    PaperAccountGuard.check_endpoint(PAPER_TRADING_URL)
    with pytest.raises(PaperVerificationError):
        PaperAccountGuard.check_endpoint(LIVE_TRADING_URL)
    with pytest.raises(PaperVerificationError):
        PaperAccountGuard.check_credentials("AKLIVEKEY1234567890", "secret")
    with pytest.raises(PaperVerificationError):
        PaperAccountGuard.check_credentials("", "")
    PaperAccountGuard.check_credentials("PKTESTKEY1234567890", "secret")


def test_guard_accepts_real_sdk_paper_client_and_rejects_live_enum():
    """Uses the SDK's own objects: the paper client's base URL must pass, the live enum must fail."""
    from alpaca.common.enums import BaseURL
    from alpaca.trading.client import TradingClient
    client = TradingClient("PKTESTKEY1234567890", "secret", paper=True)   # no network call
    PaperAccountGuard.check_endpoint(client._base_url)
    with pytest.raises(PaperVerificationError):
        PaperAccountGuard.check_endpoint(BaseURL.TRADING_LIVE)


def test_guard_rejects_non_paper_account():
    PaperAccountGuard.check_account(acct())
    with pytest.raises(PaperVerificationError):
        PaperAccountGuard.check_account(acct(number="123456789"))
    with pytest.raises(PaperVerificationError):
        PaperAccountGuard.check_account(acct(status="ACCOUNT_CLOSED"))


def test_broker_refuses_before_network_with_live_key():
    with pytest.raises(PaperVerificationError):
        AlpacaPaperBroker("AKLIVEKEY1234567890", "x")


def test_no_source_enables_live_trading():
    for p in SOURCES:
        text = p.read_text(encoding="utf-8")
        assert not re.search(r"paper\s*=\s*False", text), p
        assert "url_override" not in text, p
        if p.name != "broker.py":
            assert LIVE_TRADING_URL not in text, p


def test_trading_client_constructed_with_literal_paper_true():
    tree = ast.parse((ROOT / "engine" / "broker.py").read_text(encoding="utf-8"))
    calls = [n for n in ast.walk(tree) if isinstance(n, ast.Call) and getattr(n.func, "id", None) == "TradingClient"]
    assert calls
    for c in calls:
        kw = {k.arg: k.value for k in c.keywords}
        assert isinstance(kw.get("paper"), ast.Constant) and kw["paper"].value is True
        assert "url_override" not in kw


def _imports(path: Path):
    tree = ast.parse(path.read_text(encoding="utf-8"))
    for n in ast.walk(tree):
        if isinstance(n, ast.Import):
            yield from (a.name for a in n.names)
        elif isinstance(n, ast.ImportFrom) and n.module:
            yield n.module


RESEARCH_MODULES = ["agents/market_research_agent.py", "agents/strategy_generation_agent.py",
                    "agents/evaluation_agent.py", "agents/evolution_agent.py", "agents/llm.py",
                    "engine/evolution_engine.py", "engine/strategy_engine.py", "engine/strategy_repository.py",
                    "engine/backtesting_engine.py", "engine/validation_engine.py"]


@pytest.mark.parametrize("rel", RESEARCH_MODULES)
def test_research_agents_cannot_reach_risk_or_broker(rel):
    mods = set(_imports(ROOT / rel))
    assert not any(m == "risk" or m.startswith("risk.") for m in mods), mods
    assert "engine.execution_engine" not in mods
    assert not any(m.startswith("alpaca") for m in mods)


def test_dashboard_cannot_clear_halts():
    for p in (ROOT / "dashboard").rglob("*.py"):
        text = p.read_text(encoding="utf-8")
        assert "authorize_recovery" not in text and "_clear_halt" not in text, p
        assert "risk_limits.yaml" not in text or "read" in text, p
