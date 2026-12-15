"""Application configuration.

Two sources:
  * config/settings.yaml  - research, evolution and scheduling parameters (validated by pydantic)
  * environment / .env    - secrets and deployment options (never logged, never written to disk)

Risk limits are deliberately NOT loaded here; see risk/risk_manager.py.

One process serves one market. ``--market crypto`` (or TEE_MARKET=crypto) selects the crypto bot, which
has its own settings, risk limits, .env file, data folder (database, kill switch, backups) and logs.
Without it everything is exactly the US stock bot.
"""
from __future__ import annotations

import os
import re
import sys
from functools import lru_cache
from pathlib import Path
from typing import List, Literal, Optional

import yaml
from pydantic import BaseModel, Field, SecretStr, field_validator, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

PROJECT_ROOT = Path(__file__).resolve().parent.parent
CONFIG_DIR = PROJECT_ROOT / "config"
US, CRYPTO = "us_equity", "crypto"
MARKETS = {"us": US, "crypto": CRYPTO}


def _selected_market(argv: List[str], env: Optional[str]) -> str:
    name = env or "us"
    for i, a in enumerate(argv):
        if a == "--market":
            name = argv[i + 1] if i + 1 < len(argv) else ""
        elif a.startswith("--market="):
            name = a.split("=", 1)[1]
    if name.strip().lower() not in MARKETS:
        # never fall back silently: the operator would be acting on the wrong bot
        raise SystemExit(f"unknown market {name!r}: use 'us' or 'crypto'")
    return MARKETS[name.strip().lower()]


def _strip_market(argv: List[str]) -> List[str]:
    """Drop the flag so each script's own argument parser does not need to know about it."""
    out, skip = [], False
    for a in argv:
        if skip:
            skip = False
        elif a == "--market":
            skip = True
        elif not a.startswith("--market="):
            out.append(a)
    return out


MARKET = _selected_market(sys.argv[1:], os.environ.get("TEE_MARKET"))
sys.argv[1:] = _strip_market(sys.argv[1:])


def data_dir(market: str) -> Path:
    return PROJECT_ROOT / "data" / ("crypto" if market == CRYPTO else "")


DATA_DIR = data_dir(MARKET)
LOG_DIR = PROJECT_ROOT / "logs" / ("crypto" if MARKET == CRYPTO else "")
ENV_FILES = {US: PROJECT_ROOT / ".env", CRYPTO: PROJECT_ROOT / ".env.crypto"}
SETTINGS_FILES = {US: CONFIG_DIR / "settings.yaml", CRYPTO: CONFIG_DIR / "settings.crypto.yaml"}
RISK_FILES = {US: CONFIG_DIR / "risk_limits.yaml", CRYPTO: CONFIG_DIR / "risk_limits.crypto.yaml"}
DAYS_PER_YEAR = 365 if MARKET == CRYPTO else 252     # daily bars per year, for annualisation
CRYPTO_SYMBOL_RE = re.compile(r"^[A-Z0-9]{2,8}/USD$")


class UniverseCfg(BaseModel):
    candidates: List[str]
    benchmark: str = "SPY"
    min_avg_dollar_volume: float = Field(50e6, ge=0)
    min_price: float = Field(10.0, ge=0)
    max_symbols: int = Field(20, ge=1, le=200)
    history_days: int = Field(1500, ge=300)

    @field_validator("candidates")
    @classmethod
    def _symbols(cls, v: List[str]) -> List[str]:
        out = []
        for s in v:
            s = s.strip().upper()
            if not CRYPTO_SYMBOL_RE.match(s) and (not s.replace(".", "").isalnum() or len(s) > 10):
                raise ValueError(f"invalid symbol {s!r}")
            out.append(s)
        if not out:
            raise ValueError("universe.candidates is empty")
        return list(dict.fromkeys(out))


class DataCfg(BaseModel):
    feed: str = "iex"
    timeframe: str = "day"
    max_spread_bps: float = Field(100.0, gt=0, le=1000)   # crypto: wider quotes are treated as "no price"

    @field_validator("feed")
    @classmethod
    def _feed(cls, v: str) -> str:
        if v not in ("iex", "sip", "delayed_sip"):
            raise ValueError("data.feed must be iex, sip or delayed_sip")
        return v


class BacktestCfg(BaseModel):
    commission_bps: float = Field(0.0, ge=0, le=100)
    slippage_bps: float = Field(5.0, ge=0, le=100)
    initial_capital: float = Field(100000.0, gt=0)


class ValidationCfg(BaseModel):
    train_frac: float = Field(0.6, gt=0.2, lt=0.9)
    validation_frac: float = Field(0.2, gt=0.05, lt=0.5)
    embargo_days: int = Field(5, ge=0, le=60)
    walk_forward_folds: int = Field(4, ge=2, le=12)
    min_train_trades: int = 10
    min_validation_trades: int = 5
    min_train_sharpe: float = 0.3
    min_validation_sharpe: float = 0.2
    min_test_sharpe: float = 0.0
    min_profit_factor: float = 1.05
    max_validation_drawdown: float = 0.25
    max_test_drawdown: float = 0.25
    min_sharpe_retention: float = 0.3
    min_walk_forward_pass_rate: float = 0.5

    @model_validator(mode="after")
    def _fracs(self):
        if self.train_frac + self.validation_frac >= 0.95:
            raise ValueError("train_frac + validation_frac must leave a test holdout")
        return self


class EvolutionCfg(BaseModel):
    population_size: int = Field(12, ge=1, le=200)
    max_challengers: int = Field(10, ge=1, le=100)
    mutation_rate: float = Field(0.35, ge=0, le=1)
    crossover_rate: float = Field(0.30, ge=0, le=1)
    random_rate: float = Field(0.35, ge=0, le=1)
    elite_count: int = Field(4, ge=1)
    duplicate_correlation: float = Field(0.99, gt=0.5, le=1)


class PaperTradingCfg(BaseModel):
    min_forward_days: int = Field(20, ge=1)
    min_forward_trades: int = Field(3, ge=0)
    min_forward_sharpe: float = 0.5
    max_forward_drawdown: float = 0.15
    champion_margin: float = Field(0.10, ge=0)
    confirmations_required: int = Field(3, ge=1)
    elimination_fail_streak: int = Field(5, ge=1)
    min_days_before_elimination: int = Field(30, ge=1)
    champion_max_drawdown: float = 0.20


class ExecutionCfg(BaseModel):
    # Fractional (crypto) orders only: ignore adjustments smaller than this fraction of equity, so fees
    # are not wasted on daily drift. Full exits are never ignored.
    rebalance_band_pct: float = Field(0.005, ge=0, le=0.05)
    # Treat a larger paper account as if it had started with this much; the excess is never counted, so
    # sizing, daily loss and drawdown all work on this amount. None = use the whole account.
    capital_limit_usd: Optional[float] = Field(None, ge=1000)


class ScheduleCfg(BaseModel):
    timezone: str = "America/New_York"
    data_refresh: str = "16:30"
    research: str = "16:45"
    evolution: str = "17:00"
    execution: str = "09:45"
    daily_report: str = "17:30"
    risk_monitor_seconds: int = Field(60, ge=10)
    supervisor_seconds: int = Field(60, ge=10)
    order_monitor_seconds: int = Field(120, ge=10)

    @field_validator("data_refresh", "research", "evolution", "execution", "daily_report")
    @classmethod
    def _hhmm(cls, v: str) -> str:
        h, m = v.split(":")
        if not (0 <= int(h) < 24 and 0 <= int(m) < 60):
            raise ValueError(f"bad time {v}")
        return v


class AgentsCfg(BaseModel):
    llm_enabled: bool = False
    llm_model: str = "claude-opus-5-5"
    llm_max_calls_per_day: int = Field(10, ge=0, le=500)


class AppConfig(BaseModel):
    asset_class: Literal["us_equity", "crypto"] = US
    universe: UniverseCfg
    data: DataCfg = DataCfg()
    backtest: BacktestCfg = BacktestCfg()
    validation: ValidationCfg = ValidationCfg()
    evolution: EvolutionCfg = EvolutionCfg()
    paper_trading: PaperTradingCfg = PaperTradingCfg()
    execution: ExecutionCfg = ExecutionCfg()
    schedule: ScheduleCfg = ScheduleCfg()
    agents: AgentsCfg = AgentsCfg()

    @property
    def is_crypto(self) -> bool:
        return self.asset_class == CRYPTO

    @model_validator(mode="after")
    def _one_market(self):
        for s in [*self.universe.candidates, self.universe.benchmark]:
            if ("/" in s) != self.is_crypto:
                raise ValueError(f"symbol {s} does not belong to asset_class {self.asset_class}")
        return self


class Secrets(BaseSettings):
    """Secrets from environment / .env. SecretStr keeps values out of repr() and logs."""

    model_config = SettingsConfigDict(env_file=str(ENV_FILES[MARKET]), extra="ignore")

    alpaca_api_key: Optional[SecretStr] = None
    alpaca_secret_key: Optional[SecretStr] = None
    database_url: Optional[str] = None
    engine_mode: str = "paper"  # paper | simulation
    anthropic_api_key: Optional[SecretStr] = None
    telegram_bot_token: Optional[SecretStr] = None
    telegram_chat_id: Optional[str] = None
    smtp_host: Optional[str] = None
    smtp_port: int = 587
    smtp_user: Optional[str] = None
    smtp_password: Optional[SecretStr] = None
    notify_email_to: Optional[str] = None

    @field_validator("engine_mode")
    @classmethod
    def _mode(cls, v: str) -> str:
        v = v.lower().strip()
        if v not in ("paper", "simulation"):
            # There is intentionally no "live" mode.
            raise ValueError("ENGINE_MODE must be 'paper' or 'simulation' (live trading is not supported)")
        return v


def load_config(path: Optional[Path] = None) -> AppConfig:
    path = path or SETTINGS_FILES[MARKET]
    with open(path, "r", encoding="utf-8") as fh:
        raw = yaml.safe_load(fh) or {}
    return AppConfig.model_validate(raw)


@lru_cache(maxsize=1)
def get_config() -> AppConfig:
    return load_config()


def get_secrets() -> Secrets:
    return Secrets()


def check_separate_credentials(own: Secrets) -> None:
    """The crypto and stock bots must not share one paper account: balances and risk limits would mix."""
    if MARKET != CRYPTO:
        return
    other = Secrets(_env_file=str(ENV_FILES[US]))
    if own.alpaca_api_key and other.alpaca_api_key and \
            own.alpaca_api_key.get_secret_value() == other.alpaca_api_key.get_secret_value():
        raise SystemExit("REFUSED: the crypto bot is using the same API key as the stock bot. Create a second "
                         "Alpaca paper account and put its keys in .env.crypto (and do not set ALPACA_API_KEY "
                         "as a Windows environment variable).")


def default_database_url(mode: str) -> str:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    name = "engine_sim.db" if mode == "simulation" else "engine.db"
    return f"sqlite:///{(DATA_DIR / name).as_posix()}"


def ensure_dirs() -> None:
    for d in (DATA_DIR, LOG_DIR, DATA_DIR / "backups"):
        d.mkdir(parents=True, exist_ok=True)


os.environ.setdefault("PYTHONIOENCODING", "utf-8")
