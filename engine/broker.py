"""Broker adapters.

* AlpacaPaperBroker - the ONLY real broker. Hard-wired to Alpaca's paper endpoint.
  There is no code path, setting or environment variable that selects the live endpoint.
* SimulatedBroker   - in-process broker for offline simulation and tests.

Every broker call that can fail transiently goes through ``with_retry`` (exponential
backoff on rate limits, 5xx and connection errors).
"""
from __future__ import annotations

import functools
import logging
import random
import threading
import time
from abc import ABC, abstractmethod
from dataclasses import dataclass, field, replace
from datetime import datetime, timedelta, timezone
from typing import Callable, Dict, List, Optional, Tuple

log = logging.getLogger(__name__)

PAPER_TRADING_URL = "https://paper-api.alpaca.markets"
LIVE_TRADING_URL = "https://api.alpaca.markets"   # referenced only to REJECT it


class PaperVerificationError(RuntimeError):
    """Raised when the account cannot be proven to be an Alpaca paper account. Fatal."""


class BrokerError(RuntimeError):
    pass


@dataclass
class AccountInfo:
    account_number: str
    status: str
    equity: float
    last_equity: float
    cash: float
    buying_power: float
    long_market_value: float
    trading_blocked: bool = False
    account_blocked: bool = False


@dataclass
class PositionInfo:
    symbol: str
    qty: float
    avg_entry_price: float
    market_value: float
    current_price: float
    unrealized_pl: float


@dataclass
class OrderInfo:
    client_order_id: str
    broker_order_id: str
    symbol: str
    side: str
    qty: float
    status: str
    filled_qty: float = 0.0
    filled_avg_price: Optional[float] = None
    submitted_at: Optional[datetime] = None


@dataclass
class ClockInfo:
    is_open: bool
    timestamp: datetime
    next_open: Optional[datetime] = None
    next_close: Optional[datetime] = None


FINAL_ORDER_STATES = {"filled", "canceled", "expired", "rejected", "done_for_day", "replaced"}


# --------------------------------------------------------------------------- retry
def with_retry(max_attempts: int = 5, base_delay: float = 1.0, max_delay: float = 30.0):
    def deco(fn: Callable):
        @functools.wraps(fn)
        def wrapper(*args, **kwargs):
            attempt = 0
            while True:
                try:
                    return fn(*args, **kwargs)
                except PaperVerificationError:
                    raise
                except Exception as exc:  # noqa: BLE001
                    attempt += 1
                    status = getattr(exc, "status_code", None)
                    retryable = status in (429, 500, 502, 503, 504) or _is_connection_error(exc)
                    if not retryable or attempt >= max_attempts:
                        raise
                    delay = min(max_delay, base_delay * 2 ** (attempt - 1)) * (0.8 + 0.4 * random.random())
                    log.warning("%s failed (%s, status=%s); retry %d/%d in %.1fs",
                                fn.__name__, type(exc).__name__, status, attempt, max_attempts, delay)
                    time.sleep(delay)
        return wrapper
    return deco


def _is_connection_error(exc: Exception) -> bool:
    import requests
    return isinstance(exc, (requests.ConnectionError, requests.Timeout, ConnectionError, TimeoutError))


class RateLimiter:
    """Client-side token bucket so we stay well under Alpaca's 200 req/min."""

    def __init__(self, per_minute: int = 150):
        self.capacity = per_minute
        self.tokens = float(per_minute)
        self.rate = per_minute / 60.0
        self.updated = time.monotonic()
        self.lock = threading.Lock()

    def acquire(self) -> None:
        with self.lock:
            while True:
                now = time.monotonic()
                self.tokens = min(self.capacity, self.tokens + (now - self.updated) * self.rate)
                self.updated = now
                if self.tokens >= 1:
                    self.tokens -= 1
                    return
                time.sleep((1 - self.tokens) / self.rate)


# --------------------------------------------------------------------------- interface
class Broker(ABC):
    mode: str = "abstract"

    @abstractmethod
    def get_account(self) -> AccountInfo: ...
    @abstractmethod
    def get_positions(self) -> List[PositionInfo]: ...
    @abstractmethod
    def submit_market_order(self, symbol: str, qty: float, side: str, client_order_id: str) -> OrderInfo: ...
    @abstractmethod
    def get_order(self, client_order_id: str) -> Optional[OrderInfo]: ...
    @abstractmethod
    def cancel_order(self, broker_order_id: str) -> None: ...
    @abstractmethod
    def get_clock(self) -> ClockInfo: ...
    @abstractmethod
    def get_latest_price(self, symbol: str) -> Tuple[float, datetime]: ...
    @abstractmethod
    def ping(self) -> bool: ...


# --------------------------------------------------------------------------- paper guard
class PaperAccountGuard:
    """Deterministic proof that we are talking to a PAPER account. Any failure is fatal."""

    @staticmethod
    def check_credentials(api_key: str, secret_key: str) -> None:
        if not api_key or not secret_key:
            raise PaperVerificationError("ALPACA_API_KEY / ALPACA_SECRET_KEY are not set")
        if api_key.startswith("AK"):
            raise PaperVerificationError("API key has the LIVE-account prefix 'AK'; only paper keys (PK...) are accepted")
        if not api_key.startswith("PK"):
            raise PaperVerificationError("API key does not have the paper prefix 'PK'")

    @staticmethod
    def check_endpoint(base_url) -> None:
        # alpaca-py stores the URL as a BaseURL enum; str() of it is the member name, not the URL
        url = str(getattr(base_url, "value", base_url)).rstrip("/")
        if url != PAPER_TRADING_URL:
            raise PaperVerificationError(f"trading endpoint is not the paper endpoint (got {url!r})")

    @staticmethod
    def check_account(account: AccountInfo) -> None:
        if not str(account.account_number).upper().startswith("PA"):
            raise PaperVerificationError("account number does not identify a paper account (expected 'PA' prefix)")
        if str(account.status).upper().split(".")[-1] != "ACTIVE":
            raise PaperVerificationError(f"paper account status is {account.status}, not ACTIVE")


# --------------------------------------------------------------------------- alpaca
class AlpacaPaperBroker(Broker):
    mode = "paper"
    time_in_force = "day"
    reserved_cash = 0.0       # part of the account the engine must ignore (execution.capital_limit_usd)

    def __init__(self, api_key: str, secret_key: str, data_feed: str = "iex"):
        from alpaca.data.enums import DataFeed
        from alpaca.data.historical import StockHistoricalDataClient
        from alpaca.trading.client import TradingClient

        PaperAccountGuard.check_credentials(api_key, secret_key)
        # paper=True is a literal: no parameter can change it.
        self._trading = TradingClient(api_key, secret_key, paper=True)
        self._data = StockHistoricalDataClient(api_key, secret_key)
        self._feed = DataFeed(data_feed)
        self._limiter = RateLimiter()
        self.verified = False
        self.verify()

    def verify(self) -> AccountInfo:
        PaperAccountGuard.check_endpoint(self._trading._base_url)
        acct = self._get_account_unverified()
        PaperAccountGuard.check_account(acct)
        self.verified = True
        log.info("Alpaca PAPER account verified (status=%s)", acct.status)
        return acct

    def _require_verified(self) -> None:
        if not self.verified:
            raise PaperVerificationError("paper account has not been verified")
        PaperAccountGuard.check_endpoint(self._trading._base_url)

    @with_retry()
    def _get_account_unverified(self) -> AccountInfo:
        self._limiter.acquire()
        a = self._trading.get_account()
        return AccountInfo(
            account_number=str(a.account_number), status=str(a.status),
            equity=float(a.equity or 0), last_equity=float(a.last_equity or 0),
            cash=float(a.cash or 0), buying_power=float(a.buying_power or 0),
            long_market_value=float(a.long_market_value or 0),
            trading_blocked=bool(a.trading_blocked), account_blocked=bool(a.account_blocked))

    def get_account(self) -> AccountInfo:
        self._require_verified()
        acct = self._get_account_unverified()
        PaperAccountGuard.check_account(acct)
        r = self.reserved_cash
        return replace(acct, equity=acct.equity - r, last_equity=acct.last_equity - r, cash=acct.cash - r,
                       buying_power=acct.buying_power - r) if r else acct

    @with_retry()
    def get_positions(self) -> List[PositionInfo]:
        self._require_verified()
        self._limiter.acquire()
        return [PositionInfo(symbol=self._symbol(p.symbol), qty=float(p.qty), avg_entry_price=float(p.avg_entry_price),
                             market_value=float(p.market_value or 0), current_price=float(p.current_price or 0),
                             unrealized_pl=float(p.unrealized_pl or 0))
                for p in self._trading.get_all_positions()]

    def submit_market_order(self, symbol: str, qty: float, side: str, client_order_id: str) -> OrderInfo:
        """Not retried blindly: on an ambiguous failure we look the order up by client id first."""
        from alpaca.trading.enums import OrderSide, TimeInForce
        from alpaca.trading.requests import MarketOrderRequest

        self._require_verified()
        req = MarketOrderRequest(symbol=symbol, qty=qty, side=OrderSide(side), time_in_force=TimeInForce(self.time_in_force),
                                 client_order_id=client_order_id)
        for attempt in range(3):
            self._limiter.acquire()
            try:
                return self._to_order(self._trading.submit_order(req))
            except Exception as exc:  # noqa: BLE001
                existing = self._safe_lookup(client_order_id)
                if existing:
                    return existing
                status = getattr(exc, "status_code", None)
                if status in (429, 500, 502, 503, 504) or _is_connection_error(exc):
                    time.sleep(2 ** attempt)
                    continue
                raise BrokerError(f"order rejected by broker: {exc}") from exc
        raise BrokerError("order submission failed after retries")

    def _safe_lookup(self, client_order_id: str) -> Optional[OrderInfo]:
        try:
            return self.get_order(client_order_id)
        except Exception:  # noqa: BLE001
            return None

    @with_retry()
    def get_order(self, client_order_id: str) -> Optional[OrderInfo]:
        self._require_verified()
        self._limiter.acquire()
        try:
            return self._to_order(self._trading.get_order_by_client_id(client_order_id))
        except Exception as exc:  # noqa: BLE001
            if getattr(exc, "status_code", None) == 404:
                return None
            raise

    @with_retry()
    def cancel_order(self, broker_order_id: str) -> None:
        self._require_verified()
        self._limiter.acquire()
        self._trading.cancel_order_by_id(broker_order_id)

    @with_retry()
    def get_clock(self) -> ClockInfo:
        self._limiter.acquire()
        c = self._trading.get_clock()
        return ClockInfo(is_open=bool(c.is_open), timestamp=c.timestamp, next_open=c.next_open, next_close=c.next_close)

    @with_retry()
    def get_latest_price(self, symbol: str) -> Tuple[float, datetime]:
        from alpaca.data.requests import StockLatestTradeRequest
        self._limiter.acquire()
        res = self._data.get_stock_latest_trade(StockLatestTradeRequest(symbol_or_symbols=symbol, feed=self._feed))
        t = res[symbol]
        return float(t.price), t.timestamp

    @with_retry()
    def get_tradable_assets(self) -> Dict[str, dict]:
        from alpaca.trading.enums import AssetClass, AssetStatus
        from alpaca.trading.requests import GetAssetsRequest
        self._limiter.acquire()
        assets = self._trading.get_all_assets(GetAssetsRequest(status=AssetStatus.ACTIVE, asset_class=AssetClass.US_EQUITY))
        return {a.symbol: {"tradable": a.tradable, "exchange": str(a.exchange)} for a in assets}

    @staticmethod
    def _symbol(sym: str) -> str:
        return sym

    def ping(self) -> bool:
        try:
            self.get_clock()
            return True
        except Exception as exc:  # noqa: BLE001
            log.error("Alpaca connectivity check failed: %s", type(exc).__name__)
            return False

    @staticmethod
    def _to_order(o) -> OrderInfo:  # noqa: ANN001
        return OrderInfo(client_order_id=o.client_order_id, broker_order_id=str(o.id), symbol=o.symbol,
                         side=str(o.side.value if hasattr(o.side, "value") else o.side),
                         qty=float(o.qty or 0),
                         status=str(o.status.value if hasattr(o.status, "value") else o.status),
                         filled_qty=float(o.filled_qty or 0),
                         filled_avg_price=float(o.filled_avg_price) if o.filled_avg_price else None,
                         submitted_at=o.submitted_at)


class AlpacaPaperCryptoBroker(AlpacaPaperBroker):
    """Same paper account guard and order path, for spot crypto quoted in USD."""

    time_in_force = "ioc"      # Alpaca accepts gtc/ioc for crypto; ioc leaves nothing resting unattended

    def __init__(self, api_key: str, secret_key: str, max_spread_bps: float = 100.0):
        from alpaca.data.historical import CryptoHistoricalDataClient
        super().__init__(api_key, secret_key)
        self._data = CryptoHistoricalDataClient(api_key, secret_key)
        self.max_spread_bps = max_spread_bps

    @staticmethod
    def _symbol(sym: str) -> str:
        """Alpaca reports positions as BTCUSD but takes orders and data requests as BTC/USD."""
        return f"{sym[:-3]}/USD" if "/" not in sym and sym.endswith("USD") and len(sym) > 4 else sym

    def get_clock(self) -> ClockInfo:
        c = super().get_clock()          # still a real API call: it doubles as the connectivity check
        return ClockInfo(is_open=True, timestamp=c.timestamp)

    @with_retry()
    def get_latest_price(self, symbol: str) -> Tuple[float, datetime]:
        """Quote midpoint: trades on quiet coins can be hours old while quotes update every minute."""
        from alpaca.data.requests import CryptoLatestQuoteRequest
        self._limiter.acquire()
        q = self._data.get_crypto_latest_quote(CryptoLatestQuoteRequest(symbol_or_symbols=symbol))[symbol]
        bid, ask = float(q.bid_price), float(q.ask_price)
        if bid <= 0 or ask < bid:
            raise BrokerError(f"{symbol}: unusable quote {bid}/{ask}")
        mid = (bid + ask) / 2
        if (ask - bid) / mid * 1e4 > self.max_spread_bps:
            raise BrokerError(f"{symbol}: spread {(ask - bid) / mid * 1e4:.0f} bps is too wide to trade")
        return mid, q.timestamp

    @with_retry()
    def get_tradable_assets(self) -> Dict[str, dict]:
        from alpaca.trading.enums import AssetClass, AssetStatus
        from alpaca.trading.requests import GetAssetsRequest
        self._limiter.acquire()
        assets = self._trading.get_all_assets(GetAssetsRequest(status=AssetStatus.ACTIVE, asset_class=AssetClass.CRYPTO))
        return {a.symbol: {"tradable": a.tradable, "exchange": str(a.exchange)} for a in assets}


def connect_paper_broker(cfg, secrets) -> AlpacaPaperBroker:
    """The one way to open the real broker: verifies the paper account or raises."""
    key = secrets.alpaca_api_key.get_secret_value() if secrets.alpaca_api_key else ""
    sec = secrets.alpaca_secret_key.get_secret_value() if secrets.alpaca_secret_key else ""
    if cfg.is_crypto:
        return AlpacaPaperCryptoBroker(key, sec, cfg.data.max_spread_bps)
    return AlpacaPaperBroker(key, sec, cfg.data.feed)


# --------------------------------------------------------------------------- simulated
@dataclass
class _SimPos:
    qty: float = 0.0
    avg: float = 0.0


class SimulatedBroker(Broker):
    """Deterministic in-process broker. Fills market orders at the current reference price
    plus slippage. Driven by a price provider and a clock supplied by the simulation."""

    mode = "simulation"

    def __init__(self, initial_cash: float, price_fn: Callable[[str], Tuple[float, datetime]],
                 clock_fn: Callable[[], ClockInfo], slippage_bps: float = 5.0,
                 fee_bps: float = 0.0):
        self.fee = fee_bps / 1e4       # charged on what you receive: coins when buying, cash when selling
        self.cash = initial_cash
        self.positions: Dict[str, _SimPos] = {}
        self.orders: Dict[str, OrderInfo] = {}
        self.price_fn = price_fn
        self.clock_fn = clock_fn
        self.slippage = slippage_bps / 1e4
        self.last_equity = initial_cash
        self.account_number = "PA-SIMULATED"
        self.fail_next = 0  # test hook: number of upcoming calls to fail

    def _maybe_fail(self):
        if self.fail_next > 0:
            self.fail_next -= 1
            raise ConnectionError("simulated broker outage")

    def _mv(self) -> float:
        return sum(p.qty * self.price_fn(s)[0] for s, p in self.positions.items() if p.qty)

    def get_account(self) -> AccountInfo:
        self._maybe_fail()
        mv = self._mv()
        return AccountInfo(self.account_number, "ACTIVE", self.cash + mv, self.last_equity, self.cash,
                           self.cash, mv)

    def mark_close(self) -> None:
        """Call at end of a simulated day so last_equity behaves like Alpaca's prior-close equity."""
        self.last_equity = self.cash + self._mv()

    def get_positions(self) -> List[PositionInfo]:
        self._maybe_fail()
        out = []
        for s, p in self.positions.items():
            if p.qty:
                px = self.price_fn(s)[0]
                out.append(PositionInfo(s, p.qty, p.avg, p.qty * px, px, (px - p.avg) * p.qty))
        return out

    def submit_market_order(self, symbol: str, qty: float, side: str, client_order_id: str) -> OrderInfo:
        self._maybe_fail()
        if client_order_id in self.orders:
            return self.orders[client_order_id]
        px, ts = self.price_fn(symbol)
        fill = px * (1 + self.slippage) if side == "buy" else px * (1 - self.slippage)
        pos = self.positions.setdefault(symbol, _SimPos())
        status = "filled"
        if side == "buy":
            cost = fill * qty
            if cost > self.cash + 1e-6:
                status = "rejected"
            else:
                got = qty * (1 - self.fee)
                pos.avg = (pos.avg * pos.qty + cost) / (pos.qty + got)
                pos.qty += got
                self.cash -= cost
        else:
            if qty > pos.qty + 1e-9:
                status = "rejected"
            else:
                pos.qty -= qty
                self.cash += fill * qty * (1 - self.fee)
                if pos.qty <= 1e-9:
                    pos.qty, pos.avg = 0.0, 0.0
        o = OrderInfo(client_order_id, f"sim-{len(self.orders)+1}", symbol, side, qty, status,
                      qty if status == "filled" else 0.0, fill if status == "filled" else None, ts)
        self.orders[client_order_id] = o
        return o

    def get_order(self, client_order_id: str) -> Optional[OrderInfo]:
        return self.orders.get(client_order_id)

    def cancel_order(self, broker_order_id: str) -> None:
        for o in self.orders.values():
            if o.broker_order_id == broker_order_id and o.status not in FINAL_ORDER_STATES:
                o.status = "canceled"

    def get_clock(self) -> ClockInfo:
        return self.clock_fn()

    def get_latest_price(self, symbol: str) -> Tuple[float, datetime]:
        return self.price_fn(symbol)

    def ping(self) -> bool:
        try:
            self._maybe_fail()
            return True
        except ConnectionError:
            return False


def utc_now() -> datetime:
    return datetime.now(timezone.utc)


__all__ = ["AccountInfo", "PositionInfo", "OrderInfo", "ClockInfo", "Broker", "AlpacaPaperBroker",
           "AlpacaPaperCryptoBroker", "connect_paper_broker",
           "SimulatedBroker", "PaperAccountGuard", "PaperVerificationError", "BrokerError",
           "FINAL_ORDER_STATES", "PAPER_TRADING_URL", "LIVE_TRADING_URL", "with_retry", "timedelta", "field"]
