# Autonomous Multi-Agent Trading Evolution Engine (paper trading only)

A locally run research and **paper-trading** platform. It generates trading strategies from a fixed set of
approved templates, backtests and validates them without look-ahead, and forward-tests survivors on an
**Alpaca paper account**. A champion/challenger process promotes a strategy only after it keeps beating the
current champion on the same window. It holds cash when nothing qualifies.

> **There is no live trading.** The broker adapter hard-codes `paper=True`. It rejects non-paper keys and
> checks the endpoint and the account (number must start with `PA`) before it trades. If any check fails,
> it stops. There is no live mode, no live endpoint, no live-credential support and no mode switching.
> Tests enforce all of this (`tests/test_paper_only.py`).

This is research software, shared as is under the [MIT licence](LICENSE). Nothing it produces is investment advice,
and paper results do not predict real results.

**Just want to look around?** Do step 1, then run the simulation and the simulation dashboard from step 3. They use
made-up prices and need no Alpaca account or keys. To change something, see [CONTRIBUTING.md](CONTRIBUTING.md).

---

## 1. Install (Windows 11)

```powershell
git clone https://github.com/accounts3-prog/trading-evolution-engine.git
```
```powershell
cd trading-evolution-engine
```

Needs Python 3.12 and Git. If `python` is not on PATH, [uv](https://docs.astral.sh/uv/) can install one.

**Create the virtualenv at a short path.** Windows has a 260-character path limit. If the project folder
sits deep (for example under `AppData`), numpy's compiled modules fail to load from a `.venv` inside it.
A venv under your user folder avoids this:

```powershell
uv venv --python 3.12 $env:USERPROFILE\.venvs\tee
```
```powershell
uv pip install --python $env:USERPROFILE\.venvs\tee\Scripts\python.exe -r requirements.txt
```

(With plain Python: `python -m venv $env:USERPROFILE\.venvs\tee`, then
`$env:USERPROFILE\.venvs\tee\Scripts\pip install -r requirements.txt`.)

The commands below call that interpreter directly. Set this once per terminal:

```powershell
$py = "$env:USERPROFILE\.venvs\tee\Scripts\python.exe"
```

## 2. Configure

1. `Copy-Item .env.example .env` and set `ALPACA_API_KEY` / `ALPACA_SECRET_KEY` to your **paper** keys
   (Alpaca dashboard → Paper account → API Keys; paper keys start with `PK`). Keys are read only from
   the environment or `.env`. They are never logged, because log output passes through a redaction filter.
2. Optional: review `config/settings.yaml` (universe, schedule, gates, evolution) and
   `config/risk_limits.yaml` (risk limits). Only the risk module reads the risk file.
3. Verify, which runs no trades:

```powershell
& $py main.py check
```

`check` validates config and DB, loads the risk limits, verifies the paper account and reads one price.

## 3. Run

| What | Command |
|---|---|
| Offline end-to-end simulation (no keys needed) | `& $py main.py simulate --days 60 --fresh` |
| One research cycle on real data, no trading | `& $py main.py research-once` |
| Start the scheduled paper-trading engine | `& $py main.py run` (or `scripts\start_engine.bat`) |
| Dashboard for both bots (this PC only) | `& $py -m streamlit run dashboard/app.py` (or `scripts\start_dashboard.bat`) |
| Dashboard (simulation DB) | `& $py -m streamlit run dashboard/app.py -- --mode simulation` |
| Engine state | `& $py main.py status [--mode simulation]` |
| Tests | `& $py -m pytest tests -q` |

**Daily schedule (US/Eastern, trading days):** data refresh 16:30 → research and evolution 16:45/17:00 →
daily report and DB backup 17:30. Execution runs at 09:45 and rebalances once per session, even across
restarts. Risk monitoring runs every minute, and order and health checks every few minutes.

**Start everything:** `scripts\start_all.bat` opens both bots and the dashboard in minimised windows. It skips
whatever is already running and waits for the internet if needed. To run it at every Windows sign-in, use
`scripts\autostart_on.bat`; `scripts\autostart_off.bat` undoes that. After a reboot nothing runs until you
sign in. A bot never runs twice: a second copy says so and exits.

**If the PC sleeps:** the bots sleep too. Within a few minutes of waking they fetch missing prices, run the missed
research, make a backup, and do the day's rebalance if the market is still open (stocks until 15:45 ET, crypto until
23:00 UTC). A session that has already traded is never repeated. An end-of-day report that was missed is not
written later. US trades still need the PC awake at some point during US market hours.

On restart, the engine recovers its state from the database. It does not
re-send orders: client order IDs are deterministic, and the session is recorded. Stop it with Ctrl+C for
a graceful shutdown (jobs finish, the scheduler stops, state is saved).

### Crypto bot (separate, paper only)

A second bot on the same engine trades spot crypto (BTC, ETH, SOL, XRP, LINK, DOGE, AAVE, UNI against USD),
every day of the week. It shares nothing with the stock bot: own Alpaca paper account, settings, risk
limits, database, logs and emergency stop. Both can run at once.

1. Create a **second paper account** in Alpaca, generate its API keys, then
   `Copy-Item .env.crypto.example .env.crypto` and put them there. The bot refuses the stock bot's keys.
2. Add `--market crypto` to any command or script in this README:

| What | Command |
|---|---|
| Verify the account | `& $py main.py check --market crypto` |
| Start the engine | `& $py main.py run --market crypto` (or `scripts\start_crypto_engine.bat`) |
| Same dashboard, opening on the crypto bot (port 8502) | `scripts\start_crypto_dashboard.bat` |
| Emergency stop | `& $py scripts/emergency_stop.py "reason" --market crypto` |
| Recovery | `& $py scripts/authorize_recovery.py --market crypto` |

**Each bot has its own emergency stop.** Without `--market crypto`, a command acts on the stock bot.

- **Schedule (UTC, daily):** data 00:05, research 00:08, execution 00:30, report 23:50. It still makes one
  decision a day from daily bars; 24/7 means seven sessions a week, not constant trading.
- **Limits (`config/risk_limits.crypto.yaml`):** 5% per position, 25% total, 5 positions, $5,000 per order,
  2% loss since midnight UTC, 8% drawdown. Only `COIN/USD` symbols, no shorting or leverage.
- **Capital:** a paper account larger than $100,000 is treated as if it started with $100,000
  (`execution.capital_limit_usd`), so sizes and loss limits work as designed. Alpaca's site still shows the full
  balance. Changing the account or this number needs a fresh `data\crypto` folder; the bot refuses otherwise.
- **Costs:** 25 bps Alpaca taker fee plus 25 bps slippage per side, so about 1% per round trip.
- Alpaca's crypto volume covers only its own small venue, so treat volume-based strategies with suspicion.

## 4. Emergency stop and recovery

Either of these stops all new orders:

- Dashboard → **Risk Center → ENGAGE EMERGENCY STOP**
- `& $py scripts/emergency_stop.py "reason" [--cancel-orders]`
- Or just create the file `data\EMERGENCY_STOP`. This works even if the DB is unavailable.

Risk breaches stop trading the same way: daily loss, drawdown and unusual activity halt automatically.
**Recovery is manual and CLI-only:**

```powershell
& $py scripts/authorize_recovery.py
```

It shows the halt, then asks for your name and the exact phrase `I AUTHORIZE RECOVERY`. It refuses if
`risk_limits.yaml` changed since the engine loaded it. The dashboard cannot clear a halt, and a test
enforces that. Other scripts: `backup_db.py` (SQLite online backup) and `verify_paper_account.py`.

---

## 5. Architecture

```
main.py                    CLI: check | run | research-once | simulate | status
config/                    settings.yaml, risk_limits.yaml, typed loader, JSON logging with secret redaction
database/                  SQLAlchemy models (SQLite now, PostgreSQL by DATABASE_URL), backup, migrations
engine/
  broker.py                AlpacaPaperBroker (paper-only guard on every call), SimulatedBroker
  market_data.py           Alpaca daily bars (split/dividend adjusted), synthetic data, quality checks, store
  universe.py              liquid US stocks/ETFs only; leveraged/inverse ETFs excluded
  indicators.py            causal indicators only (no future data)
  strategy_engine.py       8 template families + composite; genomes are validated data, never code
  backtesting_engine.py    costs, slippage, next-open fills, regime breakdown
  validation_engine.py     chronological train/validation/test with embargo, walk-forward, gates
  metrics.py               return, Sharpe, Sortino, drawdown, win rate, profit factor, consistency...
  evolution_engine.py      evaluation, mutation/crossover planning, elimination, champion selection
  strategy_repository.py   lifecycle state machine, history, dedupe of failed configurations
  execution_engine.py      champion -> target weights -> risk-checked orders (idempotent)
  orchestrator.py          APScheduler jobs, restart recovery, graceful shutdown; Simulation
risk/                      deterministic risk manager, order validator, emergency shutdown
agents/                    the six agents (below) + optional LLM advisor
notifications/             local DB + log; optional e-mail / Telegram
dashboard/                 Streamlit: app.py, views/ (7 pages), plain.py (everyday wording). Shows both bots
scripts/                   operator CLIs and Windows launchers
tests/                     risk, paper-only guarantees, crypto, strategies, backtest, evolution, catch-up, dashboard
```

### Agents

| Agent | Does | Cannot |
|---|---|---|
| Market Research | regime (trend × volatility), breadth, unusual volume/volatility | trade |
| Strategy Generation | builds genomes from approved templates (random, mutation, crossover, regime-targeted; optional Claude proposals that are validated as data) | run code, touch risk |
| Evaluation | independent research gate + untouched test holdout; forward (paper) evaluation | change strategies |
| Risk | deterministic monitoring and halts; every order is validated by `risk/` | be paused or overridden |
| Evolution | population management, breeding, elimination, champion/challenger | change risk limits, read test data |
| Supervisor | health of DB, broker, data freshness, agents, risk-config integrity; can temporarily suspend execution | clear risk halts, be paused |

The operator can pause and resume research agents from the dashboard. Pausing never affects risk enforcement.

### Strategy lifecycle

`GENERATED → BACKTESTING → VALIDATION → PAPER_TRADING → PERFORMANCE_EVALUATION → CHAMPION (promoted)`,
with `ELIMINATED` (reason recorded) and `RETIRED` (replaced champion). All transitions and metrics are
stored permanently.

- **Research gate (train + validation + walk-forward):** minimum trades, Sharpe, drawdown and fold
  consistency, plus an overfitting check (validation must keep a share of train performance).
- **Holdout gate:** the final test window is read only by the Evaluation agent, once per strategy.
  Evolution fitness never sees it.
- **Paper forward test:** at least 20 days and 3 trades before the strategy can qualify. It is never
  eliminated on one bad trade: elimination needs a streak of failing evaluations *and* at least
  30 days, except for a hard drawdown breach.
- **Champion:** a challenger replaces the champion only if it beats the champion on the same window by
  a margin, 3 evaluations in a row. If nothing qualifies, the engine holds cash.
- **Memory:** a configuration that already failed under the same market regime is not regenerated
  (fingerprint dedupe). A candidate whose daily returns correlate 0.99 or more with a tracked strategy is
  eliminated as a duplicate (`evolution.duplicate_correlation`). Per-family learning statistics steer future generation.

### Risk model (`config/risk_limits.yaml`, defaults)

Max 10% per position, 50% total exposure, 5 positions, $5,000 per order. Daily loss limit 2% and max
drawdown 10%; either one halts trading until manual recovery. Max 20 orders/day and 5/minute. Minimum share price $5.
Price-deviation and stale-data checks, duplicate-order protection, and the market must be open. Long only:
no shorting, leverage, options or futures, and no crypto in the stock bot. When halted, only risk-reducing sells are allowed. The file is
SHA-256-pinned at start-up. A changed file stops order approval until restart, and no agent can write it.

---

## 6. Verification status

| Phase | Status |
|---|---|
| 1 Environment and plan | done |
| 2 Config, logging, database | done, tested |
| 3 Broker (paper guard) and market data | done; guard unit-tested; paper account connection, prices and history download verified |
| 4 Universe and indicators | done, tested (causality tests) |
| 5 Strategy templates | done, tested (8 families + composite; injection rejected) |
| 6 Backtesting and validation | done, tested (no look-ahead, costs, splits, walk-forward) |
| 7 Risk management | done, 19 dedicated tests |
| 8 Agents | done |
| 9 Evolution and champion/challenger | done, tested |
| 10 Execution | done, tested (idempotency, restart, per-order cap) |
| 11 Scheduler, recovery, shutdown | done; restart idempotency tested; continuous scheduling verified in simulation |
| 12 Dashboard | done; every page rendered headlessly; pause/resume and emergency stop tested |
| 13 Notifications | done (local + log); e-mail/Telegram code paths untested without credentials |
| 14 Extended paper observation | **pending**: run `main.py run` for several weeks on your paper account |

Latest results: 131/131 tests pass. An offline 25-day relaxed-gate simulation selects a champion, places
risk-checked orders, and replaces the champion when a challenger qualifies. With the default (strict)
gates on synthetic random-walk data, most candidates are eliminated at the holdout. This is expected: it
shows the anti-overfitting gate working.

## 7. Known limitations and next steps

- No order has been placed through the real paper API yet, stock or crypto (that needs a champion).
- Daily bars only; execution is one rebalance per session with market orders. Intraday and limit orders are not implemented.
- The IEX feed (free) has partial volume. The SIP feed needs an Alpaca data subscription (`data.feed: sip`).
- The ML family often produces few trades under default thresholds, which is legitimate behaviour.
- PostgreSQL works through `DATABASE_URL`, but `create_all` is the migration mechanism. Add Alembic before schema changes in production.
- Notification e-mail/Telegram delivery is untested without real credentials.
- `psutil` is optional; install it to add memory/CPU figures to health reports.
