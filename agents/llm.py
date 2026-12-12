"""Optional Claude advisor for research agents (disabled by default: agents.llm_enabled).

Safety boundary
  * Output is used ONLY as (a) free-text commentary stored in reports, or (b) candidate
    genomes that must pass engine.strategy_engine.validate_genome (bounded numbers for a fixed
    set of templates). Nothing returned by the model is ever executed.
  * The model is never consulted for risk or order decisions.
  * A per-day call budget caps cost; failures degrade silently to "no advice".
"""
from __future__ import annotations

import json
import logging
import re
from datetime import date
from typing import List, Optional

from config.settings import AgentsCfg, Secrets
from engine.strategy_engine import (EXIT_SPACE, REGIME_FILTERS, SIZING_METHODS, SIZING_SPACE, TEMPLATES,
                                    GenomeError, validate_genome)

log = logging.getLogger(__name__)


class LLMAdvisor:
    def __init__(self, cfg: AgentsCfg, secrets: Secrets):
        self.cfg = cfg
        self.enabled = bool(cfg.llm_enabled)
        self._client = None
        self._day: Optional[date] = None
        self._calls = 0
        if self.enabled:
            try:
                import anthropic
                key = secrets.anthropic_api_key.get_secret_value() if secrets.anthropic_api_key else None
                # With no key, the SDK resolves ANTHROPIC_API_KEY or an `ant auth login` profile.
                self._client = anthropic.Anthropic(api_key=key) if key else anthropic.Anthropic()
            except Exception as exc:  # noqa: BLE001
                log.warning("LLM advisor disabled: %s", type(exc).__name__)
                self.enabled = False

    def _budget_ok(self) -> bool:
        today = date.today()
        if self._day != today:
            self._day, self._calls = today, 0
        return self._calls < self.cfg.llm_max_calls_per_day

    def _ask(self, system: str, prompt: str, max_tokens: int = 4000) -> Optional[str]:
        if not self.enabled or self._client is None or not self._budget_ok():
            return None
        self._calls += 1
        try:
            import anthropic
            resp = self._client.beta.messages.create(
                model=self.cfg.llm_model, max_tokens=max_tokens, system=system,
                messages=[{"role": "user", "content": prompt}],
                thinking={"type": "adaptive"}, output_config={"effort": "low"},
                betas=["server-side-fallback-2026-07-01"], fallbacks="default")
            if resp.stop_reason == "refusal":
                log.info("LLM declined the request")
                return None
            return "".join(b.text for b in resp.content if b.type == "text").strip() or None
        except anthropic.RateLimitError:
            log.warning("LLM rate limited; skipping")
        except anthropic.APIStatusError as exc:
            log.warning("LLM API error %s; skipping", exc.status_code)
        except anthropic.APIConnectionError:
            log.warning("LLM unreachable; skipping")
        return None

    def commentary(self, title: str, facts: dict) -> Optional[str]:
        return self._ask(
            "You are a cautious quantitative research assistant. Summarise the facts given in at most 120 "
            "words for an operator. Do not give investment advice and do not invent numbers.",
            f"{title}\n\nFacts (JSON):\n{json.dumps(facts, default=str)[:12000]}", max_tokens=2000)

    def propose_genomes(self, regime: str, learning: dict, n: int = 3) -> List[dict]:
        spec = {
            "templates": {f: {k: [s.low, s.high, s.kind] for k, s in t.params.items()} for f, t in TEMPLATES.items()},
            "exits": {k: [s.low, s.high, s.kind] for k, s in EXIT_SPACE.items()},
            "sizing": {"method": list(SIZING_METHODS), **{k: [s.low, s.high, s.kind] for k, s in SIZING_SPACE.items()}},
            "regime_filter": list(REGIME_FILTERS),
        }
        text = self._ask(
            "You propose parameter sets for a constrained strategy search. Reply with ONLY a JSON array of objects "
            "shaped {family, params, exits, sizing, regime_filter}, using exactly the families and parameter names "
            "given, with values inside the given ranges. No prose.",
            f"Current market regime: {regime}\nWhat has worked / failed so far: "
            f"{json.dumps(learning, default=str)[:8000]}\nAllowed space: {json.dumps(spec)}\nPropose {n} candidates.")
        if not text:
            return []
        m = re.search(r"\[.*\]", text, re.S)
        try:
            items = json.loads(m.group(0) if m else text)
        except (json.JSONDecodeError, AttributeError):
            return []
        out = []
        for item in items if isinstance(items, list) else []:
            try:
                out.append(validate_genome(item))
            except GenomeError as exc:
                log.info("discarded invalid LLM genome: %s", exc)
        return out[:n]
