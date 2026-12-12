"""AGENT 2 - Strategy Generation. Produces candidate genomes from approved templates only.

It has no access to the test holdout, the broker or the risk module.
"""
from __future__ import annotations

import random
from typing import List, Optional

from agents.base import BaseAgent
from agents.llm import LLMAdvisor
from database.database import Database
from engine.evolution_engine import GenerationRequest
from engine.strategy_engine import crossover, mutate, random_genome
from engine.strategy_repository import StrategyRepository


class StrategyGenerationAgent(BaseAgent):
    name = "strategy_generation"

    def __init__(self, db: Database, repo: StrategyRepository, llm: Optional[LLMAdvisor] = None):
        super().__init__(db)
        self.repo = repo
        self.llm = llm

    def _one(self, req: GenerationRequest, rng: random.Random):
        if req.op == "mutation":
            p = req.parents[0]
            return mutate(p.config["genome"], rng), [p.id]
        if req.op == "crossover":
            a, b = req.parents
            return crossover(a.config["genome"], b.config["genome"], rng), [a.id, b.id]
        return random_genome(rng, req.family), []

    def generate(self, requests: List[GenerationRequest], generation: int, regime: str,
                 rng: random.Random, max_attempts: int = 5) -> List[str]:
        def work():
            created: List[str] = []
            duplicates = 0
            for req in requests:
                for _ in range(max_attempts):              # retry when a genome was already tried
                    genome, parents = self._one(req, rng)
                    st = self.repo.add(genome, generation, parents, req.op, regime, agent=self.name)
                    if st:
                        created.append(st.id)
                        break
                    duplicates += 1
            if self.llm and self.llm.enabled:
                for g in self.llm.propose_genomes(regime, self.repo.learning_summary()):
                    st = self.repo.add(g, generation, [], "llm", regime, agent=self.name)
                    if st:
                        created.append(st.id)
            self.decide(f"generation {generation}: created {len(created)} candidates "
                        f"({duplicates} duplicate/previously-failed genomes skipped)",
                        {"generation": generation, "created": created, "regime": regime})
            return created
        return self.run(f"generate generation {generation}", work) or []
