"""Generational (mu + lambda) GA over normalized genomes.

The search operates only on flat float genomes and scalar fitness values.
Decoding, rendering, loss calculation, and evaluation logging belong in an
injected objective callable shared with the random-search baseline.

Provisional defaults follow the current design proposal and are intended to be
finalized on separate calibration targets.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
import math

import numpy as np

LOW = 0.0
HIGH = 1.0
_SBX_EQUAL_TOL = 1e-14

Evaluate = Callable[[np.ndarray], float]
Genome = np.ndarray


@dataclass(frozen=True)
class GAConfig:
    """Search configuration.

    ``mu + n_gen * lam`` is the exact number of objective calls per run.
    The numerical values below are provisional calibration starting points.
    """

    mu: int = 100
    lam: int = 100
    n_gen: int = 200

    tournament_size: int = 2
    operator_block_size: int = 12

    block_inheritance_probability: float = 0.5
    sbx_eta: float = 2.0
    mutation_eta: float = 20.0

    @property
    def n_evaluations(self) -> int:
        """Total objective calls: initial population plus all offspring."""
        return self.mu + self.n_gen * self.lam

    def validate(self, n_genes: int) -> None:
        if (
            isinstance(n_genes, bool)
            or not isinstance(n_genes, (int, np.integer))
            or n_genes <= 0
        ):
            raise ValueError("n_genes must be a positive integer")
        if self.mu <= 0 or self.lam <= 0 or self.n_gen <= 0:
            raise ValueError("mu, lam, and n_gen must be positive")
        if self.lam % 2 != 0:
            raise ValueError("lam must be even: offspring are generated in pairs")
        if self.tournament_size <= 0:
            raise ValueError("tournament_size must be positive")
        if self.operator_block_size <= 0:
            raise ValueError("operator_block_size must be positive")
        if n_genes % self.operator_block_size != 0:
            raise ValueError(
                "n_genes must be a positive multiple of operator_block_size"
            )
        if not 0.0 <= self.block_inheritance_probability <= 1.0:
            raise ValueError("block_inheritance_probability must be in [0, 1]")
        if not math.isfinite(self.sbx_eta) or self.sbx_eta <= 0.0:
            raise ValueError("sbx_eta must be finite and positive")
        if not math.isfinite(self.mutation_eta) or self.mutation_eta <= 0.0:
            raise ValueError("mutation_eta must be finite and positive")


@dataclass(frozen=True)
class GenerationRecord:
    """Fitness summary for the initial population or one offspring generation."""

    generation: int
    population_best: float
    population_mean: float
    archive_best: float


@dataclass(frozen=True)
class GAResult:
    best_genome: np.ndarray
    best_fitness: float
    n_evaluations: int
    history: tuple[GenerationRecord, ...]


class GASearch:
    """GA using operator-block crossover, SBX, and bounded polynomial mutation.

    No fitness cache or duplicate filtering is applied: every candidate is
    evaluated and consumes one objective call, and equal genomes may occupy
    multiple survivor slots.
    """

    def __init__(
        self,
        evaluate: Evaluate,
        n_genes: int,
        config: GAConfig,
        rng: np.random.Generator,
    ) -> None:
        if not callable(evaluate):
            raise TypeError("evaluate must be callable")
        if not isinstance(rng, np.random.Generator):
            raise TypeError("rng must be a numpy.random.Generator")
        config.validate(n_genes)

        self._evaluate = evaluate
        self._n_genes = int(n_genes)
        self._config = config
        self._rng = rng

        self._n_evaluations = 0
        self._best_genome: Genome | None = None
        self._best_fitness = np.inf

    def run(self) -> GAResult:
        """Run the configured number of generations and return the best found."""
        cfg = self._config
        self._n_evaluations = 0
        self._best_genome = None
        self._best_fitness = np.inf

        # Independent uniform draws in normalized genome space.
        population = self._rng.random((cfg.mu, self._n_genes))
        fitness = self._evaluate_population(population)

        history = [self._record(0, fitness)]

        for generation in range(1, cfg.n_gen + 1):
            offspring = self._make_offspring(population, fitness)
            offspring_fitness = self._evaluate_population(offspring)

            population, fitness = self._select_survivors(
                population,
                fitness,
                offspring,
                offspring_fitness,
            )
            history.append(self._record(generation, fitness))

        if self._n_evaluations != cfg.n_evaluations:
            raise RuntimeError(
                f"expected {cfg.n_evaluations} evaluations, "
                f"made {self._n_evaluations}"
            )
        if self._best_genome is None:
            raise RuntimeError("search produced no best candidate")

        return GAResult(
            best_genome=self._best_genome.copy(),
            best_fitness=float(self._best_fitness),
            n_evaluations=self._n_evaluations,
            history=tuple(history),
        )

    # ------------------------------------------------------------------
    # Evaluation and bookkeeping
    # ------------------------------------------------------------------

    def _evaluate_population(self, genomes: np.ndarray) -> np.ndarray:
        fitness = np.empty(len(genomes), dtype=float)
        for i, genome in enumerate(genomes):
            value = float(self._evaluate(genome.copy()))
            if not np.isfinite(value):
                raise ValueError(f"objective returned non-finite fitness: {value!r}")

            self._n_evaluations += 1
            fitness[i] = value

            if value < self._best_fitness:
                self._best_fitness = value
                self._best_genome = genome.copy()
        return fitness

    def _record(self, generation: int, fitness: np.ndarray) -> GenerationRecord:
        return GenerationRecord(
            generation=generation,
            population_best=float(np.min(fitness)),
            population_mean=float(np.mean(fitness)),
            archive_best=float(self._best_fitness),
        )

    # ------------------------------------------------------------------
    # Parent selection and offspring creation
    # ------------------------------------------------------------------

    def _make_offspring(
        self,
        population: np.ndarray,
        fitness: np.ndarray,
    ) -> np.ndarray:
        children: list[Genome] = []

        for _ in range(self._config.lam // 2):
            parent_a = self._select_parent(population, fitness)
            parent_b = self._select_parent(population, fitness)

            child_a, child_b = self._crossover(parent_a, parent_b)
            children.append(self._mutate(child_a))
            children.append(self._mutate(child_b))

        return np.stack(children)

    def _select_parent(
        self,
        population: np.ndarray,
        fitness: np.ndarray,
    ) -> Genome:
        indices = self._rng.integers(
            0,
            len(population),
            size=self._config.tournament_size,
        )
        contenders = fitness[indices]
        winners = indices[contenders == np.min(contenders)]
        # Seeded random tie-breaking matters for neutral and duplicated presets.
        chosen = int(self._rng.choice(winners))
        return population[chosen].copy()

    def _crossover(
        self,
        parent_a: Genome,
        parent_b: Genome,
    ) -> tuple[Genome, Genome]:
        """Operator-block inheritance with SBX inside recombined blocks."""
        child_a = np.empty(self._n_genes, dtype=float)
        child_b = np.empty(self._n_genes, dtype=float)
        block = self._config.operator_block_size

        for start in range(0, self._n_genes, block):
            stop = start + block

            if self._rng.random() < self._config.block_inheritance_probability:
                block_a = parent_a[start:stop].copy()
                block_b = parent_b[start:stop].copy()
            else:
                block_a, block_b = self._sbx_pair(
                    parent_a[start:stop],
                    parent_b[start:stop],
                )

            # Randomize block orientation so inherited and recombined blocks
            # combine freely across the two children.
            if self._rng.random() < 0.5:
                block_a, block_b = block_b, block_a

            child_a[start:stop] = block_a
            child_b[start:stop] = block_b

        return child_a, child_b

    def _sbx_pair(
        self,
        x: np.ndarray,
        y: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Bounded simulated binary crossover for one operator block."""
        eta = self._config.sbx_eta
        exponent = 1.0 / (eta + 1.0)
        child_a = np.empty_like(x, dtype=float)
        child_b = np.empty_like(y, dtype=float)

        for i in range(len(x)):
            parent_a = float(x[i])
            parent_b = float(y[i])

            if abs(parent_a - parent_b) <= _SBX_EQUAL_TOL:
                child_a[i] = parent_a
                child_b[i] = parent_b
                continue

            lower = min(parent_a, parent_b)
            upper = max(parent_a, parent_b)
            difference = upper - lower
            rand = float(self._rng.random())

            beta = 1.0 + 2.0 * (lower - LOW) / difference
            alpha = 2.0 - beta ** -(eta + 1.0)
            if rand <= 1.0 / alpha:
                beta_q = (rand * alpha) ** exponent
            else:
                beta_q = (1.0 / (2.0 - rand * alpha)) ** exponent
            value_a = 0.5 * (lower + upper - beta_q * difference)

            beta = 1.0 + 2.0 * (HIGH - upper) / difference
            alpha = 2.0 - beta ** -(eta + 1.0)
            if rand <= 1.0 / alpha:
                beta_q = (rand * alpha) ** exponent
            else:
                beta_q = (1.0 / (2.0 - rand * alpha)) ** exponent
            value_b = 0.5 * (lower + upper + beta_q * difference)

            value_a = float(np.clip(value_a, LOW, HIGH))
            value_b = float(np.clip(value_b, LOW, HIGH))

            # Randomize which child receives which side of the pair.
            if self._rng.random() <= 0.5:
                value_a, value_b = value_b, value_a

            child_a[i] = value_a
            child_b[i] = value_b

        return child_a, child_b

    def _mutate(self, child: Genome) -> Genome:
        """Apply bounded polynomial mutation independently at probability 1/N."""
        result = child.copy()
        probability = 1.0 / self._n_genes
        mask = self._rng.random(self._n_genes) < probability

        for index in np.flatnonzero(mask):
            result[index] = self._polynomial_mutation(float(result[index]))

        return result

    def _polynomial_mutation(self, value: float) -> float:
        """Bounded polynomial mutation of one gene in [0, 1]."""
        eta = self._config.mutation_eta
        exponent = 1.0 / (eta + 1.0)
        rand = float(self._rng.random())

        if rand < 0.5:
            xy = 1.0 - value
            val = 2.0 * rand + (1.0 - 2.0 * rand) * xy ** (eta + 1.0)
            delta_q = val ** exponent - 1.0
        else:
            xy = value
            val = 2.0 * (1.0 - rand) + 2.0 * (rand - 0.5) * xy ** (eta + 1.0)
            delta_q = 1.0 - val ** exponent

        return float(np.clip(value + delta_q, LOW, HIGH))

    # ------------------------------------------------------------------
    # Survivor selection: (mu + lambda)
    # ------------------------------------------------------------------

    def _select_survivors(
        self,
        parents: np.ndarray,
        parent_fitness: np.ndarray,
        offspring: np.ndarray,
        offspring_fitness: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray]:
        pool = np.concatenate((parents, offspring), axis=0)
        pool_fitness = np.concatenate((parent_fitness, offspring_fitness))

        # Shuffle first, then stable-sort by fitness, so equal-fitness
        # candidates are resolved by the seeded RNG rather than by age.
        order = self._rng.permutation(len(pool))
        order = order[np.argsort(pool_fitness[order], kind="stable")]
        survivors = order[: self._config.mu]

        return pool[survivors].copy(), pool_fitness[survivors].copy()
