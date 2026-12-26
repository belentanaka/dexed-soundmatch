"""Unit tests for the finite-budget (mu + lambda) GA."""

import unittest

import numpy as np

from lib.ga_search import GAConfig, GASearch


def make_config(**overrides):
    values = dict(
        mu=8,
        lam=6,
        n_gen=4,
        tournament_size=2,
        block_inheritance_probability=0.5,
        sbx_eta=2.0,
        mutation_eta=20.0,
    )
    values.update(overrides)
    return GAConfig(**values)


class GASearchTests(unittest.TestCase):
    def make_search(self, evaluate, n_genes=24, seed=7, **overrides):
        return GASearch(
            evaluate=evaluate,
            n_genes=n_genes,
            config=make_config(**overrides),
            rng=np.random.default_rng(seed),
        )

    def test_default_config_has_provisional_budget(self):
        config = GAConfig()
        self.assertEqual(config.n_evaluations, 20_100)
        for n_genes in (12, 24, 36, 48):
            config.validate(n_genes)

    def test_rejects_invalid_configuration(self):
        with self.assertRaises(ValueError):
            GAConfig(lam=5).validate(24)
        with self.assertRaises(ValueError):
            GAConfig(mu=0).validate(24)
        with self.assertRaises(ValueError):
            GAConfig().validate(13)
        with self.assertRaises(ValueError):
            GAConfig(block_inheritance_probability=1.1).validate(24)
        with self.assertRaises(ValueError):
            GAConfig(sbx_eta=float("nan")).validate(24)

    def test_run_uses_exact_number_of_evaluations(self):
        evaluated = []

        def objective(genome):
            evaluated.append(genome.copy())
            return float(np.sum((genome - 0.3) ** 2))

        config = make_config()
        result = self.make_search(objective, **{
            key: getattr(config, key)
            for key in (
                "mu", "lam", "n_gen", "tournament_size",
                "block_inheritance_probability", "sbx_eta", "mutation_eta",
            )
        }).run()

        self.assertEqual(len(evaluated), config.n_evaluations)
        self.assertEqual(result.n_evaluations, config.n_evaluations)
        self.assertEqual(len(result.history), config.n_gen + 1)

        fitnesses = [float(np.sum((genome - 0.3) ** 2)) for genome in evaluated]
        best_index = int(np.argmin(fitnesses))
        self.assertEqual(result.best_fitness, fitnesses[best_index])
        np.testing.assert_array_equal(result.best_genome, evaluated[best_index])

        for genome in evaluated:
            self.assertTrue(np.all(np.isfinite(genome)))
            self.assertTrue(np.all((genome >= 0.0) & (genome <= 1.0)))

        archive = [record.archive_best for record in result.history]
        self.assertEqual(archive, sorted(archive, reverse=True))
        self.assertEqual(
            [record.generation for record in result.history],
            list(range(config.n_gen + 1)),
        )

    def test_same_seed_reproduces_run(self):
        def objective(genome):
            return float(np.sum(np.abs(genome - 0.4)))

        first = self.make_search(objective, seed=123).run()
        second = self.make_search(objective, seed=123).run()
        other = self.make_search(objective, seed=124).run()

        np.testing.assert_array_equal(first.best_genome, second.best_genome)
        self.assertEqual(first.best_fitness, second.best_fitness)
        self.assertEqual(first.history, second.history)
        self.assertFalse(np.array_equal(first.best_genome, other.best_genome))

    def test_intact_blocks_are_inherited_whole_and_randomly_oriented(self):
        rng = np.random.default_rng(11)
        search = GASearch(
            evaluate=lambda genome: 0.0,
            n_genes=24,
            config=make_config(block_inheritance_probability=1.0),
            rng=rng,
        )
        parent_a = np.array([0.1] * 12 + [0.2] * 12)
        parent_b = np.array([0.8] * 12 + [0.9] * 12)

        child_blocks = set()
        for _ in range(40):
            child_a, child_b = search._crossover(parent_a, parent_b)
            for start in (0, 12):
                stop = start + 12
                a_is_a = np.array_equal(
                    child_a[start:stop], parent_a[start:stop]
                )
                a_is_b = np.array_equal(
                    child_a[start:stop], parent_b[start:stop]
                )
                self.assertTrue(a_is_a or a_is_b)

                b_is_a = np.array_equal(
                    child_b[start:stop], parent_a[start:stop]
                )
                b_is_b = np.array_equal(
                    child_b[start:stop], parent_b[start:stop]
                )
                self.assertTrue(b_is_a or b_is_b)
                self.assertNotEqual(a_is_a, a_is_b)
                self.assertNotEqual(b_is_a, b_is_b)
                self.assertEqual(a_is_a, b_is_b)

            child_blocks.add((
                bool(np.array_equal(child_a[:12], parent_a[:12])),
                bool(np.array_equal(child_a[12:], parent_a[12:])),
            ))

        # Both blocks take independent orientations across matings.
        self.assertEqual(
            child_blocks,
            {(True, True), (True, False), (False, True), (False, False)},
        )

    def test_sbx_preserves_bounds_and_equal_parents(self):
        search = self.make_search(
            lambda genome: 0.0,
            n_genes=12,
            block_inheritance_probability=0.0,
        )
        equal = np.full(12, 0.375)
        child_a, child_b = search._sbx_pair(equal, equal)
        np.testing.assert_array_equal(child_a, equal)
        np.testing.assert_array_equal(child_b, equal)

        rng = np.random.default_rng(99)
        for _ in range(300):
            parent_a = rng.random(12)
            parent_b = rng.random(12)
            child_a, child_b = search._sbx_pair(parent_a, parent_b)
            self.assertTrue(np.all(np.isfinite(child_a)))
            self.assertTrue(np.all(np.isfinite(child_b)))
            self.assertTrue(np.all((child_a >= 0.0) & (child_a <= 1.0)))
            self.assertTrue(np.all((child_b >= 0.0) & (child_b <= 1.0)))

    def test_polynomial_mutation_stays_bounded(self):
        search = self.make_search(lambda genome: 0.0, n_genes=12)
        for value in (0.0, 1e-6, 0.2, 0.5, 0.8, 1.0 - 1e-6, 1.0):
            for _ in range(100):
                mutated = search._polynomial_mutation(value)
                self.assertTrue(np.isfinite(mutated))
                self.assertGreaterEqual(mutated, 0.0)
                self.assertLessEqual(mutated, 1.0)

    def test_mutation_probability_is_one_over_n(self):
        for n_genes in (12, 48):
            search = self.make_search(lambda genome: 0.0, n_genes=n_genes)
            child = np.full(n_genes, 0.5)
            changed = []
            for _ in range(4000):
                mutated = search._mutate(child)
                changed.append(int(np.sum(mutated != child)))
            mean_changed = float(np.mean(changed))
            self.assertAlmostEqual(mean_changed, 1.0, delta=0.08)

    def test_plus_survival_keeps_best_and_discards_worst(self):
        search = self.make_search(lambda genome: 0.0, mu=3, lam=4)
        parents = np.arange(4 * 24, dtype=float).reshape(4, 24)
        parent_fitness = np.array([4.0, 1.0, 8.0, 2.0])
        offspring = np.arange(100, 100 + 4 * 24, dtype=float).reshape(4, 24)
        offspring_fitness = np.array([0.0, 9.0, 3.0, 7.0])

        survivors, fitness = search._select_survivors(
            parents, parent_fitness, offspring, offspring_fitness
        )

        np.testing.assert_array_equal(fitness, [0.0, 1.0, 2.0])
        np.testing.assert_array_equal(survivors[0], offspring[0])
        np.testing.assert_array_equal(survivors[1], parents[1])
        np.testing.assert_array_equal(survivors[2], parents[3])

    def test_nonfinite_fitness_is_rejected(self):
        search = self.make_search(lambda genome: float("nan"))
        with self.assertRaises(ValueError):
            search.run()


if __name__ == "__main__":
    unittest.main()
