"""Unit tests for deterministic target generation and artifact writing."""

from __future__ import annotations

from dataclasses import replace
import json
from pathlib import Path
import shutil
import tempfile
import unittest

import numpy as np

from lib.base_preset import make_base_preset
from lib.param_space import ParamSpace
from lib.target_gen import (
    CandidateOutcome,
    TargetGenConfig,
    TargetGenerationError,
    _default_modulator_modes,
    compute_mrstft_diagnostics,
    generate_target_suite,
    load_target_manifest,
    sample_native_preset,
    select_targets,
)
from lib.target_quality import (
    AudioFeatures,
    CandidateAssessment,
    QualityConfig,
    RenderSpec,
    SynthRenderer,
    assess_preset,
    preset_structure_failures,
)


def features_with_centroid(centroid: float) -> AudioFeatures:
    return AudioFeatures(
        peak=0.4,
        note_rms=0.1,
        dc_offset=0.0,
        active_frame_fraction=1.0,
        tail_rms_ratio=0.0,
        end_abs_peak_ratio=0.0,
        spectral_centroid_hz=float(centroid),
        hf_power_share=0.0,
        spectral_flatness=0.0,
    )


def passing_outcome(
    index: int,
    native_key: tuple[int, ...],
    centroid: float,
    descriptor: list[float],
    *,
    active_ops: tuple[int, ...] = (0, 1),
) -> CandidateOutcome:
    assessment = CandidateAssessment(
        features=features_with_centroid(centroid),
        operators=(),
        failures=(),
    )
    return CandidateOutcome(
        candidate_index=index,
        passed=True,
        failures=(),
        assessment=assessment,
        genome=np.zeros(12 * len(active_ops), dtype=np.float32),
        descriptor=np.asarray(descriptor, dtype=np.float64),
        native_key=native_key,
    )


class BasePresetTests(unittest.TestCase):
    def test_canonical_base_preset_has_fixed_neutral_fields(self):
        patch = make_base_preset().to_patch()
        self.assertEqual(patch.algorithm, 0)
        self.assertEqual(patch.feedback, 0)
        self.assertEqual(patch.transpose, 24)
        self.assertTrue(patch.osc_key_sync)
        self.assertEqual(patch.pitch_mod_sensitivity, 0)
        self.assertEqual(patch.lfo.pitch_mod_depth, 0)
        self.assertEqual(patch.lfo.amp_mod_depth, 0)
        self.assertFalse(patch.lfo.sync)
        self.assertEqual(list(patch.pitch_envelope.rates), [99, 99, 99, 99])
        self.assertEqual(list(patch.pitch_envelope.levels), [50, 50, 50, 50])
        for op in patch.op:
            self.assertEqual(op.output_level, 0)
            self.assertEqual(op.frequency_mode, 0)
            self.assertEqual(op.velocity_sensitivity, 0)
            self.assertEqual(op.amp_mod_sensitivity, 0)
            self.assertEqual(op.rate_scaling, 0)
            self.assertEqual(op.left_depth, 0)
            self.assertEqual(op.right_depth, 0)


class TargetConfigTests(unittest.TestCase):
    def test_default_unlocking_prefixes(self):
        config = TargetGenConfig()
        self.assertEqual(config.unlocking_order_zero_based, (0, 1, 2, 3))
        self.assertEqual(
            config.active_sets,
            ((0,), (0, 1), (0, 1, 2), (0, 1, 2, 3)),
        )

    def test_config_json_roundtrip(self):
        config = TargetGenConfig()
        data = json.loads(json.dumps(config.to_dict()))
        restored = TargetGenConfig.from_dict(data)
        self.assertEqual(restored, config)

    def test_rejects_invalid_configs_and_orders(self):
        with self.assertRaises(ValueError):
            TargetGenConfig(pool_size=0)
        with self.assertRaises(ValueError):
            TargetGenConfig(n_per_test=5, pool_size=4)
        with self.assertRaises(ValueError):
            TargetGenConfig(unlocking_order_zero_based=(1, 0, 2, 3))
        with self.assertRaises(ValueError):
            TargetGenConfig(unlocking_order_zero_based=(0, 1, 2))
        mode = replace(
            _default_modulator_modes()[0],
            color_ratios=(),
            color_probability=0.5,
        )
        with self.assertRaises(ValueError):
            TargetGenConfig(modulator_modes=(mode,))


class NativeSamplingTests(unittest.TestCase):
    def test_sampling_roundtrip_frozen_fields_and_render(self):
        config = TargetGenConfig()
        base_patch = make_base_preset().to_patch()
        renderer = SynthRenderer()
        spec = RenderSpec.from_synth()
        quality = QualityConfig()

        for offset, active in enumerate(config.active_sets):
            with self.subTest(active=active):
                rng = np.random.default_rng(100 + offset)
                space = ParamSpace.for_operators(make_base_preset(), active)
                self.assertEqual(space.n_params, 12 * len(active))

                # The sampler is a proposal prior, so keep drawing until one
                # candidate passes the quality/utilization gates for this test.
                sampled = preset = None
                genome = None
                for _ in range(100):
                    candidate = sample_native_preset(active, rng, config)
                    candidate_genome = space.encode(candidate)
                    candidate_preset = space.decode(candidate_genome)
                    assessment = assess_preset(
                        renderer, candidate_preset, active, spec, quality
                    )
                    if assessment.passed:
                        sampled = candidate
                        preset = candidate_preset
                        genome = candidate_genome
                        break
                self.assertIsNotNone(sampled, "no passing candidate in 100 draws")
                self.assertEqual(genome.shape, (space.n_params,))
                self.assertTrue(np.all(np.isfinite(genome)))
                self.assertTrue(np.all((genome >= 0.0) & (genome <= 1.0)))

                np.testing.assert_array_equal(space.encode(preset), genome)
                self.assertEqual(preset_structure_failures(preset, active), ())

                sampled_patch = sampled.to_patch()
                decoded_patch = preset.to_patch()
                self.assertEqual(decoded_patch.algorithm, 0)
                self.assertEqual(decoded_patch.feedback, 0)
                self.assertEqual(
                    decoded_patch.transpose, base_patch.transpose
                )
                self.assertEqual(
                    decoded_patch.lfo.pitch_mod_depth,
                    base_patch.lfo.pitch_mod_depth,
                )
                self.assertEqual(
                    list(decoded_patch.pitch_envelope.levels),
                    list(base_patch.pitch_envelope.levels),
                )

                for op in range(6):
                    decoded_op = decoded_patch.op[op]
                    self.assertEqual(decoded_op.velocity_sensitivity, 0)
                    self.assertEqual(decoded_op.amp_mod_sensitivity, 0)
                    self.assertEqual(decoded_op.rate_scaling, 0)
                    self.assertEqual(decoded_op.left_depth, 0)
                    self.assertEqual(decoded_op.right_depth, 0)
                    self.assertEqual(decoded_op.frequency_mode, 0)
                    if op in active:
                        original = sampled_patch.op[op]
                        self.assertEqual(
                            list(decoded_op.envelope.rates),
                            list(original.envelope.rates),
                        )
                        self.assertEqual(
                            list(decoded_op.envelope.levels),
                            list(original.envelope.levels),
                        )
                        self.assertEqual(
                            decoded_op.output_level, original.output_level
                        )
                        self.assertGreater(decoded_op.output_level, 0)
                        self.assertEqual(
                            decoded_op.frequency_coarse,
                            original.frequency_coarse,
                        )
                        self.assertEqual(
                            decoded_op.frequency_fine,
                            original.frequency_fine,
                        )
                        self.assertEqual(decoded_op.detune, original.detune)
                        self.assertEqual(decoded_op.envelope.levels[3], 0)
                    else:
                        self.assertEqual(decoded_op.output_level, 0)

                audio_a = renderer.render(preset)
                audio_b = renderer.render(preset)
                self.assertTrue(np.array_equal(audio_a, audio_b))
                self.assertTrue(assessment.passed, assessment.failures)
                self.assertEqual(
                    sorted(item.op_index for item in assessment.operators),
                    list(active),
                )

    def test_modulator_utilization_on_known_strong_and_weak_fm(self):
        renderer = SynthRenderer()
        spec = renderer.spec
        quality = QualityConfig()

        def make_fm(mod_level: int, mod_sustain: int):
            patch = make_base_preset().to_patch()
            patch.op[0].output_level = 95
            patch.op[0].envelope.levels = [98, 94, 90, 0]
            patch.op[0].envelope.rates = [85, 60, 50, 85]
            patch.op[0].frequency_coarse = 1
            patch.op[0].frequency_fine = 0

            patch.op[1].output_level = mod_level
            patch.op[1].envelope.levels = [99, mod_sustain, mod_sustain, 0]
            patch.op[1].envelope.rates = [90, 60, 50, 85]
            patch.op[1].frequency_coarse = 2
            patch.op[1].frequency_fine = 0
            return patch.to_preset()

        strong = assess_preset(
            renderer, make_fm(95, 95), (0, 1), spec, quality
        )
        self.assertTrue(strong.passed, strong.failures)
        operator_map = {item.op_index: item for item in strong.operators}
        self.assertGreater(
            operator_map[1].modulator_spectral_tvd,
            quality.modulator_spectral_tvd_min,
        )

        weak = assess_preset(
            renderer, make_fm(35, 35), (0, 1), spec, quality
        )
        self.assertFalse(weak.passed)
        self.assertIn("modulator_utilization:1", weak.failures)

        muted = assess_preset(renderer, make_fm(0, 95), (0, 1), spec, quality)
        self.assertFalse(muted.passed)
        self.assertIn("active_output_level:1", muted.failures)


class SelectionTests(unittest.TestCase):
    def test_deduplicates_filters_and_balances_strata(self):
        config = replace(TargetGenConfig(), n_per_test=3)
        passers = [
            passing_outcome(0, (1,), 200.0, [0.0, 0.0]),
            passing_outcome(1, (2,), 300.0, [1.0, 0.0]),
            passing_outcome(2, (3,), 800.0, [0.0, 1.0]),
            passing_outcome(3, (4,), 900.0, [2.0, 1.0]),
            passing_outcome(4, (5,), 2000.0, [1.0, 2.0]),
            passing_outcome(5, (6,), 2500.0, [0.0, 3.0]),
            passing_outcome(6, (2,), 320.0, [9.0, 9.0]),  # duplicate native key
        ]
        rejected = CandidateOutcome(
            candidate_index=7,
            passed=False,
            failures=("peak",),
            assessment=CandidateAssessment(
                features=None, operators=(), failures=("peak",)
            ),
        )
        selected, n_unique = select_targets(
            passers + [rejected], (0, 1), config
        )
        self.assertEqual(n_unique, 6)
        self.assertEqual(len(selected), 3)
        self.assertEqual(
            [item.candidate_index for item in selected],
            sorted(item.candidate_index for item in selected),
        )
        centroids = [item.assessment.features.spectral_centroid_hz for item in selected]
        strata = {
            0 if c < 650 else (1 if c < 1400 else 2) for c in centroids
        }
        self.assertEqual(strata, {0, 1, 2})
        self.assertNotIn(6, [item.candidate_index for item in selected])

        again, _ = select_targets(list(reversed(passers + [rejected])), (0, 1), config)
        self.assertEqual(
            [item.candidate_index for item in again],
            [item.candidate_index for item in selected],
        )

    def test_balance_quota_when_n_not_divisible_by_three(self):
        config = replace(TargetGenConfig(), n_per_test=4)
        passers = [
            passing_outcome(0, (1,), 200.0, [0.0]),
            passing_outcome(1, (2,), 300.0, [5.0]),
            passing_outcome(2, (3,), 800.0, [2.0]),
            passing_outcome(3, (4,), 2000.0, [3.0]),
        ]
        selected, _ = select_targets(passers, (0, 1), config)
        centroids = [item.assessment.features.spectral_centroid_hz for item in selected]
        low_count = sum(centroid < 650 for centroid in centroids)
        self.assertEqual(low_count, 2)
        self.assertEqual(len(selected), 4)

    def test_insufficient_unique_passers_raises(self):
        config = replace(TargetGenConfig(), n_per_test=3)
        passers = [
            passing_outcome(0, (1,), 200.0, [0.0]),
            passing_outcome(1, (1,), 300.0, [1.0]),  # duplicate key
            passing_outcome(2, (2,), 800.0, [0.0]),
        ]
        with self.assertRaises(TargetGenerationError):
            select_targets(passers, (0, 1), config)


class EndToEndGenerationTests(unittest.TestCase):
    def _small_config(self) -> TargetGenConfig:
        return replace(TargetGenConfig(), pool_size=80, n_per_test=2)

    def test_reproducible_across_workers_and_writes_artifacts(self):
        config = self._small_config()
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            single_dir = root / "single"
            parallel_dir = root / "parallel"
            manifest_one = generate_target_suite(
                master_seed=123,
                config=config,
                out_dir=single_dir,
                workers=1,
                include_mrstft_diagnostics=False,
            )
            manifest_two = generate_target_suite(
                master_seed=123,
                config=config,
                out_dir=parallel_dir,
                workers=2,
                include_mrstft_diagnostics=False,
            )

            self.assertEqual(manifest_one["master_seed"], 123)
            self.assertEqual(
                manifest_one["unlocking_order_proposal"], [1, 2, 3, 4]
            )
            self.assertEqual(
                manifest_one["unlocking_order_zero_based"], [0, 1, 2, 3]
            )
            self.assertEqual(
                manifest_one["generator_config"], config.to_dict()
            )
            self.assertEqual(
                manifest_one["render_spec"], manifest_two["render_spec"]
            )
            self.assertEqual(
                manifest_one["base_preset_sha256"],
                manifest_two["base_preset_sha256"],
            )

            expected_active = [
                [0],
                [0, 1],
                [0, 1, 2],
                [0, 1, 2, 3],
            ]
            expected_n_params = [12, 24, 36, 48]
            for index in range(4):
                test_one = manifest_one["tests"][index]
                test_two = manifest_two["tests"][index]
                self.assertEqual(
                    test_one["active_ops_zero_based"], expected_active[index]
                )
                self.assertEqual(
                    test_one["active_ops_proposal"],
                    [op + 1 for op in expected_active[index]],
                )
                self.assertEqual(test_one["n_params"], expected_n_params[index])
                self.assertEqual(test_one["pool_size"], 80)
                self.assertEqual(len(test_one["targets"]), 2)
                self.assertEqual(test_one["targets"], test_two["targets"])
                self.assertEqual(
                    test_one["mr_stft_symmetric_pairwise"], None
                )
                for target in test_one["targets"]:
                    self.assertEqual(
                        target["metrics"]["passed"], True
                    )
                    self.assertEqual(target["metrics"]["failures"], [])
                    self.assertEqual(
                        [op["op_index"] for op in target["metrics"]["operators"]],
                        expected_active[index],
                    )
                    self.assertEqual(len(target["genome"]), 12 * (index + 1))
                    self.assertTrue(
                        all(0.0 <= value <= 1.0 for value in target["genome"])
                    )

                label = f"test_{index + 1:02d}"
                audio_one = np.load(
                    single_dir / "audio" / f"{label}_target_00.npy"
                )
                audio_two = np.load(
                    parallel_dir / "audio" / f"{label}_target_00.npy"
                )
                self.assertTrue(np.array_equal(audio_one, audio_two))
                self.assertEqual(audio_one.shape, (RenderSpec.from_synth().sample_count,))
                wav_path = single_dir / "audio" / f"{label}_target_00.wav"
                self.assertTrue(wav_path.exists())
                self.assertGreater(wav_path.stat().st_size, 44)

            self.assertTrue(
                (single_dir / "manifest.json").exists()
            )
            self.assertTrue((single_dir / "targets.npz").exists())
            self.assertTrue((single_dir / "pool_summary.json").exists())
            self.assertTrue((single_dir / "pool_candidates.json").exists())
            with np.load(single_dir / "targets.npz") as arrays:
                self.assertEqual(arrays["test_01_genomes"].shape, (2, 12))
                self.assertEqual(arrays["test_04_genomes"].shape, (2, 48))
                self.assertEqual(arrays["test_04_preset_arrays"].shape, (2, 145))
            with (single_dir / "pool_summary.json").open(
                "r", encoding="utf-8"
            ) as handle:
                summary = json.load(handle)
            for index in range(4):
                label = f"test_{index + 1:02d}"
                self.assertEqual(summary[label]["pool_size"], 80)
                self.assertGreaterEqual(summary[label]["n_passed"], 2)
                self.assertGreaterEqual(summary[label]["n_unique_passed"], 2)

            # Loading saved targets verifies current render/base compatibility.
            loaded = load_target_manifest(single_dir)
            self.assertEqual(loaded["master_seed"], 123)
            self.assertEqual(loaded["tests"], manifest_one["tests"])

            corrupt_dir = root / "corrupt_render_spec"
            shutil.copytree(single_dir, corrupt_dir)
            corrupt_manifest_path = corrupt_dir / "manifest.json"
            with corrupt_manifest_path.open("r", encoding="utf-8") as handle:
                corrupt_manifest = json.load(handle)
            corrupt_manifest["render_spec"]["note_duration"] = 2.0
            with corrupt_manifest_path.open("w", encoding="utf-8") as handle:
                json.dump(corrupt_manifest, handle)
            with self.assertRaises(ValueError):
                load_target_manifest(corrupt_dir)
            self.assertEqual(
                load_target_manifest(corrupt_dir, check_compatibility=False)[
                    "master_seed"
                ],
                123,
            )

            corrupt_base_dir = root / "corrupt_base_hash"
            shutil.copytree(single_dir, corrupt_base_dir)
            corrupt_manifest_path = corrupt_base_dir / "manifest.json"
            with corrupt_manifest_path.open("r", encoding="utf-8") as handle:
                corrupt_manifest = json.load(handle)
            corrupt_manifest["base_preset_sha256"] = "0" * 64
            with corrupt_manifest_path.open("w", encoding="utf-8") as handle:
                json.dump(corrupt_manifest, handle)
            with self.assertRaises(ValueError):
                load_target_manifest(corrupt_base_dir)

            # Existing output directory is never overwritten.
            with self.assertRaises(FileExistsError):
                generate_target_suite(
                    master_seed=123,
                    config=config,
                    out_dir=single_dir,
                    workers=1,
                    include_mrstft_diagnostics=False,
                )

            different_dir = root / "different"
            manifest_other = generate_target_suite(
                master_seed=124,
                config=config,
                out_dir=different_dir,
                workers=1,
                include_mrstft_diagnostics=False,
            )
            any_different = any(
                manifest_one["tests"][index]["targets"]
                != manifest_other["tests"][index]["targets"]
                for index in range(4)
            )
            self.assertTrue(any_different)

    def test_mrstft_diagnostics_shape_and_proper_order(self):
        spec = RenderSpec.from_synth()
        renderer = SynthRenderer()
        presets = []
        for seed in (1, 2):
            rng = np.random.default_rng(seed)
            presets.append(sample_native_preset((0, 1), rng))
        audios = [renderer.render(preset) for preset in presets]
        diagnostics = compute_mrstft_diagnostics(audios, spec)
        self.assertEqual(len(diagnostics["mr_stft_silence_to_target"]), 2)
        for value in diagnostics["mr_stft_silence_to_target"]:
            self.assertGreater(value, 0.0)
            # Proper (silence, target) ordering gives moderate values, not the
            # huge denominator-in-zero blow-up of the reversed argument order.
            self.assertLess(value, 1000.0)
        matrix = diagnostics["mr_stft_symmetric_pairwise"]
        self.assertEqual(len(matrix), 2)
        self.assertEqual(matrix[0][0], 0.0)
        self.assertEqual(matrix[1][1], 0.0)
        self.assertAlmostEqual(matrix[0][1], matrix[1][0])


if __name__ == "__main__":
    unittest.main()
