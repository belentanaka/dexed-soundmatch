"""Unit tests for pure-NumPy target quality and utilization gates."""

import unittest

import numpy as np

from lib.base_preset import make_base_preset
from lib.target_quality import (
    AudioFeatures,
    QualityConfig,
    RenderSpec,
    audio_gate_failures,
    evaluate_rendered_candidate,
    extract_audio_features,
    preset_structure_failures,
    spectral_tvd,
    validate_active_set,
)

SPEC = RenderSpec.from_synth()
CONFIG = QualityConfig()
FREQ = 261.6256


def clean_tone(
    frequency=FREQ,
    amplitude=0.4,
    *,
    phase=0.0,
    spec=SPEC,
    decay_seconds=0.03,
):
    """Steady sine with a short exponential release after note-off."""
    t = np.arange(spec.sample_count, dtype=np.float64) / spec.sample_rate
    release_start = spec.note_samples / spec.sample_rate
    envelope = np.ones_like(t)
    release_mask = t >= release_start
    envelope[release_mask] = np.exp(
        -(t[release_mask] - release_start) / decay_seconds
    )
    signal = amplitude * np.sin(2.0 * np.pi * frequency * t + phase)
    return signal * envelope


def apply_release(signal, spec=SPEC, decay_seconds=0.03):
    t = np.arange(spec.sample_count, dtype=np.float64) / spec.sample_rate
    release_start = spec.note_samples / spec.sample_rate
    envelope = np.ones_like(t)
    mask = t >= release_start
    envelope[mask] = np.exp(-(t[mask] - release_start) / decay_seconds)
    return np.asarray(signal, dtype=np.float64) * envelope


def features_with_centroid(centroid):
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


class ActiveSetTests(unittest.TestCase):
    def test_accepts_settled_prefixes(self):
        self.assertEqual(validate_active_set([0]), (0,))
        self.assertEqual(validate_active_set([1, 0]), (0, 1))
        self.assertEqual(validate_active_set([0, 2, 1]), (0, 1, 2))
        self.assertEqual(validate_active_set([3, 1, 2, 0]), (0, 1, 2, 3))

    def test_rejects_invalid_or_impossible_sets(self):
        for bad in ([], [1], [3], [1, 2], [0, 1, 3], [0, 0], [4], [True]):
            with self.subTest(active=bad):
                with self.assertRaises(ValueError):
                    validate_active_set(bad)


class AudioGateTests(unittest.TestCase):
    def test_clean_decaying_tone_passes_all_audio_gates(self):
        audio = clean_tone()
        features = extract_audio_features(audio, SPEC, CONFIG)
        self.assertEqual(audio_gate_failures(features, CONFIG), ())

    def test_silence_and_click_only_are_rejected(self):
        silence = np.zeros(SPEC.sample_count, dtype=np.float64)
        silent_failures = set(
            audio_gate_failures(extract_audio_features(silence, SPEC, CONFIG), CONFIG)
        )
        self.assertIn("peak", silent_failures)
        self.assertIn("note_rms", silent_failures)
        self.assertIn("active_frame_fraction", silent_failures)

        click = np.zeros(SPEC.sample_count, dtype=np.float64)
        burst = int(0.005 * SPEC.sample_rate)
        t = np.arange(burst) / SPEC.sample_rate
        click[:burst] = 0.8 * np.sin(2.0 * np.pi * FREQ * t)
        click_failures = set(
            audio_gate_failures(extract_audio_features(click, SPEC, CONFIG), CONFIG)
        )
        self.assertIn("active_frame_fraction", click_failures)

    def test_white_noise_fails_tonality_and_high_frequency_gates(self):
        rng = np.random.default_rng(0)
        noise = rng.normal(0.0, 0.05, size=SPEC.sample_count)
        features = extract_audio_features(noise, SPEC, CONFIG)
        failures = set(audio_gate_failures(features, CONFIG))
        self.assertIn("hf_power_share", failures)
        self.assertIn("spectral_flatness", failures)

    def test_dc_offset_hot_quiet_and_unreleased_tail(self):
        dc_heavy = clean_tone() + 0.05
        dc_features = extract_audio_features(dc_heavy, SPEC, CONFIG)
        self.assertIn("dc_offset", audio_gate_failures(dc_features, CONFIG))

        hot = clean_tone(amplitude=1.0)
        hot_features = extract_audio_features(hot, SPEC, CONFIG)
        self.assertIn("peak", audio_gate_failures(hot_features, CONFIG))

        quiet = clean_tone(amplitude=0.03)
        quiet_features = extract_audio_features(quiet, SPEC, CONFIG)
        quiet_failures = set(audio_gate_failures(quiet_features, CONFIG))
        self.assertIn("peak", quiet_failures)
        self.assertIn("note_rms", quiet_failures)

        t = np.arange(SPEC.sample_count, dtype=np.float64) / SPEC.sample_rate
        sustained = 0.4 * np.sin(2.0 * np.pi * FREQ * t)
        sustained_features = extract_audio_features(sustained, SPEC, CONFIG)
        sustained_failures = set(
            audio_gate_failures(sustained_features, CONFIG)
        )
        self.assertIn("tail_rms_ratio", sustained_failures)
        self.assertIn("end_abs_peak_ratio", sustained_failures)

    def test_nonfinite_audio_is_rejected(self):
        audio = clean_tone()
        audio[100] = np.nan
        with self.assertRaises(ValueError):
            extract_audio_features(audio, SPEC, CONFIG)
        assessment = evaluate_rendered_candidate(
            audio, {0: np.zeros_like(audio)}, [0], SPEC, CONFIG
        )
        self.assertFalse(assessment.passed)
        self.assertEqual(assessment.failures, ("finite",))
        self.assertIsNone(assessment.features)


class SpectralTvdTests(unittest.TestCase):
    def test_identical_and_phase_rotated_signals_have_zero_tvd(self):
        tone = clean_tone()
        shifted = clean_tone(phase=np.pi)
        self.assertAlmostEqual(spectral_tvd(tone, tone, SPEC, CONFIG), 0.0, places=12)
        self.assertLess(spectral_tvd(tone, shifted, SPEC, CONFIG), 1e-8)

    def test_fm_spectral_change_exceeds_modulator_threshold(self):
        n = SPEC.sample_count
        t = np.arange(n, dtype=np.float64) / SPEC.sample_rate
        carrier = 0.25 * np.sin(2.0 * np.pi * FREQ * t)
        modulated = 0.25 * np.sin(
            2.0 * np.pi * FREQ * t
            + 1.5 * np.sin(2.0 * np.pi * 2.0 * FREQ * t)
        )
        carrier = apply_release(carrier)
        modulated = apply_release(modulated)
        distance = spectral_tvd(modulated, carrier, SPEC, CONFIG)
        self.assertGreater(distance, CONFIG.modulator_spectral_tvd_min)


class RenderedCandidateTests(unittest.TestCase):
    def test_carrier_utilization_uses_exact_solo_contribution(self):
        carrier_a = clean_tone(frequency=FREQ, amplitude=0.25)
        carrier_b = clean_tone(frequency=2.0 * FREQ, amplitude=0.02)
        full = carrier_a + carrier_b
        assessment = evaluate_rendered_candidate(
            full,
            {0: carrier_b, 2: carrier_a},
            [0, 2],
            SPEC,
            CONFIG,
        )
        self.assertFalse(assessment.passed)
        self.assertIn("carrier_utilization:2", assessment.failures)
        self.assertNotIn("carrier_utilization:0", assessment.failures)
        by_op = {item.op_index: item for item in assessment.operators}
        self.assertGreater(by_op[0].carrier_solo_rms_ratio, 0.12)
        self.assertLess(by_op[2].carrier_solo_rms_ratio, 0.12)

    def test_modulator_utilization_requires_real_spectral_change(self):
        n = SPEC.sample_count
        t = np.arange(n, dtype=np.float64) / SPEC.sample_rate
        carrier = apply_release(0.25 * np.sin(2.0 * np.pi * FREQ * t))
        strong = apply_release(
            0.25
            * np.sin(
                2.0 * np.pi * FREQ * t
                + 1.0 * np.sin(2.0 * np.pi * 2.0 * FREQ * t)
            )
        )
        passing = evaluate_rendered_candidate(
            strong, {0: carrier, 1: carrier}, [0, 1], SPEC, CONFIG
        )
        self.assertTrue(passing.passed, passing.failures)
        self.assertFalse(
            any(code.startswith("modulator_utilization") for code in passing.failures)
        )

        weak = evaluate_rendered_candidate(
            strong, {0: carrier, 1: strong}, [0, 1], SPEC, CONFIG
        )
        self.assertFalse(weak.passed)
        self.assertIn("modulator_utilization:1", weak.failures)

        no_modulation = evaluate_rendered_candidate(
            carrier, {0: carrier, 1: carrier}, [0, 1], SPEC, CONFIG
        )
        self.assertIn("modulator_utilization:1", no_modulation.failures)

    def test_missing_ablation_is_an_error(self):
        audio = clean_tone()
        with self.assertRaises(ValueError):
            evaluate_rendered_candidate(audio, {}, [0], SPEC, CONFIG)


class PresetStructureTests(unittest.TestCase):
    def test_output_level_structure_for_active_and_locked_operators(self):
        base = make_base_preset()
        self.assertEqual(
            preset_structure_failures(base, [0]),
            ("active_output_level:0",),
        )

        patch = base.to_patch()
        patch.op[0].output_level = 99
        p0 = patch.to_preset()
        self.assertEqual(preset_structure_failures(p0, [0]), ())

        patch = p0.to_patch()
        patch.op[2].output_level = 50
        patch.op[4].output_level = 10
        p02 = patch.to_preset()
        failures = preset_structure_failures(p02, [0])
        self.assertIn("inactive_output_level:2", failures)
        self.assertIn("inactive_output_level:4", failures)
        self.assertEqual(preset_structure_failures(p02, [0, 2]), ("inactive_output_level:4",))

        patch = base.to_patch()
        patch.op[0].output_level = 99
        patch.op[2].output_level = 99
        self.assertEqual(
            preset_structure_failures(patch.to_preset(), [0, 2]),
            (),
        )


if __name__ == "__main__":
    unittest.main()
