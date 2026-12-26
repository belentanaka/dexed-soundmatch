"""Deterministic target-preset generation for the operator-unlocking study.

Pipeline per test: sample native parameter candidates from a role-based prior,
decode through ``ParamSpace``, reject candidates failing audio/causal-
utilization gates, then deterministically select diverse targets from a fixed
candidate pool. Main targets must be generated once from a frozen config and
seed; pilot runs must use separate seeds and output directories.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Iterable, Mapping
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
import shutil
import tempfile
from typing import Any
import wave

import numpy as np
from dexed import Preset

from lib.base_preset import base_preset_hash, make_base_preset
from lib.param_space import ParamSpace
from lib.target_quality import (
    CANDIDATE_OPERATORS,
    MODULATORS,
    AudioFeatures,
    CandidateAssessment,
    QualityConfig,
    RenderSpec,
    SynthRenderer,
    assess_preset,
    magnitude_frames,
    operator_role,
    validate_active_set,
)

DESCRIPTOR_BANDS = 16
DESCRIPTOR_BAND_LOW_HZ = 50.0
DESCRIPTOR_BAND_HIGH_HZ = 16000.0
DESCRIPTOR_TIME_WINDOWS = 10
N_STRATA = 3
FEATURE_QUANTILES = (10.0, 50.0, 90.0)


class TargetGenerationError(RuntimeError):
    """Raised when a pool cannot supply the requested diverse valid targets."""


@dataclass(frozen=True)
class EnvelopeRange:
    """Inclusive native DX7 level/rate ranges for envelope segments."""

    l1: tuple[int, int]
    l2: tuple[int, int]
    l3: tuple[int, int]
    r2: tuple[int, int]
    r3: tuple[int, int]


@dataclass(frozen=True)
class ModulatorMode:
    """Proposal mixture component for a modulator operator."""

    name: str
    weight: float
    simple_ratios: tuple[tuple[int, int], ...]
    color_ratios: tuple[tuple[int, int], ...]
    color_probability: float
    output_level: tuple[int, int]
    envelope: EnvelopeRange


def _default_carrier_envelopes() -> tuple[tuple[float, EnvelopeRange], ...]:
    return (
        (
            0.50,
            EnvelopeRange(
                l1=(92, 99),
                l2=(86, 98),
                l3=(80, 96),
                r2=(55, 84),
                r3=(50, 79),
            ),
        ),
        (
            0.35,
            EnvelopeRange(
                l1=(94, 99),
                l2=(78, 93),
                l3=(70, 89),
                r2=(45, 74),
                r3=(40, 69),
            ),
        ),
        (
            0.15,
            EnvelopeRange(
                l1=(99, 99),
                l2=(65, 87),
                l3=(25, 57),
                r2=(50, 79),
                r3=(45, 74),
            ),
        ),
    )


def _default_modulator_modes() -> tuple[ModulatorMode, ...]:
    return (
        ModulatorMode(
            name="warm",
            weight=0.45,
            simple_ratios=((0, 0), (1, 0), (1, 0), (1, 50), (2, 0)),
            color_ratios=(),
            color_probability=0.0,
            output_level=(58, 82),
            envelope=EnvelopeRange(
                l1=(92, 99),
                l2=(84, 97),
                l3=(74, 93),
                r2=(50, 80),
                r3=(45, 75),
            ),
        ),
        ModulatorMode(
            name="mid",
            weight=0.35,
            simple_ratios=((0, 0), (1, 0), (1, 0), (1, 50), (2, 0), (2, 0), (3, 0)),
            color_ratios=((1, 14), (1, 25), (1, 33), (2, 25)),
            color_probability=0.15,
            output_level=(72, 92),
            envelope=EnvelopeRange(
                l1=(94, 99),
                l2=(86, 99),
                l3=(80, 97),
                r2=(50, 85),
                r3=(45, 80),
            ),
        ),
        ModulatorMode(
            name="bright",
            weight=0.20,
            simple_ratios=((1, 50), (2, 0), (2, 0), (3, 0), (2, 50)),
            color_ratios=((1, 14), (2, 25), (3, 15)),
            color_probability=0.20,
            output_level=(84, 99),
            envelope=EnvelopeRange(
                l1=(96, 99),
                l2=(90, 99),
                l3=(88, 99),
                r2=(55, 85),
                r3=(50, 80),
            ),
        ),
    )


def _validate_range(
    name: str,
    value: tuple[int, int],
    *,
    low: int = 0,
    high: int = 99,
) -> None:
    if not isinstance(value, (tuple, list)) or len(value) != 2:
        raise ValueError(f"{name} must be an inclusive (low, high) pair")
    lo, hi = value
    for bound in (lo, hi):
        if isinstance(bound, (bool, np.bool_)) or not isinstance(
            bound, (int, np.integer)
        ):
            raise ValueError(f"{name} bounds must be integers, got {value!r}")
    if not low <= int(lo) <= int(hi) <= high:
        raise ValueError(
            f"{name} must satisfy {low} <= low <= high <= {high}, got {value!r}"
        )


def _validate_ratio_pair(name: str, pair: tuple[int, int]) -> None:
    if not isinstance(pair, (tuple, list)) or len(pair) != 2:
        raise ValueError(f"{name} entries must be (coarse, fine) pairs")
    coarse, fine = pair
    if isinstance(coarse, (bool, np.bool_)) or isinstance(fine, (bool, np.bool_)):
        raise ValueError(f"{name} entries must contain integers")
    if not 0 <= int(coarse) <= 31 or not 0 <= int(fine) <= 99:
        raise ValueError(f"{name} entry out of range: {pair!r}")


def _validate_envelope_range(name: str, env: EnvelopeRange) -> None:
    for field_name in ("l1", "l2", "l3"):
        _validate_range(f"{name}.{field_name}", getattr(env, field_name))
    for field_name in ("r2", "r3"):
        _validate_range(f"{name}.{field_name}", getattr(env, field_name))


@dataclass(frozen=True)
class TargetGenConfig:
    """Frozen pilot configuration; update version when changing for main runs."""

    config_version: str = "pilot-v1"
    unlocking_order_zero_based: tuple[int, ...] = CANDIDATE_OPERATORS
    pool_size: int = 1000
    n_per_test: int = 8
    quality: QualityConfig = field(default_factory=QualityConfig)

    # Role-based priors: sample operators only by role, never by test index.
    carrier_pitch_ratios: tuple[tuple[int, int, float], ...] = (
        (0, 0, 1.0),
        (1, 0, 3.0),
        (1, 25, 1.0),
        (1, 50, 1.0),
        (2, 0, 3.0),
        (3, 0, 1.0),
    )
    carrier_envelopes: tuple[tuple[float, EnvelopeRange], ...] = field(
        default_factory=_default_carrier_envelopes
    )
    carrier_output_level: tuple[int, int] = (78, 99)
    carrier_attack_rate: tuple[int, int] = (68, 95)
    carrier_release_rate: tuple[int, int] = (62, 96)

    modulator_modes: tuple[ModulatorMode, ...] = field(
        default_factory=_default_modulator_modes
    )
    modulator_attack_rate: tuple[int, int] = (70, 95)
    modulator_release_rate: tuple[int, int] = (65, 96)
    detune_range: tuple[int, int] = (0, 14)

    # Selection strata: brightness when a modulator is active, fundamental
    # register when the active set has carriers only (e.g. the 12-param test).
    brightness_strata_hz: tuple[float, float] = (650.0, 1400.0)
    register_strata_hz: tuple[float, float] = (320.0, 520.0)

    def __post_init__(self) -> None:
        if not isinstance(self.config_version, str) or not self.config_version:
            raise ValueError("config_version must be a non-empty string")
        if isinstance(self.pool_size, (bool, np.bool_)) or not isinstance(
            self.pool_size, (int, np.integer)
        ) or self.pool_size <= 0:
            raise ValueError("pool_size must be a positive integer")
        if isinstance(self.n_per_test, (bool, np.bool_)) or not isinstance(
            self.n_per_test, (int, np.integer)
        ) or self.n_per_test <= 0:
            raise ValueError("n_per_test must be a positive integer")
        if self.n_per_test > self.pool_size:
            raise ValueError("n_per_test must not exceed pool_size")

        order = tuple(self.unlocking_order_zero_based)
        if len(order) != len(CANDIDATE_OPERATORS) or set(order) != set(
            CANDIDATE_OPERATORS
        ):
            raise ValueError(
                "unlocking_order_zero_based must be a permutation of "
                f"{CANDIDATE_OPERATORS}, got {order!r}"
            )
        for count in range(1, len(order) + 1):
            validate_active_set(order[:count])

        if not self.carrier_pitch_ratios:
            raise ValueError("carrier_pitch_ratios must not be empty")
        for pair in self.carrier_pitch_ratios:
            if len(pair) != 3:
                raise ValueError("carrier pitch entries must be (coarse, fine, weight)")
            _validate_ratio_pair("carrier_pitch_ratios", (pair[0], pair[1]))
            if (
                not np.isfinite(pair[2])
                or isinstance(pair[2], (bool, np.bool_))
                or pair[2] <= 0
            ):
                raise ValueError("carrier pitch weights must be finite and positive")

        if not self.carrier_envelopes:
            raise ValueError("carrier_envelopes must not be empty")
        for weight, env in self.carrier_envelopes:
            if not np.isfinite(weight) or weight <= 0:
                raise ValueError("carrier envelope weights must be finite and positive")
            _validate_envelope_range("carrier_envelopes", env)

        _validate_range("carrier_output_level", self.carrier_output_level)
        _validate_range("carrier_attack_rate", self.carrier_attack_rate)
        _validate_range("carrier_release_rate", self.carrier_release_rate)
        _validate_range("modulator_attack_rate", self.modulator_attack_rate)
        _validate_range("modulator_release_rate", self.modulator_release_rate)
        _validate_range("detune_range", self.detune_range, high=14)

        if not self.modulator_modes:
            raise ValueError("modulator_modes must not be empty")
        for mode in self.modulator_modes:
            if not mode.name or not np.isfinite(mode.weight) or mode.weight <= 0:
                raise ValueError("modulator modes need a name and positive weight")
            if not mode.simple_ratios:
                raise ValueError(f"modulator mode {mode.name!r} needs simple_ratios")
            for pair in mode.simple_ratios:
                _validate_ratio_pair(f"{mode.name}.simple_ratios", pair)
            for pair in mode.color_ratios:
                _validate_ratio_pair(f"{mode.name}.color_ratios", pair)
            if not 0.0 <= mode.color_probability <= 1.0:
                raise ValueError(f"modulator mode {mode.name!r}: invalid color_probability")
            if mode.color_probability > 0.0 and not mode.color_ratios:
                raise ValueError(
                    f"modulator mode {mode.name!r}: color_ratios required when "
                    "color_probability > 0"
                )
            _validate_range(f"{mode.name}.output_level", mode.output_level)
            _validate_envelope_range(f"{mode.name}.envelope", mode.envelope)

        for name in ("brightness_strata_hz", "register_strata_hz"):
            thresholds = getattr(self, name)
            if len(thresholds) != 2 or not all(
                np.isfinite(t) and t > 0 for t in thresholds
            ):
                raise ValueError(f"{name} must contain two positive finite thresholds")
            if not thresholds[0] < thresholds[1]:
                raise ValueError(f"{name} must be strictly increasing")

    @property
    def active_sets(self) -> tuple[tuple[int, ...], ...]:
        """Active zero-based operator sets for each unlocking prefix."""
        order = tuple(self.unlocking_order_zero_based)
        return tuple(order[:i] for i in range(1, len(order) + 1))

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "TargetGenConfig":
        if not isinstance(data, Mapping):
            raise ValueError("config must be a JSON object/mapping")
        values: dict[str, Any] = dict(data)

        if "quality" in values and isinstance(values["quality"], Mapping):
            values["quality"] = QualityConfig(**values["quality"])

        def build_envelope(obj: Any) -> EnvelopeRange:
            if isinstance(obj, EnvelopeRange):
                return obj
            if not isinstance(obj, Mapping):
                raise ValueError(f"invalid envelope range: {obj!r}")
            return EnvelopeRange(
                **{key: tuple(value) for key, value in obj.items()}
            )

        if "carrier_envelopes" in values:
            envelopes = []
            for item in values["carrier_envelopes"]:
                if isinstance(item, EnvelopeRange):
                    raise ValueError("carrier_envelopes entries must be (weight, range)")
                weight, env = item
                envelopes.append((float(weight), build_envelope(env)))
            values["carrier_envelopes"] = tuple(envelopes)

        if "carrier_pitch_ratios" in values:
            values["carrier_pitch_ratios"] = tuple(
                (int(c), int(f), float(w))
                for c, f, w in values["carrier_pitch_ratios"]
            )

        if "modulator_modes" in values:
            modes = []
            for item in values["modulator_modes"]:
                if isinstance(item, ModulatorMode):
                    modes.append(item)
                    continue
                if not isinstance(item, Mapping):
                    raise ValueError(f"invalid modulator mode: {item!r}")
                mode_values = dict(item)
                mode_values["simple_ratios"] = tuple(
                    (int(c), int(f)) for c, f in mode_values["simple_ratios"]
                )
                mode_values["color_ratios"] = tuple(
                    (int(c), int(f)) for c, f in mode_values["color_ratios"]
                )
                mode_values["output_level"] = tuple(mode_values["output_level"])
                mode_values["envelope"] = build_envelope(mode_values["envelope"])
                modes.append(ModulatorMode(**mode_values))
            values["modulator_modes"] = tuple(modes)

        tuple_fields = (
            "unlocking_order_zero_based",
            "carrier_output_level",
            "carrier_attack_rate",
            "carrier_release_rate",
            "modulator_attack_rate",
            "modulator_release_rate",
            "detune_range",
            "brightness_strata_hz",
            "register_strata_hz",
        )
        for field_name in tuple_fields:
            if field_name in values:
                values[field_name] = tuple(values[field_name])

        return cls(**values)


def _pick_weighted_index(rng: np.random.Generator, weights: Iterable[float]) -> int:
    probs = np.asarray(tuple(weights), dtype=np.float64)
    probs = probs / np.sum(probs)
    return int(rng.choice(len(probs), p=probs))


def _draw_range(
    rng: np.random.Generator,
    inclusive_range: tuple[int, int],
) -> int:
    low, high = inclusive_range
    return int(rng.integers(int(low), int(high) + 1))


def sample_native_preset(
    active_ops: Iterable[int],
    rng: np.random.Generator,
    config: TargetGenConfig | None = None,
) -> Preset:
    """Sample one candidate Preset from the role-based native prior."""
    if config is None:
        config = TargetGenConfig()
    active = validate_active_set(active_ops)

    patch = make_base_preset().to_patch()
    for op in active:
        operator = patch.op[op]
        operator.detune = _draw_range(rng, config.detune_range)
        role = operator_role(op)

        if role == "carrier":
            envelope_index = _pick_weighted_index(
                rng, (weight for weight, _ in config.carrier_envelopes)
            )
            env = config.carrier_envelopes[envelope_index][1]
            ratio_index = _pick_weighted_index(
                rng, (weight for _, _, weight in config.carrier_pitch_ratios)
            )
            coarse, fine, _ = config.carrier_pitch_ratios[ratio_index]
            attack = _draw_range(rng, config.carrier_attack_rate)
            release = _draw_range(rng, config.carrier_release_rate)
            output_level = _draw_range(rng, config.carrier_output_level)
        else:
            mode_index = _pick_weighted_index(
                rng, (mode.weight for mode in config.modulator_modes)
            )
            mode = config.modulator_modes[mode_index]
            env = mode.envelope
            if (
                mode.color_ratios
                and float(rng.random()) < mode.color_probability
            ):
                ratios = mode.color_ratios
            else:
                ratios = mode.simple_ratios
            ratio_index = int(rng.integers(0, len(ratios)))
            coarse, fine = ratios[ratio_index]
            attack = _draw_range(rng, config.modulator_attack_rate)
            release = _draw_range(rng, config.modulator_release_rate)
            output_level = _draw_range(rng, mode.output_level)

        operator.envelope.rates = [
            int(attack),
            _draw_range(rng, env.r2),
            _draw_range(rng, env.r3),
            int(release),
        ]
        operator.envelope.levels = [
            _draw_range(rng, env.l1),
            _draw_range(rng, env.l2),
            _draw_range(rng, env.l3),
            0,
        ]
        operator.output_level = int(output_level)
        operator.frequency_coarse = int(coarse)
        operator.frequency_fine = int(fine)

    return patch.to_preset()


def diversity_descriptor(
    audio: np.ndarray,
    spec: RenderSpec,
    quality_config: QualityConfig | None = None,
) -> np.ndarray:
    """Compact log-band spectral + coarse temporal-envelope descriptor."""
    if quality_config is None:
        quality_config = QualityConfig()
    x = np.asarray(audio, dtype=np.float64)
    if not np.all(np.isfinite(x)):
        raise ValueError("audio contains non-finite samples")

    mags = magnitude_frames(x, spec, quality_config)
    power = mags**2
    mean_power = np.mean(power, axis=0)
    freqs = np.fft.rfftfreq(
        quality_config.stft_fft_size, 1.0 / spec.sample_rate
    )

    band_edges = np.geomspace(
        DESCRIPTOR_BAND_LOW_HZ,
        min(DESCRIPTOR_BAND_HIGH_HZ, spec.sample_rate / 2.0),
        DESCRIPTOR_BANDS + 1,
    )
    band_energy = np.empty(DESCRIPTOR_BANDS, dtype=np.float64)
    for band in range(DESCRIPTOR_BANDS):
        if band == DESCRIPTOR_BANDS - 1:
            mask = (freqs >= band_edges[band]) & (freqs <= band_edges[band + 1])
        else:
            mask = (freqs >= band_edges[band]) & (freqs < band_edges[band + 1])
        band_energy[band] = float(np.sum(mean_power[mask]))
    spectral_part = np.log10(band_energy + 1e-12)

    note = x[: spec.note_samples]
    windows = np.array_split(note, DESCRIPTOR_TIME_WINDOWS)
    temporal_rms = np.asarray(
        [np.sqrt(np.mean(window**2)) for window in windows], dtype=np.float64
    )
    temporal_part = np.log10(temporal_rms + 1e-6)
    return np.concatenate((spectral_part, temporal_part))


def _native_key(preset: Preset, active_ops: tuple[int, ...]) -> tuple[int, ...]:
    """Exact native integer tuple of the evolvable fields, in gene order."""
    patch = preset.to_patch()
    key: list[int] = []
    for op in active_ops:
        operator = patch.op[op]
        key.extend(int(value) for value in operator.envelope.rates)
        key.extend(int(value) for value in operator.envelope.levels)
        key.append(int(operator.output_level))
        key.append(int(operator.frequency_coarse))
        key.append(int(operator.frequency_fine))
        key.append(int(operator.detune))
    return tuple(key)


@dataclass
class CandidateOutcome:
    candidate_index: int
    passed: bool
    failures: tuple[str, ...]
    assessment: CandidateAssessment
    genome: np.ndarray | None = None
    descriptor: np.ndarray | None = None
    native_key: tuple[int, ...] | None = None

    def audit_dict(self) -> dict[str, Any]:
        data = self.assessment.to_dict()
        data["candidate_index"] = int(self.candidate_index)
        return data


def _candidate_rng(
    master_seed: int,
    active_ops: tuple[int, ...],
    candidate_index: int,
) -> np.random.Generator:
    active_mask = sum(1 << op for op in active_ops)
    seed_sequence = np.random.SeedSequence(
        [int(master_seed), int(active_mask), int(candidate_index)]
    )
    return np.random.default_rng(seed_sequence)


_WORKER_CONTEXT: dict[str, Any] = {}


def _init_worker(active_ops: tuple[int, ...], config: TargetGenConfig) -> None:
    base = make_base_preset()
    space = ParamSpace.for_operators(base, active_ops)
    _WORKER_CONTEXT.clear()
    _WORKER_CONTEXT.update(
        {
            "active_ops": tuple(active_ops),
            "config": config,
            "space": space,
            "renderer": SynthRenderer(),
            "spec": RenderSpec.from_synth(),
        }
    )


def _evaluate_candidate_task(
    task: tuple[int, int],
) -> CandidateOutcome:
    master_seed, candidate_index = task
    context = _WORKER_CONTEXT
    active_ops: tuple[int, ...] = context["active_ops"]
    config: TargetGenConfig = context["config"]
    space: ParamSpace = context["space"]
    renderer: SynthRenderer = context["renderer"]
    spec: RenderSpec = context["spec"]

    rng = _candidate_rng(master_seed, active_ops, candidate_index)
    sampled = sample_native_preset(active_ops, rng, config)
    genome = space.encode(sampled).astype(np.float32, copy=False)
    preset = space.decode(genome)
    assessment = assess_preset(
        renderer, preset, active_ops, spec, config.quality
    )

    if not assessment.passed:
        return CandidateOutcome(
            candidate_index=candidate_index,
            passed=False,
            failures=assessment.failures,
            assessment=assessment,
        )

    audio = renderer.render(preset)
    descriptor = diversity_descriptor(audio, spec, config.quality)
    return CandidateOutcome(
        candidate_index=candidate_index,
        passed=True,
        failures=(),
        assessment=assessment,
        genome=genome,
        descriptor=descriptor,
        native_key=_native_key(preset, active_ops),
    )


def _evaluate_pool(
    master_seed: int,
    active_ops: tuple[int, ...],
    config: TargetGenConfig,
    workers: int,
) -> list[CandidateOutcome]:
    tasks = [(master_seed, index) for index in range(config.pool_size)]
    if workers <= 1:
        _init_worker(active_ops, config)
        outcomes = [_evaluate_candidate_task(task) for task in tasks]
    else:
        with ProcessPoolExecutor(
            max_workers=min(workers, config.pool_size),
            initializer=_init_worker,
            initargs=(active_ops, config),
        ) as executor:
            outcomes = list(
                executor.map(_evaluate_candidate_task, tasks, chunksize=8)
            )
    outcomes.sort(key=lambda item: item.candidate_index)
    return outcomes


def brightness_stratum(
    features: AudioFeatures,
    active_ops: Iterable[int],
    config: TargetGenConfig,
) -> int:
    active = tuple(active_ops)
    if any(op in MODULATORS for op in active):
        low, high = config.brightness_strata_hz
    else:
        low, high = config.register_strata_hz
    value = features.spectral_centroid_hz
    if value < low:
        return 0
    if value < high:
        return 1
    return 2


def _pick_diverse(
    candidates: list[int],
    standardized: np.ndarray,
    selected: list[int],
) -> int:
    candidates_sorted = sorted(candidates, key=lambda idx: idx)
    if not selected:
        best_index = candidates_sorted[0]
        best_score = float(np.linalg.norm(standardized[best_index]))
        for index in candidates_sorted[1:]:
            score = float(np.linalg.norm(standardized[index]))
            if score > best_score + 1e-12:
                best_score = score
                best_index = index
        return best_index

    best_index = candidates_sorted[0]
    best_score = -math.inf
    selected_array = standardized[np.asarray(selected, dtype=int)]
    for index in candidates_sorted:
        distances = np.linalg.norm(
            selected_array - standardized[index][None, :], axis=1
        )
        score = float(np.min(distances))
        if score > best_score + 1e-12:
            best_score = score
            best_index = index
    return best_index


def select_targets(
    outcomes: list[CandidateOutcome],
    active_ops: Iterable[int],
    config: TargetGenConfig,
) -> tuple[list[CandidateOutcome], int]:
    """Deduplicate passers and select targets with balanced diversity strata."""
    active = validate_active_set(active_ops)
    passed = sorted(
        (item for item in outcomes if item.passed),
        key=lambda item: item.candidate_index,
    )

    unique: list[CandidateOutcome] = []
    seen_keys: set[tuple[int, ...]] = set()
    for item in passed:
        if (
            item.genome is None
            or item.descriptor is None
            or item.native_key is None
            or item.assessment.features is None
        ):
            raise TargetGenerationError(
                f"passing candidate {item.candidate_index} is missing selection data"
            )
        if item.native_key in seen_keys:
            continue
        seen_keys.add(item.native_key)
        unique.append(item)

    n_unique = len(unique)
    if n_unique < config.n_per_test:
        raise TargetGenerationError(
            f"only {n_unique} unique passing candidates for active set {active}; "
            f"need {config.n_per_test}"
        )

    descriptor_matrix = np.stack(
        [np.asarray(item.descriptor, dtype=np.float64) for item in unique],
        axis=0,
    )
    mean = np.mean(descriptor_matrix, axis=0)
    std = np.std(descriptor_matrix, axis=0)
    safe_std = np.where(std > 1e-8, std, 1.0)
    standardized = (descriptor_matrix - mean) / safe_std

    strata = [
        brightness_stratum(item.assessment.features, active, config)
        for item in unique
    ]
    base, remainder = divmod(config.n_per_test, N_STRATA)
    quotas = [base + (1 if stratum < remainder else 0) for stratum in range(N_STRATA)]
    remaining_quota = list(quotas)

    selected: list[int] = []
    selected_set: set[int] = set()

    while len(selected) < config.n_per_test:
        progressed = False
        for stratum in range(N_STRATA):
            if len(selected) >= config.n_per_test:
                break
            if remaining_quota[stratum] <= 0:
                continue
            available = [
                idx
                for idx in range(n_unique)
                if idx not in selected_set and strata[idx] == stratum
            ]
            if not available:
                remaining_quota[stratum] = 0
                continue
            choice = _pick_diverse(available, standardized, selected)
            selected.append(choice)
            selected_set.add(choice)
            remaining_quota[stratum] -= 1
            progressed = True
        if not progressed:
            break

    while len(selected) < config.n_per_test:
        available = [idx for idx in range(n_unique) if idx not in selected_set]
        if not available:
            break
        choice = _pick_diverse(available, standardized, selected)
        selected.append(choice)
        selected_set.add(choice)

    selected_outcomes = sorted(
        (unique[idx] for idx in selected),
        key=lambda item: item.candidate_index,
    )
    return selected_outcomes, n_unique


def _quantiles(values: list[float]) -> dict[str, float]:
    if not values:
        return {}
    array = np.asarray(values, dtype=np.float64)
    return {
        f"p{int(q):02d}": float(np.percentile(array, q))
        for q in FEATURE_QUANTILES
    }


def summarize_pool(outcomes: list[CandidateOutcome]) -> dict[str, Any]:
    failure_counts = Counter(
        failure for item in outcomes for failure in item.failures
    )
    combo_counts = Counter(
        tuple(sorted(item.failures)) for item in outcomes if not item.passed
    )
    feature_names = tuple(AudioFeatures.__dataclass_fields__)

    def feature_quantiles(items: list[CandidateOutcome]) -> dict[str, Any]:
        result: dict[str, Any] = {}
        with_features = [
            item.assessment.features
            for item in items
            if item.assessment.features is not None
        ]
        for name in feature_names:
            result[name] = _quantiles(
                [float(getattr(features, name)) for features in with_features]
            )
        return result

    return {
        "pool_size": len(outcomes),
        "n_passed": sum(1 for item in outcomes if item.passed),
        "failure_counts": dict(sorted(failure_counts.items())),
        "failure_combinations": {
            " | ".join(combo): count
            for combo, count in sorted(
                combo_counts.items(), key=lambda pair: (-pair[1], pair[0])
            )
        },
        "all_candidate_feature_quantiles": feature_quantiles(outcomes),
        "passing_candidate_feature_quantiles": feature_quantiles(
            [item for item in outcomes if item.passed]
        ),
    }


def compute_mrstft_diagnostics(
    audios: list[np.ndarray],
    spec: RenderSpec,
) -> dict[str, Any]:
    """Record MRSTFT reference diagnostics for selected targets only.

    Uses the proper ``(candidate, target)`` argument order verified for
    auraloss 0.4.0, where spectral convergence is normalized by the second
    argument.
    """
    import auraloss
    import torch

    loss_fn = auraloss.freq.MultiResolutionSTFTLoss(sample_rate=spec.sample_rate)

    def to_tensor(audio: np.ndarray) -> torch.Tensor:
        array = np.ascontiguousarray(audio, dtype=np.float32)
        return torch.from_numpy(array).view(1, 1, -1)

    silence = torch.zeros((1, 1, spec.sample_count), dtype=torch.float32)
    tensors = [to_tensor(audio) for audio in audios]
    silence_to_target: list[float] = []
    pairwise = [[0.0 for _ in audios] for _ in audios]
    with torch.no_grad():
        for target in tensors:
            silence_to_target.append(float(loss_fn(silence, target).item()))
        for i in range(len(tensors)):
            for j in range(i + 1, len(tensors)):
                forward = float(loss_fn(tensors[i], tensors[j]).item())
                backward = float(loss_fn(tensors[j], tensors[i]).item())
                symmetric = 0.5 * (forward + backward)
                pairwise[i][j] = symmetric
                pairwise[j][i] = symmetric
    return {
        "mr_stft_silence_to_target": silence_to_target,
        "mr_stft_symmetric_pairwise": pairwise,
    }


def load_target_manifest(
    out_dir: str | os.PathLike[str],
    *,
    check_compatibility: bool = True,
) -> dict[str, Any]:
    """Load a suite manifest and verify it matches current fixed settings.

    Future experiment runners should call this before using saved targets so
    changing render constants or the canonical base preset cannot silently mix
    mismatched target audio and candidate evaluation.
    """
    manifest_path = Path(out_dir) / "manifest.json"
    with manifest_path.open("r", encoding="utf-8") as handle:
        manifest = json.load(handle)
    if manifest.get("schema_version") != 1:
        raise ValueError(
            f"unsupported target manifest schema version: "
            f"{manifest.get('schema_version')!r}"
        )
    if check_compatibility:
        expected_spec = asdict(RenderSpec.from_synth())
        if manifest.get("render_spec") != expected_spec:
            raise ValueError(
                "target suite render settings do not match current Synth "
                f"constants: manifest={manifest.get('render_spec')!r}, "
                f"current={expected_spec!r}"
            )
        expected_hash = base_preset_hash(make_base_preset())
        if manifest.get("base_preset_sha256") != expected_hash:
            raise ValueError(
                "target suite base preset does not match current "
                "make_base_preset(); regenerate or revalidate targets"
            )
    return manifest


def _write_wav_pcm16(path: Path, audio: np.ndarray, sample_rate: int) -> None:
    samples = np.asarray(audio, dtype=np.float64)
    pcm = np.clip(np.round(samples * 32767.0), -32768, 32767).astype("<i2")
    with wave.open(str(path), "wb") as handle:
        handle.setnchannels(1)
        handle.setsampwidth(2)
        handle.setframerate(int(sample_rate))
        handle.writeframes(pcm.tobytes())


def _validate_generation_args(
    master_seed: int,
    workers: int,
    out_dir: Path | None,
) -> None:
    if isinstance(master_seed, (bool, np.bool_)) or not isinstance(
        master_seed, (int, np.integer)
    ) or int(master_seed) < 0:
        raise ValueError("master_seed must be a non-negative integer")
    if isinstance(workers, (bool, np.bool_)) or not isinstance(
        workers, (int, np.integer)
    ) or int(workers) <= 0:
        raise ValueError("workers must be a positive integer")
    if out_dir is not None and out_dir.exists():
        raise FileExistsError(f"output path already exists: {out_dir}")


def generate_target_suite(
    master_seed: int,
    config: TargetGenConfig | None = None,
    out_dir: str | os.PathLike[str] | None = None,
    *,
    workers: int = 1,
    include_mrstft_diagnostics: bool = True,
) -> dict[str, Any]:
    """Generate all targets for configured active sets and optionally save.

    If ``out_dir`` is omitted, results are generated in memory without writing
    files. If given, it must not exist; all artifacts are written atomically
    into a temporary sibling directory and renamed on success.
    """
    if config is None:
        config = TargetGenConfig()
    output_path = Path(out_dir) if out_dir is not None else None
    _validate_generation_args(master_seed, workers, output_path)

    base = make_base_preset()
    spec = RenderSpec.from_synth()
    renderer = SynthRenderer()
    if renderer.spec != spec:
        raise RuntimeError("renderer and analysis render specs differ")

    # Structural sanity for the configured unlocking order.
    for active in config.active_sets:
        validate_active_set(active)

    temp_root: Path | None = None
    if output_path is not None:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        temp_root = Path(
            tempfile.mkdtemp(
                prefix=f".{output_path.name}.tmp-",
                dir=str(output_path.parent),
            )
        )
        audio_dir = temp_root / "audio"
        audio_dir.mkdir(parents=True, exist_ok=True)
    else:
        audio_dir = None

    try:
        manifest: dict[str, Any] = {
            "schema_version": 1,
            "generated_at_utc": datetime.now(timezone.utc).isoformat(),
            "generator_config": config.to_dict(),
            "master_seed": int(master_seed),
            "base_preset_sha256": base_preset_hash(base),
            "render_spec": asdict(spec),
            "unlocking_order_proposal": [
                op + 1 for op in config.unlocking_order_zero_based
            ],
            "unlocking_order_zero_based": list(config.unlocking_order_zero_based),
            "tests": [],
        }
        pool_summary: dict[str, Any] = {}
        pool_candidates: dict[str, Any] = {}
        npz_arrays: dict[str, np.ndarray] = {}

        for test_number, raw_active in enumerate(config.active_sets, start=1):
            active = validate_active_set(raw_active)
            test_label = f"test_{test_number:02d}"
            outcomes = _evaluate_pool(int(master_seed), active, config, int(workers))
            summary = summarize_pool(outcomes)
            try:
                selected, n_unique = select_targets(outcomes, active, config)
            except TargetGenerationError as exc:
                raise TargetGenerationError(
                    f"{test_label} active set {active}: {exc}; "
                    f"failure_counts={summary['failure_counts']}"
                ) from exc

            summary["n_unique_passed"] = int(n_unique)
            pool_summary[test_label] = summary
            pool_candidates[test_label] = [item.audit_dict() for item in outcomes]

            space = ParamSpace.for_operators(base, active)
            if space.n_params != 12 * len(active):
                raise RuntimeError("unexpected ParamSpace size")

            canonical_targets: list[dict[str, Any]] = []
            target_genomes: list[np.ndarray] = []
            target_preset_arrays: list[np.ndarray] = []
            target_audios: list[np.ndarray] = []

            for target_index, outcome in enumerate(selected):
                if outcome.genome is None:
                    raise RuntimeError("selected target has no genome")
                genome = np.asarray(outcome.genome, dtype=np.float32)
                if genome.shape != (space.n_params,):
                    raise RuntimeError("selected target genome has wrong shape")
                preset = space.decode(genome)
                reencoded = space.encode(preset)
                if not np.array_equal(reencoded, genome):
                    raise RuntimeError(
                        "target genome failed exact encode/decode round-trip"
                    )

                audio = np.asarray(renderer.render(preset), dtype=np.float32)
                audio_repeat = np.asarray(renderer.render(preset), dtype=np.float32)
                if not np.array_equal(audio, audio_repeat):
                    raise RuntimeError("repeated target render is not bit-identical")
                assessment = assess_preset(
                    renderer, preset, active, spec, config.quality
                )
                if not assessment.passed:
                    raise RuntimeError(
                        "selected target failed canonical re-validation: "
                        f"{assessment.failures}"
                    )

                target_genomes.append(genome)
                target_preset_arrays.append(
                    np.asarray(preset.to_array(), dtype=np.float32)
                )
                target_audios.append(audio)

                if audio_dir is not None:
                    stem = f"{test_label}_target_{target_index:02d}"
                    np.save(audio_dir / f"{stem}.npy", audio)
                    _write_wav_pcm16(
                        audio_dir / f"{stem}.wav", audio, spec.sample_rate
                    )

                canonical_targets.append(
                    {
                        "target_index": target_index,
                        "source_candidate_index": int(outcome.candidate_index),
                        "genome": [float(value) for value in genome],
                        "preset_array": [
                            float(value) for value in preset.to_array()
                        ],
                        "native_key": [int(value) for value in outcome.native_key],
                        "metrics": assessment.to_dict(),
                    }
                )

            diagnostics: dict[str, Any] | None = None
            if include_mrstft_diagnostics:
                diagnostics = compute_mrstft_diagnostics(target_audios, spec)
                for index, value in enumerate(
                    diagnostics["mr_stft_silence_to_target"]
                ):
                    canonical_targets[index]["mr_stft_silence_to_target"] = float(
                        value
                    )

            # Save per-target audio only to individual files; npz holds compact
            # canonical preset/genome definitions for experiment runners.
            genome_array = np.stack(target_genomes, axis=0).astype(np.float32)
            preset_array = np.stack(target_preset_arrays, axis=0).astype(np.float32)
            npz_arrays[f"{test_label}_genomes"] = genome_array
            npz_arrays[f"{test_label}_preset_arrays"] = preset_array

            test_record: dict[str, Any] = {
                "test_number": test_number,
                "label": test_label,
                "active_ops_zero_based": list(active),
                "active_ops_proposal": [op + 1 for op in active],
                "n_params": int(space.n_params),
                "pool_size": int(config.pool_size),
                "n_passed": int(summary["n_passed"]),
                "n_unique_passed": int(n_unique),
                "failure_counts": summary["failure_counts"],
                "targets": canonical_targets,
                "mr_stft_symmetric_pairwise": (
                    diagnostics["mr_stft_symmetric_pairwise"]
                    if diagnostics is not None
                    else None
                ),
            }
            manifest["tests"].append(test_record)

        if temp_root is not None:
            with (temp_root / "targets.npz").open("wb") as handle:
                np.savez_compressed(handle, **npz_arrays)
            with (temp_root / "pool_summary.json").open("w", encoding="utf-8") as handle:
                json.dump(pool_summary, handle, indent=2)
            with (temp_root / "pool_candidates.json").open("w", encoding="utf-8") as handle:
                json.dump(pool_candidates, handle, indent=2)
            with (temp_root / "manifest.json").open("w", encoding="utf-8") as handle:
                json.dump(manifest, handle, indent=2)
            # Manifest is the completion marker: write last, then atomically
            # move the complete staging directory into place.
            os.rename(temp_root, output_path)
            temp_root = None

        return manifest
    finally:
        if temp_root is not None:
            shutil.rmtree(temp_root, ignore_errors=True)
