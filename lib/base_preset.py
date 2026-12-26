"""Canonical fixed base preset shared by target generation and experiments.

All non-evolvable parameters are fixed here so target rendering and candidate
evaluation use the same neutral DX7 configuration. In every test, active
operators get their output level (and the other 11 evolvable fields) from the
genome; all other operators stay frozen at ``output_level = 0`` from this
preset.
"""

from __future__ import annotations

import hashlib

import numpy as np
from dexed import Patch, Preset

BASE_NAME = "dexed-soundmatch-base"

# Fixed neutral values (native DX7 units) documented in the target pipeline.
BASE_TRANSPOSE = 24  # 0 semitone transpose; MIDI 60 renders at 261.63 Hz.
BASE_LFO_SPEED = 35
BASE_LFO_DELAY = 0
BASE_LFO_WAVE = 4
BASE_PITCH_ENV_RATES = (99, 99, 99, 99)
BASE_PITCH_ENV_LEVELS = (50, 50, 50, 50)  # neutral pitch center
BASE_OP_ENV_RATES = (99, 99, 99, 99)
BASE_OP_ENV_LEVELS = (99, 99, 99, 0)


def make_base_preset() -> Preset:
    """Return a fresh copy of the canonical fixed base preset."""
    patch = Patch(BASE_NAME)
    patch.algorithm = 0
    patch.feedback = 0
    patch.transpose = BASE_TRANSPOSE
    patch.osc_key_sync = True

    patch.lfo.speed = BASE_LFO_SPEED
    patch.lfo.delay = BASE_LFO_DELAY
    patch.lfo.pitch_mod_depth = 0
    patch.lfo.amp_mod_depth = 0
    patch.lfo.sync = False
    patch.lfo._wave = BASE_LFO_WAVE

    patch.pitch_mod_sensitivity = 0
    patch.pitch_envelope.rates = list(BASE_PITCH_ENV_RATES)
    patch.pitch_envelope.levels = list(BASE_PITCH_ENV_LEVELS)

    for op in patch.op:
        op.envelope.rates = list(BASE_OP_ENV_RATES)
        op.envelope.levels = list(BASE_OP_ENV_LEVELS)
        op.output_level = 0
        op.frequency_coarse = 1
        op.frequency_fine = 0
        op.frequency_mode = 0
        op.detune = 7
        op.velocity_sensitivity = 0
        op.amp_mod_sensitivity = 0
        op.rate_scaling = 0
        op.breakpoint = 39
        op.left_depth = 0
        op.right_depth = 0
        op._left_curve = 0
        op._right_curve = 0

    return patch.to_preset()


def base_preset_hash(preset: Preset) -> str:
    """Return a stable SHA-256 digest of a Preset's normalized array."""
    values = np.asarray(preset.to_array(), dtype=np.float32)
    return hashlib.sha256(values.tobytes()).hexdigest()
