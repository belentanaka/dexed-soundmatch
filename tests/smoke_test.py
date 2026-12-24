"""Smoke test for Dexed rendering and MRSTFT loss.

Verifies that the same preset gives zero loss and that two different presets
give a positive loss. Uses DX7 algorithm 1 with zero feedback and silent
operators 5 and 6.
"""

import copy
import sys

import auraloss
import torch
from dexed import Patch, Preset, DexedSynth

SAMPLE_RATE = 44100
MIDI_NOTE = 60
VELOCITY = 100
NOTE_DURATION = 1.5
RENDER_DURATION = 2.0

synth = DexedSynth(sample_rate=SAMPLE_RATE)
mrstft = auraloss.freq.MultiResolutionSTFTLoss(sample_rate=synth.sample_rate)

def render(preset):
    synth.load_preset(preset)
    audio = synth.render(
        midi_note=MIDI_NOTE,
        velocity=VELOCITY,
        note_duration=NOTE_DURATION,
        render_duration=RENDER_DURATION
    )
    return torch.from_numpy(audio).view(1, 1, len(audio))

patch1 = Patch("Smoke")
patch1.algorithm = 0
patch1.feedback = 0
patch1.op[4].output_level = 0
patch1.op[5].output_level = 0
preset1 = patch1.to_preset()

patch2 = copy.deepcopy(patch1)
patch2.op[0].frequency_coarse = 2
preset2 = patch2.to_preset()

audio1a = render(preset1)
audio1b = render(preset1)
audio2 = render(preset2)

same_loss = mrstft(audio1a, audio1b)
diff_loss = mrstft(audio1a, audio2)

print("Smoke Test")
print(f"    loss(patch1, patch1): {same_loss}")
print(f"    loss(patch1, patch2): {diff_loss}")
print(Preset.DATA_FIELDS)

if same_loss == 0.0 and diff_loss > 0.0:
    print("Result: SUCCESS")
    sys.exit(0)
else:
    print("Result: FAILED")
    sys.exit(1)