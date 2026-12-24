"""Dexed synthesizer wrapper for rendering candidate presets.

Centralizes the fixed render settings (sample rate, MIDI note, velocity, note
duration, render duration). Renders audio as a NumPy array.
"""

from dexed import DexedSynth

class Synth:
    SAMPLE_RATE = 44100
    MIDI_NOTE = 60
    VELOCITY = 100
    NOTE_DURATION = 1.5
    RENDER_DURATION = 2.0

    def __init__(self):
        self._synth = DexedSynth(sample_rate=self.SAMPLE_RATE)

    def load_patch(self, patch):
        self._synth.load_patch(patch)
    
    def load_preset(self, preset):
        self._synth.load_preset(preset)

    def render(self):
        return self._synth.render(
            midi_note=self.MIDI_NOTE,
            velocity=self.VELOCITY,
            note_duration=self.NOTE_DURATION,
            render_duration=self.RENDER_DURATION
        )