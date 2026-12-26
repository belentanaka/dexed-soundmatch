# dexed-soundmatch

## Project goal

Research code for genetic-algorithm sound matching with the Dexed FM
synthesizer. The study asks how the number of active operators in a fixed DX7
routing affects a GA's ability to match a target sound, compared with a
budget-matched random-search baseline. Fitness is an audio-based multi-scale
spectral distance computed with auraloss; parameter error is diagnostic only.

## Fixed research design

- Use DX7 algorithm 1, which is `algorithm=0` in dexed-py. The proposal numbers
  operators 1-6, while dexed-py arrays are zero-based.
- Operators 1-4 are the candidate operators. Operators 5 and 6 are always
  silent: set both output levels to 0.
- Feedback is always 0. Operator 5 can modulate operator 4, so zeroing only
  operator 6 is not enough.
- Each active operator has 12 free parameters: four envelope rates, four
  envelope levels, output level, coarse frequency, fine frequency, and detune.
- LFO, pitch envelope, sensitivities, keyboard scaling, transpose, and
  frequency mode (ratio) are fixed.
- Operators are unlocked one at a time, giving four tests with 12, 24, 36, and
  48 free parameters. The settled unlocking order is proposal operators
  `1, 2, 3, 4` (zero-based indices `0, 1, 2, 3`).
- Candidate operators that are not yet unlocked are silent: their output level
  is fixed at 0 in the shared base preset. In DX7 algorithm 1, zero-based
  indices 0 and 2 are carriers, index 1 modulates carrier 0, and index 3
  modulates carrier 2. Thus a modulator can only be audibly utilized when its
  carrier is also active. The four tests are: (1) carrier op 1 alone, which
  necessarily renders a pure sine with an amplitude envelope; (2) the complete
  op 2 -> op 1 FM pair; (3) that FM pair plus unmodulated carrier op 3;
  (4) two complete FM pairs (op 2 -> op 1 and op 4 -> op 3).
- Each render is intended to be one 2-second note at fixed pitch and velocity.
- Each test has eight targets generated from that test's free parameters. The
  design is 4 tests x 8 targets x 5 seeds x 2 methods = 320 runs.
- GA and random search each receive the same evaluation budget per run.
  The budget is provisional and determined by the final calibrated GA
  configuration; the current implementation default is 20,100 evaluations.
- Fitness and final evaluation use the same loss configuration. Log
  best-so-far fitness at every evaluation.
- GA settings are provisional until calibrated on separate calibration
  targets. Never tune on the main targets. Keep calibration and main results
  separate.

## Genome representation

The project uses a normalized float genome:

- A genome is a flat list of `12 * N` floats in `[0, 1]`, where `N` is the
  number of active operators.
- Gene order is operator by operator; each operator uses the 12-field order
  above.
- Fixed parameters and locked operators are not genes. They are set in a base
  preset and must remain unchanged.
- `ParamSpace` owns the base preset, the flat indices of the free fields, their
  native scales, and conversion between normalized genes and a `Preset`.
  Rendering uses the decoded `Preset`.
- Native conversion follows dexed-py's rule:
  `clamp(round(normalized * scale), 0, scale)`. Scales include 99 for envelope
  values and output level, 31 for coarse frequency, 99 for fine frequency, and
  14 for detune.
- Multiple normalized genomes can quantize to the same native preset. This is
  an accepted consequence of the representation. Validation must still reject
  out-of-range or non-finite genes and unchanged-fixed-field violations.

`Patch` may still be useful for readable target construction and fixed base
configuration, but the GA genome and rendering path are normalized floats and
`Preset`.

## Current implementation

The repository is in early development. `lib/random_search.py` and the
experiment runners are not implemented yet and must not be treated as
authoritative.

- `lib/synth.py`: working `Synth` wrapper around `DexedSynth`. Centralizes
  render constants and exposes `load_patch`, `load_preset`, and `render`.
- `tests/smoke_test.py`: standalone smoke script. It builds two native patches,
  changes the carrier's coarse frequency in the second, and checks that MRSTFT
  self-loss is 0 and contrast loss is positive. It exits nonzero on failure.
- `lib/param_space.py`: working `ParamSpace` over a fixed base `Preset`.
  `for_operators(base, operators)` frees the 12 evolvable fields per operator
  in canonical operator-major order; `freeze`/`unfreeze` accept field names or
  `(field, *indices)` keys with partial indexing; `decode` validates normalized
  genomes, quantizes free slots, and preserves frozen slots. Only continuous
  fields in `Preset.SCALES` can be free; categorical fields stay fixed.
- `lib/ga_search.py`: working `GASearch` over normalized float genomes with
  an injected `evaluate(genome) -> float` objective; it does not render audio
  or decode presets. Implements generational `(mu + lambda)` selection with
  fixed generations, binary tournament parent selection, independent
  operator-block inheritance or SBX, and bounded polynomial mutation at
  probability `1/N`. Initialization is independent uniform sampling in
  normalized genome space. Every candidate is evaluated and counts toward the
  budget; duplicate filtering and caching are not applied. `GAConfig`
  defaults (`mu=100`, `lam=100`, `n_gen=200`, 20,100 evaluations) and
  variation parameters are provisional calibration values.
- `tests/test_ga_search.py`: unittest suite for the GA using synthetic
  objectives. Run with `PYTHONPATH=. .venv/bin/python -m unittest
  tests.test_ga_search -v`.
- `lib/base_preset.py`: working canonical fixed base preset shared by target
  generation and (future) experiment evaluation. `make_base_preset()` fixes
  algorithm 0, feedback 0, transpose 24, key sync on, zero LFO depths, neutral
  pitch envelope and operator sensitivities/scaling, and `output_level=0` on
  all six operators; active operators get their output level from the genome.
- `lib/target_quality.py`: working pure-NumPy audio and causal-utilization
  gates. Checks non-silence/loudness band, sustained activity, clean release
  tail and endpoint, DC offset, spectral centroid, high-frequency power share,
  spectral flatness, carrier solo RMS contribution, and modulator short-time
  spectral total-variation distance under output-level ablation. Structural
  checks enforce carrier-before-modulator active sets and output-level
  silence of inactive operators.
- `lib/target_gen.py`: working deterministic target generator. Uses role-based
  native priors (same carrier/modulator prior regardless of test), fixed
  candidate pools with per-candidate seeds, multiprocessing, stratified
  farthest-point selection, canonical re-validation, and atomic artifact
  writing. Saves manifest, compact `targets.npz`, per-target `.npy`/`.wav`
  audio, pool summary, and per-candidate audit logs. Records optional MRSTFT
  diagnostics the proper way: `mrstft(candidate, target)` with target second.
  `load_target_manifest()` verifies saved render constants and base-preset hash
  against current fixed settings for future experiment runners.
- `exp/generate_targets.py`: working CLI for pilot or main target generation;
  refuses to overwrite an existing output directory.
- `tests/test_target_quality.py` and `tests/test_target_gen.py`: unittest
  suites for gates, sampling, selection, reproducible generation across
  workers, and artifact writing. Run with `PYTHONPATH=. .venv/bin/python -m
  unittest tests.test_target_quality tests.test_target_gen -v`.
- `lib/random_search.py`: empty.
- `exp/`: target generation implemented; GA/random-search experiment runners
  and results are not implemented yet. Pilot target runs use separate seeds
  and output directories (e.g. under ignored `results/`); main targets have
  not been generated yet.
- There is no dependency manifest or installed package yet. `.venv/` is
  ignored. DEAP remains installed but is no longer used by the project.

Current render constants in `lib/synth.py` are `SAMPLE_RATE=44100`,
`MIDI_NOTE=60`, `VELOCITY=100`, `NOTE_DURATION=1.5`, and
`RENDER_DURATION=2.0`. The 1.5-second held note versus the proposal's 2-second
note has not been reconciled.

## Environment and commands

- Use `.venv` with Python 3.12.16. Do not use the system Python for the project.
- Installed core packages: `dexed-py 0.3.0`, `DEAP 1.4.4`, `auraloss 0.4.0`,
  `torch 2.16.0`, and `numpy 2.5.5`.
- Activate: `source .venv/bin/activate`.
- Run the smoke script from the repository root:
  `.venv/bin/python tests/smoke_test.py`.
- Once code imports local `lib` modules, the repository root must be on the
  import path (for example `PYTHONPATH=.`) or the project must be installed.
  The target-generation CLI inserts the repository root itself.
- Generate pilot targets (example; use a fresh seed/output directory):
  `.venv/bin/python exp/generate_targets.py --seed 999 --out-dir
  results/targets_pilot_seed999 --workers 4`.
- Run the target test suites:
  `PYTHONPATH=. .venv/bin/python -m unittest tests.test_target_quality
  tests.test_target_gen -v`.
- auraloss 0.4.0 provides `MultiResolutionSTFTLoss`, not
  `MultiScaleSTFTLoss`. The smoke script uses MRSTFT; the final experiment's
  loss class and settings are not yet fixed. Its spectral-convergence term
  divides by the second argument (`target`), and silent-audio behavior is
  strongly asymmetric, so always pass candidate first and target second.

## Working rules

- Do not change fixed research parameters or silently alter locked operators.
- Do not change loss or render settings between methods, targets, or operator
  counts without recording it.
- Count evaluations consistently, including initial population and children.
  GA and random search must use the same budget and candidate distribution.
- Seed every run, record the seed, and keep RNG-controlled initialization
  reproducible.
- Preserve raw run logs; do not overwrite main results with pilot runs.
- Do not infer finalized design from unfinished modules or draft constants.
- Target generation: main targets must be generated from a frozen
  `TargetGenConfig` version and committed seed into a fresh output directory.
  Calibrate priors/gates/pool size only on pilot seeds and listening checks.
  Never select or replace main targets based on GA or random-search outcomes.
  Keep GA-calibration targets disjoint from main targets.
- Update this file when implementation status or settled decisions change.

## Open decisions

- Final calibrated GA values for population size, children per generation,
  generations (and therefore evaluation budget), block-inheritance
  probability, SBX eta, and mutation eta.
- Final render durations (in particular reconciling the current 1.5 s held
  note in `lib/synth.py` with the proposal's 2 s note) and any change to fixed
  pitch/velocity. Target manifests store render constants so mismatches can be
  detected.
- Calibration and freezing of target-generation priors, gate thresholds,
  strata thresholds, candidate pool size, and the main target seed; current
  values are pilot starting points (`pilot-v1`).
- Final spectral-loss class and parameters.
- Final success criterion for a match (target quality/utilization validation
  rules are settled in `lib/target_quality.py`).
- Whether exact duplicate native presets are cached or re-evaluated, and how
  that affects the evaluation budget. The current GA evaluates every
  candidate and allows duplicate survivors.
