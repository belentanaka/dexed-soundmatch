"""Normalized-genome parameter space over a fixed Dexed base preset.

A genome is a flat array of normalized floats in ``[0, 1]``. Each gene
controls one free scalar slot of the base :class:`dexed.Preset`. All other
slots stay frozen at their base preset values.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass

import numpy as np
from dexed import Preset

Key = str | tuple[str, int, ...]
"""A Preset field name, optionally followed by full or partial array indices."""

@dataclass(frozen=True)
class _Atom:
    """One freezable scalar element of a Preset field."""

    field: str
    index: tuple[int, ...]  # full index within the field; () for scalars
    flat_index: int  # index in Preset.to_array()
    scale: int  # native DX7 maximum from Preset.SCALES
    key: tuple[str | int, ...]  # canonical key: (field, *index)


class ParamSpace:
    """Maps normalized genomes to Presets while holding fixed values constant.

    Only continuous Preset fields (the fields in ``Preset.SCALES``) can be
    free. Categorical integer fields such as ``algorithm``, ``lfo_wave``,
    ``op_frequency_mode`` and the scaling curves always come from the base
    preset. Freezing a slot does not change its value: it keeps the value in
    the base preset.
    """

    TOTAL_PARAMS = 145

    # The 12 evolvable fields, in the proposal's per-operator order.
    GENE_FIELDS = (
        "op_env_rates",
        "op_env_levels",
        "op_output_level",
        "op_frequency_coarse",
        "op_frequency_fine",
        "op_detune",
    )

    def __init__(
        self,
        base_preset: Preset,
        free_keys: Iterable[Key] = (),
    ) -> None:
        self._base_vals = np.asarray(base_preset.to_array(), dtype=np.float32).copy()
        self._metadata = self._field_metadata()

        # Build continuous-field atoms in canonical gene order.
        self._atoms = self._build_atoms(self._metadata)
        self._atom_by_key = {atom.key: atom for atom in self._atoms}
        self._atoms_by_field: dict[str, list[_Atom]] = {}
        for atom in self._atoms:
            self._atoms_by_field.setdefault(atom.field, []).append(atom)

        self._free_atom_keys: set[tuple[str | int, ...]] = set()

        # Treat a bare string as one key, not as an iterable of characters.
        if isinstance(free_keys, str):
            free_keys = (free_keys,)
        for key in free_keys:
            self.unfreeze(key)

    # ------------------------------------------------------------------
    # Construction helpers
    # ------------------------------------------------------------------

    @classmethod
    def for_operators(
        cls,
        base_preset: Preset,
        operators: Iterable[int],
    ) -> "ParamSpace":
        """Create a space with the 12 GENE_FIELDS free for each operator.

        Operator indices are zero-based dexed-py indices (proposal operators
        1-6 correspond to indices 0-5). The argument order does not affect
        the genome layout: free slots always use canonical operator order.
        Fixed values, including silence of operators outside the list and
        routing/feedback settings, come entirely from ``base_preset``.
        """
        ops = tuple(sorted(set(operators)))
        for op in ops:
            if (
                isinstance(op, bool)
                or not isinstance(op, (int, np.integer))
                or not 0 <= int(op) < 6
            ):
                raise ValueError(f"invalid operator index: {op!r}")

        space = cls(base_preset)
        for op in ops:
            for field in cls.GENE_FIELDS:
                space.unfreeze((field, int(op)))
        return space

    # ------------------------------------------------------------------
    # Freeze state
    # ------------------------------------------------------------------

    def freeze(self, *keys: Key) -> None:
        """Remove all slots selected by keys from the genome."""
        for key in keys:
            for atom in self._resolve(key):
                self._free_atom_keys.discard(atom.key)

    def unfreeze(self, *keys: Key) -> None:
        """Add all slots selected by keys to the genome."""
        for key in keys:
            for atom in self._resolve(key):
                self._free_atom_keys.add(atom.key)

    def is_free(self, key: Key) -> bool:
        """Return True only if every slot selected by key is free."""
        atoms = self._resolve(key)
        return all(atom.key in self._free_atom_keys for atom in atoms)

    @property
    def n_params(self) -> int:
        """Length of a genome for this space."""
        return len(self._free_atom_keys)

    @property
    def free_keys(self) -> tuple[Key, ...]:
        """Expanded free slots in canonical gene order."""
        return tuple(
            self._display_key(atom) for atom in self._ordered_free_atoms()
        )

    @property
    def base_preset(self) -> Preset:
        """A copy of the fixed base preset."""
        return Preset.from_array(self._base_vals.copy())

    # ------------------------------------------------------------------
    # Genome conversion
    # ------------------------------------------------------------------

    def decode(self, genome: np.ndarray) -> Preset:
        """Decode a normalized genome into a Preset.

        Free slots are quantized to their native DX7 grid via
        ``clamp(round(gene * scale), 0, scale)`` and stored as
        ``native / scale``. Frozen slots are copied unchanged from the base
        preset. The base preset is never modified.
        """
        genome = np.asarray(genome, dtype=float)
        if genome.shape != (self.n_params,):
            raise ValueError(
                f"expected genome of length {self.n_params}, got shape {genome.shape}"
            )
        if (
            not np.all(np.isfinite(genome))
            or np.any(genome < 0.0)
            or np.any(genome > 1.0)
        ):
            raise ValueError("genome values must be finite and in [0, 1]")

        vals = self._base_vals.copy()
        for gene, atom in zip(genome, self._ordered_free_atoms()):
            native = min(max(round(float(gene) * atom.scale), 0), atom.scale)
            vals[atom.flat_index] = native / atom.scale
        return Preset.from_array(vals)

    def encode(self, preset: Preset) -> np.ndarray:
        """Project a Preset onto the free slots as a normalized genome.

        Values are quantized to the native DX7 grid, matching :meth:`decode`,
        so encoding a decoded genome returns the quantized normalized values
        rather than necessarily the original float genes.
        """
        vals = np.asarray(preset.to_array(), dtype=float)
        genome = np.empty(self.n_params, dtype=np.float32)
        for i, atom in enumerate(self._ordered_free_atoms()):
            native = min(
                max(round(float(vals[atom.flat_index]) * atom.scale), 0),
                atom.scale,
            )
            genome[i] = native / atom.scale
        return genome

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _field_metadata() -> dict[str, tuple[tuple[int, ...], int, int]]:
        """Return ``{field: (shape, flat_offset, size)}`` for all Preset fields."""
        default = Preset()
        metadata: dict[str, tuple[tuple[int, ...], int, int]] = {}
        offset = 0
        for name in Preset.DATA_FIELDS:
            arr = np.asarray(getattr(default, name))
            shape = tuple(int(d) for d in arr.shape)
            size = int(arr.size)
            metadata[name] = (shape, offset, size)
            offset += size
        if offset != ParamSpace.TOTAL_PARAMS:
            raise RuntimeError(
                f"unexpected Preset size {offset}; expected {ParamSpace.TOTAL_PARAMS}"
            )
        return metadata

    @classmethod
    def _build_atoms(
        cls,
        metadata: dict[str, tuple[tuple[int, ...], int, int]],
    ) -> list[_Atom]:
        """Build continuous-field atoms in canonical gene order.

        Canonical order is:
          1. global continuous fields in Preset.DATA_FIELDS order;
          2. operator index 0..5;
          3. within each operator, GENE_FIELDS order, then any other
             continuous per-operator fields in Preset.DATA_FIELDS order.

        Within a field, elements use C order (e.g. the four envelope rates
        of one operator are consecutive).
        """
        continuous = [
            name for name in Preset.DATA_FIELDS if name in Preset.SCALES
        ]

        def is_per_operator(name: str) -> bool:
            shape = metadata[name][0]
            return bool(shape) and shape[0] == 6

        global_fields = [name for name in continuous if not is_per_operator(name)]
        per_op_fields = [name for name in continuous if is_per_operator(name)]
        gene_order = [name for name in cls.GENE_FIELDS if name in per_op_fields]
        ordered_per_op = gene_order + [
            name for name in per_op_fields if name not in gene_order
        ]

        atoms: list[_Atom] = []

        def append_index(field: str, index: tuple[int, ...]) -> None:
            shape, offset, _ = metadata[field]
            flat = offset + int(np.ravel_multi_index(index, shape))
            atoms.append(
                _Atom(
                    field=field,
                    index=index,
                    flat_index=flat,
                    scale=Preset.SCALES[field],
                    key=(field, *index),
                )
            )

        for field in global_fields:
            shape = metadata[field][0]
            if not shape:
                append_index(field, ())
            else:
                for index in np.ndindex(shape):
                    append_index(field, tuple(int(i) for i in index))

        for op in range(6):
            for field in ordered_per_op:
                shape = metadata[field][0]
                for rest in np.ndindex(shape[1:]):
                    append_index(field, (op, *(int(i) for i in rest)))

        return atoms

    def _resolve(self, key: Key) -> list[_Atom]:
        """Resolve a field name or indexed key to its scalar atoms.

        A partial trailing index selects the whole remaining slice, e.g.
        ``("op_env_rates", 3)`` selects all four rates of operator 3.
        """
        if isinstance(key, str):
            field = key
            prefix: tuple[int, ...] = ()
        elif isinstance(key, tuple) and key and isinstance(key[0], str):
            field = key[0]
            raw_prefix = key[1:]
            checked: list[int] = []
            for part in raw_prefix:
                if isinstance(part, bool) or not isinstance(part, (int, np.integer)):
                    raise TypeError(f"index in key must be an integer: {key!r}")
                checked.append(int(part))
            prefix = tuple(checked)
        else:
            raise TypeError(
                "key must be a field name or a tuple (field, *indices)"
            )

        if field not in Preset.DATA_FIELDS:
            raise KeyError(f"unknown Preset field: {field!r}")
        if field not in Preset.SCALES:
            raise ValueError(
                f"Preset field {field!r} is categorical and cannot be free"
            )

        shape = self._metadata[field][0]
        if len(prefix) > len(shape):
            raise ValueError(
                f"too many indices for {field!r}: got {prefix}, shape is {shape}"
            )
        for dim, part in zip(shape, prefix):
            if not 0 <= part < dim:
                raise IndexError(
                    f"index {part} out of range for {field!r} dimension {dim}"
                )

        return [
            atom
            for atom in self._atoms_by_field.get(field, ())
            if atom.index[: len(prefix)] == prefix
        ]

    def _ordered_free_atoms(self) -> list[_Atom]:
        return [a for a in self._atoms if a.key in self._free_atom_keys]

    @staticmethod
    def _display_key(atom: _Atom) -> Key:
        if not atom.index:
            return atom.field
        return (atom.field, *atom.index)
