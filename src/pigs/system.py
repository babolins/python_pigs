"""Particle system definition: number of particles, species and degrees of freedom.

See ARCHITECTURE.md §4.2.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike

from pigs._validation import as_count
from pigs.dof import LinearRotor, Translation


@dataclass(frozen=True, eq=False)
class System:
    """Static description of the particles being simulated.

    Parameters
    ----------
    n_particles
        Number of (distinguishable) particles ``N``.
    translation
        Translational degree of freedom, or ``None`` if absent. A DOF that is present but
        has no moves in the schedule is *frozen* (e.g. lattice-pinned rotors).
    rotation
        Linear-rotor degree of freedom, or ``None`` if absent.
    species
        Optional non-negative integer label per particle (length ``N``), passed to
        potentials. Defaults to all zeros. Stored as a read-only ``int64`` copy.

    The system is validated on construction (see :meth:`validate`). Equality is identity:
    two separately built systems are never ``==``.
    """

    n_particles: int
    translation: Translation | None = None
    rotation: LinearRotor | None = None
    species: ArrayLike | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "n_particles", as_count(self.n_particles, "n_particles", 1))
        if self.species is not None:
            object.__setattr__(self, "species", _species(self.species))
        self.validate()

    def validate(self) -> None:
        """Check consistency (N > 0, per-particle arrays of length N, at least one DOF).

        Raises ``ValueError`` for an inconsistency and ``TypeError`` for a DOF of the wrong
        kind.
        """
        n = self.n_particles
        if n < 1:
            raise ValueError(f"n_particles must be >= 1, got {n}")
        if self.translation is None and self.rotation is None:
            raise ValueError("a System needs at least one degree of freedom")
        if self.translation is not None:
            if not isinstance(self.translation, Translation):
                raise TypeError(
                    f"translation must be a Translation, not {type(self.translation).__name__}"
                )
            self.translation.lam_array(n)
        if self.rotation is not None:
            if not isinstance(self.rotation, LinearRotor):
                raise TypeError(
                    f"rotation must be a LinearRotor, not {type(self.rotation).__name__}"
                )
            self.rotation.B_array(n)
        if self.species is not None and np.shape(self.species) != (n,):
            raise ValueError(f"species has shape {np.shape(self.species)}, expected ({n},)")

    @property
    def ndim(self) -> int:
        """Spatial dimension ``d`` (0 if translation is absent)."""
        return 0 if self.translation is None else self.translation.width

    @property
    def orientation_width(self) -> int:
        """Length of the orientation vector (3 for linear rotors, 0 if absent)."""
        return 0 if self.rotation is None else self.rotation.width

    def species_array(self) -> np.ndarray:
        """Per-particle species labels as a new contiguous ``int64`` array of length N."""
        if self.species is None:
            return np.zeros(self.n_particles, dtype=np.int64)
        return np.array(self.species, dtype=np.int64)

    def lam_array(self) -> np.ndarray:
        """Per-particle ``lam`` as a new float64 array of length N (zeros without
        translation)."""
        if self.translation is None:
            return np.zeros(self.n_particles)
        return self.translation.lam_array(self.n_particles)

    def B_array(self) -> np.ndarray:
        """Per-particle rotational constant ``B`` as a new float64 array of length N
        (zeros without rotation)."""
        if self.rotation is None:
            return np.zeros(self.n_particles)
        return self.rotation.B_array(self.n_particles)


def _species(species: object) -> np.ndarray:
    """Validated read-only ``int64`` copy of a species array (shape checked later)."""
    arr = np.array(species)
    if arr.dtype == np.bool_ or not np.issubdtype(arr.dtype, np.integer):
        raise TypeError(f"species must hold integers, got dtype {arr.dtype}")
    if arr.ndim != 1:
        raise ValueError(f"species must be a 1-D array, got shape {arr.shape}")
    if np.any(arr < 0):
        raise ValueError("species labels must be >= 0")
    arr = arr.astype(np.int64)
    arr.flags.writeable = False
    return arr
