"""Geometry helpers for transfer.py: the symmetry orbits of a layer, and a check for atoms that overlap.

Atoms are grouped into symmetry orbits and every orbit gets one height, z_i = s_i * h_orbit(i) with s_i = +1, -1 or 0
(0: the symmetry holds the atom in the middle plane). The number of free heights is therefore fixed by the symmetry.

  OrbitInfo.from_record(rec)    orbits of a crystal record
  reconstruct(info, h)          orbit heights -> height of every atom
  to_record(rec, h)             writes orbit heights back into a record
  pair_terms(xy, elements, ..)  every pair of atoms closer than a multiple of the sum of their covalent radii
  diagnose(rec)                 is the structure physically possible? Two atoms closer than OVERLAP * (r_i + r_j) overlap.
                                verdict "plausible":  no pair below SUSPECT
                                        "suspect":    a pair between OVERLAP and SUSPECT
                                        "repairable": an overlap that other heights can remove
                                        "impossible": the symmetry forces both atoms to the same height, no height removes it

Thresholds, measured on the 3155 training structures: the smallest ratio distance / (r_i + r_j) is below 0.70 in 0.2 %
(V-V, K-K, Rb-Rb), below 0.65 in 0.1 %, below 0.60 in none.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Sequence

import numpy as np
import spglib

from stemsym import data as _data

# ---------------------------------------------------------------------------
# Defaults (configuration, not physical constants)
# ---------------------------------------------------------------------------
DEFAULT_SCALE = 1.0  # global multiplier on covalent radius sums
DEFAULT_BOND_HI = 1.10  # bond term up to this multiple of the radius sum
DEFAULT_OVERLAP_RATIO = 0.7  # hard overlap below this multiple of the sum


# ---------------------------------------------------------------------------
# Small 2-D cell helpers
# ---------------------------------------------------------------------------
def cell_matrix(a: float, b: float, gamma: float) -> np.ndarray:
    """Rows are the two in-plane lattice vectors (the project's own cell convention)."""
    return _data.cell_matrix(a, b, gamma)


def _shortest_vector(a: float, b: float, gamma: float) -> float:
    """Length in Angstrom of the shortest of v1, v2, v1 + v2 and v1 - v2, taken as the shortest repeat of the cell."""
    M = cell_matrix(a, b, gamma)
    v1, v2 = M[0], M[1]
    return float(min(np.linalg.norm(v1), np.linalg.norm(v2), np.linalg.norm(v1 + v2), np.linalg.norm(v1 - v2)))


def _shift_array(nmax: int) -> np.ndarray:
    """All whole-number cell shifts (i, j) with -nmax <= i, j <= nmax, as an array [(2 nmax + 1)^2, 2]."""
    n = np.arange(-nmax, nmax + 1)
    return np.stack(np.meshgrid(n, n, indexing="ij"), -1).reshape(-1, 2)


def _min_image(xy: np.ndarray, i: int, j: int, M: np.ndarray, shifts: np.ndarray):
    """Nearest periodic image of atom j as seen from atom i.
    Returns its sideways distance in Angstrom and the shift s of that copy, which sits at xy[j] - s."""
    delta = xy[i] - xy[j] + shifts
    d = np.linalg.norm(delta @ M, axis=1)
    k = int(d.argmin())
    return float(d[k]), tuple(int(v) for v in shifts[k])


# ---------------------------------------------------------------------------
# Covalent radii
# ---------------------------------------------------------------------------
def covalent_radii(elements: Sequence[str]) -> np.ndarray:
    """Covalent radii in Angstrom (from ase)."""
    from ase.data import atomic_numbers, covalent_radii as _radii

    return np.array([float(_radii[atomic_numbers[e]]) for e in elements])


def _pair_scale(scale, e1: str, e2: str) -> float:
    """Factor on the radius sum of the element pair (e1, e2). scale is one number for all pairs, or a dict keyed by
    the pair (frozenset, sorted tuple or "A-B" string). Pairs missing from the dict get 1."""
    if isinstance(scale, dict):
        key_variants = (frozenset((e1, e2)), tuple(sorted((e1, e2))), "-".join(sorted((e1, e2))))
        for key in key_variants:
            if key in scale:
                return float(scale[key])
        return 1.0
    return float(scale)


# ---------------------------------------------------------------------------
# Symmetry-reduced representation
# ---------------------------------------------------------------------------
@dataclass
class OrbitInfo:
    """Symmetry orbits of the atoms plus the 2-D cell they live in.

    atom_orbit  [n] int     orbit index per atom
    atom_sign   [n]        +1 / -1 (height enters with this sign), 0 if pinned
    pinned      [m] bool   orbit height fixed to zero by symmetry
    xy          [n, 2]     fractional in-plane positions
    elements    [n]        element symbols
    h_prior     [m]        optional starting heights (e.g. from the network)
    """

    atom_orbit: np.ndarray
    atom_sign: np.ndarray
    pinned: np.ndarray
    xy: np.ndarray
    elements: list
    a: float
    b: float
    gamma: float
    h_prior: Optional[np.ndarray] = None

    def __post_init__(self):
        """Turns the fields into numpy arrays of the right type and checks that their sizes agree."""
        self.atom_orbit = np.asarray(self.atom_orbit, int).ravel()
        self.atom_sign = np.asarray(self.atom_sign, float).ravel()
        self.pinned = np.asarray(self.pinned, bool).ravel()
        self.xy = np.asarray(self.xy, float).reshape(-1, 2)
        self.elements = list(self.elements)
        n = len(self.atom_orbit)
        if not (len(self.atom_sign) == len(self.xy) == len(self.elements) == n):
            raise ValueError("atom arrays must have the same length")
        m = int(self.pinned.size)
        if self.atom_orbit.size and self.atom_orbit.max() >= m:
            raise ValueError("atom_orbit refers to an orbit outside pinned")
        if not np.isin(self.atom_sign, (-1.0, 0.0, 1.0)).all():
            raise ValueError("atom_sign must be +1, -1 or 0")
        if self.h_prior is not None:
            self.h_prior = np.asarray(self.h_prior, float).ravel()
            if self.h_prior.size != m:
                raise ValueError("h_prior must have one entry per orbit")

    @property
    def n_atoms(self) -> int:
        """Number of atoms."""
        return len(self.atom_orbit)

    @property
    def n_orbits(self) -> int:
        """Number of orbits, that is of heights."""
        return int(self.pinned.size)

    @property
    def free(self) -> np.ndarray:
        """Bool per orbit: True where the height is free, not pinned to 0."""
        return ~self.pinned

    @property
    def atom_multiplicity(self) -> np.ndarray:
        """Number of atoms in each orbit."""
        return np.bincount(self.atom_orbit, minlength=self.n_orbits)

    @classmethod
    def from_record(cls, rec: dict, reduced=None, h_prior=None) -> "OrbitInfo":
        """Orbit structure of a crystal record (see guess.py).

        `reduced` may be passed in (e.g. the prototype of the predicted type)
        to avoid re-detecting the symmetry from possibly imperfect heights.
        Otherwise symmetry.encode(rec) is used. A perfectly
        planar structure can look more symmetric than the true 3-D one, so the
        prototype is the safer source when it is available.
        """
        if reduced is None:
            from stemsym import symmetry as S

            reduced = S.encode(rec)
        if h_prior is None:
            h_prior = reduced.heights
        return cls(
            atom_orbit=reduced.atom_orbit,
            atom_sign=reduced.atom_sign,
            pinned=reduced.pinned,
            xy=rec["xy"],
            elements=rec["elements"],
            a=float(rec["a"]),
            b=float(rec["b"]),
            gamma=float(rec["gamma"]),
            h_prior=h_prior,
        )


def reconstruct(info: OrbitInfo, h: np.ndarray, center: Optional[bool] = None) -> np.ndarray:
    """Atomic heights from orbit heights.

    With no pinned orbit the vertical origin is arbitrary, so z is centred on
    the middle of the layer (same convention as symmetry.py).
    """
    h = np.asarray(h, float).ravel()
    if h.size != info.n_orbits:
        raise ValueError(f"h must have {info.n_orbits} entries")
    z = info.atom_sign * h[info.atom_orbit]
    if center is None:
        center = not bool(info.pinned.any())
    if center:
        z = z - 0.5 * (z.max() + z.min())
    return z


# ---------------------------------------------------------------------------
# Pair model
# ---------------------------------------------------------------------------
@dataclass
class PairTerm:
    """Atom i and the nearest copy of atom j, at xy[j] - shift, when they are close sideways (see pair_terms())."""

    i: int
    j: int
    shift: tuple
    d: float  # projected (in-plane) distance, Angstrom
    rsum: float  # calibrated covalent radius sum
    target_dz: float  # preferred |z_i - z_j| for a bond
    bond_weight: float
    overlap_weight: float

    @property
    def kind(self) -> str:
        """Returns "overlap" if the two atoms are closer sideways than overlap_ratio * rsum, else "bond"."""
        return "overlap" if self.overlap_weight > 0 else "bond"


def pair_terms(
    xy,
    elements,
    a,
    b,
    gamma,
    radii=None,
    scale=DEFAULT_SCALE,
    bond_hi: float = DEFAULT_BOND_HI,
    overlap_ratio: float = DEFAULT_OVERLAP_RATIO,
    normalize_bonds: bool = True,
) -> list:
    """Every atom pair within bond_hi * (r_i + r_j), with its nearest image.

    The projected distance only says how far apart two atoms are in the image.
    It does not say that they are bonded: the bond weight tapers to zero at
    bond_hi and the hard overlap term is kept separate.
    """
    xy = np.asarray(xy, float).reshape(-1, 2)
    elements = list(elements)
    r = covalent_radii(elements) if radii is None else np.asarray(radii, float).ravel()
    if r.size != len(elements):
        raise ValueError("radii must have one entry per atom")
    M = cell_matrix(a, b, gamma)
    # The largest distance any pair can count at, and from it how many neighbouring cells must be searched.
    scale_max = (
        max(scale.values()) if isinstance(scale, dict) and scale else (scale if not isinstance(scale, dict) else 1.0)
    )
    cutoff = bond_hi * float(scale_max) * 2.0 * float(r.max())
    nmax = int(np.ceil(cutoff / _shortest_vector(a, b, gamma))) + 1
    shifts = _shift_array(nmax)

    out = []
    for i in range(len(xy) - 1):
        for j in range(i + 1, len(xy)):
            d, shift = _min_image(xy, i, j, M, shifts)
            rsum = _pair_scale(scale, elements[i], elements[j]) * (r[i] + r[j])
            if d > bond_hi * rsum:
                continue
            # The bond weight is 1 up to the radius sum and falls linearly to 0 at bond_hi * rsum.
            # target_dz: the height difference that makes the 3D distance equal to rsum.
            bond_w = min(1.0, (bond_hi * rsum - d) / max((bond_hi - 1.0) * rsum, 1e-9))
            overlap_w = 1.0 if d < overlap_ratio * rsum else 0.0
            out.append(
                PairTerm(
                    i=i,
                    j=j,
                    shift=shift,
                    d=float(d),
                    rsum=float(rsum),
                    target_dz=float(np.sqrt(max(0.0, rsum * rsum - d * d))),
                    bond_weight=float(bond_w),
                    overlap_weight=float(overlap_w),
                )
            )
    if normalize_bonds and out:
        # Divide each bond weight by sqrt(number of bonds of i * number of bonds of j), so that atoms with many
        # neighbours do not dominate.
        deg = np.zeros(len(xy))
        for p in out:
            if p.bond_weight > 0:
                deg[p.i] += 1
                deg[p.j] += 1
        for p in out:
            p.bond_weight /= max(1.0, float(np.sqrt(deg[p.i] * deg[p.j])))
    return out


# ---------------------------------------------------------------------------
# Record adapter
# ---------------------------------------------------------------------------


def to_record(rec: dict, h, orbit_info: Optional[OrbitInfo] = None) -> dict:
    """Write orbit heights back into a record (same schema as guess.py)."""
    info = orbit_info or OrbitInfo.from_record(rec)
    z = reconstruct(info, h)
    c = float(z.max() - z.min()) + _data.VACUUM
    frac = np.c_[np.asarray(rec["xy"], float) % 1.0, 0.5 + z / c]
    return {**rec, "c": c, "z": z, "frac": frac}


# ---------------------------------------------------------------------------
# Physical check
# ---------------------------------------------------------------------------
OVERLAP = 0.65  # below this the atoms overlap (only 0.1 % of the 3155 real structures are below)
SUSPECT = 0.80  # below this the structure is suspect
SYMPREC = 0.05


def _group(info, z, c):
    """(number, symbol) of the space group of the 3D structure, or None."""
    from ase.data import atomic_numbers

    cell = _data.cell_matrix(info.a, info.b, info.gamma, c)
    frac = np.c_[info.xy % 1.0, 0.5 + np.asarray(z, float) / c]
    ds = spglib.get_symmetry_dataset((cell, frac, [atomic_numbers[e] for e in info.elements]), symprec=SYMPREC)
    return None if ds is None else (int(ds.number), str(ds.international))


def height_locked(info, i, j):
    """True if the symmetry forces z_i == z_j for any value of the free heights."""
    si, sj = info.atom_sign[i], info.atom_sign[j]
    oi, oj = info.atom_orbit[i], info.atom_orbit[j]
    return bool((si == 0 and sj == 0) or (oi == oj and si == sj))


def _lock_reason(info, i, j):
    """Text that says why no choice of heights can separate atoms i and j."""
    if i == j:
        return "its own periodic image (cell too small)"
    if info.atom_sign[i] == 0 and info.atom_sign[j] == 0:
        return "both held at z = 0 by the symmetry"
    return "same orbit and same sign, so the symmetry fixes the same height"


def _pairs_below(info, z, radii, ratio, scale):
    """Pairs (an atom with its own periodic image included) with dist3d / (r_i + r_j) < ratio."""
    out = []
    for p in pair_terms(
        info.xy,
        info.elements,
        info.a,
        info.b,
        info.gamma,
        radii=radii,
        scale=scale,
        bond_hi=ratio,
        normalize_bonds=False,
    ):
        dist = float(np.hypot(p.d, z[p.i] - z[p.j]))
        if dist < ratio * p.rsum:
            out.append(dict(i=p.i, j=p.j, d=p.d, dist3d=dist, rsum=p.rsum, ratio=dist / p.rsum))
    # An atom and its own copy in the next cell are at the same height, so the cell must be long enough for them.
    shortest = _shortest_vector(info.a, info.b, info.gamma)
    for i in range(info.n_atoms):
        rsum = 2 * float(radii[i]) * _pair_scale(scale, info.elements[i], info.elements[i])
        if shortest < ratio * rsum:
            out.append(dict(i=i, j=i, d=shortest, dist3d=shortest, rsum=rsum, ratio=shortest / rsum))
    for r in out:
        r["locked"] = height_locked(info, r["i"], r["j"])
        r["pair"] = f"{info.elements[r['i']]}{r['i']}-{info.elements[r['j']]}{r['j']}"
        r["elements"] = (info.elements[r["i"]], info.elements[r["j"]])
        r["orbits"] = (int(info.atom_orbit[r["i"]]), int(info.atom_orbit[r["j"]]))
        r["reason"] = _lock_reason(info, r["i"], r["j"]) if r["locked"] else "free heights can separate them"
    return sorted(out, key=lambda r: r["ratio"])


def diagnose(rec, info=None, overlap=OVERLAP, suspect=SUSPECT, scale=1.0):
    """Physical verdict of a structure. info: OrbitInfo (default: symmetry detected in rec)."""
    info = info or OrbitInfo.from_record(rec)
    z = np.asarray(rec["z"], float)
    radii = covalent_radii(info.elements)
    found = _pairs_below(info, z, radii, suspect, scale)
    over = [r for r in found if r["ratio"] < overlap]
    for r in over:
        # The height difference that would bring this pair up to the overlap limit.
        r["min_dz"] = float(np.sqrt(max(0.0, (overlap * r["rsum"]) ** 2 - r["d"] ** 2)))

    locked = [r for r in over if r["locked"]]
    if locked:
        verdict = "impossible"
        reasons = [
            f"{r['pair']}: distance {r['dist3d']:.2f} A = {r['ratio']:.2f} x sum of the radii "
            f"({r['rsum']:.2f} A), {r['reason']}, no height solves it"
            for r in locked
        ]
    elif over:
        verdict = "repairable"
        reasons = [
            f"{r['pair']}: distance {r['dist3d']:.2f} A = {r['ratio']:.2f} x sum of the radii, "
            f"needs |dz| >= {r['min_dz']:.2f} A"
            for r in over
        ]
    elif found:
        verdict = "suspect"
        reasons = [f"{r['pair']}: ratio {r['ratio']:.2f}, between {overlap:.2f} and {suspect:.2f}" for r in found[:3]]
    else:
        verdict, reasons = "plausible", []
    return dict(
        verdict=verdict,
        min_ratio=found[0]["ratio"] if found else None,
        violations=over,
        near=found,
        reasons=reasons,
        group=_group(info, z, float(rec["c"])),
    )
