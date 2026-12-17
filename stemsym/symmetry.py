"""Symmetry-reduced description of a layer: an arrangement type plus one height per group of equivalent atoms.

encode(record)            -> Reduced (type key, cell, heights, ...)
Vocabulary(fit_records)   -> the list of types seen in training, each with a prototype
vocab.decode(type_id, a, b, gamma, heights, formula) -> full structure record

Facts this relies on (checked on the training set):
  * every structure is a flat layer: alpha = beta = 90, the layer is perpendicular to c
  * a layer group has at most one horizontal mirror/inversion plane, so each group of
    symmetry-equivalent atoms (an "orbit") has exactly one free height: all atoms at +h/-h
    (when the group flips z) or all at the same h (when it does not)
  * a top-down image cannot tell a structure from its mirror image in z, and neither can the
    leaderboard's matcher, so the overall sign of the heights is fixed by convention
"""

from dataclasses import dataclass
from collections import Counter, defaultdict
from functools import lru_cache, reduce
from math import gcd
import numpy as np
import spglib
from . import data

SYMPREC = 0.1  # Angstrom, the tolerance of spglib. Coordinates are stored with 3 decimals
PIN = 0.03  # Angstrom, an orbit closer than this to the middle of the layer counts as lying in it


@lru_cache(None)
def _en(symbol):
    """(electronegativity, atomic number) of an element, used as the sort key of the roles.
    An element without a known electronegativity gets 9.9 and so sorts last."""
    from pymatgen.core import Element

    e = Element(symbol)
    x = e.X
    return (9.9 if x is None or np.isnan(x) else float(x), e.Z)


@lru_cache(None)
def atomic_number(symbol):
    """Atomic number Z of an element symbol."""
    return _en(symbol)[1]


def role_order(elements):
    """Elements sorted from most electropositive to most electronegative. Position = role."""
    return sorted(set(elements), key=_en)


@dataclass
class Reduced:
    """A crystal in the form made by encode(): the name of its pattern (key), its cell, one height per orbit, and per
    atom the orbit, sign and role from which all atom heights are rebuilt."""

    key: tuple  # arrangement type: (space group, flips z?, ((role, site letter, multiplicity), ...))
    symbol: str  # space group symbol, for people
    a: float
    b: float
    gamma: float
    heights: np.ndarray  # one per orbit, canonical order, Angstrom
    pinned: np.ndarray  # bool per orbit: height fixed to 0 by symmetry
    orbit_role: np.ndarray  # role per orbit
    orbit_letter: list  # site letter per orbit
    atom_orbit: np.ndarray  # orbit index per atom
    atom_sign: np.ndarray  # +1 / -1 / 0 per atom
    atom_role: np.ndarray
    xy: np.ndarray  # fractional in-plane positions per atom
    n_ops: int = 1  # number of symmetry operations found by spglib


def encode(rec, symprec=SYMPREC):
    """Crystal record (see data.py) -> Reduced. spglib finds the space group and the orbits of equivalent atoms.
    The elements are replaced by their role (order in electronegativity), so MoS2 and WSe2 get the same name."""
    els = rec["elements"]
    roles = role_order(els)
    role_of = np.array([roles.index(e) for e in els])
    z = np.asarray(rec["z"], float)
    # A 3D cell for spglib: the layer in the middle, with the usual empty space above and below.
    c = (z.max() - z.min()) + data.VACUUM
    frac = np.c_[rec["xy"], 0.5 + z / c]
    cell = (data.cell_matrix(rec["a"], rec["b"], rec["gamma"], c), frac, [atomic_number(e) for e in els])
    ds = spglib.get_symmetry_dataset(cell, symprec=symprec)
    if ds is None:
        # spglib gave no result: treat the crystal as P1, every atom its own orbit.
        number, symbol, letters, eq, rots = 1, "P1", ["a"] * len(els), np.arange(len(els)), np.eye(3, dtype=int)[None]
    else:
        number, symbol, letters, eq, rots = (
            ds.number,
            ds.international,
            list(ds.wyckoffs),
            np.asarray(ds.equivalent_atoms),
            np.asarray(ds.rotations),
        )
    # flips: some operation turns z into -z, for example a mirror plane in the middle of the layer or an inversion.
    flips = bool((rots[:, 2, 2] == -1).any())
    orbits = []
    for rep in np.unique(eq):
        idx = np.where(eq == rep)[0]
        zi = z[idx]
        if flips:
            # The atoms of the orbit sit at +h and -h, or all at 0 (pinned to the middle plane).
            h = float(np.abs(zi).mean())
            pinned = h < PIN
            sign = np.zeros(len(idx)) if pinned else np.sign(zi)
            h = 0.0 if pinned else h
        else:
            # Without such an operation all atoms of the orbit share one height.
            h, pinned, sign = float(zi.mean()), False, np.ones(len(idx))
        orbits.append(
            dict(
                idx=idx, role=int(role_of[idx[0]]), letter=letters[idx[0]], mult=len(idx), h=h, pinned=pinned, sign=sign
            )
        )
    if not flips:
        # Fix the overall sign by labels, not by sizes: read the orbits from top to bottom and from
        # bottom to top, and keep the orientation whose label sequence comes first.
        label = lambda o: (o["role"], o["letter"], o["mult"])
        down = [label(o) for o in sorted(orbits, key=lambda o: -o["h"])]
        up = [label(o) for o in sorted(orbits, key=lambda o: o["h"])]
        moment = sum(o["h"] * (k + 1) for k, o in enumerate(sorted(orbits, key=label)))
        if up < down or (up == down and moment < 0):
            for o in orbits:
                o["h"] = -o["h"]
    # Fixed order of the orbits: by role, site letter, multiplicity, then height.
    orbits.sort(key=lambda o: (o["role"], o["letter"], o["mult"], round(o["h"], 3)))
    atom_orbit = np.zeros(len(els), int)
    atom_sign = np.zeros(len(els))
    for k, o in enumerate(orbits):
        atom_orbit[o["idx"]] = k
        atom_sign[o["idx"]] = o["sign"]
    key = (int(number), flips, tuple((o["role"], o["letter"], o["mult"]) for o in orbits))
    return Reduced(
        key=key,
        symbol=symbol,
        a=float(rec["a"]),
        b=float(rec["b"]),
        gamma=float(rec["gamma"]),
        heights=np.array([o["h"] for o in orbits]),
        pinned=np.array([o["pinned"] for o in orbits]),
        orbit_role=np.array([o["role"] for o in orbits]),
        orbit_letter=[o["letter"] for o in orbits],
        atom_orbit=atom_orbit,
        atom_sign=atom_sign,
        atom_role=role_of,
        xy=np.asarray(rec["xy"], float),
        n_ops=len(rots),
    )


# Origins tried by encode_joined(). Moving the corner of the cell can change the site letters of the same pattern.
SHIFTS = [(0, 0), (0.5, 0), (0, 0.5), (0.5, 0.5), (1 / 3, 2 / 3), (2 / 3, 1 / 3), (0.25, 0.25), (0.13, 0.37)]


def up_or_down(e, tol=1.0):
    """For every pair of atom groups: do their upper atoms sit on the same side (1), on opposite sides (-1), or is there no difference (0)?

    encode() keeps only the size of the heights. Two patterns in which one group is turned over then get the same name, although
    they are different crystals. The test uses sideways distances only, so it does not depend on how the crystal is described.
    """
    M = data.cell_matrix(e.a, e.b, e.gamma)
    out = []
    # Shortest sideways distance in Angstrom from the first atom of p to any atom of q, in this cell or a neighbour.
    side = lambda p, q: min(
        np.linalg.norm(((e.xy[i] - e.xy[j] + 0.5) % 1.0 - 0.5 + s) @ M) for i in p[:1] for j in q for s in NEAR
    )
    for p in range(len(e.heights)):
        for q in range(p + 1, len(e.heights)):
            if e.key[1] and not e.pinned[p] and not e.pinned[q]:
                # a: the upper atoms of group p. up, down: the upper and lower atoms of group q. If the upper atom of
                # p is closer (sideways) to the upper atoms of q than to the lower ones, they are on the same side.
                a = np.where((e.atom_orbit == p) & (e.atom_sign > 0))[0]
                up, down = (np.where((e.atom_orbit == q) & (e.atom_sign * s > 0))[0] for s in (1, -1))
                d = side(a, up) - side(a, down) if len(a) and len(up) and len(down) else 0.0
                out.append(0 if abs(d) < tol else (1 if d < 0 else -1))
            else:
                out.append(0)
    return tuple(out)


# The cell and its 8 neighbours, as shifts in cell fractions.
NEAR = np.array([(i, j) for i in (-1, 0, 1) for j in (-1, 0, 1)])


def encode_joined(rec, symprec=SYMPREC):
    """Like encode(), but a pattern gets the same name however the crystal is described.

    The site letters in the name depend on where the corner of the cell is and how the axes are turned, so encode() can
    give one pattern several names (up to 6). Here the crystal is described in all these ways, and the name that comes
    first is kept. Only the name, the orbits and their heights change, the cell and the sideways positions stay. The axes
    are swapped only if both have the same length, because b/a of the prototype is used to find the cell in the image.
    """
    xy, z = np.asarray(rec["xy"], float), np.asarray(rec["z"], float)
    best = None
    first = encode(rec, symprec)
    for sx, sy in SHIFTS:
        for swap in (False, True) if abs(rec["a"] - rec["b"]) < 0.03 else (False,):
            for turn in (1, -1):
                for up in (1, -1):
                    q = (turn * xy + [sx, sy]) % 1.0
                    e = encode({**rec, "xy": q[:, ::-1] if swap else q, "z": up * z}, symprec)
                    if e.key[:2] != first.key[:2]:  # a borderline symmetry was judged differently: ignore this one
                        continue
                    rank = (e.key[2], tuple(np.round(e.heights, 2)))
                    if best is None or rank < best[0]:
                        best = (rank, e)
    e = best[1]
    e.a, e.b, e.gamma, e.xy = first.a, first.b, first.gamma, first.xy
    e.key = (*e.key, up_or_down(e))
    return e


def role_counts(key):
    """Atoms per role for a type, reduced to the smallest whole numbers."""
    n = defaultdict(int)
    for role, _, mult in key[2]:
        n[role] += mult
    counts = [n[r] for r in sorted(n)]
    g = reduce(gcd, counts)
    return tuple(c // g for c in counts)


def formula_counts(formula):
    """Formula counts in role order (most electropositive first)."""
    return tuple(formula[e] for e in role_order(formula))


def shape_class(a, b, gamma):
    """Name of the cell shape: "hex", "square", "rect", "rhombic" or "oblique".
    The angles are compared exactly, which works because the dataset stores whole degrees (see data.clean_cell)."""
    eq = abs(a - b) < 0.03
    if eq and gamma in (120.0, 60.0):
        return "hex"
    if gamma == 90.0:
        return "square" if eq else "rect"
    return "rhombic" if eq else "oblique"


class Vocabulary:
    """Arrangement types seen in the training structures, most common first."""

    def __init__(self, reduced_list, encode=encode):
        """reduced_list: the Reduced form of the training crystals, all made by the function `encode`.
        Groups them by name and keeps one prototype per name."""
        self.encode = encode  # the function that made the names: encode or encode_joined
        groups = defaultdict(list)
        for r in reduced_list:
            groups[r.key].append(r)
        self.keys = sorted(groups, key=lambda k: -len(groups[k]))
        self.index = {k: i for i, k in enumerate(self.keys)}
        self.count = [len(groups[k]) for k in self.keys]  # training crystals per type
        self.proto = []
        for k in self.keys:
            members = groups[k]
            # The prototype is the member closest to the median of (b/a, gamma / 30 degrees, heights),
            # with the distance summed over these numbers.
            feats = np.array([[m.b / m.a, m.gamma / 30.0, *m.heights] for m in members])
            self.proto.append(members[int(np.abs(feats - np.median(feats, 0)).sum(1).argmin())])
        self.counts = [role_counts(k) for k in self.keys]  # atom ratio per type, compared with the formula
        self.n_orbits = [len(k[2]) for k in self.keys]
        self.shapes = [Counter(shape_class(m.a, m.b, m.gamma) for m in groups[k]) for k in self.keys]

    def __len__(self):
        """Number of types."""
        return len(self.keys)

    def compatible(self, formula):
        """Types whose atom ratios fit the formula."""
        f = formula_counts(formula)
        return [i for i, c in enumerate(self.counts) if c == f]

    def decode(self, type_id, a, b, gamma, heights, formula):
        """Full crystal record (see data.py) from a type and one height per orbit. The sideways positions and the
        up and down signs come from the prototype, the elements from the formula by role, the cell from a, b, gamma.
        The layer is centred at z = 0 and c is its thickness plus data.VACUUM."""
        p = self.proto[type_id]
        elements_by_role = role_order(formula)
        z = p.atom_sign * np.asarray(heights, float)[p.atom_orbit]
        z = z - 0.5 * (z.max() + z.min())
        c = (z.max() - z.min()) + data.VACUUM
        return dict(
            a=float(a),
            b=float(b),
            gamma=float(gamma),
            c=float(c),
            elements=[elements_by_role[r] for r in p.atom_role],
            frac=np.c_[p.xy, 0.5 + z / c],
            xy=p.xy.copy(),
            z=z,
        )
