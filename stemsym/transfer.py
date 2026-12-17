"""Heights of a guess from the most similar training crystal of the same type.

The sum of two covalent radii misses the real bond length by 0.18 A on average, too much to set a height.
But two crystals of the same type differ mostly in the size of their atoms. So the bonds of the most similar
training crystal (the template) are taken, each bond is changed by the difference between the radii of the new
and the old elements, and one height per orbit is solved so that the bonds get these lengths in the cell seen
in the image (distance least squares, Meier and Villiger 1969). The radii are fitted to the bonds of the
training crystals, and only differences between them are used.

    lib = library()         the training crystals, read once
    heights(rec, lib)       one height per orbit of rec, from its template
    start(rec, lib)         rec with these heights, where they differ enough from the ones rec has

Measured on the first guess of the 300 validation crystals: the worst
orbit is within 0.1 A of the truth in 74% of the crystals, against 79% for the network, and the two are wrong
in different crystals. Where they agree within 0.1 A the network is wrong in 8%, where they do not in 42%.
That is why start() gives MACE a second start only where they disagree.

Only heights change here. No atom moves sideways, and a, b and gamma stay as they are.
"""

from collections import defaultdict
from functools import lru_cache

import numpy as np
from scipy.optimize import least_squares

from stemsym import data, groups, symmetry as S
from stemsym import geometry as HG

# Single-bond covalent radii in pm (Pyykko and Atsumi, Chem. Eur. J. 15, 186, 2009). They only decide which atoms are bonded.
_PM = (
    "H 32 Li 133 Be 102 B 85 C 75 N 71 O 63 F 64 Na 155 Mg 139 Al 126 Si 116 P 111 S 103 Cl 99 K 196 Ca 171 "
    "Sc 148 Ti 136 V 134 Cr 122 Mn 119 Fe 116 Co 111 Ni 110 Cu 112 Zn 118 Ga 124 Ge 121 As 121 Se 116 Br 114 "
    "Rb 210 Sr 185 Y 163 Zr 154 Nb 147 Mo 138 Tc 128 Ru 125 Rh 125 Pd 120 Ag 128 Cd 136 In 142 Sn 140 Sb 140 "
    "Te 136 I 133 Cs 232 Ba 196 La 180 Ce 163 Pr 176 Nd 174 Pm 173 Sm 172 Eu 168 Gd 169 Tb 168 Dy 167 Ho 166 "
    "Er 165 Tm 164 Yb 170 Lu 162 Hf 152 Ta 146 W 137 Re 131 Os 129 Ir 122 Pt 123 Au 124 Hg 133 Tl 144 Pb 144 "
    "Bi 151"
).split()
SINGLE_BOND = {e: int(r) / 100 for e, r in zip(_PM[0::2], _PM[1::2])}
BONDED, BONDED_SAME = 1.30, 1.15  # atoms are bonded up to this multiple of the radius sum (different / same element)
STAY = 0.05  # weak pull to the heights of the template: settles orbits that no bond holds
GAP = 0.1  # Angstrom: heights further than this from the ones a guess has are a second start
SAME_SETTING = 15.0  # degrees: a template must have its cell angle this close to the one of the guess


def bonds(elements, xy, z, a, b, gamma):
    """Pairs of bonded atoms, copies of the cell included. Returns i, j, shift [n, 2] and length [n]:
    atom i is bonded to the copy of atom j that lies `shift` cells away."""
    unknown = sorted(set(elements) - set(SINGLE_BOND))
    if unknown:
        raise ValueError(f"no single-bond radius for {unknown}")
    elements = np.asarray(elements)
    xy, z = np.asarray(xy, float), np.asarray(z, float)
    r = np.array([SINGLE_BOND[e] for e in elements])
    reach = int(np.ceil(2 * BONDED * r.max() / HG._shortest_vector(a, b, gamma))) + 1
    shifts = HG._shift_array(reach)
    # flat[i, j, s]: sideways vector in Angstrom from atom i to the copy of atom j shifted by shifts[s].
    # d[i, j, s]: the 3D distance between them.
    flat = (xy[None, :, None] + shifts - xy[:, None, None]) @ HG.cell_matrix(a, b, gamma)
    d = np.sqrt((flat**2).sum(-1) + ((z[None, :] - z[:, None]) ** 2)[..., None])
    limit = np.where(elements[:, None] == elements[None, :], BONDED_SAME, BONDED) * (r[:, None] + r[None, :])
    i, j, s = np.nonzero((d > 1e-6) & (d <= limit[..., None]))
    # Keep each bond once: i < j, or for a bond of an atom with its own copy, only the direction whose shift is
    # positive (first number above 0, or 0 and the second above 0).
    ahead = (shifts[s, 0] > 0) | ((shifts[s, 0] == 0) & (shifts[s, 1] > 0))
    once = (i < j) | ((i == j) & ahead)  # every bond is found from both of its ends
    return i[once], j[once], shifts[s[once]].astype(float), d[i, j, s][once]


def fit_radii(elements, pairs):
    """One radius per element, so that two radii add up to the length of a bond between them (least squares).
    elements: one list per crystal. pairs: what bonds() returns, per crystal. Elements without a bond are left out."""
    names = sorted({e for els in elements for e in els})
    column = {e: n for n, e in enumerate(names)}
    rows, lengths = [], []
    for els, (i, j, _, length) in zip(elements, pairs):
        # One row per bond, with a 1 in the column of each of its two elements (2 if both are the same).
        A = np.zeros((len(length), len(names)))
        for end in (i, j):
            np.add.at(A, (np.arange(len(length)), [column[els[k]] for k in end]), 1.0)
        rows.append(A)
        lengths.append(length)
    A = np.concatenate(rows)
    radii = np.linalg.lstsq(A, np.concatenate(lengths), rcond=None)[0]
    return {e: float(r) for e, r, used in zip(names, radii, A.any(0)) if used}


@lru_cache(None)
def _place(element):
    """(group, row) of an element in the periodic table."""
    from pymatgen.core import Element

    e = Element(element)
    return e.group, e.row


def unlike(rec, other):
    """How different two crystals of the same type are: first the places of their elements in the periodic
    table, then the shape and the size of their cells."""
    # Elements are paired by role. A step of one group counts 1, a step of one row 0.5. Then the difference in the
    # ratio of the long to the short side (log scale, weight 2) and in the length of the short side (log scale).
    pairs = zip(S.role_order(rec["elements"]), S.role_order(other["elements"]))
    chemistry = sum(
        abs(g - g2) + 0.5 * abs(r - r2) for (g, r), (g2, r2) in ((_place(e), _place(e2)) for e, e2 in pairs)
    )
    (short, long), (short2, long2) = sorted((rec["a"], rec["b"])), sorted((other["a"], other["b"]))
    return chemistry + 2.0 * abs(np.log(long / short) - np.log(long2 / short2)) + abs(np.log(short / short2))


class Library:
    """Training crystals by type, with their bonds and the radii fitted to these bonds."""

    def __init__(self, records):
        """records: training crystals (see data.py). Encodes each one, groups them by type, finds their bonds and
        fits one radius per element to all these bonds."""
        self.records = list(records)
        self.reduced = [S.encode(r) for r in self.records]
        self.by_type = defaultdict(list)
        for n, t in enumerate(self.reduced):
            self.by_type[t.key].append(n)
        self.bonds = [
            bonds(r["elements"], t.xy, t.atom_sign * t.heights[t.atom_orbit], t.a, t.b, t.gamma)
            for r, t in zip(self.records, self.reduced)
        ]
        self.radii = fit_radii([r["elements"] for r in self.records], self.bonds)

    def nearest(self, rec, key):
        """Number of the crystal of this type that is most like rec, or None if there is none."""
        same = [n for n in self.by_type.get(key, ()) if abs(self.reduced[n].gamma - rec["gamma"]) < SAME_SETTING]
        return min(same, key=lambda n: unlike(rec, self.records[n])) if same else None


@lru_cache(None)
def library(held_out=None):
    """The training crystals, read once. Like the networks, it never sees the held-out groups (groups.HELD_OUT)."""
    records = data.load("train")[1]
    return Library([records[n] for n in groups.training_crystals(records, held_out)])


def heights(rec, lib, reduced=None):
    """One height per orbit of rec, from the bonds of its template. None if the library has no crystal of
    this type or does not know one of the elements. reduced: symmetry.encode(rec), if already at hand."""
    mine = S.encode(rec) if reduced is None else reduced
    n = lib.nearest(rec, mine.key)
    if n is None or not set(rec["elements"]) <= set(lib.radii):
        return None
    template, old = lib.reduced[n], lib.records[n]["elements"]
    i, j, shift, length = lib.bonds[n]
    free = ~template.pinned
    if not free.any() or not len(length):
        return template.heights.copy()
    roles = S.role_order(rec["elements"])
    # new: the elements of rec on the atoms of the template, by role. grown: how much larger each new atom is than
    # the old one. wanted: every bond of the template, made longer or shorter by the change of both its atoms.
    new = [roles[r] for r in template.atom_role]
    grown = np.array([lib.radii[e] - lib.radii[o] for e, o in zip(new, old)])
    wanted = length + grown[i] + grown[j]
    info = HG.OrbitInfo(
        atom_orbit=template.atom_orbit,
        atom_sign=template.atom_sign,
        pinned=template.pinned,
        xy=template.xy,
        elements=new,
        a=rec["a"],
        b=rec["b"],
        gamma=rec["gamma"],
    )
    # Sideways length of every template bond in the cell of rec. It stays fixed: the fit changes only the heights,
    # and through them the 3D bond lengths.
    flat = np.linalg.norm((info.xy[j] + shift - info.xy[i]) @ HG.cell_matrix(info.a, info.b, info.gamma), axis=1)

    def misfit(x):
        """x: the free orbit heights. Returns, for least squares, every bond length minus the wanted one, and a
        weak pull (STAY) of x towards the heights of the template."""
        h = template.heights.copy()
        h[free] = x
        z = HG.reconstruct(info, h)
        return np.r_[np.hypot(flat, z[j] - z[i]) - wanted, STAY * (x - template.heights[free])]

    h = template.heights.copy()
    # soft_l1 with f_scale 0.1 A: bonds that miss by much more than 0.1 A count less, so a few bad ones do not rule.
    h[free] = least_squares(misfit, h[free], method="trf", loss="soft_l1", f_scale=0.1, max_nfev=100).x
    return h


def same_type(rec, other):
    """Do two crystals have the same symmetry and orbits? Atoms that move without a symmetry rule can lose them."""
    return S.encode(rec).key == S.encode(other).key


def start(rec, lib, gap=GAP):
    """rec with the heights of its template, as a second start for MACE. None if these are within `gap` of the
    heights rec has, if there is no template, or if the result has another type or overlapping atoms."""
    mine = S.encode(rec)
    h = heights(rec, lib, mine)
    if h is None or np.abs(h - mine.heights)[~mine.pinned].max(initial=0.0) <= gap:
        return None
    info = HG.OrbitInfo.from_record(rec, reduced=mine)
    new = HG.to_record(rec, h, info)
    if S.encode(new).key != mine.key or HG.diagnose(new, info)["verdict"] in ("repairable", "impossible"):
        return None
    return new
