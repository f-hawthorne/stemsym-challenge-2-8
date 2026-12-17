"""Describes every pattern (structure type) by what it is made of, so that a rare pattern can learn from common ones.

Besides its number, each pattern gets two lists of numbers, measured on the typical crystal of the pattern:
  for each group of equal atoms   which element role it has, its height, how many neighbours it has, whether they sit above,
                                  below or beside it, and whether it is an octahedron (every neighbour has one exactly
                                  opposite) or a prism (every neighbour has one exactly below or above it)
  for the whole pattern           which symmetries it has (3-fold axis, mirror, inversion, ...), shape of the cell, thickness
Nothing here depends on the crystal in the image. The numbers describe the patterns the network chooses from, not its
input.
"""

from functools import lru_cache
import numpy as np
import spglib
import torch
from . import data
from .model import MAX_ORB

KINDS = [
    (1, -1),
    (1, 0),
    (1, 1),
    (1, 2),
    (-1, -3),
    (-1, 1),
    (-1, 0),
    (-1, -1),
    (-1, -2),
]  # (determinant, trace): axes 2, 3, 4, 6, inversion, mirror, -3, -4, -6
N_ATOM, N_WHOLE = 18, len(KINDS) + 7  # numbers per group of atoms and for the whole pattern, see describe()


@lru_cache(None)
def symmetries(number):
    """Which kinds of symmetry a space group has, and how many operations (without shifts)."""
    # spglib lists the 530 settings (Hall numbers) of the 230 space groups. The first setting of this group is used.
    for hall in range(1, 531):
        if spglib.get_spacegroup_type(hall).number == number:
            R = np.unique(spglib.get_symmetry_from_database(hall)["rotations"], axis=0)
            found = {(int(round(np.linalg.det(r))), int(np.trace(r))) for r in R}
            return np.array([float(k in found) for k in KINDS]), len(R)


def neighbours(M, xy, z, role, i):
    """Vectors from atom i to its nearest atoms of another element (any atom if there is only one element), and the
    role of each of these atoms. Nearest means within 1.2 times the shortest such distance, cells up to 2 away."""
    s = np.array([np.r_[np.array([u, v]) @ M, 0.0] for u in range(-2, 3) for v in range(-2, 3)])
    p = np.c_[xy @ M, z]
    v = (p[:, None] + s[None] - p[i]).reshape(-1, 3)
    other = np.repeat(role != role[i] if len(set(role)) > 1 else np.ones(len(role), bool), len(s))
    which = np.repeat(role, len(s))
    d = np.linalg.norm(v, axis=1)
    ok = other & (d > 0.5)
    near = ok & (d < 1.2 * d[ok].min())
    return v[near], which[near]


def describe(p):
    """p: the typical crystal of a pattern (symmetry.Reduced). Returns (numbers per group of atoms, numbers for the whole pattern)."""
    M = data.cell_matrix(p.a, p.b, p.gamma)
    z = p.atom_sign * p.heights[p.atom_orbit]
    thick = np.ptp(z)
    role = p.atom_role
    per = np.sqrt(abs(np.linalg.det(M)) / len(z))  # square root of the area per atom, a length scale in Angstrom
    A = np.zeros((MAX_ORB, N_ATOM))
    # has(V, w): share of the vectors in w that have a vector of V within 0.35 A.
    has = lambda V, w: np.mean([np.linalg.norm(V - q, axis=1).min() < 0.35 for q in w])
    for o in range(min(len(p.heights), MAX_ORB)):
        at = np.where(p.atom_orbit == o)[0]
        i = at[0]
        V, who = neighbours(M, p.xy, z, role, i)
        d = (p.xy - p.xy[i] + 0.5) % 1.0 - 0.5
        stacked = (np.linalg.norm(d @ M, axis=1) < 0.3).sum() - 1  # other atoms within 0.3 A sideways of atom i
        # The 18 numbers, in order: role (4, one of them 1), atoms in the group / 4, pinned, height relative to half
        # the thickness, height / 3 A, neighbours / 6, share of neighbours of each role (4), share above minus share
        # below, octahedron share (opposite neighbour), prism share (neighbour mirrored in z), mean neighbour
        # distance / per, stacked / 2.
        A[o] = np.r_[
            np.eye(4)[min(role[i], 3)],
            len(at) / 4,
            p.pinned[o],
            abs(z[i]) / max(thick / 2, 0.5),
            p.heights[o] / 3,
            len(V) / 6,
            [np.mean(who == r) for r in range(4)],
            np.mean(V[:, 2] > 0.3) - np.mean(V[:, 2] < -0.3),
            has(V, -V),
            has(V, V * [1, 1, -1]),
            np.linalg.norm(V, axis=1).mean() / per,
            stacked / 2,
        ]
    kinds, n = symmetries(p.key[0])
    g = np.radians(p.gamma)
    # Whole pattern: kinds of symmetry (9), log of the number of operations / 3, flips z, atoms / 12,
    # thickness / 5 A, log(b/a), cos(gamma), a equal to b.
    return (
        A,
        np.r_[
            kinds,
            np.log(n) / 3,
            float(p.key[1]),
            len(z) / 12,
            thick / 5,
            np.log(p.b / p.a),
            np.cos(g),
            float(abs(p.a - p.b) < 0.03),
        ],
    )


def tables(vocab):
    """The descriptions of all patterns, as tables for the network."""
    D = [describe(p) for p in vocab.proto]
    return dict(
        pattern_atoms=torch.tensor(np.stack([d[0] for d in D]), dtype=torch.float32),
        pattern_whole=torch.tensor(np.stack([d[1] for d in D]), dtype=torch.float32),
    )
