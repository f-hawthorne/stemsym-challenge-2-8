"""Picks one crystal per image: the first stable guess. If none is stable, the first guess as it was before MACE."""

import numpy as np
from stemsym import data
from stemsym.guess import is_stable


def bond_ratio(rec):
    """The smallest ratio, over all pairs of atoms and copies in nearby cells, of their distance to the sum of their
    covalent radii. About 1 is a normal bond."""
    from ase.data import atomic_numbers, covalent_radii

    M = data.cell_matrix(rec["a"], rec["b"], rec["gamma"])
    p = np.c_[np.asarray(rec["xy"]) @ M, rec["z"]]
    r = np.array([covalent_radii[atomic_numbers[e]] for e in rec["elements"]])
    # The 25 cell shifts (i, j) from -2 to 2, in Angstrom. d[a, b, s]: distance from atom a to the copy of atom b
    # shifted by s.
    s = np.array([np.r_[np.array([i, j]) @ M, 0.0] for i in range(-2, 3) for j in range(-2, 3)])
    d = np.linalg.norm(p[:, None, None] - p[None, :, None] - s[None, None], axis=-1)
    # Shift number 12 of the 25 is (0, 0).
    d[np.arange(len(p)), np.arange(len(p)), 12] = np.inf  # an atom with itself
    return float((d / (r[:, None] + r[None])[..., None]).min())


def choose(images, min_bond=0.0):
    """Returns one entry per image: id, rec (the crystal), picked (which guess), stable.
    min_bond: guesses with a smaller bond_ratio are skipped if a better one exists. 0 switches this off."""
    out = []
    for im in images:
        G = im["guesses"]
        # Guesses that pass the bond test, or all of them if the test is off or none passes.
        ok = [
            n
            for n, g in enumerate(G)
            if min_bond <= 0 or bond_ratio(g["rec"] if is_stable(g) else g["before"]) >= min_bond
        ] or list(range(len(G)))
        good = [n for n in ok if is_stable(G[n])]
        n = good[0] if good else ok[0]
        out.append(dict(id=im["id"], rec=G[n]["rec"] if good else G[n]["before"], picked=n, stable=bool(good)))
    return out
