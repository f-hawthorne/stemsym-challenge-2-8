"""Predicts the height c of the cell. c is the thickness of the layer plus empty space. The empty space is about 15 A,
but in a third of the crystals it differs by more than 0.5 A, and the score depends on it. A forest of decision trees
learns it from the training crystals, never from the held-out groups (groups.HELD_OUT). Cross-validation there: mean
error 0.14 A instead of 0.43 A.
"""

from functools import lru_cache
import numpy as np
from stemsym import prepare, symmetry as S
from stemsym.groups import training_crystals


def features(rec, key_number):
    """What the trees see: the elements, the cell, the thickness, the structure type and the heights.

    rec: a crystal (see guess.py). key_number: {pattern name of symmetry.encode(): number}, -1 for a name not in it.
    Returns a vector of 27 numbers."""
    from ase.data import atomic_numbers, covalent_radii

    q = S.encode(rec)
    # atomic number, covalent radius and electronegativity of up to 4 elements, in electronegativity order, padded
    # with zeros
    e = [(atomic_numbers[x], covalent_radii[atomic_numbers[x]], S._en(x)[0]) for x in S.role_order(rec["elements"])[:4]]
    e += [(0, 0, 0)] * (4 - len(e))
    # the first 6 orbit heights, padded with zeros
    h = np.abs(q.heights)[:6]
    area = rec["a"] * rec["b"] * np.sin(np.radians(rec["gamma"]))
    n = len(rec["elements"])
    return np.r_[
        np.ravel(e),
        rec["a"],
        rec["b"],
        rec["gamma"],
        np.ptp(rec["z"]),
        area,
        area / n,
        n,
        q.key[0],
        key_number.get(q.key, -1),
        h,
        np.zeros(6 - len(h)),
    ]


@lru_cache(None)
def model():
    """Trains the forest once (the result is kept in memory). Returns (forest, {pattern name: number}).

    The forest learns the empty space, c minus the thickness of the layer, from features() of the training crystals
    that are not in a held-out group."""
    from sklearn.ensemble import ExtraTreesRegressor

    D = prepare.build("train")
    R, fit = D["records"], training_crystals(D["records"])
    # every pattern name of the training crystals gets a fixed number, in sorted order
    number = {k: n for n, k in enumerate(sorted({D["reduced"][i].key for i in fit}, key=str))}
    X, y = np.array([features(R[i], number) for i in fit]), np.array([R[i]["c"] - np.ptp(R[i]["z"]) for i in fit])
    return ExtraTreesRegressor(600, max_features=0.5, n_jobs=4, random_state=0).fit(X, y), number


def set_box(recs):
    """Returns the crystals with the predicted c. The atoms do not move.

    The layer is centred at height 0, which puts it in the middle of the cell, and frac is computed again for the
    new c."""
    m, number = model()
    space = m.predict(np.array([features(r, number) for r in recs]))
    out = []
    for r, s in zip(recs, space):
        z = np.asarray(r["z"])
        z = z - 0.5 * (z.max() + z.min())
        c = float(np.ptp(z) + s)
        out.append({**r, "z": z, "c": c, "frac": np.c_[np.asarray(r["xy"]) % 1.0, 0.5 + z / c]})
    return out
