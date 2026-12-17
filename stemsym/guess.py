"""What the steps hand to each other.

After step 1 there is one entry per image:

    image = {"id":      material id,
             "formula": {"Ta": 1, "S": 2},
             "tile":    the clean cell, 64 x 64 numbers,
             "found":   (a, b, gamma) of the cell seen in the image,
             "guesses": [guess, guess, guess]}          best first

    guess = {"rec":   the crystal: a, b, gamma, c, elements, frac, xy, z     (Angstrom, degrees)
             "type":  number of the structure type,
             "prob":  probability from the network,
             "k":     how many image cells make one true cell,
             "match": how well the simulated image of this crystal fits the real one (1 = perfect),
             "score": the ranking of step 1 (larger = better),
             "placed": how the crystal lies in the image cell (needed by heights.py),
             # added by heights.py:
             "before":    the crystal before MACE,
             "relaxed":   was MACE run on this guess?
             "converged": did MACE come to rest?
             "moved":     largest distance an atom moved in MACE (Angstrom),
             "energy":    MACE energy per atom (eV), None if not run}

The true crystal is never in here. Only evaluate.py looks at it.
"""

import pickle
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUTPUT = ROOT / "output"  # everything a run writes
NETWORKS = ROOT / "networks"
NEEDED = {"rec", "type", "prob", "k", "match", "score", "placed"}
CRYSTAL = {"a", "b", "gamma", "c", "elements", "frac", "xy", "z"}


def check(images):
    """Stops with a clear message if a step returned something the next one cannot read."""
    for im in images:
        assert im["guesses"], f"{im['id']}: no guess left"
        for g in im["guesses"]:
            assert NEEDED <= set(g), f"{im['id']}: guess lacks {NEEDED - set(g)}"
            assert CRYSTAL <= set(g["rec"]), f"{im['id']}: crystal lacks {CRYSTAL - set(g['rec'])}"
            assert (
                len(g["rec"]["elements"]) == len(g["rec"]["frac"]) == len(g["rec"]["z"])
            ), f"{im['id']}: number of atoms does not agree"
    return images


def is_stable(g, limit=0.5):
    """A right crystal already sits close to an energy minimum: MACE comes to rest and no atom moves far."""
    return bool(g["relaxed"] and g["converged"] and g["moved"] < limit)


def save(images, name):
    """Writes the result of a step (any picklable object, usually the list of images) to output/NAME.pkl."""
    OUTPUT.mkdir(exist_ok=True)
    pickle.dump(images, open(OUTPUT / f"{name}.pkl", "wb"))
    print(f"saved output/{name}.pkl", flush=True)


def load(name):
    """Reads back what save() wrote to output/NAME.pkl."""
    return pickle.load(open(OUTPUT / f"{name}.pkl", "rb"))
