"""Who is in which test group. Decided by the id of the crystal, so it is the same on every computer."""

import hashlib
import numpy as np


def group_of(material_id):
    """The crystals of the training file are divided by their id, so it is the same on every computer.
    val:   300 crystals, used for all decisions while the method was developed. Too often looked at to be a fair test.
    fresh: 313 crystals, a second development group.
    check: 593 crystals, looked at once, with the finished method (held_out.py). Its network is trained with --held-out check.
    train: the rest, 1949 crystals."""
    # The md5 hash of the id, taken modulo 10: 0 is val, 1 is fresh, 2 and 3 are check, 4 to 9 are train.
    return {0: "val", 1: "fresh", 2: "check", 3: "check"}.get(
        int(hashlib.md5(material_id.encode()).hexdigest(), 16) % 10, "train"
    )


HELD_OUT = ("val", "fresh")  # the groups nothing may learn from. held_out.py sets this to ("check",)


def training_crystals(records, held_out=None):
    """Numbers of the crystals a network may learn from."""
    held_out = HELD_OUT if held_out is None else held_out
    return np.array([i for i, r in enumerate(records) if group_of(r["id"]) not in held_out])
