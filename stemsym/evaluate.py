"""Scores crystals against the true ones, always in the same way (the matching rule of the leaderboard)."""

import numpy as np
from stemsym import data, score


def true_crystals(split="train"):
    """The true crystals of the dataset file `split` ("train" or "test"), as {id: record}."""
    return {r["id"]: r for r in data.load(split)[1]}


def measure(crystals, truth=None):
    """crystals: the output of choose(). Returns a dict of numbers and the error of every crystal (nan = not matched)."""
    truth = truth or true_crystals()
    true = [truth[c["id"]] for c in crystals]
    s = score.score([c["rec"] for c in crystals], true)
    err = np.array([np.nan if o[1] is None else o[1] for o in s["detail"]], float)
    # nan < 0.1 is False, so a crystal that is not matched counts as a miss in "below".
    return (
        dict(
            crystals=len(err),
            matched=s["matched"],
            median=float(np.nanmedian(err)),
            mean=s["rmse_A"],
            below=100 * float(np.mean(err < 0.1)),
            a_error=s["a_MAE"],
            leaderboard=s["rmse"],
        ),
        err,
    )


def report(name, m):
    """Prints the numbers from measure() on one line, headed by `name`."""
    print(
        f"{name:28s} matched {m['matched']:3d}/{m['crystals']}   median {m['median']:.3f} A   mean {m['mean']:.3f} A   below 0.1 A {m['below']:4.1f}%   a {m['a_error']:.3f} A   leaderboard {m['leaderboard']:.4f}",
        flush=True,
    )
