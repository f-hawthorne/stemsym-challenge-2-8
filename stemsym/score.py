"""Scoring with the leaderboard's own comparison (jarvis_leaderboard/rebuild.py)."""

import warnings
import numpy as np


def to_structure(rec):
    """Crystal record (see guess.py) -> pymatgen Structure."""
    from pymatgen.core import Lattice, Structure

    return Structure(
        Lattice.from_parameters(rec["a"], rec["b"], rec["c"], 90, 90, rec["gamma"]), rec["elements"], rec["frac"]
    )


def compare(pred, true):
    """Returns (relative rms or None, rms in Angstrom or None, |a_pred - a_true|)."""
    from pymatgen.analysis.structure_matcher import StructureMatcher

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        P, T = to_structure(pred), to_structure(true)
        d = StructureMatcher(stol=0.5, angle_tol=10, ltol=0.3).get_rms_dist(P, T)
    # d is None when the matcher finds no match. Otherwise d[0] is the rms distance divided by (volume per atom)^(1/3)
    # of the matched cells. Multiplied by this length of the true crystal it is about the distance in Angstrom.
    scale = (T.volume / len(T)) ** (1 / 3)
    return (None, None, abs(pred["a"] - true["a"])) if d is None else (d[0], d[0] * scale, abs(pred["a"] - true["a"]))


def score(preds, trues):
    """Compares predicted and true crystals pair by pair. Returns the number matched, the mean relative rms (rmse) and
    the mean rms in Angstrom over the matched ones, the mean error in a over all, and the result of every pair."""
    out = [compare(p, t) for p, t in zip(preds, trues, strict=True)]
    rel = [o[0] for o in out if o[0] is not None]
    return dict(
        matched=len(rel),
        n=len(out),
        rmse=float(np.mean(rel)) if rel else float("nan"),
        rmse_A=float(np.mean([o[1] for o in out if o[1] is not None])) if rel else float("nan"),
        a_MAE=float(np.mean([o[2] for o in out])),
        detail=out,
    )
