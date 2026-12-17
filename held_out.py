"""The whole method on the group check: 593 crystals that the network has not seen. The rules of the method were fixed
before this group was run, but the last two steps were kept because of their gain here (see the README).

    python held_out.py check0                 the method as it is (the row of the 593 held-out crystals in the README)
    python held_out.py check0 --no-second     without the second MACE start (transfer.py)

The network must have been trained without the group check. networks/check0.pt is one, made by
    python -m stemsym.train --out check0 --held-out check
Each run prints the score after choose() and the score after the builder (build.py), both also for rare patterns, and
what the builder replaced. With MACE one run took 49 minutes on a laptop with a GPU. The result is kept in
output/held_out_NAME.pkl."""

import argparse, collections, pickle
import numpy as np
import torch
from stemsym import groups, guess

groups.HELD_OUT = ("check",)  # before anything learns from the training crystals (box.py, transfer.py, build.py)
from stemsym import prepare
from stemsym.propose import propose
from stemsym.heights import improve_heights
from stemsym.build import improve
from stemsym.choose import choose
from stemsym.evaluate import measure, report, true_crystals

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("network")
    ap.add_argument("--no-second", action="store_true")
    a = ap.parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    D = prepare.joined_names(prepare.build("train"))
    R, red = D["records"], D["reduced"]
    T = true_crystals()
    # for every crystal: how many training crystals (outside check) have the same pattern name
    n = collections.Counter(red[i].key for i in groups.training_crystals(R))
    seen = {r["id"]: n.get(q.key, 0) for r, q in zip(R, red)}

    def show(name, crystals):
        """Prints the score of crystals against the true ones, and how many are below 0.1 A among the crystals whose
        pattern was never seen in training, seen 1 to 5 times, and seen more often. Returns the distance per crystal."""
        m, e = measure(crystals, T)
        report(name, m)
        # a crystal the matcher cannot match counts as 9 A, a miss
        e = np.nan_to_num(e, nan=9)
        s = np.array([seen[c["id"]] for c in crystals])
        print(
            "      below 0.1 A: "
            + ", ".join(
                f"{t} {np.sum(e[w] < .1)}/{w.sum()}"
                for t, w in (("never seen", s == 0), ("seen 1-5", (s > 0) & (s <= 5)), ("seen more", s > 5))
            ),
            flush=True,
        )
        return e

    # the same steps as run.py: three guesses, MACE, the first stable guess, then the rebuilding of doubtful answers
    images = improve_heights(propose([a.network], "check", device=device), device=device, second=not a.no_second)
    first = choose(images)
    before = show(f"{a.network}, after choose", first)
    final = improve(images, first)
    after = show(f"{a.network}, after the builder", final)
    print(
        f"      builder: gained {np.sum((after < .1) & (before >= .1))}, lost {np.sum((after >= .1) & (before < .1))}"
    )
    for c, x, y in zip(final, before, after):
        if c.get("built"):
            print(
                f"      replaced {''.join(f'{k}{v}' for k, v in T[c['id']]['formula'].items()):14s} {x:.3f} -> {y:.3f}",
                flush=True,
            )
    guess.OUTPUT.mkdir(exist_ok=True)
    pickle.dump(
        dict(images=images, first=first, final=final, errors=(before, after)),
        open(guess.OUTPUT / f"held_out_{a.network}.pkl", "wb"),
    )
