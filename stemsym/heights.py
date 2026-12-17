"""Moves the atoms of each guess to better places. improve_heights() and finish() at the bottom do five things:
  a) inplane.py slides atoms sideways until the simulated image fits the real one,
  b) MACE moves all atoms to the lowest energy (relax.py, runs in its own Python),
  c) transfer.py gives MACE a second start where a similar training crystal says other heights (atoms move only up and down),
  d) box.py predicts the height c of the cell,
  e) inplane.py fits the image once more, because MACE can push atoms sideways, away from where the image shows them.
"""

import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path
import numpy as np
from stemsym import data, guess
from stemsym.guess import is_stable
from . import box, inplane, transfer

MLIP_PYTHON = os.environ.get("STEMSYM_MLIP_PYTHON", sys.executable)  # the Python that has MACE (environment_mace.yml)


def mace(records, mode="z", model="medium-mpa-0", device="cpu", fmax=0.03, steps=150, head="", quiet=True):
    """Relaxes crystal records with MACE by running relax.py in the MACE Python (MLIP_PYTHON).
    Returns new records (same a, b and gamma, moved atoms, c set to the new thickness plus data.VACUUM, the input
    record where MACE failed) and the raw per-structure info that relax.py writes."""
    with tempfile.TemporaryDirectory() as d:
        inp, out = Path(d) / "in.json", Path(d) / "out.json"
        json.dump(
            [
                dict(
                    a=float(r["a"]),
                    b=float(r["b"]),
                    gamma=float(r["gamma"]),
                    c=float(r["c"]),
                    elements=list(r["elements"]),
                    frac=np.asarray(r["frac"], float).tolist(),
                )
                for r in records
            ],
            open(inp, "w"),
        )
        cmd = [
            MLIP_PYTHON,
            str(Path(__file__).with_name("relax.py")),
            str(inp),
            str(out),
            "--model",
            model,
            "--mode",
            mode,
            "--device",
            device,
            "--fmax",
            str(fmax),
            "--steps",
            str(steps),
        ] + (["--head", head] if head else [])
        p = subprocess.run(cmd, capture_output=True, text=True)
        if p.returncode != 0:
            raise RuntimeError(
                "MACE did not run. Set STEMSYM_MLIP_PYTHON to a Python that has mace-torch, or use --no-mace.\n"
                + p.stderr[-1500:]
            )
        if not quiet:
            print(p.stdout[-400:])
        info = json.load(open(out))
    new = []
    for r, i in zip(records, info):
        if not i["ok"]:
            new.append(dict(r))
            continue
        frac = np.array(i["frac"])
        zc = frac[:, 2] * r["c"]
        z = zc - 0.5 * (zc.max() + zc.min())
        c = float(np.ptp(z)) + data.VACUUM  # the box follows the new thickness, as in the dataset
        new.append({**r, "c": c, "frac": np.c_[frac[:, :2] % 1.0, 0.5 + z / c], "xy": frac[:, :2] % 1.0, "z": z})
    return new, info


def max_move(before, after):
    """Largest distance any atom moved between two versions of a structure (same cell), in Angstrom."""
    M = data.cell_matrix(before["a"], before["b"], before["gamma"])
    # Sideways change in cell fractions, taken the short way across the cell edge (between -0.5 and 0.5).
    d = (np.asarray(after["xy"]) - np.asarray(before["xy"]) + 0.5) % 1.0 - 0.5
    dz = np.asarray(after["z"]) - np.asarray(before["z"])
    return float(np.sqrt(((d @ M) ** 2).sum(1) + dz**2).max())


# The usual MACE learned from calculations that add a correction (Hubbard U) to these metals when O or F is present.
# The crystals of the challenge were calculated without it. Started from the true positions of training crystals of this
# kind, the usual MACE is off by 0.1 A or more in 55%, the MatPES version in 11%. For all other crystals the usual one is
# slightly better (measured on 300 training crystals).
U_METALS, U_PARTNERS = {"Co", "Cr", "Fe", "Mn", "Mo", "Ni", "V", "W"}, {"O", "F"}


def mace_version(rec):
    """Name of the MACE model for a crystal: mace-matpes-pbe-0 if it has one of U_METALS together with O or F,
    else medium-omat-0."""
    e = set(rec["elements"])
    return "mace-matpes-pbe-0" if e & U_METALS and e & U_PARTNERS else "medium-omat-0"


def run_mace(guesses, steps, mode="sym"):
    """Relaxes the crystal of every guess with its MACE model (mace_version), at most `steps` steps, in `mode` (see
    relax.py). Changes the guesses in place: sets before, relaxed, converged, moved and energy per atom (eV),
    and replaces rec where MACE ran."""
    new, info = [None] * len(guesses), [None] * len(guesses)
    # One call of MACE per model, each with all the guesses that need it.
    for version in ("medium-omat-0", "mace-matpes-pbe-0"):
        which = [n for n, g in enumerate(guesses) if mace_version(g["rec"]) == version]
        if which:
            for n, r, i in zip(which, *mace([guesses[n]["rec"] for n in which], mode=mode, model=version, steps=steps)):
                new[n], info[n] = r, i
    for g, r, i in zip(guesses, new, info):
        g["before"] = g["rec"]
        g.update(
            relaxed=bool(i["ok"]),
            converged=bool(i.get("converged", False)),
            moved=max_move(g["before"], r) if i["ok"] else float("nan"),
            energy=i["energy"] / len(r["elements"]) if i["ok"] else None,
        )
        if i["ok"]:
            g["rec"] = r


def second_start(guesses, steps, lib):
    """Relaxes a guess again from the heights of a similar training crystal, where these differ from the network's.
    Atoms move only up and down here, in the new start and in MACE. The new result replaces the old one if it is
    stable, still has the type it started with, and the old one is not stable or is higher in energy."""
    # Pairs of (guess, copy of the guess with the new heights), only where transfer.py proposes other heights.
    again = [(g, {**g, "rec": s}) for g in guesses if (s := transfer.start(g["before"], lib)) is not None]
    if again:
        run_mace([new for _, new in again], steps, mode="z")
    kept = [
        (g, new)
        for g, new in again
        if is_stable(new)
        and transfer.same_type(new["rec"], new["before"])
        and (not is_stable(g) or new["energy"] < g["energy"])
    ]
    for g, new in kept:
        g.update(new)
    failed = sum(not new["relaxed"] for _, new in again)
    print(
        f"second start: {len(again)} of {len(guesses)} guesses relaxed again, {failed} failed in MACE, {len(kept)} kept",
        flush=True,
    )


def fit_again(images, device="cuda"):
    """Slides the atoms back to where the image shows them, after MACE. The heights of MACE stay."""
    for im in images:
        for g in im["guesses"]:
            if is_stable(g) and g["placed"] is not None:
                # refine() returns (record, match before, match after, number of free sideways numbers).
                g["rec"] = inplane.refine(g["rec"], im["tile"], im["found"], g["placed"], stiffness=0.3, device=device)[
                    0
                ]
    return images


def improve_heights(images, use_mace=True, steps=200, device="cuda", again=True, second=True):
    """Takes the images of step 1 and returns them with better atom positions."""
    for im in images:
        for g in im["guesses"]:
            g["rec"] = inplane.refine(g["rec"], im["tile"], im["found"], g["placed"], stiffness=0.1, device=device)[0]
            g.update(before=g["rec"], relaxed=False, converged=False, moved=float("nan"), energy=None)
    if use_mace:
        first = [im["guesses"][0] for im in images]
        run_mace(first, steps)
        if second:
            second_start(first, steps, transfer.library())
    return finish(images, use_mace, steps, device, again)


def finish(images, use_mace=True, steps=200, device="cuda", again=True):
    """The steps after the first guesses have been through MACE."""
    if use_mace:
        # The other guesses only where the first one is not stable. Relaxing all of them takes over an hour on a laptop CPU.
        rest = [g for im in images if not is_stable(im["guesses"][0]) for g in im["guesses"][1:]]
        if rest:
            run_mace(rest, min(steps, 100))
    G = [g for im in images for g in im["guesses"]]  # last: the height of the cell (box.py)
    for name in ("rec", "before"):
        for g, r in zip(G, box.set_box([g[name] for g in G])):
            g[name] = r
    return guess.check(fit_again(images, device) if again else images)
