"""Stand-alone, runs in the Python that has MACE:   python search.py in.json out.json
It imports nothing from the project. build.py starts it with the Python named by STEMSYM_MLIP_PYTHON.
For every image: a short relaxation of all candidates (12 steps), then a longer one (60 more steps) of the 7 lowest
that differ in energy. Cell fixed, symmetry kept.
in.json:  {id: {model, crystals: [{a, b, gamma, c, elements, frac}]}}
out.json: {id: [{n, energy, frac}]}, where n is the number of the crystal in in.json and energy is in eV per atom."""

import json, sys, time
import numpy as np
import torch
from ase import Atoms
from ase.constraints import FixSymmetry
from ase.optimize import LBFGS
from mace.calculators import mace_mp

torch.set_num_threads(4)
J = json.load(open(sys.argv[1]))
out, calc, t0 = {}, {}, time.time()
for count, (name, q) in enumerate(J.items()):
    # One MACE calculator per model, made the first time it is needed (single precision, on the CPU).
    if q["model"] not in calc:
        calc[q["model"]] = mace_mp(model=q["model"], device="cpu", default_dtype="float32")
    first, done = [], []
    for n, s in enumerate(q["crystals"]):
        try:
            g = np.radians(s["gamma"])
            at = Atoms(
                s["elements"],
                scaled_positions=s["frac"],
                cell=[[s["a"], 0, 0], [s["b"] * np.cos(g), s["b"] * np.sin(g), 0], [0, 0, s["c"]]],
                pbc=True,
            )
            at.calc = calc[q["model"]]
            at.set_constraint(FixSymmetry(at, symprec=0.05, adjust_positions=True, adjust_cell=False, verbose=False))
            # Short first round: 12 steps of at most 0.15 A, stopping early if all forces are below 0.05 eV/A.
            LBFGS(at, logfile=None, maxstep=0.15).run(fmax=0.05, steps=12)
            e = float(at.get_potential_energy()) / len(at)
            if np.isfinite(e):
                first.append((e, n, at))
        except Exception:  # a crystal MACE cannot handle is left out
            pass
    # Second round, lowest energy first: up to 60 more steps for at most 7 crystals. A crystal within 2e-4 eV per
    # atom of one already taken counts as the same one and is skipped.
    used = []
    for e, n, at in sorted(first, key=lambda x: x[:2]):
        if len(done) >= 7:
            break
        if any(abs(e - y) < 2e-4 for y in used):  # the same crystal again
            continue
        used.append(e)
        try:
            LBFGS(at, logfile=None, maxstep=0.1).run(fmax=0.03, steps=60)
            done.append(
                dict(
                    n=n,
                    energy=float(at.get_potential_energy()) / len(at),
                    frac=at.get_scaled_positions(wrap=False).tolist(),
                )
            )
        except Exception:  # a crystal that fails in the second round is left out
            pass
    out[name] = [x for x in done if np.isfinite(x["energy"]) and np.isfinite(x["frac"]).all()]
    print(f"MACE {count + 1}/{len(J)} {time.time() - t0:.0f}s", flush=True)
json.dump(out, open(sys.argv[2], "w"))
