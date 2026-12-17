"""Stand-alone: let a pretrained energy model (MACE) move the atoms to where the energy is lowest.

This file imports nothing from the project, so it can run in another Python environment:
    python relax.py in.json out.json --model medium-mpa-0 --mode z

in.json:  list of {a, b, gamma, c, elements, frac}
out.json: one dict per structure, in the same order. ok says whether MACE ran. If it did: frac, energy (eV, whole cell),
          energy_start, force_start, force_end (largest force component, eV/A), steps and converged.
modes:    z    only the heights move (the photo fixes cell and sideways positions)
          sym  all positions move, but the structure keeps its symmetry and the cell stays fixed
heights.py calls it with the Python named by STEMSYM_MLIP_PYTHON.
"""

import argparse, json, time
import numpy as np


def cell(a, b, gamma, c):
    """3 x 3 cell matrix with the vectors as rows, a along x and c along z (the same as data.cell_matrix)."""
    g = np.radians(gamma)
    return np.array([[a, 0, 0], [b * np.cos(g), b * np.sin(g), 0], [0, 0, c]])


def main():
    """Reads in.json, relaxes every structure with LBFGS until the largest force is below --fmax or --steps steps
    are done, and writes out.json."""
    ap = argparse.ArgumentParser()
    ap.add_argument("inp")
    ap.add_argument("out")
    ap.add_argument("--model", default="medium-mpa-0")
    ap.add_argument("--mode", default="z", choices=["z", "sym"])
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--fmax", type=float, default=0.03)
    ap.add_argument("--steps", type=int, default=150)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--head", default="")
    a = ap.parse_args()
    import torch

    torch.set_num_threads(a.threads)
    from ase import Atoms
    from ase.constraints import FixedLine, FixSymmetry
    from ase.optimize import LBFGS
    from mace.calculators import mace_mp

    # MACE runs in double precision (float64) here, and in single precision (float32) in search.py.
    kw = {"head": a.head} if a.head else {}
    calc = mace_mp(model=a.model, device=a.device, default_dtype="float64", **kw)
    structures = json.load(open(a.inp))
    out, t0 = [], time.time()
    for n, s in enumerate(structures):
        res = dict(ok=False)
        try:
            atoms = Atoms(
                s["elements"], scaled_positions=s["frac"], cell=cell(s["a"], s["b"], s["gamma"], s["c"]), pbc=True
            )
            atoms.calc = calc
            # z: every atom may move only along the z axis. sym: the symmetry found within 0.05 A is kept, the cell is
            # not changed.
            if a.mode == "z":
                atoms.set_constraint(FixedLine(indices=list(range(len(atoms))), direction=[0, 0, 1]))
            else:
                atoms.set_constraint(
                    FixSymmetry(atoms, symprec=0.05, adjust_positions=True, adjust_cell=False, verbose=False)
                )
            e0 = float(atoms.get_potential_energy())
            f0 = float(np.abs(atoms.get_forces()).max())
            opt = LBFGS(atoms, logfile=None, maxstep=0.1)  # no atom moves more than 0.1 A in one step
            done = opt.run(fmax=a.fmax, steps=a.steps)
            res = dict(
                ok=True,
                frac=atoms.get_scaled_positions(wrap=False).tolist(),
                energy=float(atoms.get_potential_energy()),
                energy_start=e0,
                force_start=f0,
                force_end=float(np.abs(atoms.get_forces()).max()),
                steps=int(opt.get_number_of_steps()),
                converged=bool(done),
            )
        except Exception as err:  # a structure the model cannot handle keeps its input positions
            res["error"] = f"{type(err).__name__}: {err}"[:200]
        out.append(res)
        if (n + 1) % 25 == 0:
            print(f"{n + 1}/{len(structures)} {time.time() - t0:.0f}s", flush=True)
    json.dump(out, open(a.out, "w"))
    print(f"done {len(out)} structures in {time.time() - t0:.0f}s, failed {sum(not r['ok'] for r in out)}", flush=True)


if __name__ == "__main__":
    main()
