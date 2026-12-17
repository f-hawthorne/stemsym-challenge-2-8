"""Turn the prepared data into tensors for the network."""

import numpy as np
import torch
from . import symmetry as S
from .model import MAX_EL, MAX_ORB, axis_changes, lattice_symmetries


def cell_features(found, has_tile):
    """Five numbers per image from the cell seen in it: ln(a / 4 A), ln(b / 4 A), cos(gamma), ln(b / a), and 1 if a
    cell was found. found [N, 3]: a, b, gamma. All five are 0 where no cell was found. Returns [N, 5]."""
    a, b, g = found[:, 0], found[:, 1], found[:, 2]
    # the 1e-3 keeps the logarithm finite where no cell was found (a = b = 0)
    f = np.stack(
        [
            np.log(np.maximum(a, 1e-3) / 4.0),
            np.log(np.maximum(b, 1e-3) / 4.0),
            np.cos(np.radians(g)),
            np.log(np.maximum(b, 1e-3) / np.maximum(a, 1e-3)),
            has_tile.astype(float),
        ],
        1,
    )
    f[~has_tile] = 0.0
    return f


def tensors(D, vocab, device="cuda"):
    """D: output of prepare.build. Targets are filled where the true structure is known and its type is in the
    vocabulary.

    Returns a dict of tensors on device, one row per image. Inputs: tile, cell (cell_features), el and frac (elements in
    electronegativity order and their shares), compat (patterns that fit the formula), sym (axis changes that leave the
    cell looking the same). Targets: type (-1 if unknown), k (k - 1, -1 if unknown), heights and free (orbits whose
    height is not fixed by symmetry), true_cell."""
    n = len(D["records"])
    U = axis_changes()
    el = np.zeros((n, MAX_EL), int)
    frac = np.zeros((n, MAX_EL))
    compat = np.zeros((n, len(vocab)), bool)
    sym = np.zeros((n, len(U)), bool)
    type_id = -np.ones(n, int)
    heights = np.zeros((n, MAX_ORB))
    free = np.zeros((n, MAX_ORB), bool)
    true_cell = np.zeros((n, 3))
    for i, r in enumerate(D["records"]):
        roles = S.role_order(r["formula"])
        tot = sum(r["formula"].values())
        for j, e in enumerate(roles[:MAX_EL]):
            el[i, j] = S.atomic_number(e)
            frac[i, j] = r["formula"][e] / tot
        compat[i, vocab.compatible(r["formula"])] = True
        sym[i] = lattice_symmetries(D["found"][i], U) if D["has_tile"][i] else False
        # keeping the axes as they are is always allowed, also where no cell was found
        sym[i, (U == np.eye(2, dtype=int)).all((1, 2))] = True
        if "reduced" in D and D["reduced"][i] is not None:
            red = D["reduced"][i]
            true_cell[i] = (red.a, red.b, red.gamma)
            if red.key in vocab.index:
                type_id[i] = vocab.index[red.key]
                m = min(len(red.heights), MAX_ORB)
                heights[i, :m] = red.heights[:m]
                free[i, :m] = ~red.pinned[:m]
    # k = 1..4 is stored as the class number 0..3, and -1 where it is unknown (D["k"] is 0 there)
    k = np.where(D["k"] > 0, D["k"] - 1, -1) if "k" in D else -np.ones(n, int)
    t = lambda x, dt=torch.float32: torch.as_tensor(np.asarray(x), dtype=dt, device=device)
    return dict(
        tile=t(D["tiles"]),
        cell=t(cell_features(D["found"], D["has_tile"])),
        el=t(el, torch.long),
        frac=t(frac),
        compat=t(compat, torch.bool),
        sym=t(sym, torch.bool),
        type=t(type_id, torch.long),
        k=t(k, torch.long),
        heights=t(heights),
        free=t(free, torch.bool),
        true_cell=t(true_cell),
        has_tile=t(D["has_tile"], torch.bool),
    )


def take(X, idx):
    """The rows idx (indices, a slice or a mask) of every tensor in X, a dict from tensors()."""
    return {k: v[idx] for k, v in X.items()}
