"""Redraw check: draw the tile a structure would give, and compare it with the tile from the photo.

The photo's simulator (AtomVision) puts one blob per atom, with brightness Z**1.7 and a fixed
blob shape. Here the same picture is drawn directly in the photo cell's coordinates, so no
rotation or position search is needed: the best shift is found exactly with one Fourier transform.
"""

import math
import numpy as np
import torch
from . import fold, symmetry as S
from .data import PIXEL, cell_matrix

WIDTH = 0.5  # Angstrom, AtomVision's default blob width


def blob(d):
    """AtomVision's blob profile (Gaussian plus half a Lorentzian, cut at 4 widths), 1 at the centre."""
    w = WIDTH
    # g: Gaussian of width w. l: Lorentzian of half width w / 2, at half weight. top: g + l at d = 0, so the peak is 1.
    g = torch.exp(-(d**2) / (2 * w * w)) / (w * math.sqrt(2 * math.pi))
    l = 0.5 * (w / 2) / math.pi / (d**2 + (w / 2) ** 2)
    top = 1 / (w * math.sqrt(2 * math.pi)) + 0.5 / (math.pi * (w / 2))
    return (g + l) * (d < 4 * w) / top


def brightness(elements, xy, a, b, gamma, same=PIXEL):
    """Brightness of each atom, Z**1.7. The simulator counts atoms of one element that fall on the same pixel
    only once (its numpy "array[rows, cols] += ..." keeps one of them), so every repeat gets 0 here."""
    d = np.asarray(xy, float)[:, None] - np.asarray(xy, float)[None]
    dist = np.linalg.norm((d - np.round(d)) @ cell_matrix(a, b, gamma), axis=-1)
    w = np.array([S.atomic_number(e) ** 1.7 for e in elements])
    for i in range(len(w)):
        if any(elements[i] == elements[j] and dist[i, j] < same for j in range(i)):
            w[i] = 0.0
    return w


def render(found, xy, weight, n=32):
    """found: (a', b', gamma') of the photo cell. xy [C, A, 2]: atom positions in photo-cell fractions.
    weight [C, A]: brightness per atom (0 = no atom). Returns [C, n, n]."""
    dev = xy.device
    G = torch.as_tensor(fold._gram(*found), dtype=torch.float32, device=dev)
    # reach: how many neighbouring cells a blob of 4 widths can extend into. off: those cell shifts.
    # grid: the n x n tile points, in photo-cell fractions.
    reach = int(math.ceil(4 * WIDTH / min(found[0], found[1] * abs(math.sin(math.radians(found[2])))))) + 1
    o = torch.arange(-reach, reach + 1, device=dev).float()
    off = torch.stack(torch.meshgrid(o, o, indexing="ij"), -1).reshape(-1, 2)
    g = torch.arange(n, device=dev).float() / n
    grid = torch.stack(torch.meshgrid(g, g, indexing="ij"), -1).reshape(-1, 2)
    C, A = xy.shape[:2]
    out = torch.zeros(C, n * n, device=dev)
    pos = xy % 1.0
    step = max(1, int(2e7 // (C * n * n * len(off))))  # several atoms at a time, within a memory budget
    for s in range(0, A, step):
        d = grid[None, None, :, None] - pos[:, s : s + step, None, None] - off[None, None, None]  # [C, a, P, O, 2]
        # Squared distance in Angstrom^2 from the fractions: d . G . d, with G the Gram matrix of the photo cell.
        d2 = torch.einsum("capoi,ij,capoj->capo", d, G, d)
        out += (weight[:, s : s + step, None] * blob(d2.clamp(min=0).sqrt()).sum(-1)).sum(1)
    return out.view(-1, n, n)


def best_match(tile, pictures):
    """Highest correlation between the tile and each picture over all shifts. tile [n, n], pictures [C, n, n]."""
    z = lambda x: (x - x.mean((-2, -1), keepdim=True)) / x.std((-2, -1), keepdim=True).clamp(min=1e-6)
    n = tile.shape[-1]
    # Both pictures are scaled to mean 0 and standard deviation 1. The Fourier transform gives their product summed
    # over the tile for every circular shift, and dividing by n * n turns it into a correlation (about 1 = perfect).
    cc = torch.fft.irfft2(torch.fft.rfft2(z(tile))[None] * torch.fft.rfft2(z(pictures)).conj(), s=(n, n))
    return cc.flatten(1).amax(1) / (n * n)


def cell_options(found, k, shape, slack=0.03):
    """Every way to write a cell k times the photo cell that has the wanted shape (b/a, gamma).
    Returns a list of (a, b, gamma, mismatch, M). Atoms at (x, y) of that cell sit at (x, y) @ M in the photo cell."""
    Gf = fold._gram(*found)
    Ms = fold._supercells()[k]
    G = Ms @ Gf @ Ms.transpose(0, 2, 1)
    a, b = np.sqrt(G[:, 0, 0]), np.sqrt(G[:, 1, 1])
    gamma = np.degrees(np.arccos(np.clip(G[:, 0, 1] / (a * b), -1, 1)))
    # Mismatch as in fold.build_cell. Every cell within `slack` of the best one is kept.
    miss = np.abs(np.log(b / a) - np.log(shape[0])) + np.abs(gamma - shape[1]) / 30.0
    keep = np.where(miss < miss.min() + slack)[0]
    return [(float(a[i]), float(b[i]), float(gamma[i]), float(miss[i]), Ms[i]) for i in keep]


@torch.no_grad()
def judge(tile, found, proto, formula, ks=(1, 2, 3, 4), max_miss=0.25, n=32, device="cuda"):
    """Score a prototype against the photo's tile, for each size factor k.

    Returns {k: (match, a, b, gamma, mismatch, M, mirrored)}: the best redraw match over the ways of
    placing the type's cell on the photo cell, including the mirror image, the cell that goes with
    it, and how the atoms were placed (see place)."""
    roles = S.role_order(formula)
    w = torch.tensor(
        brightness([roles[r] for r in proto.atom_role], proto.xy, proto.a, proto.b, proto.gamma),
        dtype=torch.float32,
        device=device,
    )
    t = torch.as_tensor(tile, dtype=torch.float32, device=device)
    if t.shape[-1] != n:
        t = torch.nn.functional.avg_pool2d(t[None, None], t.shape[-1] // n)[0, 0]
    out = {}
    for k in ks:
        cands = []
        for mirrored in (False, True):
            # Mirror image: x and y of the prototype are swapped, so the cell is looked for with a/b instead of b/a,
            # and its two sides are swapped back for the crystal.
            xy = proto.xy[:, ::-1] if mirrored else proto.xy
            shape = (proto.a / proto.b, proto.gamma) if mirrored else (proto.b / proto.a, proto.gamma)
            for a, b, g, miss, M in cell_options(found, k, shape):
                if miss < max_miss:
                    cands.append((xy @ M, (b, a, g) if mirrored else (a, b, g), miss, M, mirrored))
        if not cands:
            continue
        # All placements of this k are drawn and compared at once. The best one is kept.
        xyf = torch.as_tensor(np.stack([c[0] for c in cands]), dtype=torch.float32, device=device)
        m = best_match(t, render(found, xyf, w[None].expand(len(cands), -1), n))
        i = int(m.argmax())
        out[k] = (float(m[i]), *cands[i][1], cands[i][2], cands[i][3], cands[i][4])
    return out


def place(xy, M, mirrored):
    """Atom positions of a structure, written in photo-cell fractions. Works on numpy arrays and tensors."""
    return (xy.flip(-1) if hasattr(xy, "flip") else xy[..., ::-1]) @ M if mirrored else xy @ M
