"""Fine-tune the sideways positions against the photo, without breaking the symmetry.

Most atoms sit on spots that symmetry fixes exactly. The rest have a few free sideways numbers,
which the network copies from a typical example of the type. Here those numbers are adjusted until
the redrawn tile fits the photo's tile best. Light atoms barely show in the photo, so a penalty
keeps every atom close to where it started unless the photo clearly says otherwise.
"""

import numpy as np
import spglib
import torch
from stemsym import data, render, symmetry as S


def free_modes(rec, symprec=0.05):
    """Basis [2n, m] of sideways displacements (cell fractions) that keep the symmetry. Rigid shifts are left out."""
    n = len(rec["elements"])
    frac = np.asarray(rec["frac"], float)
    numbers = np.array([S.atomic_number(e) for e in rec["elements"]])
    sym = spglib.get_symmetry(
        (data.cell_matrix(rec["a"], rec["b"], rec["gamma"], rec["c"]), frac, numbers), symprec=symprec
    )
    if sym is None:
        return np.zeros((2 * n, 0))
    # P / count: the average over the symmetry operations of how each one moves sideways displacements of the atoms.
    # Averaging over a symmetry group gives a projector onto the displacements that every operation leaves as they are.
    P = np.zeros((2 * n, 2 * n))
    count = 0
    M3 = data.cell_matrix(rec["a"], rec["b"], rec["gamma"], rec["c"])
    for W, w in zip(sym["rotations"], sym["translations"]):
        # j[i]: the atom that atom i lands on. The 100 A added for another element means it never counts as that atom.
        img = frac @ W.T + w
        d = img[:, None] - frac[None]
        d -= np.round(d)
        dist = np.linalg.norm(d @ M3, axis=2) + 100.0 * (numbers[:, None] != numbers[None])
        j = dist.argmin(1)
        # Skip an operation that misses an atom by more than 0.3 A or sends two atoms onto the same one.
        if dist.min(1).max() > 0.3 or len(set(j)) < n:
            continue
        for i in range(n):
            P[2 * j[i] : 2 * j[i] + 2, 2 * i : 2 * i + 2] += W[:2, :2]
        count += 1
    if count == 0:
        return np.zeros((2 * n, 0))
    # A projector has singular values 1 (kept) and 0 (dropped). 0.5 separates the two.
    U, sv, _ = np.linalg.svd(P / count)
    B = U[:, sv > 0.5]
    # Remove the two shifts of the whole crystal (all atoms along a, all along b). They do not change the match,
    # since render.best_match takes the best over all shifts.
    T = np.zeros((2 * n, 2))
    T[0::2, 0] = 1
    T[1::2, 1] = 1
    Q, _ = np.linalg.qr(T)
    B = B - Q @ (Q.T @ B)
    # Orthonormal basis of what is left.
    U, sv, _ = np.linalg.svd(B, full_matrices=False)
    return U[:, sv > 1e-6]


def refine(rec, tile, found, placed, steps=80, lr=0.004, stiffness=0.5, n=32, device="cpu"):
    """Returns (new record, match before, match after, number of free sideways numbers).
    tile: the averaged photo cell. found: (a, b, gamma) of the photo cell. placed: (M, mirrored) from render.judge().
    stiffness: penalty per A^2 of mean squared move. Only the sideways positions change."""
    if placed is None:
        return rec, float("nan"), float("nan"), 0
    B = free_modes(rec)
    M, mirrored = placed
    t = torch.as_tensor(tile, dtype=torch.float32, device=device)
    if t.shape[-1] != n:  # average neighbouring pixels down to n x n
        t = torch.nn.functional.avg_pool2d(t[None, None], t.shape[-1] // n)[0, 0]
    w = torch.tensor(
        render.brightness(rec["elements"], rec["xy"], rec["a"], rec["b"], rec["gamma"]),
        dtype=torch.float32,
        device=device,
    )[None]
    xy0 = torch.as_tensor(np.asarray(rec["xy"]), dtype=torch.float32, device=device)
    Mt = torch.as_tensor(np.asarray(M), dtype=torch.float32, device=device)
    # draw(xy): how well the tile drawn from these positions fits the photo tile, best over all shifts.
    draw = lambda xy: render.best_match(t, render.render(found, render.place(xy, Mt, mirrored)[None], w, n))[0]
    with torch.no_grad():
        before = float(draw(xy0))
    if B.shape[1] == 0:
        return rec, before, before, 0
    Bt = torch.as_tensor(B, dtype=torch.float32, device=device)
    G = torch.as_tensor(data.cell_matrix(rec["a"], rec["b"], rec["gamma"]), dtype=torch.float32, device=device)
    # theta: how far to move along each free mode. Adam raises the fit minus stiffness * mean squared move.
    theta = torch.zeros(B.shape[1], device=device, requires_grad=True)
    opt = torch.optim.Adam([theta], lr=lr)
    best, best_theta = before, theta.detach().clone()
    for _ in range(steps):
        d = (Bt @ theta).view(-1, 2)
        move2 = ((d @ G) ** 2).sum(1).mean()  # mean squared displacement, Angstrom^2
        m = draw(xy0 + d)
        loss = -m + stiffness * move2
        value = float(m.detach()) - stiffness * float(move2.detach())
        if value > best:  # remember the best point seen, before stepping on
            best, best_theta = value, theta.detach().clone()
        opt.zero_grad()
        loss.backward()
        opt.step()
    d = (Bt @ best_theta).view(-1, 2)
    with torch.no_grad():
        after = float(draw(xy0 + d))
    xy = (np.asarray(rec["xy"]) + d.cpu().numpy()) % 1.0
    return {**rec, "xy": xy, "frac": np.c_[xy, np.asarray(rec["frac"])[:, 2]]}, before, after, B.shape[1]
