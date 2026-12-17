"""Find the repeating tile of a photo and average all its copies into one clean tile.

find_lattice(images) -> two lattice vectors per image, in pixels (row, col), reduced:
                        |v1| <= |v2|, angle between 90 and 120 degrees
fold(images, V, n)   -> tiles [B, 2, n, n]: mean over all copies, and spread between copies

The tile is drawn in cell coordinates (fractions of v1 and v2), so it has no rotation left and
its edges wrap around. Where the tile sits in the cell (the origin) is arbitrary.
"""

import numpy as np
import torch
import torch.nn.functional as F

PAD = 512
R_MIN, R_MAX = 36, 216  # search window for lattice vectors, pixels (1.8 to 10.8 Angstrom)


def autocorrelation(x, smooth=1.5):
    """How similar the photo is to a shifted copy of itself, for every shift.

    x: [B, H, W] float. Returns [B, PAD, PAD] with zero shift at the centre. Each value is the
    Pearson correlation over the region where the photo and its shifted copy overlap, so it never
    exceeds 1 and is not thrown off by brightness that drifts across the photo."""
    B, H, W = x.shape
    k = int(3 * smooth) if smooth > 0 else 0
    if k:
        # Gaussian smoothing of width `smooth` pixels, first along rows and then along columns, edges reflected.
        g = torch.exp(-torch.arange(-k, k + 1, device=x.device).float() ** 2 / (2 * smooth**2))
        g = g / g.sum()
        x = F.conv2d(F.pad(x[:, None], (k, k, 0, 0), mode="reflect"), g.view(1, 1, 1, -1))
        x = F.conv2d(F.pad(x, (0, 0, k, k), mode="reflect"), g.view(1, 1, -1, 1))[:, 0]
    x = x - x.mean((1, 2), keepdim=True)
    # Zero padding to PAD = 2 x 256 pixels, so that the Fourier transforms give the correlation without wrap-around.
    s = (PAD, PAD)
    # Transforms of the photo, of its square, and of a mask that is 1 where the photo exists.
    Fx, Fq = torch.fft.rfft2(x, s=s), torch.fft.rfft2(x * x, s=s)
    Fm = torch.fft.rfft2(torch.ones(1, H, W, device=x.device), s=s)
    corr = lambda Fu, Fv: torch.fft.irfft2(Fu.conj() * Fv, s=s)  # cross-correlation of u and v, for every shift
    # For every shift: N is the number of overlapping pixels, S1 and S2 are the sums of the photo and of its shifted
    # copy over the overlap. num and den are the covariance and the product of the two standard deviations, times N.
    N = corr(Fm, Fm).clamp(min=1.0)
    S1, S2 = corr(Fx, Fm), corr(Fm, Fx)
    num = corr(Fx, Fx) - S1 * S2 / N
    den = ((corr(Fq, Fm) - S1**2 / N).clamp(min=0) * (corr(Fm, Fq) - S2**2 / N).clamp(min=0)).sqrt()
    # Shifts whose overlap covers less than 8 % of the photo are too noisy and are set to 0.
    rho = torch.where(N > 0.08 * H * W, num / den.clamp(min=1e-6), torch.zeros_like(num))
    return torch.fft.fftshift(rho, dim=(1, 2))


def _reduce(v1, v2):
    """Gauss reduction of two lattice vectors, then the convention |v1| <= |v2| with an angle of 90 degrees or more."""
    # Take the nearest whole multiple of the shorter vector away from the longer one until nothing changes.
    for _ in range(50):
        if v1 @ v1 > v2 @ v2:
            v1, v2 = v2, v1
        m = round(float(v1 @ v2) / float(v1 @ v1))
        if m == 0:
            break
        v2 = v2 - m * v1
    if v1 @ v2 > 0:
        v2 = -v2
    # Turning both vectors around leaves the sign of this cross product as it was, so this step does not change
    # the handedness of the pair.
    if v1[0] * v2[1] - v1[1] * v2[0] < 0:
        v1, v2 = -v1, -v2
    return v1, v2


def _lattice_from_peaks(pts, val, tol):
    """pts: [n, 2] peak positions (relative to centre), val: their heights.
    Returns (V, top): the two reduced lattice vectors as a 2 x 2 array, or None if the strong peaks do not give two
    directions, and the height of the highest peak."""
    top = val.max()
    keep = val >= top - tol  # only peaks almost as high as the highest one
    q = pts[keep]
    if len(q) < 2:
        return None, top
    # The shortest strong peak is the first vector. The second is the shortest one that is not along it:
    # `cross` is the sine of the angle to v1, and 0.25 means more than about 14 degrees.
    q = q[np.argsort((q**2).sum(1))]
    v1 = q[0]
    cross = np.abs(q[:, 0] * v1[1] - q[:, 1] * v1[0]) / (np.linalg.norm(q, axis=1) * np.linalg.norm(v1))
    rest = q[cross > 0.25]
    if len(rest) == 0:
        return None, top
    v1, v2 = _reduce(v1, rest[0])
    V = np.stack([v1, v2])
    for _ in range(2):  # least squares over all strong peaks that sit on the lattice
        # hk: every peak in lattice units. A peak counts if it is within 0.12 of a lattice point other than the origin.
        hk = q @ np.linalg.inv(V)
        r = np.round(hk)
        on = (np.abs(hk - r).max(1) < 0.12) & (np.abs(r).sum(1) > 0)
        if on.sum() >= 3 and np.linalg.matrix_rank(r[on]) == 2:
            V = np.linalg.lstsq(r[on], q[on], rcond=None)[0]
    v1, v2 = _reduce(V[0], V[1])
    return np.stack([v1, v2]), top


@torch.no_grad()
def find_lattice(images, tol=0.03, device="cuda", batch=64):
    """images: uint8/float array [N, 256, 256]. Returns V [N, 2, 2] (pixels) and a peak height per image.
    Images without a clear repeat (pure noise) get NaN."""
    c = PAD // 2
    yy, xx = np.mgrid[-c:c, -c:c]
    rr = np.hypot(yy, xx)
    ring = torch.tensor((rr >= R_MIN) & (rr <= R_MAX), device=device)  # shifts of a plausible cell length
    out_V, out_q = [], []
    for s in range(0, len(images), batch):
        x = torch.as_tensor(images[s : s + batch], device=device).float()
        A = autocorrelation(x)
        # A peak is the largest value in its 9 x 9 neighbourhood, lies in the ring, and has a correlation above 0.2.
        peak = (F.max_pool2d(A[:, None], 9, 1, 4)[:, 0] == A) & ring & (A > 0.2)
        # sub-pixel positions from a parabola through the neighbours
        up, dn = torch.roll(A, 1, 1), torch.roll(A, -1, 1)
        lf, rt = torch.roll(A, 1, 2), torch.roll(A, -1, 2)
        dy = 0.5 * (up - dn) / (up - 2 * A + dn).clamp(max=-1e-6)
        dx = 0.5 * (lf - rt) / (lf - 2 * A + rt).clamp(max=-1e-6)
        for b in range(len(x)):
            idx = torch.nonzero(peak[b])
            if len(idx) < 2:
                out_V.append(np.full((2, 2), np.nan))
                out_q.append(0.0)
                continue
            i, j = idx[:, 0], idx[:, 1]
            # Peak positions relative to zero shift, with the sub-pixel correction kept within one pixel.
            pts = (
                torch.stack([i - c + dy[b, i, j].clamp(-1, 1), j - c + dx[b, i, j].clamp(-1, 1)], 1)
                .cpu()
                .numpy()
                .astype(float)
            )
            heights = A[b, i, j].cpu().numpy()
            for t in (tol, 2.5 * tol, 6 * tol):  # photos with uneven brightness need a looser cut
                V, top = _lattice_from_peaks(pts, heights, t)
                if V is not None:
                    break
            out_V.append(np.full((2, 2), np.nan) if V is None else V)
            out_q.append(float(top))
    return np.stack(out_V), np.array(out_q)


def cell_params(V, pixel):
    """Lattice vectors in pixels -> (a, b, gamma) with a <= b."""
    a, b = np.linalg.norm(V[..., 0, :], axis=-1), np.linalg.norm(V[..., 1, :], axis=-1)
    cosg = (V[..., 0, :] * V[..., 1, :]).sum(-1) / (a * b)
    return a * pixel, b * pixel, np.degrees(np.arccos(np.clip(cosg, -1, 1)))


@torch.no_grad()
def fold(images, V, n=64, device="cuda", batch=256):
    """Average all copies of the cell. Returns float32 [N, 2, n, n]: mean and spread, each standardised."""
    H = images.shape[-1]
    # (row, col) of every pixel of the photo, [H * H, 2].
    p = (
        torch.stack(torch.meshgrid(torch.arange(H, device=device), torch.arange(H, device=device), indexing="ij"), -1)
        .reshape(-1, 2)
        .float()
    )
    tiles = []
    for s in range(0, len(images), batch):
        x = torch.as_tensor(images[s : s + batch], device=device).float().flatten(1)
        x = (x - x.mean(1, keepdim=True)) / x.std(1, keepdim=True).clamp(min=1e-6)
        Vb = np.array(V[s : s + batch], float)
        Vb[np.isnan(Vb).any((1, 2))] = 64.0 * np.eye(2)  # photos without a lattice get a dummy cell
        Vi = torch.linalg.inv(torch.as_tensor(Vb, device=device).float())
        # Pixel position @ inverse cell = position in cell fractions. Taken modulo 1, every copy of the cell lands on
        # the same tile.
        g = (torch.einsum("pi,bij->bpj", p, Vi) % 1.0) * n  # [B, P, 2] grid coordinates
        g0 = g.floor()
        d = g - g0
        g0 = g0.long() % n
        B = len(x)
        # Each pixel is shared among the four nearest tile points with bilinear weights. acc holds, per tile point,
        # the sum of the weights, of weight * value and of weight * value^2.
        acc = torch.zeros(B, 3, n * n, device=device)
        for di in (0, 1):
            for dj in (0, 1):
                w = (d[..., 0] if di else 1 - d[..., 0]) * (d[..., 1] if dj else 1 - d[..., 1])
                k = ((g0[..., 0] + di) % n) * n + (g0[..., 1] + dj) % n
                acc[:, 0].scatter_add_(1, k, w)
                acc[:, 1].scatter_add_(1, k, w * x)
                acc[:, 2].scatter_add_(1, k, w * x * x)
        w = acc[:, 0].clamp(min=1e-6)
        mean = acc[:, 1] / w
        spread = (acc[:, 2] / w - mean**2).clamp(min=0).sqrt()
        t = torch.stack([mean, spread], 1).view(B, 2, n, n)
        # Each of the two channels is scaled to mean 0 and standard deviation 1.
        t = (t - t.mean((2, 3), keepdim=True)) / t.std((2, 3), keepdim=True).clamp(min=1e-6)
        tiles.append(t.cpu())
    return torch.cat(tiles).numpy()


def _gram(a, b, gamma):
    """2 x 2 matrix of the dot products of the two cell vectors of (a, b, gamma). It holds the lengths and the angle,
    and M @ G @ M.T is the same matrix for the cell whose vectors are M @ (v1, v2)."""
    c = np.cos(np.radians(gamma))
    return np.array([[a * a, a * b * c], [a * b * c, b * b]])


_SUPER = None


def _supercells():
    """Small whole-number changes of cell, grouped by how many times larger the new cell is."""
    global _SUPER
    if _SUPER is None:
        import itertools

        _SUPER = {}
        # Every 2 x 2 matrix of whole numbers from -3 to 3 whose determinant is 1, 2, 3 or 4 in size.
        # Computed once and kept in _SUPER.
        for m in itertools.product(range(-3, 4), repeat=4):
            M = np.array(m, float).reshape(2, 2)
            k = round(abs(np.linalg.det(M)))
            if 1 <= k <= 4 and abs(abs(np.linalg.det(M)) - k) < 1e-9:
                _SUPER.setdefault(k, []).append(M)
        _SUPER = {k: np.stack(v) for k, v in _SUPER.items()}
    return _SUPER


def cell_relation(found, true, tol=0.04):
    """How many times larger the true cell (a, b, gamma) is than the cell seen in the photo. 0 = no simple relation."""
    Gf, Gt = _gram(*found), _gram(*true)
    for k, Ms in _supercells().items():
        # Largest difference between the Gram matrix of each k-times cell and the true one, relative to the true one.
        e = np.abs(Ms @ Gf @ Ms.transpose(0, 2, 1) - Gt).max((1, 2)) / Gt.max()
        if e.min() < tol:
            return k
    return 0


def build_cell(found, k, shape):
    """Cell k times larger than the photo's cell, written the way the prototype writes its cell.

    found: (a, b, gamma) seen in the photo. shape: (b/a, gamma) of the prototype.
    Returns (a, b, gamma, mismatch)."""
    Gf = _gram(*found)
    Ms = _supercells()[k]
    G = Ms @ Gf @ Ms.transpose(0, 2, 1)
    a, b = np.sqrt(G[:, 0, 0]), np.sqrt(G[:, 1, 1])
    gamma = np.degrees(np.arccos(np.clip(G[:, 0, 1] / (a * b), -1, 1)))
    # Mismatch: difference in log(b/a), plus difference in gamma counted in units of 30 degrees.
    miss = np.abs(np.log(b / a) - np.log(shape[0])) + np.abs(gamma - shape[1]) / 30.0
    i = int(miss.argmin())
    return float(a[i]), float(b[i]), float(gamma[i]), float(miss[i])
