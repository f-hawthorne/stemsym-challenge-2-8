"""Builds new crystals from the image and physics, when our answer looks wrong.

On the 593 held-out crystals (held_out.py, rules fixed before the run) this step alone brings 10 more crystals below
0.1 A and loses none. On top of the second MACE start (transfer.py) its net gain is 7. See the table in the README.

The network can only choose a pattern from its list. Here we also try crystals that are not on the list:
  1. flagged()    is our answer doubtful? It looks at the first guess of the network: MACE does not come to rest on it,
                  or its crystal before MACE, redrawn, fits the image badly.
  2. candidates() change the guesses of the network a little (a group of equal atoms jumps to another site, or is
                  turned over), and place the elements in other ways on the patterns of the training crystals. Keep
                  what fits the image and has no atoms that are too close. slid() adds the guesses that fit the image
                  badly, after slide(), which lets all atoms move freely until the image fits. This breaks the
                  symmetry of the guess, so less symmetric crystals can be reached too.
  3. search.py    MACE relaxes them (in its own Python).
  4. improve()    take the lowest energy among those that fit the image best (a common pattern gets a small bonus),
                  and replace our answer only if the energy is clearly lower (MARGIN), or if the image says so clearly
                  (BETTER). The data also has crystals that are not the most stable ones, hence the margin.
The true crystal is never used. Only the cell sizes the network proposes are tried, and our answer stays if the new
crystal is the same one.
"""

import itertools
import json
import subprocess
import tempfile
from collections import Counter, defaultdict
from pathlib import Path
import numpy as np
import torch
from ase.data import atomic_numbers, covalent_radii
from stemsym import data, prepare, render, score, symmetry as S
from stemsym.groups import training_crystals
from stemsym.guess import is_stable
from stemsym import inplane
from stemsym.box import set_box
from stemsym.heights import MLIP_PYTHON, mace_version

MIN_FIT = 0.95  # a guess that fits the image worse than this is doubtful
MARGIN = 0.3  # eV per atom: a new crystal must be lower than our answer by this much
KEEP = 40  # crystals per image from candidates() that go to MACE, next to the guesses of the network and slid()
BETTER = 0.05  # or: it fits the image better by this much, and its energy is at most 0.02 eV per atom higher
# If even our answer fits worse than TRUST, the image cannot be read (three columns of equal brightness). BETTER is
# then not used.
TRUST = 0.3
COMMON = (
    0.03  # eV per atom: when energies are almost equal, the pattern that is more common in the training crystals wins
)
SAME = 0.3  # Angstrom: two crystals closer than this are the same one
SHORT = 0.62  # shortest allowed bond, as a fraction of the sum of the covalent radii
# The 9 cells around and including the home cell, as whole-number shifts. Index 4 is the home cell (0, 0).
CELLS = np.array([(i, j) for i in range(-1, 2) for j in range(-1, 2)])
# Shifts (fractions of the cell) that move a group of atoms to another high-symmetry site. A hexagonal cell has three
# such sites, (0, 0), (1/3, 2/3) and (2/3, 1/3). In other cells the shift is half a cell along a, along b, or both.
HEX_SITES, OTHER_SITES = [(1 / 3, 2 / 3), (2 / 3, 1 / 3)], [(0.5, 0), (0, 0.5), (0.5, 0.5)]


# ---------------------------------------------------------------- is our answer doubtful?
def small(tile):
    """Halves the resolution of a tile by averaging 2 x 2 pixels (64 x 64 -> 32 x 32). Returns a torch tensor."""
    return torch.nn.functional.avg_pool2d(torch.as_tensor(tile)[None, None], 2)[0, 0]


def image_fit(rec, im, placed):
    """How well the redrawn crystal fits the image (1 = perfect).

    rec: a crystal (see guess.py). im: one image entry. placed: (M, mirrored), how the crystal lies in the image cell.
    Returns the highest correlation between the drawn crystal and the image cell over all shifts."""
    M, mirrored = placed
    w = torch.tensor(
        render.brightness(rec["elements"], rec["xy"], rec["a"], rec["b"], rec["gamma"]), dtype=torch.float32
    )[None]
    xy = torch.as_tensor(render.place(np.asarray(rec["xy"]), np.asarray(M), mirrored).copy(), dtype=torch.float32)[None]
    return float(render.best_match(small(im["tile"]), render.render(im["found"], xy, w, 32))[0])


def flagged(im):
    """True if the answer for this image is doubtful: the first guess is not stable in MACE (guess.is_stable), or its
    crystal before MACE fits the image worse than MIN_FIT. A first guess that could not be placed in the image is never
    flagged."""
    g = im["guesses"][0]
    return g["placed"] is not None and (not is_stable(g) or image_fit(g["before"], im, g["placed"]) < MIN_FIT)


# ---------------------------------------------------------------- small tools
def radii(elements):
    """Covalent radius (Angstrom) of each element in the list, as an array."""
    return np.array([covalent_radii[atomic_numbers[e]] for e in elements])


def distances(M, xy, z):
    """Distance from every atom to every atom in the 9 cells around it. [n, n, 9]

    M: 2 x 2 cell matrix (rows are the cell vectors in Angstrom). xy: fractional sideways positions [n, 2]. z: heights
    in Angstrom [n]. The last axis runs over CELLS, so index 4 is the copy in the same cell."""
    # positions in Angstrom, and the shift of each of the 9 cells
    p = np.c_[xy @ M, z]
    s = np.c_[CELLS @ M, np.zeros(9)]
    return np.linalg.norm(p[:, None, None] - p[None, :, None] - s[None, None], axis=-1)


def shortest(M, xy, z, r):
    """Smallest ratio of the distance between two atoms to the sum of their covalent radii r, over all pairs and the
    9 cells around. About 1 is a normal bond."""
    d = distances(M, xy, z)
    n = np.arange(len(xy))
    # the distance of an atom to itself (same cell, index 4) is set large so that it does not count
    d[n, n, 4] = 9
    return (d / (r[:, None] + r[None])[..., None]).min()


def stretch(M, xy, z, r, target):
    """Scales all heights by one factor so that the shortest bond, as a fraction of the sum of the covalent radii r,
    comes closest to target. Tries 25 factors from 0.6 to 1.8, with a small preference for 1. Flat layers (heights
    within 0.05 A) come back unchanged."""
    if np.ptp(z) < 0.05:
        return z
    return z * min(np.linspace(0.6, 1.8, 25), key=lambda s: abs(shortest(M, xy, z * s, r) - target) + 0.02 * abs(s - 1))


def fingerprint(M, elements, xy, z):
    """The list of all short distances. Two candidates with the same list are the same crystal.

    For each pair of elements and each distance between 0.1 and 4.5 A (in steps of 0.25 A), counts the pairs of atoms
    at that distance. Returns a sorted tuple, so it can be put in a set."""
    d = distances(M, xy, z)
    n = len(xy)
    return tuple(
        sorted(
            Counter(
                (*sorted((elements[i], elements[j])), round(q / 0.25))
                for i in range(n)
                for j in range(n)
                for q in d[i, j]
                if 0.1 < q < 4.5
            ).items()
        )
    )


def crystal(cell, elements, xy, z):
    """A crystal record (see guess.py) from cell = (a, b, gamma), elements, fractional xy and heights z in Angstrom.
    The layer is centred at height 0 and c is its thickness plus data.VACUUM."""
    z = z - 0.5 * (z.max() + z.min())
    c = np.ptp(z) + data.VACUUM
    return dict(
        a=cell[0],
        b=cell[1],
        gamma=cell[2],
        c=c,
        elements=list(elements),
        frac=np.c_[xy % 1, 0.5 + z / c],
        xy=xy % 1,
        z=z,
    )


# ---------------------------------------------------------------- step 2: make candidates
def small_changes(rec):
    """The guess with one or two changes: a group of equal atoms jumps to another site, or is turned over.

    rec: a crystal (see guess.py). Yields (number of changes, xy, z) for every single change and every pair of changes,
    leaving out pairs that do the same kind of change to the same group."""
    # groups of symmetry-equivalent atoms of the guess, and the sign of each atom's height (+1 up, -1 down, 0 middle)
    q = S.encode(rec)
    up = q.atom_sign
    z, xy = np.asarray(rec["z"]), np.asarray(rec["xy"])
    # every possible change: (group, "jump", shift, direction of the lower atoms) or (group, "turn", None, 0)
    ops = []
    hexagonal = abs(rec["a"] - rec["b"]) < 0.05 and abs(rec["gamma"] - 120) < 1
    for o in range(len(q.heights)):
        at = q.atom_orbit == o
        for site in HEX_SITES if hexagonal else OTHER_SITES:
            for s in (1, -1) if hexagonal and (up[at] < 0).any() else (1,):  # the lower atoms may jump the other way
                ops.append((o, "jump", site, s))
        # a group that lies in the middle plane (pinned) cannot be turned over
        if not q.pinned[o]:
            ops.append((o, "turn", None, 0))
    for L in [(x,) for x in ops] + [
        p for p in itertools.combinations(ops, 2) if p[0][0] != p[1][0] or p[0][1] != p[1][1]
    ]:
        X, Z = xy.copy(), z.copy()
        for o, kind, site, s in L:
            at = q.atom_orbit == o
            if kind == "jump":
                # all atoms of the group move by the shift, the lower ones by s times the shift
                X[at] += np.array(site) * np.where(up[at] < 0, s, 1)[:, None]
            else:
                # turned over: the upper atoms of the group go down and the lower ones up
                Z[at] *= -1
        yield len(L), X, Z


def placements(orbit, formula, limit=300):
    """All ways to give the elements to the groups of equal atoms so that the formula is right.

    orbit: group number of every atom. formula: {element: count}. Returns at most limit tuples, each with one element
    per group."""
    n = len(orbit)
    # atoms of each element still to be placed: count in the formula times the number of formula units in the cell
    left = {e: k * (n // sum(formula.values())) for e, k in formula.items()}
    sizes = [int(np.sum(orbit == o)) for o in range(orbit.max() + 1)]
    out = []

    def go(o, chosen):
        """Depth-first search: gives group o every element that still has enough atoms left, then goes on with the
        next group. A complete choice is added to out."""
        if len(out) >= limit:
            return
        if o == len(sizes):
            out.append(tuple(chosen))
            return
        for e in formula:
            if left[e] >= sizes[o]:
                left[e] -= sizes[o]
                chosen.append(e)
                go(o + 1, chosen)
                chosen.pop()
                left[e] += sizes[o]

    go(0, [])
    return out


def all_tries(im, vocab):
    """Every candidate before any check: (source, cell, cell matrix, elements, xy, z, how it lies in the image cell).

    Two kinds. ("change", guess number, number of changes): a guess of the network before MACE, with small_changes()
    and with two elements of equal count swapped. ("pattern", template number, ln of its count in training): a template
    of vocab with the elements of the formula placed on it in every allowed way, in the cells the network proposed."""
    f = im["formula"]
    out = []
    for n, g in enumerate(im["guesses"]):
        if g["placed"] is None:
            continue
        r = g["before"]
        cell = (r["a"], r["b"], r["gamma"])
        M = data.cell_matrix(*cell)
        els = list(r["elements"])
        # the elements of the guess with two elements swapped, for each pair that has the same count in the formula
        swapped = (
            [[{a: b, b: a}.get(x, x) for x in els] for a, b in itertools.combinations(f, 2) if f[a] == f[b]]
            if len(f) > 1
            else []
        )
        for e in [els] + swapped:
            # the guess itself (no change) and its small changes. A swap counts as one more change.
            for cost, X, Z in itertools.chain([(0, np.asarray(r["xy"]), np.asarray(r["z"]))], small_changes(r)):
                out.append((("change", n, cost + (e is not els)), cell, M, e, X, Z, g["placed"]))
    for t, p in enumerate(vocab.proto):
        n = len(p.xy)
        # only templates that hold a whole number of formula units, with at most 14 atoms
        if n % sum(f.values()) or n > 14:
            continue
        # the heights of the template's own atoms
        z = p.atom_sign * p.heights[p.atom_orbit]
        orbit = p.atom_orbit
        ways = placements(orbit, f)
        if n <= 12 and len(ways) < 2:  # only one way: the network knows that one already
            ways = []
            if n <= 8:  # small cells: let every atom choose its element
                orbit = np.arange(n)
                ways = placements(orbit, f)
        if not ways:
            continue
        # only the cell sizes k (image cells per true cell) that the network proposed for this image
        for k in sorted({g["k"] for g in im["guesses"] if g["k"] > 0}):
            # the template as it is, and with its a and b axes swapped
            for mirrored in (False, True):
                xy = p.xy[:, ::-1] if mirrored else p.xy
                shape = (p.a / p.b, p.gamma) if mirrored else (p.b / p.a, p.gamma)
                seen = set()
                for a, b, g, miss, M in render.cell_options(im["found"], k, shape):
                    # key: the sorted coordinates of the atoms in the image cell, so that ways of placing the cell that
                    # put the atoms at the same points are tried once. Cells whose shape mismatch with the template
                    # (see render.cell_options) is 0.08 or more are skipped.
                    key = tuple(np.round(np.sort((xy @ M % 1).round(2).ravel()), 2))
                    if miss >= 0.08 or key in seen:
                        continue
                    seen.add(key)
                    cell = (b, a, g) if mirrored else (a, b, g)
                    for w in ways:
                        out.append(
                            (
                                ("pattern", t, np.log(vocab.count[t])),
                                cell,
                                data.cell_matrix(*cell),
                                [w[o] for o in orbit],
                                p.xy,
                                z,
                                (M, mirrored),
                            )
                        )
    return out


@torch.no_grad()
def fit_all(im, C, n=32):
    """image_fit for thousands of candidates at once. The picture is a sum of shifted blobs, which is a product in
    Fourier space.

    C: the list from all_tries(). n: size of the drawn picture in pixels. Returns one fit per candidate, an array."""
    t = small(im["tile"])
    fits = np.zeros(len(C))
    # candidates with the same number of atoms are handled together, so their arrays can be stacked
    size = defaultdict(list)
    for i, c in enumerate(C):
        size[len(c[3])].append(i)
    # Fourier transform of one atom of brightness 1 at the origin, drawn in the image cell
    blob = torch.fft.rfft2(render.render(im["found"], torch.zeros(1, 1, 2), torch.ones(1, 1), n))[0]
    # Fourier transform of the image cell, scaled to mean 0 and spread 1
    T = torch.fft.rfft2((t - t.mean()) / t.std(unbiased=False))
    # whole-number frequencies along the two axes (rfft2 keeps only the non-negative ones of the second axis)
    h, k = torch.fft.fftfreq(n, 1 / n), torch.fft.rfftfreq(n, 1 / n)
    # In the half spectrum of rfft2 every column except the first and the last stands for two columns of the full one
    twice = torch.full((len(k),), 2.0)
    twice[0] = twice[-1] = 1
    for N, I in size.items():
        # at most 2048 candidates at a time, to bound the memory
        for s in range(0, len(I), 2048):
            J = I[s : s + 2048]
            # atom positions in fractions of the image cell [candidates, atoms, 2]
            X = torch.as_tensor(
                np.stack([render.place(C[j][4], np.asarray(C[j][6][0]), C[j][6][1]) for j in J]).copy(),
                dtype=torch.float32,
            )
            Z = np.array([[atomic_numbers[e] for e in C[j][3]] for j in J])
            xy = np.stack([C[j][4] for j in J])
            M = np.stack([C[j][2] for j in J])
            # sideways vector between every pair of atoms, wrapped into -0.5..0.5 of the cell, in Angstrom
            d = xy[:, :, None] - xy[:, None]
            d = np.einsum("cijp,cpq->cijq", d - np.round(d), M)
            # An atom with an earlier atom of the same element less than 0.05 A away (one pixel) adds no brightness,
            # as in the simulator of the dataset
            hidden = (
                ((d**2).sum(-1) < 0.05**2) & (Z[:, :, None] == Z[:, None]) & np.tril(np.ones((N, N), bool), -1)[None]
            ).any(
                2
            )  # see render.brightness
            # brightness of every atom, Z**1.7
            w = torch.as_tensor(np.where(hidden, 0, Z**1.7), dtype=torch.complex64)
            # Fourier transform of the drawn picture: every atom adds its brightness times a phase set by its
            # position, and the whole is multiplied by the transform of one blob
            P = (
                torch.einsum(
                    "cha,cka,ca->chk",
                    torch.exp(-2j * np.pi * h[None, :, None] * X[:, None, :, 0]),
                    torch.exp(-2j * np.pi * k[None, :, None] * X[:, None, :, 1]),
                    w,
                )
                * blob[None]
            )
            # mean of the picture set to 0
            P[:, 0, 0] = 0
            # root of the sum of squares of the picture, computed from its Fourier transform (Parseval)
            norm = ((P.abs() ** 2 * twice).sum((1, 2)) / n**2).clamp(min=1e-9).sqrt()
            # correlation of the image cell with the picture over all shifts, kept at the best shift. Dividing by norm
            # and by n (the norm of the scaled image cell) gives a number between -1 and 1, as in render.best_match.
            fits[J] = (torch.fft.irfft2(T[None] * P.conj(), s=(n, n)).flatten(1).amax(1) / norm / n).numpy()
    return fits


def candidates(im, vocab):
    """The best new crystals for one image, before MACE.

    Returns at most KEEP dicts with source, rec, placed, first_fit (before the sideways fit), fit (after it) and ionic,
    best first."""
    C = all_tries(im, vocab)
    fits = fit_all(im, C)
    order = np.argsort(-fits)
    keep, seen = [], set()
    # best fit first, at most the 4000 best. Stop at 0.12 below the best fit, or when 60 different crystals are kept.
    for i in order[:4000]:
        if fits[i] < fits[order[0]] - 0.12 or len(keep) >= 60:
            break
        source, cell, M, els, X, z, placed = C[i]
        r = radii(els)
        X = X % 1
        # A template comes with the heights of other elements, so its heights are scaled until the shortest bond comes
        # closest to the sum of the covalent radii
        z1 = stretch(M, X, z, r, 1.0) if source[0] == "pattern" else z
        if shortest(M, X, z1, r) < SHORT:
            # atoms too close: stretch again towards 0.95. A flat layer is first spread over heights from -1 to 1 A.
            z1 = stretch(M, X, z if np.ptp(z) > 0.05 else z + np.linspace(-1, 1, len(z)), r, 0.95)
            if shortest(M, X, z1, r) < SHORT:
                continue
        f = fingerprint(M, els, X, z1)
        if f in seen:
            continue
        seen.add(f)
        # chemistry: the nearest neighbour of an atom is usually an element that attracts electrons much more, or much
        # less. ionic = mean difference in electronegativity between each atom and its nearest neighbour (not itself).
        d = distances(M, X, z1)
        d[d < 0.1] = 9
        near = d.min(2).argmin(1)
        x = np.array([S._en(e)[0] for e in els])
        keep.append(
            dict(
                source=source,
                rec=crystal(cell, els, X, z1),
                placed=placed,
                first_fit=float(fits[i]),
                ionic=float(np.abs(x - x[near]).mean()),
            )
        )
    # a short sideways fit of every kept crystal to the image (inplane.py)
    for c in keep:
        c["rec"], _, after, _ = inplane.refine(c["rec"], im["tile"], im["found"], c["placed"], stiffness=0.1, steps=25)
        c["fit"] = c["first_fit"] if np.isnan(after) else after
    best = max((c["fit"] for c in keep), default=0)
    # bonus: 0.15 times ln(count in training) for a template, 0.3 minus 0.3 per change for a guess of the network
    bonus = lambda c: (
        0.15 * c["source"][2] if c["source"][0] == "pattern" else 0.3 - 0.3 * c["source"][2]
    )  # common patterns and small changes first
    # only those within 0.02 of the best fit, ranked by fit, ionic and bonus
    return sorted(
        (c for c in keep if c["fit"] > best - 0.02), key=lambda c: -((c["fit"] - best) * 20 + c["ionic"] + bonus(c))
    )[:KEEP]


def slide(rec, im, placed, stiffness=0.05, starts=6, steps=150):
    """All atoms may move sideways, without any symmetry, until the redrawn image fits. Starts from slightly shaken
    positions, because in a symmetric crystal the force that breaks the symmetry is zero.

    stiffness: penalty per A^2 of mean squared move. starts: number of shaken starts, run side by side. Returns
    (the crystal of the best start, its fit). The heights do not change."""
    M, mirrored = placed
    t = small(im["tile"])
    n = len(rec["elements"])
    fixed = torch.tensor(np.asarray(rec["xy"]), dtype=torch.float32)
    M = torch.tensor(np.asarray(M), dtype=torch.float32)
    G = torch.tensor(data.cell_matrix(rec["a"], rec["b"], rec["gamma"]), dtype=torch.float32)
    shaken = np.asarray(rec["xy"]) + np.random.default_rng(0).normal(0, 0.02, (n, 2))  # so that stacked atoms all count
    w = torch.tensor(render.brightness(rec["elements"], shaken, rec["a"], rec["b"], rec["gamma"]), dtype=torch.float32)[
        None
    ].expand(starts, -1)
    # random first moves of about 0.08 A. The first start is shaken ten times less.
    d = torch.randn(starts, n, 2, generator=torch.Generator().manual_seed(0)) * 0.08
    d[0] *= 0.1
    # from Angstrom to fractions of the cell
    d = (d @ torch.linalg.inv(G)).requires_grad_(True)
    opt = torch.optim.Adam([d], lr=0.01)

    def look():
        """For every start: the fit of the moved crystal to the image, its mean squared move in A^2, and the moves
        with their mean taken out (a shift of the whole crystal changes nothing)."""
        e = d - d.mean(1, keepdim=True)
        X = torch.stack([render.place(fixed + q, M, mirrored) for q in e])
        return render.best_match(t, render.render(im["found"], X, w, 32)), ((e @ G) ** 2).sum(-1).mean(1), e

    for _ in range(steps):
        fit, move, _ = look()
        loss = (stiffness * move - fit).sum()
        opt.zero_grad()
        loss.backward()
        opt.step()
    with torch.no_grad():
        fit, move, e = look()
        # the start with the best fit minus the penalty for moving
        i = int((fit - stiffness * move).argmax())
        xy = (np.asarray(rec["xy"]) + e[i].numpy()) % 1
    return {**rec, "xy": xy, "frac": np.c_[xy, np.asarray(rec["frac"])[:, 2]]}, float(fit[i])


def slid(im):
    """The guesses of the network that do not fit the image, after slide().

    Returns a list of dict(source, rec, placed, fit), with source = ("slid", guess number, 0)."""
    out = []
    for n, g in enumerate(im["guesses"]):
        if g["placed"] is not None and image_fit(g["before"], im, g["placed"]) < MIN_FIT:
            # the crystal before MACE, and also the one after MACE if MACE was run on this guess
            for e in ("before", "rec") if g["relaxed"] else ("before",):
                r, fit = slide(g[e], im, g["placed"])
                out.append(dict(source=("slid", n, 0), rec=r, placed=g["placed"], fit=fit))
    return out


# ---------------------------------------------------------------- steps 3 and 4
def relax(jobs):
    """jobs: {id: (MACE version, list of crystals)}. Returns {id: [dict(n, energy per atom, frac), ...]}, see search.py.

    n is the place of the crystal in its list. search.py runs in the Python of MACE (MLIP_PYTHON), and the crystals go
    there and back through JSON files in a temporary folder."""
    with tempfile.TemporaryDirectory() as d:
        # a crystal as plain numbers that JSON can hold
        row = lambda r: dict(
            a=float(r["a"]),
            b=float(r["b"]),
            gamma=float(r["gamma"]),
            c=float(r["c"]),
            elements=list(r["elements"]),
            frac=np.asarray(r["frac"], float).tolist(),
        )
        json.dump(
            {i: dict(model=m, crystals=[row(r) for r in L]) for i, (m, L) in jobs.items()}, open(f"{d}/in.json", "w")
        )
        subprocess.run(
            [MLIP_PYTHON, str(Path(__file__).with_name("search.py")), f"{d}/in.json", f"{d}/out.json"], check=True
        )
        return json.load(open(f"{d}/out.json"))


def improve(images, crystals, held_out=None):
    """crystals: the output of choose(). Returns the same list, where doubtful answers are replaced if a clearly better
    crystal was built. Every entry of a doubtful image also gets built (True if replaced), tried (the relaxed
    candidates) and energy.
    held_out: names of the groups of training crystals whose patterns must not be used, because we score on them (see
    groups.py). None means groups.HELD_OUT, and () allows all training crystals, as for the test images."""
    # the templates: one per pattern name of the allowed training crystals, with how often each name occurs
    D = prepare.joined_names(prepare.build("train"))
    vocab = S.Vocabulary([D["reduced"][i] for i in training_crystals(D["records"], held_out)], S.encode_joined)
    todo = {}
    count = dict(zip(vocab.keys, vocab.count))
    for n, im in enumerate(images):
        if flagged(im):
            # the guesses of the network, as they were before MACE, also go to MACE here, next to the new crystals
            own = [
                dict(rec=g["before"], placed=g["placed"], source=("network", k, 0))
                for k, g in enumerate(im["guesses"])
                if g["placed"] is not None
            ]
            todo[im["id"]] = (n, own + slid(im) + candidates(im, vocab))
            print(f"building {len(todo)}: image {n + 1}/{len(images)}, {len(todo[im['id']][1])} candidates", flush=True)
    print(f"{len(todo)} of {len(images)} answers look doubtful", flush=True)
    # one call of MACE for all doubtful images. The MACE model is chosen from the elements of the image.
    moved = relax({i: (mace_version(L[0]["rec"]), [c["rec"] for c in L]) for i, (_, L) in todo.items()}) if todo else {}
    out = list(crystals)
    for i, (n, L) in todo.items():
        im, new = images[n], []
        for x in moved[i]:
            # the crystal as MACE left it (fractional heights back to Angstrom), then a short sideways fit to the image
            c = L[x["n"]]
            r = c["rec"]
            p = np.array(x["frac"])
            rec = crystal((r["a"], r["b"], r["gamma"]), r["elements"], p[:, :2], p[:, 2] * r["c"])
            rec, _, fit, _ = inplane.refine(rec, im["tile"], im["found"], c["placed"], stiffness=0.3, steps=25)
            new.append(dict(rec=rec, energy=x["energy"], fit=fit, source=c["source"]))
        # MACE energy per atom of our answer (None if MACE was not run on it)
        ours = im["guesses"][crystals[n]["picked"]]["energy"]
        entry = dict(out[n], built=False, tried=new, energy=ours)
        if new:
            # among the crystals within 0.01 of the best fit, the lowest energy, where a pattern seen often in training
            # gets a bonus of COMMON times ln(1 + count)
            top = max(q["fit"] for q in new)
            best = min(
                (q for q in new if q["fit"] > top - 0.01),
                key=lambda q: q["energy"] - COMMON * np.log1p(count.get(S.encode_joined(q["rec"]).key, 0)),
            )
            boxed = set_box([best["rec"]])[0]
            # distance in Angstrom between the new crystal and our answer, None if the matcher cannot match them
            same = score.compare(boxed, out[n]["rec"])[1]
            placed = im["guesses"][crystals[n]["picked"]]["placed"]
            fit = image_fit(out[n]["rec"], im, placed) if placed is not None else 0.0
            # Replace our answer if the new crystal is a different one with an energy lower by MARGIN, or if our answer
            # fits better than TRUST and the new one fits better by BETTER, at most 0.02 eV per atom higher in energy
            lower = ours is not None and best["energy"] < ours - MARGIN and not (same is not None and same < SAME)
            if lower or (
                ours is not None and fit > TRUST and best["fit"] - fit > BETTER and best["energy"] < ours + 0.02
            ):
                entry.update(rec=boxed, built=True, energy=best["energy"])
        out[n] = entry
    print(f"{sum(bool(c.get('built')) for c in out)} answers replaced", flush=True)
    return out
