"""The network.

    formula + cell seen in the photo ─► cond ─► c ──────────────────┐
    tile (one clean cell of the photo) ─► TileReader, steered by c ─┴─► mix ─► g ─► type, size factor k
    g + chosen type + elements ─► small transformer, one token per orbit ─► one height per orbit

Design choices, each tied to a property of the problem:
  * The tile is drawn in cell coordinates and wraps around, so every convolution uses circular
    padding. Shifting the origin then only shifts the features, and pooling removes the shift.
  * A cell can be written with several equivalent pairs of axes. `lattice_symmetries` lists them.
    Training picks one at random and prediction averages over all of them (frame averaging), so the
    answer does not depend on that arbitrary choice.
  * The network only outputs quantities that do not depend on origin or axes: the arrangement type,
    how many photo-cells make one true cell (k), and one height per group of equivalent atoms.
"""

import itertools
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

# at most 4 elements per formula, at most 12 orbits per pattern, 26 Wyckoff letters
MAX_EL, MAX_ORB, N_LETTER = 4, 12, 26


# ---------------------------------------------------------------- equivalent axis choices
def axis_changes():
    """All whole-number changes of axes with entries -1, 0, 1 that keep the cell area. Returns [U, 2, 2]."""
    out = []
    for m in itertools.product((-1, 0, 1), repeat=4):
        U = np.array(m).reshape(2, 2)
        # determinant +1 or -1: the new axes span a cell of the same area
        if abs(round(np.linalg.det(U))) == 1:
            out.append(U)
    return np.stack(out)


def lattice_symmetries(found, U=None, tol=0.02):
    """Which axis changes leave the cell (a, b, gamma) looking the same. Returns a bool mask over axis_changes()."""
    U = axis_changes() if U is None else U
    a, b, g = found
    c = np.cos(np.radians(g))
    # G holds the lengths of the axes and the angle between them (dot products of the cell vectors). Two ways of
    # writing the cell look the same when G is the same within tol, relative to its largest entry.
    G = np.array([[a * a, a * b * c], [a * b * c, b * b]])
    G2 = U @ G @ U.transpose(0, 2, 1)
    return np.abs(G2 - G).max((1, 2)) / G.max() < tol


def tile_permutations(n, U=None):
    """Index tables: tile.flatten()[perm[u]] is the tile redrawn with axis change u. n: tile size. Returns [U, n*n]."""
    U = axis_changes() if U is None else U
    # pixel (i, j) of the new tile takes its value from pixel (i, j) @ U^T of the old one, wrapped around
    ij = np.stack(np.meshgrid(np.arange(n), np.arange(n), indexing="ij"), -1).reshape(-1, 2)
    src = (ij @ U.transpose(0, 2, 1)) % n  # [u, n*n, 2]
    return torch.as_tensor(src[..., 0] * n + src[..., 1])


# ---------------------------------------------------------------- what chemistry knows about each element
def element_facts():
    """Table [100, 27], one row per element: column and block of the periodic table, row, size, how strongly it attracts
    electrons, outer electrons and the log of the atomic number. Only used with the switch --facts. These are textbook
    numbers, nothing comes from the challenge data.

    Columns: 0-17 column of the table (one-hot), 18-21 block s, p, d, f (one-hot), 22 row / 7, 23 covalent radius,
    24 electronegativity, 25 outer electrons / 12, 26 ln(Z) / 4.6. Columns 23 and 24 are shifted and scaled to be
    near 0. Row 0 (no element) is all zero.
    """
    from ase.data import covalent_radii
    from pymatgen.core import Element

    T = torch.zeros(100, 27)
    for z in range(1, 100):
        e = Element.from_Z(z)
        x = e.X
        x = 1.5 if x is None or np.isnan(x) else float(x)  # noble gases have no value
        T[z, e.group - 1] = 1
        T[z, 18 + "spdf".index(e.block)] = 1
        outer = e.group if e.group <= 12 else e.group - 10  # electrons that take part in bonds
        T[z, 22:] = torch.tensor(
            [e.row / 7, (covalent_radii[z] - 1.4) / 0.4, (x - 1.8) / 0.6, outer / 12, np.log(z) / 4.6]
        )
    return T


def formula_facts(el, share, T):
    """What the whole formula says, from the table of element_facts(). el [B,4], share [B,4] of each element.
    Returns [B,16]. The most useful one for layers: how many outer electrons each metal atom keeps after the non-metals
    took what they need. 0 (TiS2) and 6 (PtS2) like octahedra, 2 (MoS2) likes prisms.

    The 16 numbers: the electrons left per metal atom as 11 soft bins (0 to 10), whether there is a metal, the electrons
    left / 6, the spread of electronegativity / 2, smallest over largest covalent radius, and the share of d-block
    metal atoms."""
    # F_: the facts of each element [B, 4, 27]. there: 1 where an element is present.
    F_, there = T[el], (el > 0).float()
    # undo the scaling of element_facts(): column number, electronegativity, covalent radius
    group = (F_[..., :18] * torch.arange(1, 19, device=el.device)).sum(-1)
    x = F_[..., 24] * 0.6 + 1.8
    size = F_[..., 23] * 0.4 + 1.4
    # non-metals take electrons: columns 14 to 18 with electronegativity above 2.09, and hydrogen. The others give.
    takes = there * (((group >= 14) & (x > 2.09)) | (el == 1)).float()
    gives = there - takes
    # metal: share of metal atoms. wants: electrons the non-metals need for a full shell (1 for hydrogen,
    # 18 - column for the others). has: outer electrons of the metal atoms. left: what remains per metal atom.
    metal = (share * gives).sum(-1)
    wants = (share * takes * torch.where(el == 1, torch.ones_like(x), 18 - group)).sum(-1)
    has = (share * gives * F_[..., 25] * 12).sum(-1)
    left = (has - wants) / metal.clamp(min=0.05) * (metal > 0)
    # empty element slots get the value w, so that they never win the max or min below
    big = lambda v, w: (v * there + w * (1 - there))
    spread = big(x, -9.0).amax(-1) - big(x, 9.0).amin(-1)
    ratio = big(size, 9.0).amin(-1) / big(size, 0.1).amax(-1)
    # the electrons left as 11 soft bins: a bell of width 1 around each whole number from 0 to 10
    steps = torch.exp(-((left.clamp(-1, 10)[:, None] - torch.arange(0, 11, device=el.device)) ** 2))
    return torch.cat(
        [
            steps,
            torch.stack(
                [(metal > 0).float(), left.clamp(-6, 12) / 6, spread / 2, ratio, (share * gives * F_[..., 20]).sum(-1)],
                -1,
            ),
        ],
        -1,
    )


# ---------------------------------------------------------------- building blocks
class FiLM(nn.Module):
    """Scales and shifts every channel of a feature map by amounts read from a condition vector (feature-wise linear
    modulation). The weights start at zero, so the layer starts as the identity."""

    def __init__(self, cond, ch):
        """cond: length of the condition vector. ch: number of channels of the feature map."""
        super().__init__()
        self.lin = nn.Linear(cond, 2 * ch)
        nn.init.zeros_(self.lin.weight)
        nn.init.zeros_(self.lin.bias)

    def forward(self, x, c):
        """x [B, ch, h, w], c [B, cond]. Returns x * (1 + scale) + shift, same shape as x."""
        s, b = self.lin(c).chunk(2, -1)
        return x * (1 + s[..., None, None]) + b[..., None, None]


class TorusBlock(nn.Module):
    """Residual block of two 3 x 3 convolutions with circular padding (the tile wraps around like a torus), with
    group normalisation, GELU and a FiLM step that brings in the condition vector."""

    def __init__(self, ch, cond):
        """ch: number of channels, kept the same. cond: length of the condition vector."""
        super().__init__()
        self.c1 = nn.Conv2d(ch, ch, 3, padding=1, padding_mode="circular")
        self.c2 = nn.Conv2d(ch, ch, 3, padding=1, padding_mode="circular")
        self.n1, self.n2 = nn.GroupNorm(8, ch), nn.GroupNorm(8, ch)
        self.film = FiLM(cond, ch)

    def forward(self, x, c):
        """x [B, ch, h, w], c [B, cond]. Returns x plus the output of the block, same shape as x."""
        h = self.c1(F.gelu(self.n1(x)))
        h = self.c2(F.gelu(self.film(self.n2(h), c)))
        return x + h


class TileReader(nn.Module):
    """Convolutional network that turns the tile into one vector. Three stages of two TorusBlocks each, at 32 x 32,
    16 x 16 and 8 x 8 pixels for a 64 x 64 tile, then the mean and the maximum over all pixels."""

    def __init__(self, cond, widths=(64, 128, 192), out=256, in_ch=2):
        """cond: length of the condition vector. widths: channels of the three stages. out: length of the output
        vector. in_ch: channels of the tile (mean and spread of the folded image)."""
        super().__init__()
        # the tile is smooth, so the first layer halves the resolution (64 -> 32)
        self.stem = nn.Conv2d(in_ch, widths[0], 5, stride=2, padding=2, padding_mode="circular")
        self.blocks, self.down = nn.ModuleList(), nn.ModuleList()
        for i, w in enumerate(widths):
            self.blocks.append(nn.ModuleList([TorusBlock(w, cond), TorusBlock(w, cond)]))
            # between stages: a 1 x 1 convolution to the width of the next stage (used after halving the resolution)
            self.down.append(nn.Conv2d(w, widths[i + 1], 1) if i + 1 < len(widths) else nn.Identity())
        self.out = nn.Sequential(nn.Linear(2 * widths[-1], out), nn.GELU())

    def forward(self, x, c):
        """x: tile [B, in_ch, n, n]. c: condition vector [B, cond]. Returns [B, out]."""
        x = self.stem(x)
        for i, (blocks, down) in enumerate(zip(self.blocks, self.down)):
            for b in blocks:
                x = b(x, c)
            if i + 1 < len(self.blocks):
                x = down(F.avg_pool2d(x, 2))
        # mean and maximum over all pixels: neither depends on where the origin of the tile is
        return self.out(torch.cat([x.mean((2, 3)), x.amax((2, 3))], -1))


class StemSym(nn.Module):
    """The whole network. From the tile, the cell seen in the image and the formula, it gives scores for every
    pattern, scores for k = 1 to 4, and, for a chosen pattern, one height per orbit (see the module docstring)."""

    def __init__(self, tables, d=256, use_tile=True, tile_channels=2, use_facts=False, use_parts=True):
        """tables: per-pattern lookup tables from type_tables(), stored in the network. d: width of the shared vector g.
        use_tile: False replaces the tile by zeros. tile_channels: how many channels of the tile are read.
        use_facts: also describe elements by element_facts(). use_parts: also describe patterns by patterns.py."""
        super().__init__()
        self.use_tile, self.tile_channels = use_tile, tile_channels
        for k, v in tables.items():
            self.register_buffer(k, v)
        n_types = tables["slot_role"].shape[0]
        # one learned vector of 64 numbers per atomic number
        self.el = nn.Embedding(100, 64)
        # element vector plus its share in the formula -> one token per element
        self.el_tok = nn.Sequential(nn.Linear(64 + 1, 128), nn.GELU(), nn.Linear(128, 128))
        # formula vector (128) plus the 5 numbers of dataset.cell_features() -> condition vector c
        self.cond = nn.Sequential(nn.Linear(128 + 5, 128), nn.GELU(), nn.Linear(128, 128))
        self.reader = TileReader(128, in_ch=tile_channels)
        # tile vector (256) plus c (128) -> g
        self.mix = nn.Sequential(nn.Linear(256 + 128, d), nn.GELU(), nn.Dropout(0.1), nn.Linear(d, d), nn.GELU())
        self.type_head = nn.Linear(d, n_types)
        # k = 1, 2, 3 or 4 image cells per true cell
        self.k_head = nn.Linear(d, 4)
        # atom head: one token per orbit of the chosen type
        da = 128
        # learned vectors for the pattern, the Wyckoff letter of the orbit and the place of the orbit in the list
        self.t_emb, self.l_emb, self.s_emb = (
            nn.Embedding(n_types, da),
            nn.Embedding(N_LETTER, da),
            nn.Embedding(MAX_ORB, da),
        )
        self.a_el = nn.Linear(64, da)
        # the 6 numbers per orbit built in heights()
        self.a_num = nn.Linear(6, da)
        self.a_ctx = nn.Linear(d, da)
        # two transformer layers in which the orbits of one pattern look at each other, then one height per orbit
        layer = nn.TransformerEncoderLayer(da, 4, 256, dropout=0.1, batch_first=True, norm_first=True)
        self.a_mix = nn.TransformerEncoder(layer, 2, enable_nested_tensor=False)
        self.a_out = nn.Sequential(nn.LayerNorm(da), nn.Linear(da, 1))
        # switch, off by default: describe each element by its place in the periodic table as well, not only by its
        # number
        self.use_facts = use_facts
        if use_facts:
            self.register_buffer("facts", element_facts())
            self.read_facts = nn.Sequential(nn.Linear(27, 64), nn.GELU(), nn.Linear(64, 64))
            self.read_formula = nn.Linear(16, 128)
            nn.init.zeros_(self.el.weight)  # an element that was hardly seen is then described by its facts alone

        # every pattern is described by its parts (patterns.py)
        self.use_parts = use_parts
        if use_parts:
            na, nw = tables["pattern_atoms"].shape[-1], tables["pattern_whole"].shape[-1]
            self.part = nn.Sequential(nn.Linear(na, da), nn.GELU(), nn.Linear(da, da))
            self.whole = nn.Sequential(nn.Linear(2 * da + nw, da), nn.GELU(), nn.Dropout(0.1), nn.Linear(da, da))
            self.ask = nn.Linear(d, da)
            for w in (self.type_head.weight, self.type_head.bias, self.t_emb.weight):
                nn.init.zeros_(w)  # what is special about one pattern starts at zero and has to be learned

    def patterns(self):
        """One vector per pattern [T, 128] and one per group of atoms in it [T, MAX_ORB, 128]."""
        p = self.part(self.pattern_atoms)
        u = self.slot_used[..., None]
        n = u.sum(1).clamp(min=1)
        # the vector of a pattern is read from the mean and the maximum over its used orbits, and its overall numbers
        return self.whole(torch.cat([(p * u).sum(1) / n, p.masked_fill(~u, -1e4).amax(1), self.pattern_whole], -1)), p

    def elements(self, el):
        """Learned vector [..., 64] for each atomic number in el. With use_facts, plus a vector read from the facts of
        the element (element_facts())."""
        return self.el(el) + self.read_facts(self.facts[el]) if self.use_facts else self.el(el)

    def context(self, tile, cell, el, frac):
        """tile [B,2,n,n], cell [B,5], el [B,4] atomic numbers (0 = none), frac [B,4] share of each element.

        Returns g [B, d], the shared vector the heads read, and e [B, 4, 64], the vector of each element."""
        e = self.elements(el)
        # one token per element, empty slots set to zero. Their sum describes the formula.
        tok = self.el_tok(torch.cat([e, frac[..., None]], -1)) * (el > 0)[..., None]
        f = tok.sum(1)
        if self.use_facts:
            f = f + self.read_formula(formula_facts(el, frac, self.facts))
        c = self.cond(torch.cat([f, cell], -1))
        t = (
            self.reader(tile[:, : self.tile_channels], c)
            if self.use_tile
            else torch.zeros(len(tile), 256, device=tile.device)
        )
        return self.mix(torch.cat([t, c], -1)), e

    def heights(self, g, e, type_id, true_cell):
        """One height per orbit of the given type. true_cell [B,3]: a, b, gamma of the full cell.

        g [B, d] and e [B, 4, 64] come from context(). type_id [B]: the pattern. Returns [B, MAX_ORB], heights in
        Angstrom for the orbits the pattern has. The other slots hold numbers that mean nothing."""
        role, letter = self.slot_role[type_id], self.slot_letter[type_id]
        used = self.slot_used[type_id]
        # the vector of the element that sits on each orbit (role = place of the element in electronegativity order)
        el = torch.gather(e, 1, role[..., None].expand(-1, -1, e.shape[-1]))
        # 6 numbers per orbit: number of atoms / 4, height fixed to 0 by symmetry, whether a symmetry of the pattern
        # turns the layer upside down, a / 5 and b / 5 (Angstrom), gamma / 100 (degrees)
        num = torch.cat(
            [
                self.slot_mult[type_id][..., None] / 4.0,
                self.slot_pinned[type_id][..., None].float(),
                self.type_flips[type_id][:, None, None].expand(-1, MAX_ORB, 1).float(),
                (true_cell[:, None, :2] / 5.0).expand(-1, MAX_ORB, 2),
                (true_cell[:, None, 2:] / 100.0).expand(-1, MAX_ORB, 1),
            ],
            -1,
        )
        tok = (
            self.t_emb(type_id)[:, None]
            + self.l_emb(letter)
            + self.s_emb.weight[None]
            + self.a_el(el)
            + self.a_num(num)
            + self.a_ctx(g)[:, None]
        )
        if self.use_parts:
            whole, part = self.patterns()
            tok = tok + whole[type_id][:, None] + part[type_id]
        # the orbits the pattern does not have are masked out
        out = self.a_mix(tok, src_key_padding_mask=~used)
        return self.a_out(out)[..., 0]

    def forward(self, tile, cell, el, frac, compatible):
        """tile [B, C, n, n], cell [B, 5], el [B, 4], frac [B, 4] as in context(). compatible [B, T]: True for the
        patterns whose atom ratios fit the formula.

        Returns (pattern logits [B, T], k logits [B, 4], g, e). Patterns that do not fit get -1e4, so their probability
        is zero."""
        g, e = self.context(tile, cell, el, frac)
        logits = self.type_head(g)
        if self.use_parts:  # how well the image and formula fit the description of each pattern
            # dot product of a question vector read from g with the vector of each pattern, divided by sqrt(128)
            logits = logits + self.ask(g) @ self.patterns()[0].T / 128**0.5
        logits = logits.masked_fill(~compatible, -1e4)
        return logits, self.k_head(g), g, e


def type_tables(vocab, parts=True):
    """Per-type lookup tables for the atom head. parts: also the description of every pattern (patterns.py).

    Per pattern and orbit slot: role of the element, Wyckoff letter, number of atoms, height fixed to 0, slot used.
    Per pattern: whether a symmetry turns the layer upside down (type_flips). Returns a dict of tensors."""
    T = len(vocab)
    role = torch.zeros(T, MAX_ORB, dtype=torch.long)
    letter = torch.zeros(T, MAX_ORB, dtype=torch.long)
    mult = torch.zeros(T, MAX_ORB)
    pinned = torch.zeros(T, MAX_ORB, dtype=torch.bool)
    used = torch.zeros(T, MAX_ORB, dtype=torch.bool)
    flips = torch.zeros(T, dtype=torch.bool)
    for t, key in enumerate(vocab.keys):
        flips[t] = key[1]
        p = vocab.proto[t]
        for s, (r, l, m) in enumerate(key[2][:MAX_ORB]):
            role[t, s], mult[t, s], used[t, s] = r, m, True
            # Wyckoff letter a..z -> 0..25, anything that is not a letter -> 25
            letter[t, s] = min(ord(l.lower()) - ord("a"), N_LETTER - 1) if l.isalpha() else N_LETTER - 1
            pinned[t, s] = bool(p.pinned[s])
    out = dict(slot_role=role, slot_letter=letter, slot_mult=mult, slot_pinned=pinned, slot_used=used, type_flips=flips)
    if parts:
        from .patterns import tables

        out.update(tables(vocab))
    return out
