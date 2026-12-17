"""Load the challenge data and turn it into numbers.

Each example becomes a dict:
    id        material id (str)
    formula   {element: count}, reduced, as given in the question text
    a, b, gamma   in-plane cell (Angstrom, degrees)
    c         cell height (Angstrom), mostly empty space above the layer
    elements  list of element symbols, one per atom
    frac      [n, 3] fractional coordinates as given
    xy        [n, 2] fractional in-plane coordinates
    z         [n] heights in Angstrom, measured from the middle of the layer
Images are returned separately as a uint8 array [N, 256, 256].
"""

import hashlib, io, os, re, urllib.request
from pathlib import Path
import numpy as np

REVISION = "0db756fb10712364f3f870e17dea2ae18442ee37"
SITE = "https://huggingface.co/datasets/knc6/microscopygpt-c2db-stem/resolve"
DATA_DIR = Path(
    os.environ.get("STEMSYM_DATA", Path(__file__).resolve().parent.parent / "data_cache")
)  # downloaded here the first time
PIXEL = 0.05  # Angstrom per pixel, measured on the training images
VACUUM = 15.0  # typical empty space: c is about thickness + 15 (median over the training set)


def parse_formula(text):
    """Formula text such as "MoS2" -> {"Mo": 1, "S": 2}. An element without a number counts once."""
    return {e: int(n or 1) for e, n in re.findall(r"([A-Z][a-z]?)(\d*)", text)}


def clean_cell(a, b, gamma):
    """Angles are stored as whole numbers, and hexagonal cells often say 119 or 121."""
    if abs(a - b) < 0.03:
        if gamma in (119.0, 121.0):
            gamma = 120.0
        if gamma in (59.0, 61.0):
            gamma = 60.0
    return a, b, gamma


def parse_answer(text):
    """Answer text of the dataset -> record with a, b, gamma, c, elements, frac, xy and z (see the top of this file).

    The text has the cell lengths on the first line, the cell angles on the second, then one line per atom with its
    element and fractional x, y, z. Everything from ". The miller index" on is ignored."""
    lines = [l.split() for l in text.split(". The miller index")[0].strip().split("\n")]
    # L: lengths a, b, c in Angstrom. A: angles alpha, beta, gamma in degrees.
    L, A = np.array(lines[0], float), np.array(lines[1], float)
    assert A[0] == 90 and A[1] == 90, "cell is not a flat layer cell"
    frac = np.array([l[1:4] for l in lines[2:]], float)
    a, b, gamma = clean_cell(L[0], L[1], A[2])
    # Heights in Angstrom with the layer in one piece, then shifted so that the middle of the layer is at z = 0.
    zc = unwrap(frac[:, 2]) * L[2]
    return dict(
        a=a,
        b=b,
        gamma=gamma,
        c=L[2],
        elements=[l[0] for l in lines[2:]],
        frac=frac,
        xy=frac[:, :2] % 1.0,
        z=zc - 0.5 * (zc.max() + zc.min()),
    )


def unwrap(fz):
    """A layer can straddle the top of the cell. Shift it so that it is in one piece."""
    f = np.asarray(fz) % 1.0
    order = np.sort(f)
    gaps = np.diff(np.r_[order, order[0] + 1.0])
    start = order[(np.argmax(gaps) + 1) % len(order)]  # first atom after the largest empty gap
    return (f - start) % 1.0


def load(split):
    """split: 'train' or 'test'. Returns (images, records)."""
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    cache = DATA_DIR / f"{split}_images.npy"
    file = DATA_DIR / f"{split}.parquet"
    if not file.exists():
        urllib.request.urlretrieve(f"{SITE}/{REVISION}/data/{split}-00000-of-00001.parquet", file)
    import pandas as pd

    raw = pd.read_parquet(file)
    # The parquet file holds each image as encoded image bytes. They are decoded once and kept as a .npy file.
    if cache.exists():
        images = np.load(cache)
    else:
        from PIL import Image

        images = np.stack([np.array(Image.open(io.BytesIO(i["bytes"]))) for i in raw.image]).astype(np.uint8)
        np.save(cache, images)
    records = []
    for i, q, ans in zip(raw.id, raw.question, raw.answer):
        r = parse_answer(ans)
        r["id"] = i
        # The question text contains "... formula is MoS2. ...": the formula is an input of the method.
        r["formula"] = parse_formula(re.search(r"formula is (.*?)\. ", q).group(1))
        records.append(r)
    return images, records


def in_val(material_id):
    """Fixed validation split inside the training set (about 10%)."""
    return int(hashlib.md5(material_id.encode()).hexdigest(), 16) % 10 == 0


def cell_matrix(a, b, gamma, c=None):
    """Cell vectors as rows, in Angstrom: a along x, b in the plane at angle gamma to a.
    Returns 2 x 2 without c, and 3 x 3 with c along z when c is given. Fractions @ matrix = positions in Angstrom."""
    g = np.radians(gamma)
    m = np.array([[a, 0.0], [b * np.cos(g), b * np.sin(g)]])
    if c is None:
        return m
    out = np.zeros((3, 3))
    out[:2, :2] = m
    out[2, 2] = c
    return out
