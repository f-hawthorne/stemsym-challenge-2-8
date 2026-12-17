"""Build everything the network needs, once, and cache it: tiles, photo cells, reduced structures."""

import pickle
import numpy as np
import torch
from . import data, fold, symmetry

# size in pixels of the averaged picture of one cell (the tile), TILE x TILE
TILE = 64


def build(split, device=None, force=False):
    """Everything the network needs for one split ("train" or "test"), read from the cache if it is there. force: build
    again. Returns a dict with one entry per image: records (the dataset answers), V (cell vectors in pixels), peak
    (height of the correlation peak, from fold.find_lattice), found (a, b, gamma seen in the image, 0 if none),
    has_tile, tiles [N, 2, TILE, TILE], reduced (symmetry.encode), k (image cells per true cell, 0 if unknown) and val
    (in the fixed validation group)."""
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    cache = data.DATA_DIR / f"{split}_prepared_v2.pkl"
    if cache.exists() and not force:
        return pickle.load(open(cache, "rb"))
    images, records = data.load(split)
    V, peak = fold.find_lattice(images, tol=0.02, device=device)
    found = np.stack(fold.cell_params(V, data.PIXEL), 1)  # a', b', gamma' seen in the photo
    # images without a clear repeat have no cell (NaN) and get an empty tile
    has_tile = ~np.isnan(found[:, 0])
    tiles = fold.fold(images, V, TILE, device=device)
    tiles[~has_tile] = 0.0
    out = dict(
        records=records, V=V, peak=peak, found=np.nan_to_num(found), has_tile=has_tile, tiles=tiles.astype(np.float32)
    )
    out["reduced"] = [symmetry.encode(r) for r in records]
    # how many image cells make one true cell, from the true cell of the dataset. 0: no simple relation or no cell.
    out["k"] = np.array(
        [
            fold.cell_relation(found[i], (r["a"], r["b"], r["gamma"])) if has_tile[i] else 0
            for i, r in enumerate(records)
        ]
    )
    out["val"] = np.array([data.in_val(r["id"]) for r in records])
    pickle.dump(out, open(cache, "wb"))
    return out


def joined_names(D):
    """The training data with one name per pattern (symmetry.encode_joined). Made once, then cached.

    Only for the training split: the cache file has a fixed name, so D must be the output of build("train")."""
    cache = data.DATA_DIR / "train_joined_names_v3.pkl"
    if not cache.exists():
        names = [symmetry.encode_joined(r) for r in D["records"]]
        pickle.dump(names, open(cache, "wb"))
    return {**D, "reduced": pickle.load(open(cache, "rb"))}
