"""Step 1. The networks look at each image and give the best few complete crystals."""

import numpy as np
import torch
from . import fold, groups, guess, prepare, render, symmetry as S
from .dataset import take, tensors
from .model import StemSym, tile_permutations, type_tables
from .train import predict_probs


@torch.no_grad()
def candidates(model, X, D, vocab, perms, idx, top=5, weight=20.0, use_redraw=True, keep=3, device="cuda"):
    """The best few complete structures for each example, best first.

    Each candidate is a dict: rec (the structure), score, type, k, match (redraw), prob (network).
    weight = how much one unit of redraw match counts against log-probability.
    model may be a list of trained copies: their answers are averaged."""
    models = model if isinstance(model, (list, tuple)) else [model]
    Xi = take(X, torch.as_tensor(idx, device=X["tile"].device))
    outs = [predict_probs(m, Xi, perms) for m in models]
    # P [examples, types]: probability of each type. K [examples, 4]: probability of k = 1 to 4. Mean over networks.
    P = torch.stack([o[0] for o in outs]).mean(0).cpu().numpy()
    K = torch.stack([o[1] for o in outs]).mean(0).cpu().numpy()
    flat = []  # (example, score, type, k, cell, match, placed)
    for j, i in enumerate(idx):
        formula = D["records"][i]["formula"]
        # The `top` most likely types with a probability above 0.001, or else the single most likely one.
        order = [t for t in np.argsort(-P[j])[:top] if P[j, t] > 1e-3] or [int(P[j].argmax())]
        found = []
        for t in order:
            p = vocab.proto[t]
            if not D["has_tile"][i]:
                # No cell was found in the image: the type alone decides, with the cell of its prototype.
                found.append((np.log(P[j, t]), t, 0, (p.a, p.b, p.gamma), float("nan"), None))
            elif use_redraw:
                J = render.judge(D["tiles"][i, 0], D["found"][i], p, formula, device=device)
                # Score of each k: ln p(type) + ln p(k) + weight * match - 8 * cell mismatch. 1e-6 avoids ln(0).
                opts = [
                    (
                        np.log(P[j, t]) + np.log(K[j, k - 1] + 1e-6) + weight * m - 8.0 * miss,
                        t,
                        k,
                        (a, b, g),
                        m,
                        (M, mir),
                    )
                    for k, (m, a, b, g, miss, M, mir) in J.items()
                ]
                if opts:
                    found.append(max(opts, key=lambda o: o[0]))
            else:
                # Without the redraw: the same score without the match term. build_cell() gives (a, b, gamma, mismatch).
                opts = [fold.build_cell(D["found"][i], k, (p.b / p.a, p.gamma)) + (k,) for k in (1, 2, 3, 4)]
                o = max(opts, key=lambda o: np.log(K[j, o[4] - 1] + 1e-6) - 8.0 * o[3])
                found.append(
                    (np.log(P[j, t]) + np.log(K[j, o[4] - 1] + 1e-6) - 8.0 * o[3], t, o[4], o[:3], float("nan"), None)
                )
        if not found:  # no type could be placed on the image cell: the most likely type, with its prototype's cell
            t = int(P[j].argmax())
            p = vocab.proto[t]
            found = [(0.0, t, 0, (p.a, p.b, p.gamma), float("nan"), None)]
        flat += [(j,) + c for c in sorted(found, key=lambda c: -c[0])[:keep]]
    # The networks give one height per orbit for each kept guess, from its type and its cell, averaged over networks.
    dev = Xi["tile"].device
    jj = torch.as_tensor([f[0] for f in flat], device=dev)
    t = torch.as_tensor([f[2] for f in flat], device=dev)
    cell_t = torch.as_tensor(np.array([f[4] for f in flat]), dtype=torch.float32, device=dev)
    H = (
        torch.stack([m.heights(o[2][jj], m.elements(Xi["el"][jj]), t, cell_t).float() for m, o in zip(models, outs)])
        .mean(0)
        .cpu()
        .numpy()
    )
    out = [[] for _ in idx]
    for n, (j, sc, tt, k, cell, match, placed) in enumerate(flat):
        p = vocab.proto[tt]
        # Pinned orbits get height 0. The network has MAX_ORB height slots, only the first len(p.heights) are used.
        rec = vocab.decode(tt, *cell, np.where(p.pinned, 0.0, H[n, : len(p.heights)]), D["records"][idx[j]]["formula"])
        out[j].append(
            dict(
                rec=rec,
                score=float(sc),
                type=int(tt),
                k=int(k),
                match=float(match),
                prob=float(P[j, tt]),
                placed=placed,
            )
        )
    return out


def load_networks(names, device="cuda"):
    """Returns (networks, training data, vocabulary of structure types, tile tables). The vocabulary must be
    made from the same crystals the networks were trained on, so every network remembers its held-out groups."""
    D = prepare.build("train", device=device)
    saved = [torch.load(guess.NETWORKS / f"{n}.pt", map_location=device) for n in names]
    held = {tuple(s["args"].get("held_out", ("val",))) for s in saved}
    assert len(held) == 1, f"these networks were trained on different crystals, do not mix them: {held}"
    # pattern names from symmetry.encode_joined() and pattern descriptions (patterns.py), as train.py saves them
    assert all(s["args"].get("version") == 3 for s in saved), "this network was not made by train.py. Train it again"
    D = prepare.joined_names(D)
    vocab = S.Vocabulary([D["reduced"][i] for i in groups.training_crystals(D["records"], held.pop())], S.encode_joined)
    models = []
    for s in saved:
        m = StemSym(
            type_tables(vocab, True),
            use_parts=True,
            use_tile=not s["args"]["no_tile"],
            tile_channels=s["args"]["channels"],
            use_facts=s["args"].get("facts", False),
        ).to(device)
        m.load_state_dict(s["model"])
        m.eval()
        models.append(m)
    return models, D, vocab, tile_permutations(prepare.TILE).to(device)


def propose(names, group="val", keep=3, top=5, weight=20.0, device="cuda"):
    """names: the networks to average. group: "val", "fresh" or "test". Returns the list of images (see guess.py)."""
    models, D, vocab, perms = load_networks(names, device)
    if group == "test":
        D = {k: v for k, v in prepare.build("test", device=device).items() if k != "reduced"}
        idx = np.arange(len(D["records"]))  # the true patterns are left out
    else:
        idx = np.array([i for i, r in enumerate(D["records"]) if groups.group_of(r["id"]) == group])
    X = tensors(D, vocab, device)
    found = candidates(models, X, D, vocab, perms, idx, top=top, weight=weight, keep=keep, device=device)
    return guess.check(
        [
            dict(
                id=D["records"][i]["id"],
                formula=D["records"][i]["formula"],
                tile=D["tiles"][i, 0],
                found=D["found"][i],
                guesses=g,
            )
            for i, g in zip(idx, found)
        ]
    )
