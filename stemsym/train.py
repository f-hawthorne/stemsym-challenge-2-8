"""Trains one network.

usage: python -m stemsym.train --out NAME [--seed 0] [--epochs 150] [--held-out val fresh] [--facts]

The crystals of the held-out groups are never used for training (see groups.py). --facts is a switch, off by default:
the network also gets textbook facts about the elements of the formula (column, size, ...). The network is saved in
networks/NAME.pt and remembers how it was trained, so run.py needs no switch.
"""

import argparse, json, time
import numpy as np
import torch
import torch.nn.functional as F
from . import fold, groups, guess, prepare, score, symmetry as S
from .dataset import tensors, take
from .model import StemSym, type_tables, tile_permutations, MAX_ORB

# folder where trained networks are saved
RUNS = guess.NETWORKS


def augment(X, perms):
    """Random equivalent choice of axes and origin. Changes nothing physical.

    X: a batch from dataset.tensors(). perms: from model.tile_permutations(). Returns X with the tiles redrawn."""
    B, C, n, _ = X["tile"].shape
    # for every tile one of the axis changes that leave its cell looking the same, drawn at random
    u = torch.multinomial(X["sym"].float(), 1)[:, 0]
    tile = torch.gather(X["tile"].flatten(2), 2, perms[u][:, None].expand(-1, C, -1)).view(B, C, n, n)
    # a random new origin: the tile wraps around, so rolling it moves the origin
    dx, dy = np.random.randint(n, size=2)
    return {**X, "tile": torch.roll(tile, (int(dx), int(dy)), (2, 3))}


@torch.no_grad()
def predict_probs(model, X, perms, batch=256):
    """Frame averaging: mean prediction over every equivalent choice of axes.

    Returns, per example, the probability of every pattern [N, T], of k = 1 to 4 [N, 4], and the shared vector g
    [N, d], each averaged over the axis changes that leave the cell of that example looking the same."""
    model.eval()
    n = len(X["type"])
    P, K, G = [], [], []
    for s in range(0, n, batch):
        Xb = take(X, slice(s, s + batch))
        B, C, m, _ = Xb["tile"].shape
        p = k = g = 0
        # w[i, u] = 1 if axis change u is a symmetry of the cell of example i, else 0
        w = Xb["sym"].float()
        for u in torch.nonzero(Xb["sym"].any(0))[:, 0]:
            tile = torch.gather(Xb["tile"].flatten(2), 2, perms[u][None, None].expand(B, C, -1)).view(B, C, m, m)
            logits, klog, gg, e = model(tile, Xb["cell"], Xb["el"], Xb["frac"], Xb["compat"])
            wu = w[:, u, None]
            p = p + wu * logits.softmax(-1)
            k = k + wu * klog.softmax(-1)
            g = g + wu * gg
        tot = w.sum(1, keepdim=True)
        P.append(p / tot)
        K.append(k / tot)
        G.append(g / tot)
    return torch.cat(P), torch.cat(K), torch.cat(G)


@torch.no_grad()
def predict_structures(model, X, D, vocab, perms, idx):
    """Full prediction for the examples idx of D: type, cell, heights, then the complete structure.

    Uses only the most likely pattern. Returns (crystals, pattern number per example, k per example (0 where the image
    showed no cell), pattern probabilities [N, T])."""
    Xi = take(X, torch.as_tensor(idx, device=X["tile"].device))
    P, K, G = predict_probs(model, Xi, perms)
    t = P.argmax(1)
    cells, ks = [], []
    for j, i in enumerate(idx):
        p = vocab.proto[int(t[j])]
        # no cell found in the image: take the cell of the template
        if not D["has_tile"][i]:
            cells.append((p.a, p.b, p.gamma))
            ks.append(0)
            continue
        # for k = 1 to 4: (a, b, gamma, shape mismatch with the template, k)
        opts = [fold.build_cell(D["found"][i], k, (p.b / p.a, p.gamma)) + (k,) for k in (1, 2, 3, 4)]
        # score of each k: ln p(k) - 8 x shape mismatch
        best = max(
            opts, key=lambda o: np.log(float(K[j, o[4] - 1]) + 1e-6) - 8.0 * o[3]
        )  # likely size factor that also fits the type's cell shape
        cells.append(best[:3])
        ks.append(best[4])
    cell_t = torch.as_tensor(np.array(cells), dtype=torch.float32, device=G.device)
    e = model.elements(Xi["el"])
    H = model.heights(G, e, t, cell_t).cpu().numpy()
    out = []
    for j, i in enumerate(idx):
        tt = int(t[j])
        p = vocab.proto[tt]
        # orbits that the symmetry fixes to the middle plane get height 0
        h = np.where(p.pinned, 0.0, H[j, : len(p.heights)])
        out.append(vocab.decode(tt, *cells[j], h, D["records"][i]["formula"]))
    return out, t.cpu().numpy(), np.array(ks), P.cpu().numpy()


def smooth_ce(logits, target, compatible, eps=0.05):
    """Cross-entropy with label smoothing spread only over the types the formula allows.

    logits [B, T], target [B] pattern numbers, compatible [B, T] bool. eps: share of the target spread over the
    allowed patterns. Returns the mean loss."""
    logp = logits.log_softmax(-1)
    n = compatible.sum(1).clamp(min=1)
    spread = -(logp * compatible).sum(1) / n
    return ((1 - eps) * F.nll_loss(logp, target, reduction="none") + eps * spread).mean()


@torch.no_grad()
def evaluate(model, X, D, vocab, perms, idx, tag="val"):
    """Scores the network on the examples idx: pattern right in the first and in the first three, k right, height
    error with the true pattern and cell given (and the error of the template's heights, for comparison), and the
    numbers of the leaderboard's matcher. Returns a dict whose keys start with tag."""
    preds, t, ks, P = predict_structures(model, X, D, vocab, perms, idx)
    true_t = X["type"][idx].cpu().numpy()
    true_k = D["k"][idx]
    top3 = np.argsort(-P, 1)[:, :3]
    s = score.score(preds, [D["records"][i] for i in idx])
    # distance in Angstrom per crystal, nan where the matcher found no match
    ang = np.array([o[1] if o[1] is not None else np.nan for o in s["detail"]])
    # heights with the true type and true cell given (only crystals whose pattern is in the list)
    known = np.where(true_t >= 0)[0]
    Xi = take(X, torch.as_tensor(np.asarray(idx)[known], device=X["tile"].device))
    _, _, G = predict_probs(model, Xi, perms)
    H = model.heights(G, model.elements(Xi["el"]), Xi["type"], Xi["true_cell"])
    free = Xi["free"]
    # the heights of the template of the true pattern, padded to MAX_ORB
    proto_h = torch.stack(
        [
            torch.as_tensor(
                np.pad(vocab.proto[int(q)].heights, (0, MAX_ORB - len(vocab.proto[int(q)].heights))),
                dtype=torch.float32,
            )
            for q in Xi["type"]
        ]
    ).to(H.device)
    return {
        f"{tag}_type_top1": float((t == true_t).mean()),
        f"{tag}_type_top3": float((top3 == true_t[:, None]).any(1).mean()),
        f"{tag}_k_acc": float((ks == true_k)[true_k > 0].mean()),
        f"{tag}_height_MAE": float((H - Xi["heights"]).abs()[free].mean()),
        f"{tag}_height_MAE_prototype": float((proto_h - Xi["heights"]).abs()[free].mean()),
        f"{tag}_matched": s["matched"],
        f"{tag}_n": s["n"],
        f"{tag}_rmse": s["rmse"],
        f"{tag}_rmse_A": s["rmse_A"],
        f"{tag}_median_A": float(np.nanmedian(ang)),
        f"{tag}_under_0.1A": float(np.mean(ang < 0.1)),
        f"{tag}_a_MAE": s["a_MAE"],
    }


def main(argv=None):
    """Trains one network with the arguments of the command line (see the top of this file), checks it on the group
    val every 25 epochs, and saves it in networks/NAME.pt with its log in networks/NAME.json. Returns the last check."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=150)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--batch", type=int, default=128)
    # --no-tile: the network does not see the image, only the formula and the cell. --channels 1: only the mean of the
    # folded image, without its spread.
    ap.add_argument("--no-tile", action="store_true")
    ap.add_argument("--channels", type=int, default=2)
    ap.add_argument("--out", default="run")
    ap.add_argument("--facts", action="store_true")
    ap.add_argument("--held-out", nargs="+", default=["val", "fresh"])
    a = ap.parse_args(argv)
    torch.manual_seed(a.seed)
    np.random.seed(a.seed)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    D = prepare.build("train", device=dev)
    held = tuple(a.held_out)
    # fit: the crystals the network learns from. val: the group val, used only for the printed checks.
    fit, val = groups.training_crystals(D["records"], held), np.where(D["val"])[0]
    D = prepare.joined_names(D)
    vocab = S.Vocabulary([D["reduced"][i] for i in fit], S.encode_joined)
    X = tensors(D, vocab, dev)
    X_fit = take(X, torch.as_tensor(fit, device=dev))
    n_fit = len(X_fit["type"])
    perms = tile_permutations(prepare.TILE).to(dev)
    model = StemSym(type_tables(vocab), use_tile=not a.no_tile, tile_channels=a.channels, use_facts=a.facts).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=0.05)
    # the learning rate rises during the first 10% of the steps and then falls towards zero
    steps = a.epochs * int(np.ceil(n_fit / a.batch))
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, a.lr, total_steps=steps, pct_start=0.1)
    print(
        f"{sum(p.numel() for p in model.parameters()) / 1e6:.2f}M parameters | {len(vocab)} types | training crystals {n_fit} val {len(val)}",
        flush=True,
    )
    fast = dev == "cuda" and torch.cuda.is_bf16_supported(
        including_emulation=False
    )  # half precision only where the GPU really has it
    t0 = time.time()
    log = []
    for ep in range(a.epochs):
        model.train()
        tot = np.zeros(3)
        if ep == 1:
            print(f"first round took {time.time() - t0:.1f}s", flush=True)
        for b in torch.randperm(n_fit, device=dev).split(a.batch):
            Xb = augment(take(X_fit, b), perms)
            with torch.autocast(dev, dtype=torch.bfloat16, enabled=fast):
                logits, klog, g, e = model(Xb["tile"], Xb["cell"], Xb["el"], Xb["frac"], Xb["compat"])
                h = model.heights(g, e, Xb["type"], Xb["true_cell"])
            # three losses: the pattern, k (only where k is known, -1 marks unknown) and the heights (only orbits
            # whose height is not fixed by symmetry, heights in Angstrom)
            lt = smooth_ce(logits.float(), Xb["type"], Xb["compat"])
            hk = Xb["k"] >= 0
            lk = F.cross_entropy(klog.float()[hk], Xb["k"][hk])
            lh = F.smooth_l1_loss(h.float()[Xb["free"]], Xb["heights"][Xb["free"]], beta=0.1)
            loss = lt + 0.5 * lk + 2.0 * lh
            opt.zero_grad(set_to_none=True)
            loss.backward()
            # large gradients are scaled down to a total length of 2
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
            sched.step()
            tot += [lt.item(), lk.item(), lh.item()]
        if (ep + 1) % 25 == 0 or ep + 1 == a.epochs:
            r = evaluate(model, X, D, vocab, perms, val)
            log.append({"epoch": ep + 1, **r})
            # the loss is printed as roughly the mean per batch of each of its three parts
            print(
                f"ep {ep + 1:3d} {time.time() - t0:4.0f}s loss {tot / n_fit * a.batch} | type {r['val_type_top1']:.3f}/{r['val_type_top3']:.3f} k {r['val_k_acc']:.3f} "
                f"h {r['val_height_MAE']:.3f} (proto {r['val_height_MAE_prototype']:.3f}) | matched {r['val_matched']}/{r['val_n']} rmse {r['val_rmse']:.4f} "
                f"{r['val_rmse_A']:.3f}A a_MAE {r['val_a_MAE']:.3f}",
                flush=True,
            )
    RUNS.mkdir(parents=True, exist_ok=True)
    # version 3: pattern names from encode_joined() and patterns described by their parts (see propose.load_networks)
    torch.save({"model": model.state_dict(), "args": {**vars(a), "held_out": held, "version": 3}}, RUNS / f"{a.out}.pt")
    json.dump({"args": vars(a), "log": log}, open(RUNS / f"{a.out}.json", "w"), indent=1)
    return log[-1]


if __name__ == "__main__":
    main()
