#!/usr/bin/env python3
"""Benchmark place-recognition methods on the six cameras of a Super 6 take.

Question: given a frame of one camera, can a method find the frame another camera took at
the same moment, and do its scores agree with how much the two cameras really overlap?

Ground truth needs no labels: the six cameras are fixed to one cap, so at one moment their
overlap is known from calibration.json (sixcam.overlap_matrix).

Measures, per method
  pair R@K   query = camera i at moment t, database = every sampled frame of camera j.
             Hit if the frame of the same moment is in the top K. Frames closer than --guard
             seconds to t are left out of the database (they show nearly the same thing).
             Reported as a 6x6 matrix and averaged over the pairs that overlap (>= --overlap-thr).
  rig R@K    database = all frames of the five other cameras. Hit if a same-moment frame of
             an overlapping camera is in the top K.
  rank corr  Spearman correlation, over the 15 camera pairs of one moment, between the
             method's similarity and the calibrated overlap; averaged over moments.
  partner    how often the most similar other camera at a moment is the one with the most overlap.
  AUC        same-moment similarity separating overlapping from non-overlapping pairs.

Caveat: a place the wearer comes back to later counts as a miss, since the take has no poses.
This lowers every method's R@K alike.

Run
  python vpr_benchmark.py /workspace/prateeth/six-cam-data/session1 --out vpr_out_s1
  python vpr_benchmark.py SESSION --smoke          # 12 moments, to check everything loads
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
import traceback

import cv2
import numpy as np

import sixcam
from vpr_methods import LABELS, METHODS


class Ctx:
    def __init__(self, args, n_moments, allowed):
        self.device = args.device
        self.batch = args.batch
        self.weights_dir = args.weights_dir
        self.rerank = args.rerank
        self.max_patch_gb = args.max_patch_gb
        self.n_moments = n_moments
        self.allowed = allowed          # [T, T] bool: may moment b be in the database for query moment a
        self.shared = {}

    @staticmethod
    def progress(items, label):
        items = list(items)
        step = max(1, len(items) // 10)
        t0 = time.time()
        for i, item in enumerate(items):
            if i and i % step == 0:
                print(f"    {label}: {i}/{len(items)}  {time.time() - t0:.0f} s", flush=True)
            yield item


def pick_moments(session, args):
    pulse, rows, t_ns = session.aligned(only_downloaded=True)
    if len(pulse) == 0:
        sys.exit("no moment has all six videos on disk; download the session first")
    sec = (t_ns - session.t0_ns) / 1e9
    keep = (sec >= args.start) & (sec <= (args.end if args.end else np.inf))
    pulse, rows, sec = pulse[keep], rows[keep], sec[keep]
    stride = max(1, int(round(args.every * sixcam.FPS)))
    slot = (pulse - pulse[0]) // stride
    first = np.ones(len(pulse), bool)
    first[1:] = slot[1:] != slot[:-1]
    pulse, rows, sec = pulse[first], rows[first], sec[first]
    if args.max_moments and len(pulse) > args.max_moments:
        idx = np.linspace(0, len(pulse) - 1, args.max_moments).astype(int)
        pulse, rows, sec = pulse[idx], rows[idx], sec[idx]
    return pulse, rows, sec


def cache_frames(session, pulse, rows, args, turns):
    """Decode the sampled frames once, shrink, turn upright, save as JPEG. Returns paths [T*6]."""
    tag = f"frames_w{args.width}_{'upright' if args.upright else 'asrecorded'}"
    folder = os.path.join(args.out, tag)
    os.makedirs(folder, exist_ok=True)
    paths = [[os.path.join(folder, f"{int(p):08d}_cam{c}.jpg") for c in sixcam.CAMS] for p in pulse]
    todo = sum(not os.path.isfile(x) for row in paths for x in row)
    print(f"frames: {len(pulse)} moments x 6 cameras, {todo} to decode into {folder}")
    t0 = time.time()
    for ci, c in enumerate(sixcam.CAMS):
        for m in range(len(pulse)):
            if os.path.isfile(paths[m][ci]):
                continue
            img = session.read(c, rows[m, ci])
            h = int(round(img.shape[0] * args.width / img.shape[1]))
            img = cv2.resize(img, (args.width, h), interpolation=cv2.INTER_AREA)
            img = np.ascontiguousarray(np.rot90(img, turns[c]))
            tmp = paths[m][ci] + ".tmp.jpg"
            cv2.imwrite(tmp, img, [cv2.IMWRITE_JPEG_QUALITY, 95])
            os.replace(tmp, paths[m][ci])
        if todo:
            print(f"  camera {c} done, {time.time() - t0:.0f} s", flush=True)
    session.close()
    return [x for row in paths for x in row]


def evaluate(sim, same, overlap, allowed, ks, thr):
    """sim [T*6, T*6] (index = moment*6 + camera), same [T,6,6] same-moment similarity."""
    t_count = allowed.shape[0]
    s4 = sim.reshape(t_count, 6, t_count, 6)
    if same is None:
        same = s4[np.arange(t_count), :, np.arange(t_count), :]
    sym_overlap = np.minimum(overlap, overlap.T)
    positive = (sym_overlap >= thr) & ~np.eye(6, dtype=bool)
    res = {}

    # pair R@K: camera i -> camera j
    pair = {k: np.full((6, 6), np.nan) for k in ks}
    for i in range(6):
        for j in range(6):
            if i == j:
                continue
            s = np.where(allowed, s4[:, i, :, j], -np.inf)
            rank = (s > np.diag(s)[:, None]).sum(1)
            for k in ks:
                pair[k][i, j] = float(np.mean(rank < k))
    for k in ks:
        res[f"pair_R@{k}"] = float(np.nanmean(pair[k][positive])) if positive.any() else float("nan")
        res[f"pair_R@{k}_matrix"] = pair[k].tolist()
    negative = ~positive & ~np.eye(6, dtype=bool)
    res["pair_R@1_non_overlapping"] = float(np.nanmean(pair[ks[0]][negative])) if negative.any() else None

    # rig R@K: camera i -> all five other cameras
    hits = {k: [] for k in ks}
    for i in range(6):
        if not positive[i].any():
            continue
        s = np.where(allowed[:, :, None], s4[:, i, :, :], -np.inf).copy()   # [T, T, 6]
        s[:, :, i] = -np.inf
        best = np.where(positive[i][None, :], s[np.arange(t_count), np.arange(t_count), :], -np.inf).max(1)
        rank = (s > best[:, None, None]).sum((1, 2))
        for k in ks:
            hits[k].append(rank < k)
    for k in ks:
        res[f"rig_R@{k}"] = float(np.mean(np.concatenate(hits[k]))) if hits[k] else float("nan")

    # agreement with the calibrated overlap at the same moment
    iu = np.triu_indices(6, 1)
    sym_sim = ((same + same.transpose(0, 2, 1)) / 2)[:, iu[0], iu[1]]       # [T, 15]
    ov = sym_overlap[iu]
    rank_ov = np.argsort(np.argsort(ov)).astype(float)
    rank_sim = np.argsort(np.argsort(sym_sim, axis=1), axis=1).astype(float)
    a = rank_sim - rank_sim.mean(1, keepdims=True)
    b = rank_ov - rank_ov.mean()
    res["overlap_rank_corr"] = float(np.mean((a * b).sum(1) / (np.sqrt((a * a).sum(1)) * np.sqrt((b * b).sum()))))
    masked = np.where(np.eye(6, dtype=bool)[None], -np.inf, same)
    truth = np.where(np.eye(6, dtype=bool), -np.inf, overlap).argmax(1)
    res["best_partner_acc"] = float(np.mean(masked.argmax(2) == truth[None, :]))
    labels = np.broadcast_to(positive[iu][None, :], sym_sim.shape).ravel()
    if labels.any() and not labels.all():
        from sklearn.metrics import roc_auc_score
        res["overlap_auc"] = float(roc_auc_score(labels, sym_sim.ravel()))
    else:
        res["overlap_auc"] = None
    res["same_moment_similarity_mean"] = same.mean(0).tolist()
    return res


def write_report(results, overlap, args, info):
    ks = args.ks
    cols = ([f"pair R@{k}" for k in ks] + [f"rig R@{k}" for k in ks]
            + ["rank corr", "partner", "AUC", "dim", "ms/img"])
    lines = ["| method | " + " | ".join(cols) + " |", "|" + "---|" * (len(cols) + 1)]
    for name, r in results.items():
        if "error" in r:
            lines.append(f"| {LABELS[name]} | failed: {r['error']} |" + " |" * (len(cols) - 1))
            continue
        auc = "n/a" if r["overlap_auc"] is None else f"{r['overlap_auc']:.3f}"
        vals = ([f"{100 * r[f'pair_R@{k}']:.1f}" for k in ks] + [f"{100 * r[f'rig_R@{k}']:.1f}" for k in ks]
                + [f"{r['overlap_rank_corr']:.3f}", f"{100 * r['best_partner_acc']:.1f}", auc,
                   str(r["dim"]), f"{r['ms_per_image']:.1f}"])
        lines.append(f"| {LABELS[name]} | " + " | ".join(vals) + " |")
    table = "\n".join(lines)
    text = (f"# VPR between the six cameras: {os.path.basename(info['session'])}\n\n"
            f"{info['moments']} moments ({info['first_s']:.0f} s to {info['last_s']:.0f} s, every {args.every} s), "
            f"{info['moments'] * 6} frames, {'upright' if args.upright else 'as recorded'}, guard {args.guard} s, "
            f"overlapping = both cameras see >= {args.overlap_thr:.0%} of each other "
            f"({info['positive_pairs']} of 15 pairs).\n\n{table}\n\n"
            "R@K and partner in %. pair R@K averages the overlapping camera pairs. "
            "A revisited place counts as a miss (no poses in the take).\n")
    with open(os.path.join(args.out, "results.md"), "w") as f:
        f.write(text)
    with open(os.path.join(args.out, "results.json"), "w") as f:
        json.dump({"info": info, "overlap": overlap.tolist(), "methods": results}, f, indent=1)
    print("\n" + text)

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    good = [n for n, r in results.items() if "error" not in r]
    panels = [("calibrated overlap (row seen by column)", overlap)]
    panels += [(f"{LABELS[n]}: pair R@1", np.array(results[n]["pair_R@1_matrix"], dtype=float)) for n in good]
    ncol = min(3, len(panels))
    nrow = -(-len(panels) // ncol)
    fig, axes = plt.subplots(nrow, ncol, figsize=(4.6 * ncol, 4.3 * nrow), squeeze=False)
    for ax in axes.ravel():
        ax.axis("off")
    for ax, (title, mat) in zip(axes.ravel(), panels):
        ax.axis("on")
        ax.imshow(np.nan_to_num(mat, nan=0.0), vmin=0, vmax=1, cmap="viridis")
        for i in range(6):
            for j in range(6):
                if i != j:
                    v = mat[i, j]
                    ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=8,
                            color="black" if v > 0.6 else "white")
        ax.set_xticks(range(6), [f"cam{c}" for c in sixcam.CAMS], fontsize=8)
        ax.set_yticks(range(6), [f"cam{c}" for c in sixcam.CAMS], fontsize=8)
        ax.set_title(title, fontsize=10)
    fig.suptitle("Finding the same moment in another camera (query = row, database = column)", fontsize=12)
    fig.tight_layout()
    fig.savefig(os.path.join(args.out, "benchmark.png"), dpi=130)
    print("wrote", os.path.join(args.out, "results.md"), "results.json", "benchmark.png")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("session", help="session folder, e.g. /workspace/prateeth/six-cam-data/session1")
    ap.add_argument("--out", default="vpr_out")
    ap.add_argument("--methods", default=",".join(METHODS), help="comma separated: " + ", ".join(METHODS))
    ap.add_argument("--every", type=float, default=2.0, help="seconds between sampled moments")
    ap.add_argument("--start", type=float, default=0.0, help="seconds after camera 1's first frame")
    ap.add_argument("--end", type=float, default=0.0, help="0 = to the end")
    ap.add_argument("--max-moments", type=int, default=0)
    ap.add_argument("--guard", type=float, default=10.0,
                    help="frames within this many seconds of the query are left out of the database")
    ap.add_argument("--overlap-thr", type=float, default=0.3,
                    help="two cameras overlap if each sees at least this share of the other's picture")
    ap.add_argument("--overlap-depth", type=float, default=1.0, help="scene distance in metres; 0 = far away")
    ap.add_argument("--ks", default="1,5,10", type=lambda s: [int(v) for v in s.split(",")])
    ap.add_argument("--width", type=int, default=960, help="width of the cached frames")
    ap.add_argument("--as-recorded", dest="upright", action="store_false",
                    help="do not turn the two side cameras upright")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--rerank", type=int, default=10, help="Patch-NetVLAD: candidates re-ranked per camera")
    ap.add_argument("--max-patch-gb", type=float, default=12.0, help="Patch-NetVLAD: RAM for patch descriptors")
    ap.add_argument("--weights-dir", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "weights"))
    ap.add_argument("--recompute", action="store_true", help="ignore cached descriptors")
    ap.add_argument("--smoke", action="store_true", help="12 moments only: check that every method loads and runs")
    args = ap.parse_args()

    names = [n.strip() for n in args.methods.split(",") if n.strip()]
    unknown = [n for n in names if n not in METHODS]
    if unknown:
        sys.exit(f"unknown method(s) {unknown}; choose from {list(METHODS)}")
    if args.smoke:
        args.max_moments, args.guard, args.out = 12, min(args.guard, 1.0), args.out.rstrip("/") + "_smoke"
    if args.device == "auto":
        try:
            import torch
            args.device = "cuda" if torch.cuda.is_available() else "cpu"
        except ImportError:
            args.device = "cpu"
    os.makedirs(args.out, exist_ok=True)

    session = sixcam.Session(args.session)
    if session.cams is None:
        sys.exit("calibration.json is missing from the session folder (download.sh fetches it)")
    overlap = sixcam.overlap_matrix(session.cams, args.overlap_depth or None)
    turns = sixcam.upright_turns(session.cams) if args.upright else {c: 0 for c in sixcam.CAMS}
    pulse, rows, sec = pick_moments(session, args)
    paths = cache_frames(session, pulse, rows, args, turns)
    t_count = len(pulse)
    allowed = (np.abs(sec[:, None] - sec[None, :]) > args.guard) | np.eye(t_count, dtype=bool)
    if allowed.sum(1).min() < 2:
        sys.exit(f"only {t_count} moments over {sec[-1] - sec[0]:.0f} s: with --guard {args.guard} "
                 "the database would be empty; sample more or lower --guard")
    sym = np.minimum(overlap, overlap.T)
    info = {"session": session.root, "moments": t_count, "first_s": float(sec[0]), "last_s": float(sec[-1]),
            "every_s": args.every, "guard_s": args.guard, "upright": args.upright, "device": args.device,
            "overlap_thr": args.overlap_thr,
            "positive_pairs": int(((sym >= args.overlap_thr) & ~np.eye(6, dtype=bool)).sum() // 2)}
    print(f"device {args.device}; {t_count} moments; overlapping pairs {info['positive_pairs']} of 15")

    ctx = Ctx(args, t_count, allowed)
    key = f"{t_count}_{int(pulse[0])}_{int(pulse[-1])}_{'u' if args.upright else 'r'}_w{args.width}"
    results = {}
    for name in names:
        print(f"\n== {LABELS[name]}", flush=True)
        cache = os.path.join(args.out, f"cache_{name}_{key}.npz")
        try:
            if os.path.isfile(cache) and not args.recompute:
                out = dict(np.load(cache, allow_pickle=False))
                out = {k: (v.item() if v.ndim == 0 else v) for k, v in out.items()}
                print("  from cache", cache)
            else:
                out = METHODS[name](paths, ctx)
                np.savez(cache, **out)
            if "sim" in out:
                sim, same, dim = out["sim"], out.get("same"), int(out["dim"])
            else:
                sim, same, dim = out["desc"] @ out["desc"].T, None, int(out["desc"].shape[1])
            r = evaluate(sim, same, overlap, allowed, args.ks, args.overlap_thr)
            r.update(dim=dim, seconds=float(out["seconds"]),
                     ms_per_image=1000 * float(out["seconds"]) / len(paths))
            if "note" in out:
                r["note"] = str(out["note"])
            results[name] = r
            print(f"  pair R@{args.ks[0]} {100 * r[f'pair_R@{args.ks[0]}']:.1f} %, "
                  f"rig R@{args.ks[0]} {100 * r[f'rig_R@{args.ks[0]}']:.1f} %, "
                  f"rank corr {r['overlap_rank_corr']:.3f}, {r['ms_per_image']:.1f} ms/image")
        except Exception as e:  # one method failing (missing package, download) must not stop the rest
            traceback.print_exc()
            results[name] = {"error": f"{type(e).__name__}: {e}"[:300]}
    write_report(results, overlap, args, info)


if __name__ == "__main__":
    main()
