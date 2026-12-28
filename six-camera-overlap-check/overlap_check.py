#!/usr/bin/env python3
"""Overlap between the six cameras at chosen moments, by place recognition.

For each chosen moment the six frames (one per camera, lined up by time) are described by
each method and compared with each other: a 6x6 similarity per moment. That is set against
the overlap the calibration gives for the same camera pairs. No database, no retrieval:
only the six frames of each moment are compared, so this runs in a few minutes.

  python overlap_check.py SESSION                        # 20 moments spread over the take
  python overlap_check.py SESSION --at 585               # one moment (seconds after camera 1's first frame)
  python overlap_check.py SESSION --at 120,585,900 --methods megaloc,patchnetvlad
  python overlap_check.py SESSION --moments 60

Without --at, moments are taken near the start of 30-second pieces, where decoding is quick.

Output in --out (default overlap_out/)
  overlap.csv   one row per moment and camera pair: calibrated overlap and every method's similarity
  overlap.md    per method: agreement with the calibration, and the mean 6x6 similarity
  overlap.png   the calibrated overlap next to each method's mean similarity

Read per method
  rank corr     do the 15 pair similarities of a moment order like the calibrated overlaps (1 = same order)
  partner       how often a camera's most similar camera is the one it overlaps most
  weakest pair  how often the least-overlapping pair (the two side cameras) is also the least similar
  agree         share of (moment, pair) decisions "overlap / no overlap" matching the calibration,
                at the similarity threshold that agrees best (also printed)

bow and vlad learn their dictionary from the chosen frames, so they need many moments to mean much.
"""
from __future__ import annotations

import argparse
import csv
import os
import sys
import traceback

import numpy as np

import sixcam
from vpr_benchmark import Ctx, cache_frames
from vpr_methods import LABELS, METHODS

DEFAULT = "netvlad,patchnetvlad,eigenplaces,salad,boq,megaloc"


def pick(session, args):
    pulse, rows, t_ns = session.aligned(only_downloaded=True)
    if len(pulse) == 0:
        sys.exit("no moment has all six videos on disk; download the session first")
    sec = (t_ns - session.t0_ns) / 1e9
    if args.at:
        idx = sorted({int(np.argmin(np.abs(sec - a))) for a in args.at})
    else:
        # frames to decode before reaching the moment (from the start of its piece), worst camera
        cost = np.zeros(len(pulse), dtype=np.int64)
        for c in sixcam.CAMS:
            f = rows[:, c - 1]
            cost = np.maximum(cost, f - session.piece_first[c][session.piece_of(c, f)])
        edges = np.linspace(sec[0], sec[-1], args.moments + 1)
        idx = []
        for a, b in zip(edges[:-1], edges[1:]):
            inside = np.flatnonzero((sec >= a) & (sec <= b))
            if len(inside):
                idx.append(int(inside[np.argmin(cost[inside])]))
        idx = sorted(set(idx))
    idx = np.array(idx)
    return pulse[idx], rows[idx], sec[idx]


def measures(same, overlap, thr):
    """same [T,6,6] similarity, overlap [6,6] calibrated. Returns dict of agreement figures."""
    iu = np.triu_indices(6, 1)
    sym_ov = np.minimum(overlap, overlap.T)
    ov = sym_ov[iu]
    sim = ((same + same.transpose(0, 2, 1)) / 2)[:, iu[0], iu[1]]          # [T, 15]
    rank_ov = np.argsort(np.argsort(ov)).astype(float)
    rank_sim = np.argsort(np.argsort(sim, axis=1), axis=1).astype(float)
    a, b = rank_sim - rank_sim.mean(1, keepdims=True), rank_ov - rank_ov.mean()
    out = {"rank_corr": float(np.mean((a * b).sum(1) / (np.sqrt((a * a).sum(1)) * np.sqrt((b * b).sum()))))}
    eye = np.eye(6, dtype=bool)
    truth = np.where(eye, -np.inf, overlap).argmax(1)
    out["partner"] = float(np.mean(np.where(eye[None], -np.inf, same).argmax(2) == truth[None]))
    out["weakest_pair"] = float(np.mean(sim.argmin(1) == ov.argmin()))
    label = np.broadcast_to((ov >= thr)[None], sim.shape)
    best = (-1.0, 0.0)
    for cut in np.unique(sim):
        acc = float(np.mean((sim >= cut) == label))
        if acc > best[0]:
            best = (acc, float(cut))
    out["agree"], out["threshold"] = best
    out["called_overlapping"] = (sim >= best[1]).mean(0)                    # per pair, share of moments
    out["sim"] = sim
    out["mean"] = same.mean(0)
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("session")
    ap.add_argument("--out", default="overlap_out")
    ap.add_argument("--at", default="", type=lambda s: [float(v) for v in s.split(",") if v],
                    help="moments in seconds after camera 1's first frame, comma separated")
    ap.add_argument("--moments", type=int, default=20, help="how many moments when --at is not given")
    ap.add_argument("--methods", default=DEFAULT, help="comma separated: " + ", ".join(METHODS))
    ap.add_argument("--overlap-thr", type=float, default=0.3,
                    help="two cameras overlap if each sees at least this share of the other's picture")
    ap.add_argument("--overlap-depth", type=float, default=1.0, help="scene distance in metres; 0 = far away")
    ap.add_argument("--width", type=int, default=960)
    ap.add_argument("--as-recorded", dest="upright", action="store_false",
                    help="do not turn the two side cameras upright")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--weights-dir", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "weights"))
    args = ap.parse_args()
    args.rerank, args.max_patch_gb = 0, 12.0       # Patch-NetVLAD: only the same-moment patch scores
    names = [n.strip() for n in args.methods.split(",") if n.strip()]
    unknown = [n for n in names if n not in METHODS]
    if unknown:
        sys.exit(f"unknown method(s) {unknown}; choose from {list(METHODS)}")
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
    pulse, rows, sec = pick(session, args)
    paths = cache_frames(session, pulse, rows, args, turns)
    t_count = len(pulse)
    ctx = Ctx(args, t_count, np.eye(t_count, dtype=bool))
    iu = np.triu_indices(6, 1)
    sym_ov = np.minimum(overlap, overlap.T)[iu]
    pairs = [f"{i + 1}-{j + 1}" for i, j in zip(*iu)]
    print(f"device {args.device}; {t_count} moments: " + " ".join(f"{s:.0f}" for s in sec) + " s")

    results = {}
    for name in names:
        print(f"\n== {LABELS[name]}", flush=True)
        try:
            out = METHODS[name](paths, ctx)
            if "same" in out:
                same = out["same"]
            else:
                d = out["desc"].reshape(t_count, 6, -1)
                same = np.einsum("tid,tjd->tij", d, d)
            results[name] = measures(same, overlap, args.overlap_thr)
            r = results[name]
            print(f"  rank corr {r['rank_corr']:.3f}, partner {100 * r['partner']:.0f} %, "
                  f"weakest pair found {100 * r['weakest_pair']:.0f} %, agree {100 * r['agree']:.1f} %")
        except Exception as e:
            traceback.print_exc()
            print(f"  failed: {type(e).__name__}: {e}")
    good = list(results)
    if not good:
        sys.exit("no method ran")

    with open(os.path.join(args.out, "overlap.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["seconds", "pulse", "pair", "calibrated_overlap", "overlapping"] + good)
        for t in range(t_count):
            for k, pair in enumerate(pairs):
                w.writerow([f"{sec[t]:.3f}", int(pulse[t]), pair, f"{sym_ov[k]:.3f}",
                            int(sym_ov[k] >= args.overlap_thr)] + [f"{results[n]['sim'][t, k]:.4f}" for n in good])

    lines = [f"# Overlap between the six cameras: {os.path.basename(session.root)}", "",
             f"{t_count} moments ({', '.join(f'{s:.0f}' for s in sec)} s), "
             f"{'upright' if args.upright else 'as recorded'}. Overlapping = both cameras see >= "
             f"{args.overlap_thr:.0%} of each other, scene at {args.overlap_depth or 'far'} m.", "",
             "| method | rank corr | partner % | weakest pair % | agree % | threshold |", "|---|---|---|---|---|---|"]
    for n in good:
        r = results[n]
        lines.append(f"| {LABELS[n]} | {r['rank_corr']:.3f} | {100 * r['partner']:.0f} | "
                     f"{100 * r['weakest_pair']:.0f} | {100 * r['agree']:.1f} | {r['threshold']:.3f} |")
    lines += ["", "## Per camera pair: calibrated overlap, then mean similarity "
                  "(share of moments called overlapping)", "",
              "| pair | calibrated | " + " | ".join(LABELS[n] for n in good) + " |", "|---|---|" + "---|" * len(good)]
    for k in np.argsort(-sym_ov):
        cells = [f"{results[n]['sim'][:, k].mean():.3f} ({100 * results[n]['called_overlapping'][k]:.0f} %)" for n in good]
        lines.append(f"| {pairs[k]} | {sym_ov[k]:.2f} | " + " | ".join(cells) + " |")
    text = "\n".join(lines) + "\n"
    with open(os.path.join(args.out, "overlap.md"), "w") as f:
        f.write(text)
    print("\n" + text)

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    panels = [("calibrated overlap (row seen by column)", overlap, 0.0, 1.0)]
    for n in good:
        m = results[n]["mean"].astype(float)
        off = m[~np.eye(6, dtype=bool)]
        panels.append((f"{LABELS[n]}: mean similarity", m, float(off.min()), float(off.max())))
    ncol = min(3, len(panels))
    nrow = -(-len(panels) // ncol)
    fig, axes = plt.subplots(nrow, ncol, figsize=(4.6 * ncol, 4.3 * nrow), squeeze=False)
    for ax in axes.ravel():
        ax.axis("off")
    for ax, (title, mat, lo, hi) in zip(axes.ravel(), panels):
        ax.axis("on")
        show = np.where(np.eye(6, dtype=bool), np.nan, mat)
        ax.imshow(show, vmin=lo, vmax=hi if hi > lo else lo + 1, cmap="viridis")
        for i in range(6):
            for j in range(6):
                if i != j:
                    dark = (mat[i, j] - lo) / max(hi - lo, 1e-9) > 0.6
                    ax.text(j, i, f"{mat[i, j]:.2f}", ha="center", va="center", fontsize=8,
                            color="black" if dark else "white")
        ax.set_xticks(range(6), [f"cam{c}" for c in sixcam.CAMS], fontsize=8)
        ax.set_yticks(range(6), [f"cam{c}" for c in sixcam.CAMS], fontsize=8)
        ax.set_title(title, fontsize=10)
    fig.suptitle(f"Six cameras at the same moment, {t_count} moments (each panel on its own colour scale)", fontsize=12)
    fig.tight_layout()
    fig.savefig(os.path.join(args.out, "overlap.png"), dpi=130)
    print("wrote", os.path.join(args.out, "overlap.csv"), "overlap.md", "overlap.png")


if __name__ == "__main__":
    main()
