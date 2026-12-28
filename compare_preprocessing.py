"""
Compare Cellpose segmentation with the original preprocessing ("gamma") and the
per-movie percentile preprocessing ("percentile_stack"), measured against the
manually corrected cells.

It re-runs Cellpose only on selected frames and never writes into the data folders:
  * every frame where the automatic run missed a corrected cell entirely ("missed" frames)
  * a random sample of frames that needed no correction ("ok" frames), to check that
    the new preprocessing does not break what already works

For each corrected cell it reports whether some segmented cell matches it (IoU >= 0.5)
and how well (IoU).

Usage:
    python compare_preprocessing.py "C:/path/to/oufti" [--ok-frames 5] [--max-missed 30] [--out result.csv]
"""
import argparse
import csv
import os
import time

import numpy as np
import tifffile as tiff

import step1_detection as s1
from eval_detection import find_pairs, iou, MATCH_IOU

MODES = ("gamma", "percentile_stack")


def select_frames(auto, corr, ok_per_file, max_missed, rng):
    missed, ok = [], []
    for f in sorted(corr):
        if f not in auto:
            continue
        a_all = [x["mask"] > 0 for x in auto[f].get("all", []) if x.get("mask") is not None]
        a_chosen = [x["mask"] > 0 for x in auto[f].get("chosen", []) if x.get("mask") is not None]
        cells = [x["mask"] > 0 for x in corr[f].get("chosen", []) if x.get("mask") is not None]
        if not cells:
            continue
        if any(max([iou(m, y) for y in a_all] or [0]) < MATCH_IOU for m in cells):
            missed.append(f)
        elif all(max([iou(m, y) for y in a_chosen] or [0]) >= 0.999 for m in cells):
            ok.append(f)
    if len(missed) > max_missed:
        missed = sorted(rng.choice(missed, max_missed, replace=False).tolist())
    ok = sorted(rng.choice(ok, min(ok_per_file, len(ok)), replace=False).tolist()) if ok else []
    return missed, ok


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("root")
    ap.add_argument("--ok-frames", type=int, default=5, help="correct frames sampled per file")
    ap.add_argument("--max-missed", type=int, default=30, help="max missed-cell frames per file")
    ap.add_argument("--out", default=None)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    rng = np.random.default_rng(args.seed)
    model, backend = s1.create_segmentation_model()
    rows = []
    t0 = time.time()
    pairs = [p for p in find_pairs(args.root)
             if p["auto"] and p["tif"] and os.path.getmtime(p["auto"]) <= os.path.getmtime(p["corr"])]
    for i, p in enumerate(pairs):
        auto = np.load(p["auto"], allow_pickle=True).item()
        corr = np.load(p["corr"], allow_pickle=True).item()
        missed, ok = select_frames(auto, corr, args.ok_frames, args.max_missed, rng)
        if not missed and not ok:
            continue
        with tiff.TiffFile(p["tif"]) as t:
            images = t.asarray()
        if images.ndim == 2:
            images = images[None]
        stack_range = s1.compute_stack_range(images)
        name = os.path.basename(p["tif"])
        for kind, frames in (("missed", missed), ("ok", ok)):
            for f in frames:
                if f >= len(images):
                    continue
                frame = images[f]
                cells = [x["mask"] > 0 for x in corr[f]["chosen"] if x.get("mask") is not None]
                for mode in MODES:
                    s1.CONFIG["preprocessing"] = mode
                    img, norm = s1.prepare_frame_for_segmentation(frame, stack_range)
                    masks = s1.run_segmentation_eval(model, backend, img, normalize=norm)
                    found = [c["mask"] > 0 for c in s1.extract_cells(masks, frame)]
                    for ci, m in enumerate(cells):
                        best = max([iou(m, y) for y in found] or [0])
                        rows.append({"file": name, "frame": f, "kind": kind, "cell": ci, "mode": mode,
                                     "detected": int(best >= MATCH_IOU), "iou": round(best, 3)})
        print(f"[{i + 1}/{len(pairs)}] {name}: {len(missed)} missed + {len(ok)} ok frames "
              f"({time.time() - t0:.0f}s)", flush=True)

    print("\n=== Result (share of corrected cells that Cellpose segments, IoU >= 0.5) ===")
    for kind in ("missed", "ok"):
        print(f"\n{kind} frames:")
        for mode in MODES:
            r = [x for x in rows if x["kind"] == kind and x["mode"] == mode]
            if not r:
                continue
            det = np.mean([x["detected"] for x in r])
            good = [x["iou"] for x in r if x["detected"]]
            print(f"  {mode:17s} cells={len(r):5d}  detected={det:6.1%}  "
                  f"median IoU of detected={np.median(good) if good else 0:.3f}")

    if args.out:
        with open(args.out, "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)
        print(f"\nPer-cell results: {args.out}")


if __name__ == "__main__":
    main()
