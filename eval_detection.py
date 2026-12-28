"""
Compare automatic detection (step 1) with manual corrections (step 2).

Expected layout under ROOT:
    <name>/                                   original TIF files
    <name>_results/*_segmentation_data.npy    automatic output
    <name>_results/corrected_results/*_segmentation_data.npy   manually corrected

For every frame and every corrected cell it classifies the automatic result:
    ok          auto picked the same cell and the outline was not changed
    boundary    auto picked the same cell but its outline was edited (MATCH_IOU <= IoU < OK_IOU)
    wrong_pick  the right cell was segmented (in "all") but a different cell was chosen
    seg_miss    no automatically segmented cell overlaps the corrected cell well enough
    extra       auto chose a cell where the corrected frame has none

Usage:
    python eval_detection.py "C:/path/to/oufti" [--out report.csv]
"""
import argparse
import csv
import glob
import os
from collections import Counter, defaultdict

import numpy as np

OK_IOU = 0.999  # any manual edit of the outline counts as a correction
MATCH_IOU = 0.50


def iou(a, b):
    a = a > 0
    b = b > 0
    if a.shape != b.shape:
        return 0.0
    union = np.logical_or(a, b).sum()
    return float(np.logical_and(a, b).sum() / union) if union else 0.0


def best_match(mask, cells):
    best, best_iou = None, 0.0
    for c in cells:
        m = c.get("mask")
        if m is None:
            continue
        v = iou(mask, m)
        if v > best_iou:
            best, best_iou = c, v
    return best, best_iou


def side_of(cell, corrected_chosen):
    ordered = sorted(corrected_chosen, key=lambda c: c["cx"])
    if len(ordered) == 2:
        return "Left" if cell is ordered[0] else "Right"
    return "Single"


def find_pairs(root):
    pairs = []
    for corr in glob.glob(os.path.join(root, "*_results", "corrected_results", "*_segmentation_data.npy")):
        results_dir = os.path.dirname(os.path.dirname(corr))
        auto = os.path.join(results_dir, os.path.basename(corr))
        src_dir = results_dir[: -len("_results")]
        tif = os.path.join(src_dir, os.path.basename(corr).replace("_segmentation_data.npy", ""))
        pairs.append({"corr": corr, "auto": auto if os.path.exists(auto) else None,
                      "tif": tif if os.path.exists(tif) else None})
    return sorted(pairs, key=lambda p: p["corr"])


def evaluate_pair(pair):
    corr = np.load(pair["corr"], allow_pickle=True).item()
    auto = np.load(pair["auto"], allow_pickle=True).item()
    rows = []
    for frame in sorted(corr):
        if frame not in auto:
            continue
        c_chosen = [c for c in corr[frame].get("chosen", []) if c.get("mask") is not None]
        a_chosen = [c for c in auto[frame].get("chosen", []) if c.get("mask") is not None]
        a_all = [c for c in auto[frame].get("all", []) if c.get("mask") is not None]
        used = set()
        for cc in c_chosen:
            picked, picked_iou = best_match(cc["mask"], a_chosen)
            if picked is not None and picked_iou >= MATCH_IOU:
                used.add(id(picked))
                status = "ok" if picked_iou >= OK_IOU else "boundary"
                score = picked_iou
            else:
                _, any_iou = best_match(cc["mask"], a_all)
                status = "wrong_pick" if any_iou >= MATCH_IOU else "seg_miss"
                score = picked_iou
            rows.append({"frame": frame, "side": side_of(cc, c_chosen), "status": status, "iou": round(score, 3)})
        for ac in a_chosen:
            if id(ac) not in used and not c_chosen:
                rows.append({"frame": frame, "side": "-", "status": "extra", "iou": 0.0})
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("root")
    ap.add_argument("--out", default=None, help="per-frame CSV report")
    args = ap.parse_args()

    pairs = find_pairs(args.root)
    print(f"Found {len(pairs)} corrected files "
          f"({sum(p['auto'] is not None for p in pairs)} with auto output, "
          f"{sum(p['tif'] is not None for p in pairs)} with source TIF)\n")

    total = Counter()
    all_rows = []
    by_experiment = defaultdict(Counter)
    for p in pairs:
        if p["auto"] is None:
            print(f"  [skip, no auto npy] {p['corr']}")
            continue
        if os.path.getmtime(p["auto"]) > os.path.getmtime(p["corr"]):
            print(f"  [skip, auto npy is newer than the correction - step 1 was re-run] {p['corr']}")
            continue
        rows = evaluate_pair(p)
        cnt = Counter(r["status"] for r in rows)
        total.update(cnt)
        exp = os.path.basename(os.path.dirname(os.path.dirname(p["corr"])))
        by_experiment[exp].update(cnt)
        n = sum(cnt.values()) or 1
        mean_iou = np.mean([r["iou"] for r in rows if r["status"] in ("ok", "boundary")] or [0])
        name = os.path.basename(p["corr"]).replace(".tif_segmentation_data.npy", "")
        print(f"{exp[:40]:40s} {name[:32]:32s} cells={n:5d} ok={cnt['ok']/n:6.1%} "
              f"boundary={cnt['boundary']/n:6.1%} wrong_pick={cnt['wrong_pick']/n:6.1%} "
              f"seg_miss={cnt['seg_miss']/n:6.1%} extra={cnt['extra']:3d} meanIoU={mean_iou:.3f}")
        for r in rows:
            all_rows.append({"experiment": exp, "file": name, **r})

    n = sum(total.values()) or 1
    print("\n=== By experiment ===")
    for exp, cnt in by_experiment.items():
        m = sum(cnt.values()) or 1
        print(f"{exp[:60]:60s} " + "  ".join(f"{k}={cnt[k]/m:6.1%}" for k in ("ok", "boundary", "wrong_pick", "seg_miss")))
    print("\n=== Overall ===")
    for k in ("ok", "boundary", "wrong_pick", "seg_miss", "extra"):
        print(f"  {k:11s} {total[k]:7d}  ({total[k]/n:6.1%})")

    if args.out:
        with open(args.out, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=["experiment", "file", "frame", "side", "status", "iou"])
            w.writeheader()
            w.writerows(all_rows)
        print(f"\nPer-frame report: {args.out}")


if __name__ == "__main__":
    main()
