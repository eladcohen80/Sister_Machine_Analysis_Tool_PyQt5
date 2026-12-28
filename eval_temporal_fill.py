"""
Offline evaluation of temporal_fill on existing step-1 outputs (no GPU, no Cellpose).

For every corrected cell it checks, before and after the fill, whether the automatic
choice matches the correction (IoU >= GOOD_IOU), and counts:
    fixed   wrong before, right after
    broken  right before, wrong after   (the "dragged error" risk)

Usage:
    python eval_temporal_fill.py "C:/path/to/oufti"
"""
import argparse
import os
from collections import Counter

import numpy as np
import tifffile as tiff

from eval_detection import find_pairs, iou
from temporal_fill import temporal_gap_fill, compute_frame_offsets

GOOD_IOU = 0.8
SETTINGS = [
    dict(max_gap=1, anchor_iou=0.7),
    dict(max_gap=3, anchor_iou=0.7),
    dict(max_gap=1, anchor_iou=0.7, copy_missing=True),
    dict(max_gap=3, anchor_iou=0.7, copy_missing=True),
    dict(max_gap=3, anchor_iou=0.6, copy_missing=True),
]


def good_cells(backup, corr):
    res = {}
    for f in corr:
        if f not in backup:
            continue
        chosen = [c["mask"] > 0 for c in backup[f].get("chosen", []) if c.get("mask") is not None]
        for i, c in enumerate(corr[f].get("chosen", [])):
            if c.get("mask") is None:
                continue
            res[(f, i)] = max([iou(c["mask"] > 0, m) for m in chosen] or [0]) >= GOOD_IOU
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("root")
    args = ap.parse_args()
    totals = [Counter() for _ in SETTINGS]
    pairs = [p for p in find_pairs(args.root)
             if p["auto"] and p["tif"] and os.path.getmtime(p["auto"]) <= os.path.getmtime(p["corr"])]
    for n, p in enumerate(pairs):
        auto = np.load(p["auto"], allow_pickle=True).item()
        corr = np.load(p["corr"], allow_pickle=True).item()
        before = good_cells(auto, corr)
        images = tiff.imread(p["tif"])
        if images.ndim == 2:
            images = images[None]
        frames = sorted(auto)
        offsets = compute_frame_offsets([images[f] for f in frames if f < len(images)])
        if len(offsets) != len(frames):
            continue
        for s, setting in enumerate(SETTINGS):
            work = {f: {"chosen": list(d.get("chosen", [])), "all": d.get("all", [])} for f, d in auto.items()}
            repaired = temporal_gap_fill(work, offsets=offsets, **setting)
            after = good_cells(work, corr)
            t = totals[s]
            t["cells"] += len(before)
            t["wrong_before"] += sum(not v for v in before.values())
            t["wrong_after"] += sum(not v for v in after.values())
            t["fixed"] += sum((not before[k]) and after[k] for k in before)
            t["broken"] += sum(before[k] and (not after[k]) for k in before)
            t["repairs"] += len(repaired)
        print(f"[{n + 1}/{len(pairs)}] {os.path.basename(p['corr'])}", flush=True)

    print(f"\nGOOD = IoU >= {GOOD_IOU} with the corrected cell")
    for setting, t in zip(SETTINGS, totals):
        print(f"max_gap={setting['max_gap']} anchor_iou={setting['anchor_iou']} copy={setting.get('copy_missing', False)!s:5}:  "
              f"repairs={t['repairs']:5d}  wrong before={t['wrong_before']:5d}  after={t['wrong_after']:5d}  "
              f"fixed={t['fixed']:5d}  broken={t['broken']:4d}  "
              f"(errors reduced by {1 - t['wrong_after'] / max(t['wrong_before'], 1):.0%})")


if __name__ == "__main__":
    main()
