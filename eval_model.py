"""
Compare the built-in Cellpose model with a fine-tuned one on the held-out test movies
(split_files.json from build_training_set.py), against the manual corrections.

Per test movie it re-segments
  * every frame where the automatic run missed a corrected cell ("missed")
  * every other frame with a correction ("other_corrected")
  * a random sample of frames that needed no correction ("ok")
with each model, using the same step-1 preprocessing and mask refinement, and reports
for every corrected cell whether a segmented cell matches it (IoU >= 0.5) and how well.

Usage:
    python eval_model.py "C:/path/to/oufti" "C:/sister_machine_software/cellpose_training" MODEL_PATH [--ok-frames 10]
"""
import argparse
import csv
import json
import os

import numpy as np
import tifffile as tiff

import step1_detection as s1
from build_training_set import frame_changed
from eval_detection import find_pairs, iou, MATCH_IOU


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("root")
    ap.add_argument("training_folder")
    ap.add_argument("model")
    ap.add_argument("--ok-frames", type=int, default=10)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    with open(os.path.join(args.training_folder, "split_files.json")) as fh:
        test_tifs = {os.path.normcase(os.path.normpath(p)) for p in json.load(fh)["test"]}
    pairs = [p for p in find_pairs(args.root)
             if p["tif"] and os.path.normcase(os.path.normpath(p["tif"])) in test_tifs]
    print(f"{len(pairs)} held-out test movies", flush=True)

    s1.CONFIG["custom_model_path"] = None
    base, backend = s1.create_segmentation_model()
    s1.CONFIG["custom_model_path"] = args.model
    tuned, _ = s1.create_segmentation_model()
    s1.CONFIG["custom_model_path"] = None
    models = {"base": base, "fine_tuned": tuned}

    rng = np.random.default_rng(args.seed)
    rows = []
    for i, p in enumerate(pairs):
        auto = np.load(p["auto"], allow_pickle=True).item()
        corr = np.load(p["corr"], allow_pickle=True).item()
        frames = [f for f in sorted(corr) if f in auto]
        kinds = {}
        for f in frames:
            if not frame_changed(auto[f], corr[f]):
                continue
            a_all = [x["mask"] > 0 for x in auto[f].get("all", []) if x.get("mask") is not None]
            cells = [x["mask"] > 0 for x in corr[f]["chosen"] if x.get("mask") is not None]
            missed = any(max([iou(m, y) for y in a_all] or [0]) < MATCH_IOU for m in cells)
            kinds[f] = "missed" if missed else "other_corrected"
        ok = [f for f in frames if f not in kinds]
        for f in rng.choice(ok, min(args.ok_frames, len(ok)), replace=False).tolist() if ok else []:
            kinds[f] = "ok"
        with tiff.TiffFile(p["tif"]) as t:
            n_pages = len(t.pages)
            for f, kind in sorted(kinds.items()):
                if f >= n_pages:
                    continue
                frame = t.pages[f].asarray()
                if frame.ndim == 3:
                    frame = frame[..., 0]
                img, norm = s1.prepare_frame_for_segmentation(frame)
                cells = [x["mask"] > 0 for x in corr[f]["chosen"] if x.get("mask") is not None]
                for name, model in models.items():
                    masks = s1.run_segmentation_eval(model, backend, img, normalize=norm)
                    found = [c["mask"] > 0 for c in s1.extract_cells(masks, frame)]
                    for ci, m in enumerate(cells):
                        best = max([iou(m, y) for y in found] or [0])
                        rows.append({"file": os.path.basename(p["tif"]), "frame": f, "kind": kind, "cell": ci,
                                     "model": name, "detected": int(best >= MATCH_IOU), "iou": round(best, 3)})
        print(f"[{i + 1}/{len(pairs)}] {os.path.basename(p['tif'])}: "
              f"{sum(k == 'missed' for k in kinds.values())} missed, "
              f"{sum(k == 'other_corrected' for k in kinds.values())} other corrected, "
              f"{sum(k == 'ok' for k in kinds.values())} ok frames", flush=True)

    print("\n=== Held-out movies: corrected cells found by the segmentation (IoU >= 0.5) ===")
    for kind in ("missed", "other_corrected", "ok"):
        print(f"\n{kind} frames:")
        for name in models:
            r = [x for x in rows if x["kind"] == kind and x["model"] == name]
            if not r:
                continue
            ious = np.array([x["iou"] for x in r])
            print(f"  {name:11s} cells={len(r):5d}  detected={np.mean(ious >= MATCH_IOU):6.1%}  "
                  f"IoU>=0.8: {np.mean(ious >= 0.8):6.1%}  median IoU={np.median(ious):.3f}")

    out = os.path.join(args.training_folder, "eval_model_results.csv")
    with open(out, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print(f"\nPer-cell results: {out}")


if __name__ == "__main__":
    main()
