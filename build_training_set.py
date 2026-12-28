"""
Build a Cellpose training set from the manual corrections.

For every corrected movie (see eval_detection.find_pairs) it takes
  * every frame where the correction differs from the automatic result
  * a random sample of frames that needed no correction (so the model keeps what it does well)

Image: the frame exactly as step 1 feeds it to Cellpose (adjust_gamma), cropped to the
top of the channel (down to the lower edge of the two chosen cells + a margin), where the
labels are reliable.
Labels: the automatically segmented cells ("all"), with every manually corrected cell
painted over them; automatic cells that overlap a corrected cell are removed first.

Movies are split into train / test by file (never by frame, since neighbouring frames are
almost identical), about TEST_FRACTION of each experiment going to test.

Usage:
    python build_training_set.py "C:/path/to/oufti" "C:/path/to/output_folder" [--ok-per-file 15]
"""
import argparse
import hashlib
import json
import os

import numpy as np
import tifffile as tiff

from eval_detection import find_pairs, iou
from step1_detection import adjust_gamma

TEST_FRACTION = 0.2
BOTTOM_MARGIN = 48


def is_test(name):
    h = int(hashlib.md5(name.encode("utf-8")).hexdigest(), 16)
    return (h % 1000) / 1000.0 < TEST_FRACTION


def frame_changed(auto_f, corr_f):
    a = [c["mask"] > 0 for c in auto_f.get("chosen", []) if c.get("mask") is not None]
    c = [x["mask"] > 0 for x in corr_f.get("chosen", []) if x.get("mask") is not None]
    if len(a) != len(c):
        return True
    return any(max([iou(m, y) for y in a] or [0]) < 0.999 for m in c)


def make_label(auto_f, corr_f, shape):
    corrected = [x["mask"] > 0 for x in corr_f.get("chosen", []) if x.get("mask") is not None]
    label = np.zeros(shape, dtype=np.int32)
    n = 0
    for c in auto_f.get("all", []):
        m = c.get("mask")
        if m is None or m.shape != shape:
            continue
        m = m > 0
        if any(np.logical_and(m, k).sum() > 0.1 * min(m.sum(), k.sum()) for k in corrected):
            continue
        n += 1
        label[m & (label == 0)] = n
    for k in corrected:
        n += 1
        label[k] = n
    return label, corrected


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("root")
    ap.add_argument("out")
    ap.add_argument("--ok-per-file", type=int, default=15)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    rng = np.random.default_rng(args.seed)

    data = {"train": {"images": [], "labels": [], "meta": []}, "test": {"images": [], "labels": [], "meta": []}}
    split_files = {"train": [], "test": []}
    pairs = [p for p in find_pairs(args.root) if p["auto"] and p["tif"]]
    for i, p in enumerate(pairs):
        exp = os.path.basename(os.path.dirname(os.path.dirname(p["corr"])))
        name = os.path.basename(p["tif"])
        split = "test" if is_test(exp + "/" + name) else "train"
        split_files[split].append(p["tif"])
        if split == "test":
            print(f"[{i + 1}/{len(pairs)}] {name}: held out for test", flush=True)
            continue
        auto = np.load(p["auto"], allow_pickle=True).item()
        corr = np.load(p["corr"], allow_pickle=True).item()
        frames = [f for f in sorted(corr) if f in auto]
        changed = [f for f in frames if frame_changed(auto[f], corr[f])]
        ok = [f for f in frames if f not in set(changed)]
        ok = rng.choice(ok, min(args.ok_per_file, len(ok)), replace=False).tolist() if ok else []
        with tiff.TiffFile(p["tif"]) as t:
            n_pages = len(t.pages)
            for f in sorted(set(changed) | set(ok)):
                if f >= n_pages:
                    continue
                frame = t.pages[f].asarray()
                if frame.ndim == 3:
                    frame = frame[..., 0]
                label, corrected = make_label(auto[f], corr[f], frame.shape)
                if not corrected:
                    continue
                y_max = max(int(np.nonzero(k)[0].max()) for k in corrected)
                y1 = min(frame.shape[0], y_max + BOTTOM_MARGIN)
                img = adjust_gamma(frame)[:y1]
                lab = label[:y1]
                # renumber labels after cropping
                ids = [v for v in np.unique(lab) if v]
                lut = np.zeros(lab.max() + 1, dtype=np.int32)
                lut[ids] = np.arange(1, len(ids) + 1)
                data[split]["images"].append(img)
                data[split]["labels"].append(lut[lab])
                data[split]["meta"].append({"file": p["tif"], "frame": int(f), "changed": f in set(changed)})
        print(f"[{i + 1}/{len(pairs)}] {name}: {len(changed)} corrected + {len(ok)} ok frames", flush=True)

    for split in ("train",):
        d = data[split]
        np.savez_compressed(os.path.join(args.out, f"{split}.npz"),
                            images=np.array(d["images"], dtype=object),
                            labels=np.array(d["labels"], dtype=object))
        with open(os.path.join(args.out, f"{split}_meta.json"), "w") as fh:
            json.dump(d["meta"], fh)
    with open(os.path.join(args.out, "split_files.json"), "w") as fh:
        json.dump(split_files, fh, indent=1)
    n_changed = sum(m["changed"] for m in data["train"]["meta"])
    print(f"\ntrain images: {len(data['train']['images'])} ({n_changed} with corrections)")
    print(f"test movies held out: {len(split_files['test'])}  train movies: {len(split_files['train'])}")


if __name__ == "__main__":
    main()
