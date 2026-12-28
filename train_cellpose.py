"""
Fine-tune the Cellpose model used by step 1 (cpsam_v2) on the training set
built by build_training_set.py.

Usage:
    python train_cellpose.py "C:/sister_machine_software/cellpose_training" [--epochs 40] [--nimg-per-epoch 400]

The model is saved under <training folder>/models/<model name>.
"""
import argparse
import json
import os
import time

import numpy as np
import torch
from cellpose import io, models, train


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("folder")
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--nimg-per-epoch", type=int, default=400)
    ap.add_argument("--lr", type=float, default=1e-5)
    ap.add_argument("--batch-size", type=int, default=1)
    ap.add_argument("--changed-weight", type=int, default=3,
                    help="how many times a frame with a manual correction is repeated")
    ap.add_argument("--val-fraction", type=float, default=0.1)
    ap.add_argument("--model-name", default="sister_cpsam_ft")
    ap.add_argument("--limit", type=int, default=0, help="use only N images (quick test)")
    args = ap.parse_args()
    io.logger_setup()  # per-epoch loss and timing to the console

    d = np.load(os.path.join(args.folder, "train.npz"), allow_pickle=True)
    images, labels = list(d["images"]), list(d["labels"])
    with open(os.path.join(args.folder, "train_meta.json")) as fh:
        meta = json.load(fh)

    # validation split by movie, so validation frames are not neighbours of training frames
    rng = np.random.default_rng(0)
    movies = sorted({m["file"] for m in meta})
    val_movies = set(rng.choice(movies, max(1, int(len(movies) * args.val_fraction)), replace=False))
    tr_i = [i for i, m in enumerate(meta) if m["file"] not in val_movies]
    va_i = [i for i, m in enumerate(meta) if m["file"] in val_movies]
    # oversample frames that needed a manual correction (dim / missed cells)
    tr_i = [i for i in tr_i for _ in range(args.changed_weight if meta[i]["changed"] else 1)]
    if args.limit:
        tr_i, va_i = tr_i[:args.limit], va_i[:max(1, args.limit // 5)]

    print(f"train images {len(tr_i)} (after oversampling), validation images {len(va_i)} "
          f"from {len(val_movies)} movies", flush=True)
    model = models.CellposeModel(gpu=torch.cuda.is_available())
    save_path = args.folder
    t0 = time.time()
    model_path, train_losses, test_losses = train.train_seg(
        model.net,
        train_data=[images[i] for i in tr_i], train_labels=[labels[i] for i in tr_i],
        test_data=[images[i] for i in va_i], test_labels=[labels[i] for i in va_i],
        batch_size=args.batch_size, learning_rate=args.lr, weight_decay=0.1,
        n_epochs=args.epochs, nimg_per_epoch=min(args.nimg_per_epoch, len(tr_i)),
        min_train_masks=1, save_path=save_path, model_name=args.model_name,
    )
    print(f"done in {(time.time() - t0) / 60:.1f} min -> {model_path}")
    with open(os.path.join(args.folder, f"{args.model_name}_losses.json"), "w") as fh:
        json.dump({"train": [float(x) for x in train_losses], "val": [float(x) for x in test_losses]}, fh)
    if torch.cuda.is_available():
        print(f"peak GPU memory {torch.cuda.max_memory_allocated() / 2**30:.1f} GB")


if __name__ == "__main__":
    main()
