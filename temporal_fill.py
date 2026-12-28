"""
Temporal gap filling for the two chosen cells (post-processing after step 1).

Idea: a short glitch (the cell is missed or a wrong cell is picked for 1-2 frames)
shows up as a mask that suddenly differs from the frame before, while the frame
after the glitch agrees again with the frame before. Such frames are repaired
from the neighbours.

Safeguards against dragging an error forward:
  * bidirectional: a frame is repaired only if a LATER frame confirms the earlier
    state (anchor before and anchor after must agree, IoU >= anchor_iou)
  * only short gaps (<= max_gap frames); a longer change is accepted as real
  * a repaired frame is never used as an anchor for another repair
  * a real division (mother becomes shorter) makes the anchors disagree, so
    nothing is filled across it
  * the replacement is preferably a cell actually segmented in that frame
    (best match to the anchor); the anchor mask is copied only if none exists
"""
import cv2
import numpy as np


def _iou(a, b):
    if a is None or b is None or a.shape != b.shape:
        return 0.0
    union = np.logical_or(a, b).sum()
    return float(np.logical_and(a, b).sum() / union) if union else 0.0


def _centroid(m):
    ys, xs = np.nonzero(m)
    return ys.mean(), xs.mean()


def compute_frame_offsets(images):
    """Cumulative (dy, dx) of every frame relative to the first one, by phase
    correlation between consecutive frames (the whole field of view jitters)."""
    offsets = [(0.0, 0.0)]
    prev = np.asarray(images[0], dtype=np.float32)
    win = cv2.createHanningWindow(prev.shape[::-1], cv2.CV_32F)
    for i in range(1, len(images)):
        cur = np.asarray(images[i], dtype=np.float32)
        (sx, sy), _ = cv2.phaseCorrelate(prev, cur, win)
        oy, ox = offsets[-1]
        offsets.append((oy + sy, ox + sx))
        prev = cur
    return offsets


def _shift(m, dy, dx):
    return np.roll(np.roll(m, int(round(dy)), axis=0), int(round(dx)), axis=1)


def _aligned_iou(a, b, max_shift):
    """IoU after moving b so that its centroid sits on a's centroid.
    Frames jitter by several pixels, so plain IoU between frames is not a
    reliable identity test. Returns 0 if the centroids are further apart than max_shift."""
    if a is None or b is None or a.shape != b.shape or not a.any() or not b.any():
        return 0.0
    (ya, xa), (yb, xb) = _centroid(a), _centroid(b)
    dy, dx = int(round(ya - yb)), int(round(xa - xb))
    if (dy * dy + dx * dx) ** 0.5 > max_shift:
        return 0.0
    return _iou(a, np.roll(np.roll(b, dy, axis=0), dx, axis=1))


def _side_masks(backup, frames, side):
    out = []
    for f in frames:
        chosen = backup[f].get("chosen", []) if f in backup else []
        cells = [c for c in chosen if c.get("mask") is not None]
        if len(cells) == 2:
            cells = sorted(cells, key=lambda c: c["cx"])
            out.append(cells[side]["mask"] > 0)
        else:
            out.append(None)
    return out


def _cell_from_mask(mask, frame=None, template=None):
    ys, xs = np.where(mask)
    cell = dict(template or {})
    cell.update({
        "mask": mask.astype(np.uint8),
        "y_min": int(ys.min()), "y_max": int(ys.max()),
        "cx": int(xs.mean()), "cy": int(ys.mean()),
        "area": int(mask.sum()),
        "filled_from_neighbors": True,
    })
    if frame is not None:
        cell["intensity"] = float(np.mean(frame[mask]))
    else:
        cell.pop("intensity", None)
    return cell


def temporal_gap_fill(backup, images=None, max_gap=2, anchor_iou=0.7, change_iou=0.5,
                      max_shift=6, copy_missing=False, offsets=None):
    """Repairs short glitches in backup[frame]["chosen"] in place.
    images: optional list of raw frames, used to recompute intensity of repaired cells.
    offsets: per-frame (dy, dx) from compute_frame_offsets (computed from images if
    not given and images are available). Masks are first moved by the measured
    frame shift; then identity is judged by shape after aligning centroids, and only
    when the remaining centroid distance is <= max_shift pixels (well below the
    spacing between neighbouring cells, so a neighbour is not taken for the same cell).
    copy_missing: if no segmented cell in the gap frame matches, copy the anchor mask,
    shifted by the jitter of the other side's cell. Off by default (riskier).
    Returns a list of (frame, side) that were repaired."""
    frames = sorted(backup)
    if offsets is None and images is not None:
        offsets = compute_frame_offsets([images[f] for f in frames])
    if offsets is None:
        offsets = [(0.0, 0.0)] * len(frames)

    def same_k(i, m_i, j, m_j):
        """Is m_j (frame index j) the same cell as m_i (frame index i)?"""
        if m_i is None or m_j is None:
            return 0.0
        dy, dx = offsets[i][0] - offsets[j][0], offsets[i][1] - offsets[j][1]
        return _aligned_iou(m_i, _shift(m_j, dy, dx), max_shift)

    repaired = []
    for side in (0, 1):
        masks = _side_masks(backup, frames, side)
        other_masks = _side_masks(backup, frames, 1 - side)
        a = 0
        while a < len(frames) - 1:
            if masks[a] is None:
                a += 1
                continue
            if same_k(a, masks[a], a + 1, masks[a + 1]) >= anchor_iou:
                a += 1
                continue
            # frame a+1 changed; look for a later frame that agrees with the anchor again
            b = None
            for j in range(2, max_gap + 2):
                if a + j >= len(frames):
                    break
                if same_k(a, masks[a], a + j, masks[a + j]) >= anchor_iou:
                    b = a + j
                    break
            if b is None:
                a += 1  # lasting change: accept it as real
                continue
            gap = range(a + 1, b)
            if not all(same_k(a, masks[a], k, masks[k]) < change_iou for k in gap):
                a = b
                continue
            for k in gap:
                f = frames[k]
                anchor = masks[a]
                cands = [c for c in backup[f].get("all", []) if c.get("mask") is not None]
                best = max(cands, key=lambda c: same_k(a, anchor, k, c["mask"] > 0), default=None)
                current = sorted([c for c in backup[f].get("chosen", []) if c.get("mask") is not None],
                                 key=lambda c: c["cx"])
                # the cell currently on the other side (if the frame has two), else any existing cell
                others = [current[1 - side]] if len(current) == 2 else current
                if best is not None and same_k(a, anchor, k, best["mask"] > 0) >= anchor_iou:
                    new_cell = dict(best)
                elif not copy_missing:
                    continue
                else:
                    # move the anchor mask by the measured frame shift; require the other
                    # side's cell to be stable, so the frame itself is not a mess
                    if same_k(a, other_masks[a], k, other_masks[k]) < anchor_iou:
                        continue
                    moved = _shift(anchor, offsets[k][0] - offsets[a][0], offsets[k][1] - offsets[a][1])
                    frame = images[f] if images is not None and f < len(images) else None
                    new_cell = _cell_from_mask(moved, frame, template=current[side] if len(current) == 2 else None)
                others = [c for c in others if _iou(new_cell["mask"] > 0, c["mask"] > 0) < 0.3]
                if len(current) == 2 and not others:
                    continue  # would collide with the other side's cell
                backup[f]["chosen"] = sorted([new_cell] + others[:1], key=lambda c: c["cx"])
                masks[k] = new_cell["mask"] > 0  # not used as anchor: we jump to b below
                repaired.append((f, side))
            a = b
    return repaired
