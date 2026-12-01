"""Run the images x conditions x segmenters grid and write results CSVs.

    python run_experiments.py                      # full grid, 50 test images
    python run_experiments.py --n 3 --conditions raw    # smoke test
    python run_experiments.py --degrade noise      # optional robustness run

Every predicted mask is cached in results/masks/<tag>/<segmenter>/<condition>/
as .npz (with its runtime), so an interrupted run resumes where it stopped and
re-scoring never re-segments. Masks from rescaled inputs are resized back to
the ground-truth shape with nearest-neighbour interpolation before scoring.

Outputs (tag = "clean" unless --degrade):
    results/results[_<tag>].csv  one row per image x condition x segmenter
    results/morph[_<tag>].csv    one row per matched nucleus (IoU >= 0.5)

Code drafted with AI assistance (Claude, Anthropic) and reviewed by the team.
"""
import argparse
import time

import numpy as np
import pandas as pd
from skimage.transform import resize

import config
from data import load_pairs
from degrade import DEGRADATIONS, degrade
from metrics import dice_iou, instance_scores, morph_errors, nn_distance
from preprocessing import CONDITIONS
from segmenters import SEGMENTERS


def to_gt_shape(pred, shape):
    if pred.shape == tuple(shape):
        return pred
    out = resize(pred, shape, order=0, preserve_range=True, anti_aliasing=False)
    return out.astype(np.int32)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=None, help="only the first N images")
    ap.add_argument("--conditions", nargs="+", default=list(CONDITIONS), choices=list(CONDITIONS))
    ap.add_argument("--segmenters", nargs="+", default=list(SEGMENTERS), choices=list(SEGMENTERS))
    ap.add_argument("--degrade", choices=list(DEGRADATIONS), default=None)
    ap.add_argument("--force", action="store_true", help="ignore cached masks")
    args = ap.parse_args()

    tag = args.degrade or "clean"
    suffix = "" if tag == "clean" else f"_{tag}"
    partial = (args.n is not None or set(args.conditions) != set(CONDITIONS)
               or set(args.segmenters) != set(SEGMENTERS))
    if partial:                       # smoke tests never overwrite the full-grid CSVs
        suffix += "_partial"
    config.RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    rows, morph = [], []
    t_start = time.time()
    for k, (image_id, img, gt) in enumerate(load_pairs(n=args.n)):
        if args.degrade:
            img = degrade(img, args.degrade, k)
        nn_gt = nn_distance(gt)
        for cond in args.conditions:
            x = None                                  # preprocess lazily (skip if all cached)
            for seg in args.segmenters:
                cache = config.MASK_CACHE / tag / seg / cond / f"{image_id}.npz"
                if cache.exists() and not args.force:
                    z = np.load(cache)
                    pred, seg_time = z["mask"].astype(np.int32), float(z["seg_time"])
                else:
                    if x is None:
                        x = CONDITIONS[cond](img)
                    t0 = time.time()
                    pred = SEGMENTERS[seg](x)
                    seg_time = time.time() - t0
                    pred = to_gt_shape(pred, gt.shape)
                    cache.parent.mkdir(parents=True, exist_ok=True)
                    np.savez_compressed(cache, mask=pred.astype(np.uint16), seg_time=seg_time)

                d, i = dice_iou(pred, gt)
                rows.append(dict(image=image_id, cond=cond, seg=seg, degrade=tag,
                                 dice=d, iou=i, **instance_scores(pred, gt, config.IOU_THRESHOLDS),
                                 nn_pred=nn_distance(pred), nn_gt=nn_gt, seg_time=seg_time))
                for r in morph_errors(pred, gt, config.MORPH_IOU):
                    morph.append(dict(image=image_id, cond=cond, seg=seg, degrade=tag, **r))
        last = [r for r in rows if r["image"] == image_id]
        summary = "  ".join(f"{r['seg'][:4]}/{r['cond']}={r['f1_50']:.2f}" for r in last[:4])
        print(f"[{k + 1}] {image_id[:30]}  {summary}  ({time.time() - t_start:.0f}s)", flush=True)

    pd.DataFrame(rows).to_csv(config.RESULTS_DIR / f"results{suffix}.csv", index=False)
    pd.DataFrame(morph).to_csv(config.RESULTS_DIR / f"morph{suffix}.csv", index=False)
    print(f"wrote results{suffix}.csv ({len(rows)} rows) and morph{suffix}.csv ({len(morph)} rows)")


if __name__ == "__main__":
    main()
