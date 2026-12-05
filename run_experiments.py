"""run_experiments.py: the main experiment. Runs every image x condition x segmenter.

CS 279 final project, Autumn 2026. Theresa Jiao, Angel Ochoa Rodriguez.

For each of the 50 test images, we apply each of the 7 preprocessing
conditions, segment the result with both segmenters, and score the
prediction against the ground truth. That is 50 x 7 x 2 = 700 runs, one row
each in results/results.csv. analyze.py then makes the tables and figures.

    python run_experiments.py                      # full grid, 50 test images
    python run_experiments.py --n 3 --conditions raw    # smoke test
    python run_experiments.py --degrade noise      # optional robustness run
    python run_experiments.py --min-area 30        # size-filtered re-scoring (no re-segmenting)

Every predicted mask is cached in
results/masks/<tag>/<segmenter>/<settings>/<condition>/ as .npz (with its
runtime), where <settings> names the segmenter parameters (config.seg_params_tag).
An interrupted run resumes where it stopped, re-scoring never re-segments, and
changing a parameter never reuses old masks. Masks from rescaled inputs are
resized back to the ground-truth shape with nearest-neighbour interpolation
before scoring. With --min-area N, objects under N px^2 are removed from both
the ground truth and the predictions before scoring.

Outputs (tag = "clean" unless --degrade; _minN added with --min-area):
    results/results[_<tag>].csv  one row per image x condition x segmenter
    results/morph[_<tag>].csv    one row per matched nucleus (IoU >= 0.5)
    results/objects[_<tag>].csv  one row per TRUE nucleus: its area, and
                                 whether it was matched (IoU >= 0.5)

Code drafted with AI assistance (Claude, Anthropic) and reviewed, edited, and revised by the team.
"""
import argparse
import time

import numpy as np
import pandas as pd
from skimage.transform import resize

import config
from data import load_pairs
from degrade import DEGRADATIONS, degrade
from metrics import (dice_iou, drop_small, gt_match_flags, instance_scores,
                     morph_errors, nn_distance)
from preprocessing import CONDITIONS
from segmenters import SEGMENTERS


def to_gt_shape(pred, shape):
    """Resize a predicted mask back to the ground-truth size (needed after
    the rescale condition). Other masks are returned unchanged."""
    if pred.shape == tuple(shape):
        return pred
    # order=0 is nearest neighbour: it copies label ids instead of averaging
    # them (averaging labels 3 and 5 would invent a fake nucleus 4)
    out = resize(pred, shape, order=0, preserve_range=True, anti_aliasing=False)
    return out.astype(np.int32)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=None, help="only the first N images")
    ap.add_argument("--conditions", nargs="+", default=list(CONDITIONS), choices=list(CONDITIONS))
    ap.add_argument("--segmenters", nargs="+", default=list(SEGMENTERS), choices=list(SEGMENTERS))
    ap.add_argument("--degrade", choices=list(DEGRADATIONS), default=None)
    ap.add_argument("--force", action="store_true", help="ignore cached masks")
    ap.add_argument("--min-area", type=int, default=0,
                    help=f"score only objects >= this many px^2, in GT and predictions "
                         f"(sensitivity analysis; config.EVAL_MIN_AREA = {config.EVAL_MIN_AREA})")
    args = ap.parse_args()

    # Output file names: results.csv for the main run, plus a suffix for
    # degraded, size-filtered or partial runs so they never overwrite it.
    tag = args.degrade or "clean"
    suffix = "" if tag == "clean" else f"_{tag}"
    if args.min_area:
        suffix += f"_min{args.min_area}"
    partial = (args.n is not None or set(args.conditions) != set(CONDITIONS)
               or set(args.segmenters) != set(SEGMENTERS))
    if partial:                       # smoke tests never overwrite the full-grid CSVs
        suffix += "_partial"
    config.RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    rows, morph, objects = [], [], []
    t_start = time.time()
    for k, (image_id, img, gt_full) in enumerate(load_pairs(n=args.n)):
        if args.degrade:
            img = degrade(img, args.degrade, k)
        gt = drop_small(gt_full, args.min_area)       # no-op unless --min-area
        nn_gt = nn_distance(gt)
        for cond in args.conditions:
            x = None                                  # preprocess lazily (skip if all cached)
            for seg in args.segmenters:
                # Cellpose takes about half a second per image on our laptop CPU, so we
                # save every predicted mask and reuse it on later runs.
                cache = config.mask_path(tag, seg, cond, image_id)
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

                # score it: one row per image/condition/segmenter, one row per
                # matched nucleus (morph), one row per true nucleus (objects)
                pred = drop_small(pred, args.min_area)
                d, i = dice_iou(pred, gt)
                rows.append(dict(image=image_id, cond=cond, seg=seg, degrade=tag,
                                 dice=d, iou=i, **instance_scores(pred, gt, config.IOU_THRESHOLDS),
                                 nn_pred=nn_distance(pred), nn_gt=nn_gt, seg_time=seg_time))
                for r in morph_errors(pred, gt, config.MORPH_IOU):
                    morph.append(dict(image=image_id, cond=cond, seg=seg, degrade=tag, **r))
                areas, hit = gt_match_flags(pred, gt, config.MORPH_IOU)
                objects.extend(dict(image=image_id, cond=cond, seg=seg, degrade=tag,
                                    gt_area=int(a), matched=bool(h)) for a, h in zip(areas, hit))
        # progress line, so we can tell a long run is still going
        last = [r for r in rows if r["image"] == image_id]
        summary = "  ".join(f"{r['seg'][:4]}/{r['cond']}={r['f1_50']:.2f}" for r in last[:4])
        print(f"[{k + 1}] {image_id[:30]}  {summary}  ({time.time() - t_start:.0f}s)", flush=True)

    pd.DataFrame(rows).to_csv(config.RESULTS_DIR / f"results{suffix}.csv", index=False)
    pd.DataFrame(morph).to_csv(config.RESULTS_DIR / f"morph{suffix}.csv", index=False)
    pd.DataFrame(objects).to_csv(config.RESULTS_DIR / f"objects{suffix}.csv", index=False)
    print(f"wrote results{suffix}.csv ({len(rows)} rows), morph{suffix}.csv ({len(morph)} rows), "
          f"objects{suffix}.csv ({len(objects)} rows)")


if __name__ == "__main__":
    main()
