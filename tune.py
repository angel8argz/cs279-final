"""tune.py: picks the segmenters' size floors using the VALIDATION split (never the test set).

CS 279 final project, Autumn 2026. Theresa Jiao, Angel Ochoa Rodriguez.

    python tune.py          # about 6 minutes on a laptop CPU

Why we wrote this: in our first full run, both tools found fewer nuclei than
the answer key, mostly because they missed very small annotated objects. We
wanted to know if lowering the size floors would fix that. Tuning on the test
images would be cheating (the test scores would no longer be a fair check), so
this script uses the 50 validation images instead (raw, no preprocessing) and
reports how each setting scores against the ground truth:
    classical: min_size                       (objects smaller than this are dropped)
    cellpose:  min_size, cellprob_threshold   (lower threshold = more, dimmer objects)
All other parameters stay as in config.py. The chosen values are copied into
config.py by hand and then used, unchanged, for all 7 preprocessing conditions.

Selection rule (fixed before running): highest mean F1 at IoU 0.5 over all
annotated objects; if several settings are within 0.002 of the best, keep the
one closest to the original setting.

Output: results/tuning.csv (one row per segmenter x setting).
Result: the original settings won for both tools, so config.py did not change
(details in CHANGES.md).

Code drafted with AI assistance (Claude, Anthropic) and reviewed by the team.
"""
import itertools
import time

import numpy as np
import pandas as pd

import config
from data import load_pairs
from metrics import drop_small, gt_match_flags, instance_scores
from segmenters import cellpose_seg, classical

# Every setting we try: 5 for classical, 3 x 4 = 12 for Cellpose.
GRID = {
    "classical": [dict(min_size=m) for m in (30, 20, 10, 5, 0)],
    "cellpose": [dict(min_size=m, cellprob_threshold=p)
                 for m, p in itertools.product((15, 8, 0), (0.0, -1.0, -2.0, -3.0))],
}
ORIGINAL = {"classical": dict(min_size=30), "cellpose": dict(min_size=15, cellprob_threshold=0.0)}
TIE = 0.002      # F1 differences smaller than this count as a tie


def distance_from_original(seg, params):
    """How far a setting is from the original one (used to break ties in
    favour of the original)."""
    o = ORIGINAL[seg]
    return sum(abs(params[k] - o[k]) / (abs(o[k]) + 1) for k in o)


def main():
    pairs = list(load_pairs(split=config.TUNE_SPLIT))    # validation images only
    print(f"{len(pairs)} {config.TUNE_SPLIT} images")
    rows = []
    for seg, settings in GRID.items():
        for params in settings:
            t0 = time.time()
            # running totals over the validation images for this one setting
            f50, f75, f50_min, n_pred, n_true, small_hit, small_n = [], [], [], 0, 0, 0, 0
            for _, img, gt in pairs:
                if seg == "classical":
                    pred = classical(img, **params)
                else:
                    pred = cellpose_seg(img, **params)
                s = instance_scores(pred, gt, config.IOU_THRESHOLDS)
                f50.append(s["f1_50"]); f75.append(s["f1_75"])
                n_pred += s["n_pred"]; n_true += s["n_gt"]
                m = config.EVAL_MIN_AREA
                f50_min.append(instance_scores(drop_small(pred, m), drop_small(gt, m),
                                               (0.5,))["f1_50"])
                # how many small true objects (< 100 px^2) this setting recovers
                areas, hit = gt_match_flags(pred, gt, 0.5)
                small = areas < 100
                small_hit += int(hit[small].sum()); small_n += int(small.sum())
            row = dict(seg=seg, **params, f1_50=np.mean(f50), f1_75=np.mean(f75),
                       f1_50_min30=np.mean(f50_min), n_true=n_true, n_pred=n_pred,
                       count_err_per_image=(n_pred - n_true) / len(pairs),
                       small_found=small_hit, small_total=small_n,
                       seconds=time.time() - t0)
            rows.append(row)
            print({k: (round(v, 4) if isinstance(v, float) else v) for k, v in row.items()}, flush=True)

    df = pd.DataFrame(rows)
    df.to_csv(config.RESULTS_DIR / "tuning.csv", index=False)
    # apply the selection rule from the top of this file
    print("\nchosen (copy into config.py):")
    for seg in GRID:
        d = df[df.seg == seg]
        close = d[d.f1_50 >= d.f1_50.max() - TIE]      # everything tied with the best
        keys = list(ORIGINAL[seg])
        best = min(close.to_dict("records"),
                   key=lambda r: distance_from_original(seg, {k: r[k] for k in keys}))
        print(f"  {seg}: {{{', '.join(f'{k}={best[k]}' for k in keys)}}}  "
              f"F1@0.5 {best['f1_50']:.4f} (original "
              f"{d[np.all([d[k] == v for k, v in ORIGINAL[seg].items()], axis=0)].f1_50.iloc[0]:.4f})")


if __name__ == "__main__":
    main()
