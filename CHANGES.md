# Changes

What changed in the code and the analysis, why, and what effect it had.
All numbers are from the 50 test images unless marked "validation."

---

## v2: December 2, 2026. Undercounting follow-up

### Why
In v1, both segmenters found fewer nuclei than the ground truth on raw images:
5,401 (classical) and 5,204 (Cellpose) of 5,720. A breakdown by size showed
that most misses were very small annotated objects:

| True object size | Number | Classical missed | Cellpose missed |
|---|---|---|---|
| under 30 px² | 263 | 100% | 99% |
| 30–100 px² | 194 | 74% | 55% |
| 100–300 px² | 438 | 33% | 29% |
| 300 px² and up | 4,825 | 8.4% | 1.4% |

(A "miss" is a true object with no predicted object at IoU ≥ 0.5. A typical
nucleus is about 690 px².)

Two changes followed. **Option 1** reports the results again with tiny objects
excluded. **Option 2** tests whether lower size floors in the segmenters
recover the tiny objects.

### Option 1: size-filtered scoring (sensitivity analysis)
- **What:** `run_experiments.py --min-area 30` removes every object smaller
  than 30 px², from both the ground truth and the predictions, before scoring.
  The cached masks are re-scored; nothing is re-segmented. Outputs go to
  `results/*_min30.csv`, and `analyze.py --suffix _min30` writes
  `tables/*_min30.*` and `figures/*_min30.*`.
- **Cutoff:** 30 px² (`config.EVAL_MIN_AREA`) is under 5% of a typical
  nucleus. It equals the classical segmenter's existing size floor, and it
  was fixed before its effect on the results was seen.
- **Effect:** 263 of 5,720 ground-truth objects (4.6%) are excluded.

  | Raw images | Classical, all objects | Classical, ≥30 px² | Cellpose, all objects | Cellpose, ≥30 px² |
  |---|---|---|---|---|
  | Mean F1 at IoU 0.5 | 0.848 | 0.868 | 0.918 | 0.941 |
  | Mean F1 at IoU 0.75 | 0.736 | 0.754 | 0.899 | 0.922 |
  | Mean count error per image | −6.4 | −1.1 | −10.3 | −5.2 |

  - Every condition rises by about 0.02 F1, for both segmenters.
  - Morphology errors are essentially unchanged.
  - Of the 36 condition-vs-raw tests in `tables/stats.csv`, 35 keep the same
    direction and significance (Holm-adjusted p < 0.05). The one change is
    Cellpose Dice with `nlm`: median difference −0.0007 in both versions, with
    p_holm 0.0506 (all objects) vs 0.044 (≥30 px²).
  - After filtering, Cellpose still undercounts by about 5 nuclei per image.
    These are mostly 30–300 px² objects and merged neighbours.

### Option 2: lower size floors, tuned on the validation split
- **What:** new script `tune.py` runs both segmenters on the 50 **validation**
  images (raw only, never the test images). It tries:
  - classical `min_size` ∈ {30, 20, 10, 5, 0}
  - Cellpose `min_size` ∈ {15, 8, 0} × `cellprob_threshold` ∈ {0, −1, −2, −3}

  All other parameters are unchanged. The full results are in
  `results/tuning.csv`.
- **Selection rule (fixed before running):** highest mean F1 at IoU 0.5 over
  all annotated objects. Settings within 0.002 of the best go to the one
  closest to the original.
- **Result, validation:**

  | Setting | Mean F1@0.5 | Mean F1@0.75 | Count error per image | Objects < 100 px² found (of 450) |
  |---|---|---|---|---|
  | classical `min_size` 30 (original) | **0.821** | 0.714 | −7.6 | 54 |
  | classical `min_size` 10 | 0.818 | 0.711 | −6.0 | 63 |
  | classical `min_size` 0 | 0.815 | 0.708 | −4.2 | 63 |
  | Cellpose defaults (15, 0) (original) | **0.947** | 0.931 | −9.3 | 91 |
  | Cellpose cellprob −1 | 0.946 | 0.929 | −9.7 | 83 |
  | Cellpose cellprob −3 | 0.937 | 0.884 | −11.1 | 41 |

  At each threshold, Cellpose `min_size` 8 or 0 scored within 0.0002 F1@0.5
  of `min_size` 15.
- **Outcome: the original settings scored best for both segmenters, so they
  are kept.** `config.py` documents this.
  - **Classical:** lowering the floor from 30 to 0 added 167 predicted
    objects, but only 9 were matches to small true objects. The rest were
    false detections, so F1 fell.
  - **Cellpose:** `min_size` had no effect, since it produces almost no masks
    under 15 px² at this diameter. A lower `cellprob_threshold` gave fewer
    objects and lower F1, likely because masks grow and neighbours merge
    (not checked).

### Other code changes in v2
- **Mask cache keyed by settings.** Masks are now cached in
  `results/masks/<tag>/<segmenter>/<settings>/<condition>/`, where
  `<settings>` names the segmenter parameters (`config.seg_params_tag`).
  Changing a parameter can never reuse masks made with old settings.
- **`results/objects.csv`** has one row per true nucleus × condition ×
  segmenter: its area, and whether it was matched. `analyze.py` turns it into
  `tables/misses_by_size.{csv,md}`.
- **`analyze.py --suffix`** analyzes a different results set (e.g. `_min30`).
  It no longer takes `--results` / `--morph`.
- **`metrics.py`:** new `drop_small` and `gt_match_flags`, each with a unit
  test (12 tests in total, all passing).
- **`segmenters.cellpose_seg`** now passes `min_size` and
  `cellprob_threshold` from `config.py`. Their values equal Cellpose's
  defaults, so its output is unchanged.

### Reproducibility check
After these changes, the full grid was re-segmented from scratch with no
cached masks. All 700 rows of `results/results.csv` match v1 exactly (Dice,
F1@0.5, F1@0.75, predicted count, count error; maximum difference 0).

### Where v1 is
`results/archive_v1/` holds the v1 CSVs, logs, tables, figures, and predicted
masks.

### Reproduce v2
```bash
python tune.py                          # optional, ~6 min; validation only
python run_experiments.py               # full grid
python run_experiments.py --min-area 30
python analyze.py
python analyze.py --suffix _min30
```

---

## v1: December 2, 2026

- **Mask decoding fixed (`data.py`).** BBBC039 masks reuse 2–3 values so that
  touching nuclei differ. Each connected region of one value is one nucleus.
  The first version treated each value as one object (2–3 "nuclei" per
  image). Confirmed with `check_data.py` (e.g. `IXMtest_A09_s1`: 156 nuclei).
- **`CELLPOSE_DIAMETER` = 28.3 px**, the median nucleus diameter on the
  training split. It was 30.0, a placeholder, before. Cellpose masks were
  recomputed.
- **Figure layout fixes** in `analyze.py` (overlay titles, legends), and a
  pandas deprecation warning removed.
