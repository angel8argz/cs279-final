"""diagnostics.py: follow-up checks we ran to explain surprising results.

CS 279 final project, Autumn 2026. Theresa Jiao, Angel Ochoa Rodriguez.

After the main run, a few results needed explaining: Is Cellpose really
better than the classical method, or is it chance? Why is Cellpose's spacing
error bigger even though it is more accurate? Why do two images (A12_s7 and
F12_s8) fail so badly? Each question gets one subcommand. This script reads
results/ and the cached masks; it segments only for the optional --sweep.

    python diagnostics.py tools       # Cellpose vs classical, paired by image
    python diagnostics.py spacing      # why nearest-neighbour spacing errors differ
    python diagnostics.py inspect IXMtest_A12_s7 [--sweep]   # one image in depth
    python diagnostics.py all          # tools + spacing + A12_s7 (with sweep) + F12_s8

tools   -> tables/tool_comparison.{csv,md}
    For each condition and metric (F1@0.5, F1@0.75, Dice): images where Cellpose
    scores higher / lower, median paired difference, Wilcoxon signed-rank p,
    Holm-adjusted p (family = the 7 conditions within one metric).
spacing -> tables/spacing_breakdown.{csv,md}
    Per segmenter x condition, summed over images: correct matches (IoU >= 0.5),
    false alarms (unmatched predictions), misses (unmatched true objects). Then,
    as medians over images: spacing error (pred - true median nearest-neighbour
    distance), the same error using only correctly matched predictions, and the
    nearest-neighbour distance of false alarms vs matched predictions, and of
    missed vs found true objects.
inspect -> tables/inspect_<image>.md, figures/inspect_<image>.png
    Every true object classified (raw condition) as found / merged into one
    outline (its best-overlapping prediction covers >= 30% of >= 2 true objects)
    / outlined too poorly (overlap, but IoU < 0.5) / not detected (no overlap),
    by size; how the image's object sizes compare with the test set; F1 by
    condition; zoomed overlays of its 4 largest clusters. --sweep re-segments
    THIS IMAGE ONLY with other Cellpose diameters and classical min_distance
    values. It is a diagnosis of the failure, not a change to the pipeline.

Code drafted with AI assistance (Claude, Anthropic) and reviewed, edited, and revised by the team.
"""
import argparse

import numpy as np
import pandas as pd
from scipy import ndimage as ndi
from scipy.spatial import cKDTree
from scipy.stats import wilcoxon
from statsmodels.stats.multitest import multipletests

import config
from analyze import COND_ORDER, GT_RGB, PRED_RGB, SEG_ORDER, plt, save, write_md
from data import read_image, read_mask, split_ids
from metrics import centroids, instance_scores, iou_matrix, match, nn_distance

SIZE_EDGES = [0, 30, 100, 300, np.inf]
SIZE_NAMES = ["<30 px", "30-100 px", "100-300 px", ">=300 px"]
OUTCOMES = ["found", "merged into one outline", "outlined too poorly", "not detected"]
MERGE_COVER = 0.3   # an outline "covers" a true object if it overlaps >= 30% of it


def full_id(prefix):
    """Full test image id from a short prefix (the real ids are very long)."""
    ids = [i for i in split_ids() if i.startswith(prefix)]
    if len(ids) != 1:
        raise SystemExit(f"{prefix!r} matches {len(ids)} test images")
    return ids[0]


def load_pred(seg, cond, image_id):
    """A predicted mask saved by run_experiments.py (main, clean run)."""
    return np.load(config.mask_path("clean", seg, cond, image_id))["mask"].astype(np.int32)


def nn_each(c):
    """Distance from each centroid to its nearest other centroid (NaN if alone)."""
    return cKDTree(c).query(c, k=2)[0][:, 1] if len(c) > 1 else np.full(len(c), np.nan)


def nanmed(a):
    """Median that skips NaNs (and returns NaN, without a warning, if all are NaN)."""
    a = np.asarray(a, float)
    return float(np.nanmedian(a)) if np.isfinite(a).any() else np.nan


def classify(pred, gt, thr=0.5):
    """Per true object: area and outcome (see OUTCOMES). Per prediction: matched,
    and how many true objects it covers by >= MERGE_COVER of their area."""
    iou, pred_s, gt_s = iou_matrix(pred, gt)
    n_gt, n_pred = iou.shape
    hit_g, hit_p = np.zeros(n_gt, bool), np.zeros(n_pred, bool)
    for g, p, _ in match(iou, thr):
        hit_g[g], hit_p[p] = True, True
    # ov[g, p] = pixels shared by true object g and prediction p (same trick
    # as metrics.iou_matrix)
    ov = np.bincount(gt_s.ravel() * (n_pred + 1) + pred_s.ravel(),
                     minlength=(n_gt + 1) * (n_pred + 1)).reshape(n_gt + 1, n_pred + 1)[1:, 1:]
    g_area = np.bincount(gt_s.ravel(), minlength=n_gt + 1)[1:]
    covers = (ov >= MERGE_COVER * g_area[:, None]).sum(axis=0) if n_pred else np.zeros(0, int)
    outcome = []
    for g in range(n_gt):
        if hit_g[g]:
            outcome.append(OUTCOMES[0])
            continue
        # not matched: look at the prediction that overlaps this object the most
        p = int(ov[g].argmax()) if n_pred else -1
        if p < 0 or ov[g, p] == 0:
            outcome.append(OUTCOMES[3])
        elif covers[p] >= 2:
            outcome.append(OUTCOMES[1])
        else:
            outcome.append(OUTCOMES[2])
    objects = pd.DataFrame({"area": g_area, "outcome": outcome})
    preds = pd.DataFrame({"matched": hit_p, "gt_covered": covers})
    return objects, preds


# ---- tools ------------------------------------------------------------------
def tool_comparison():
    """Cellpose vs classical on the same images (paired Wilcoxon, Holm-corrected)."""
    df = pd.read_csv(config.RESULTS_DIR / "results.csv")
    rows = []
    for metric in ["f1_50", "f1_75", "dice"]:
        block = []
        for cond in COND_ORDER:
            w = df[df.cond == cond].pivot_table(index="image", columns="seg", values=metric)
            diff = w["cellpose"] - w["classical"]
            p = 1.0 if np.allclose(diff, 0) else wilcoxon(w["cellpose"], w["classical"]).pvalue
            block.append(dict(metric=metric, cond=cond, n=len(diff),
                              classical_median=w["classical"].median(),
                              cellpose_median=w["cellpose"].median(),
                              median_diff=diff.median(), cellpose_better=int((diff > 0).sum()),
                              cellpose_worse=int((diff < 0).sum()), p=p))
        for r, a in zip(block, multipletests([r["p"] for r in block], method="holm")[1]):
            r["p_holm"] = a
        rows += block
    t = pd.DataFrame(rows)
    t.to_csv(config.TABLE_DIR / "tool_comparison.csv", index=False)
    write_md(t, config.TABLE_DIR / "tool_comparison.md", floatfmt="{:.4g}")
    print(t.to_string(index=False))


# ---- spacing ----------------------------------------------------------------
def spacing_breakdown():
    """Split each tool's spacing error into its parts: misses push the spacing up
    (fewer nuclei = farther apart), and false alarms squeezed between real
    nuclei pull it down."""
    rows = []
    for image_id in split_ids():
        gt = read_mask(image_id)
        nn_g = nn_each(centroids(gt))
        for seg in SEG_ORDER:
            for cond in COND_ORDER:
                pred = load_pred(seg, cond, image_id)
                objects, preds = classify(pred, gt)
                hit_g = (objects.outcome == OUTCOMES[0]).to_numpy()
                hit_p = preds.matched.to_numpy()
                nn_p = nn_each(centroids(pred))
                rows.append(dict(
                    image=image_id, seg=seg, cond=cond,
                    matched=int(hit_g.sum()), false_alarms=int((~hit_p).sum()),
                    misses=int((~hit_g).sum()),
                    nn_err=nn_distance(pred) - nn_distance(gt),
                    nn_err_matched_only=nanmed(nn_each(centroids(pred)[hit_p])) - nanmed(nn_g),
                    nn_false_alarms=nanmed(nn_p[~hit_p]), nn_matched_preds=nanmed(nn_p[hit_p]),
                    nn_missed_true=nanmed(nn_g[~hit_g]), nn_found_true=nanmed(nn_g[hit_g])))
    d = pd.DataFrame(rows)
    g = d.groupby(["seg", "cond"], sort=False)
    t = g[["matched", "false_alarms", "misses"]].sum().join(
        g[["nn_err", "nn_err_matched_only", "nn_false_alarms", "nn_matched_preds",
           "nn_missed_true", "nn_found_true"]].median().round(2))
    t = t.reindex(pd.MultiIndex.from_product([SEG_ORDER, COND_ORDER], names=["seg", "cond"]))
    t.to_csv(config.TABLE_DIR / "spacing_breakdown.csv")
    write_md(t.reset_index(), config.TABLE_DIR / "spacing_breakdown.md", floatfmt="{:.2f}")
    print(t.to_string())


# ---- inspect one image ------------------------------------------------------
def inspect(prefix, sweep=False):
    """Everything about one image, written to tables/inspect_<image>.md."""
    image_id = full_id(prefix)
    short = image_id[:14].removeprefix("IXMtest_")     # e.g. "A12_s7"
    img, gt = read_image(image_id), read_mask(image_id)
    preds = {seg: load_pred(seg, "raw", image_id) for seg in SEG_ORDER}
    areas = np.bincount(gt.ravel())[1:]
    lines = [f"# {image_id}", "",
             f"{gt.max()} annotated objects, median area {np.median(areas):.0f} px². "
             f"Raw condition unless stated. Made by `python diagnostics.py inspect {prefix}`.", ""]

    ob = pd.read_csv(config.RESULTS_DIR / "objects.csv")
    ob = ob[(ob.cond == "raw") & (ob.seg == SEG_ORDER[0])]
    per = ob.groupby("image").gt_area.agg(median_area="median",
                                           small_share=lambda a: (a < 300).mean())
    rank = int(per.small_share.rank(ascending=False, method="min")[image_id])
    lines += ["## Compared with the other test images", "",
              f"- Share of objects under 300 px²: {per.small_share[image_id]:.1%} "
              f"(test-set median {per.small_share.median():.1%}; rank {rank} of {len(per)}).",
              f"- Median object area: {per.median_area[image_id]:.0f} px² "
              f"(test-set median of per-image medians {per.median_area.median():.0f} px²).", ""]

    lines += ["## Outcome of every true object, by size", ""]
    for seg in SEG_ORDER:
        objects, pr = classify(preds[seg], gt)
        objects["size"] = pd.Categorical(pd.cut(objects.area, SIZE_EDGES, labels=SIZE_NAMES,
                                                right=False), SIZE_NAMES, ordered=True)
        tab = pd.crosstab(objects["size"], pd.Categorical(objects.outcome, OUTCOMES),
                          dropna=False).reindex(SIZE_NAMES, fill_value=0)
        tab.loc["all"] = tab.sum()
        merges = sorted(pr.gt_covered[pr.gt_covered >= 2].tolist(), reverse=True)
        lines += [f"**{seg}**: {len(pr)} outlines, {int(pr.matched.sum())} correct, "
                  f"{int((~pr.matched).sum())} false alarms; "
                  f"{len(merges)} outlines cover 2+ true objects {merges}.", ""]
        tab_md = tab.reset_index().rename(columns={"index": "size", "row_0": "size"})
        lines += _md_table(tab_md) + [""]

    r = pd.read_csv(config.RESULTS_DIR / "results.csv")
    f1 = r[r.image == image_id].pivot_table(index="cond", columns="seg", values="f1_50")
    f1 = f1.reindex(COND_ORDER)[SEG_ORDER].round(3).reset_index()
    lines += ["## F1 at IoU 0.5 by condition", ""] + _md_table(f1) + [""]

    if sweep:
        # Would different settings have fixed this image? (diagnosis only: the
        # pipeline still uses the frozen settings for every image)
        from segmenters import cellpose_seg, classical
        diam = np.median(np.sqrt(4 * areas / np.pi))
        rows = [dict(setting=f"Cellpose diameter {d}" + (" (pipeline)" if d == config.CELLPOSE_DIAMETER else ""),
                     **_score(cellpose_seg(img, diameter=d), gt))
                for d in (config.CELLPOSE_DIAMETER, 20, 14, 10)]
        rows += [dict(setting=f"classical min_distance {m}" + (" (pipeline)" if m == config.CLASSICAL["min_distance"] else ""),
                      **_score(classical(img, min_distance=m), gt))
                 for m in (config.CLASSICAL["min_distance"], 4, 2)]
        lines += ["## Diagnostic sweep (this image only; not a pipeline change)", "",
                  f"Median true object diameter in this image: {diam:.1f} px.", ""]
        lines += _md_table(pd.DataFrame(rows)) + [""]

    (config.TABLE_DIR / f"inspect_{short}.md").write_text("\n".join(lines))
    print("\n".join(lines))
    cluster_figure(image_id, img, gt, preds, f"inspect_{short}")


def _score(pred, gt):
    """Number of outlines and F1 at IoU 0.5, for the sweep table."""
    s = instance_scores(pred, gt, (0.5,))
    return dict(outlines=s["n_pred"], f1_50=round(s["f1_50"], 3))


def _md_table(df):
    """DataFrame -> list of markdown table lines (values printed as-is)."""
    cols = [str(c) for c in df.columns]
    out = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    out += ["| " + " | ".join(str(v) for v in row) + " |" for row in df.itertuples(index=False)]
    return out


def cluster_figure(image_id, img, gt, preds, name, n_clusters=4):
    """Zoomed panels of the n_clusters largest groups of touching true objects
    (image, answer key, each tool's outlines); saved as figures/<name>."""
    from skimage.segmentation import find_boundaries
    # grow every true object by 6 px so that nuclei that touch (or nearly touch)
    # join into one blob; each blob is a "cluster"
    clusters, n = ndi.label(ndi.binary_dilation(gt > 0, iterations=6))
    counts = sorted(((len(np.unique(gt[clusters == k])) - 1, k) for k in range(1, n + 1)),
                    reverse=True)
    top = [k for _, k in counts[:n_clusters]]
    lo, hi = np.percentile(img, [1, 99.8])
    base = np.clip((img - lo) / (hi - lo), 0, 1)
    colors = np.random.default_rng(1).uniform(0.25, 1, (gt.max() + 1, 3))
    colors[0] = 0
    fig, axes = plt.subplots(len(top), 4, figsize=(11, 2.8 * len(top)), squeeze=False,
                             layout="constrained")
    for i, k in enumerate(top):
        # crop a box around the cluster, with 8 px of margin
        ys, xs = np.where(clusters == k)
        sl =(slice(max(ys.min() - 8, 0), ys.max() + 9), slice(max(xs.min() - 8, 0), xs.max() + 9))
        crop = np.repeat(base[sl][..., None], 3, 2)
        panels = [("image", crop), (f"answer key ({len(np.unique(gt[sl])) - 1} objects)", colors[gt[sl]])]
        for seg in SEG_ORDER:
            rgb = crop.copy()
            rgb[find_boundaries(gt[sl], mode="inner")] = GT_RGB
            rgb[find_boundaries(preds[seg][sl], mode="inner")] = PRED_RGB
            n = len(np.unique(preds[seg][sl])) - 1
            panels.append((f"{seg} ({n} outline{'' if n == 1 else 's'})", rgb))
        for ax, (title, im) in zip(axes[i], panels):
            ax.imshow(im, interpolation="nearest")
            ax.set_title(title, fontsize=8)
            ax.axis("off")
        for ax in axes[i]:
            ax.grid(False)
    fig.suptitle(f"{image_id[:14]}: {len(top)} largest clusters, raw image. "
                 f"Outlines: answer key aqua, tool orange", fontsize=9)
    save(fig, name)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=["tools", "spacing", "inspect", "all"])
    ap.add_argument("image", nargs="?", default="IXMtest_A12_s7",
                    help="test image id or unique prefix (for inspect)")
    ap.add_argument("--sweep", action="store_true", help="inspect: re-segment this image "
                    "with other Cellpose diameters / classical min_distance values")
    args = ap.parse_args()
    config.TABLE_DIR.mkdir(exist_ok=True)
    if args.what in ("tools", "all"):
        tool_comparison()
    if args.what in ("spacing", "all"):
        spacing_breakdown()
    if args.what == "inspect":
        inspect(args.image, args.sweep)
    if args.what == "all":
        inspect("IXMtest_A12_s7", sweep=True)
        inspect("IXMtest_F12_s8", sweep=True)


if __name__ == "__main__":
    main()
