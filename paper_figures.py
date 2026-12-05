"""paper_figures.py: the figures and tables that go in our written report.

CS 279 final project, Autumn 2026. Theresa Jiao, Angel Ochoa Rodriguez.

analyze.py makes many figures for us to look at; this script makes the few
that fit in a ~5 page report, with cleaner labels. It reads the outputs of
run_experiments.py, analyze.py and diagnostics.py, so run those first. It
segments nothing.

    python paper_figures.py

To avoid cherry-picking a nice-looking example, the example image is chosen
by a fixed rule (below), not by hand.

figures/paper_example.{png,pdf}
    One typical test image, zoomed in (raw condition): the image, the answer
    key, and each tool's outlines over the answer key's. "Typical" = the image
    whose raw F1@0.5 is closest to the median image for both tools (sum of
    the two distances). The crop is the CROP x CROP px window that holds the
    most answer-key nuclei entirely inside it.
figures/paper_A12_s7.{png,pdf}
    The 2 largest clusters of IXMtest_A12_s7, same panels as
    figures/inspect_A12_s7.png (which shows 4).
tables/paper_vs_raw.{csv,md}
    Each condition vs raw, F1@0.5 and F1@0.75, both tools: median paired
    difference, images better / worse (ties left out), Holm-adjusted p.
    From tables/stats.csv. The first row is the raw median F1 for reference.
tables/paper_tools_raw.{csv,md}
    Classical vs Cellpose on raw images: per-image medians and the paired
    test (tables/tool_comparison.csv), count error (tables/summary.csv),
    totals of correct matches / false alarms / misses and the spacing errors
    (tables/spacing_breakdown.csv), and misses among nuclei >= 300 px²
    (results/objects.csv).

Code drafted with AI assistance (Claude, Anthropic) and reviewed, edited, and revised by the team.
"""
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from skimage.measure import regionprops

import config
from analyze import COND_ORDER, GT_RGB, PRED_RGB, SEG_ORDER, plt, save, write_md
from data import read_image, read_mask
from diagnostics import cluster_figure, full_id, load_pred

CROP = 200                      # px, side of the zoomed window in paper_example
SEG_NAME = {"classical": "Classical", "cellpose": "Cellpose"}
METRIC_NAME = {"f1_50": "F1@0.5", "f1_75": "F1@0.75", "dice": "Dice"}
SUPERSCRIPT = str.maketrans("-0123456789", "⁻⁰¹²³⁴⁵⁶⁷⁸⁹")   # for "10⁻⁵" in p-values


# ---- small formatting helpers ---------------------------------------------------
def _need(path):
    """Read a CSV made by an earlier script, with a clear error if it is missing."""
    if not path.exists():
        raise SystemExit(f"missing {path}: run analyze.py and diagnostics.py first")
    return pd.read_csv(path)


def minus(s):
    """Use a real minus sign (−) instead of a hyphen (-) in the tables."""
    return s.replace("-", "−")


def sci(p):
    """0.0000243 -> '2.4 × 10⁻⁵'."""
    e = int(np.floor(np.log10(p)))
    return f"{p / 10 ** e:.1f} × 10{str(e).translate(SUPERSCRIPT)}"


def diff(x):
    """A difference with its sign, e.g. +0.004 or −0.042 (4 decimals if tiny)."""
    if x == 0:
        return "0.000"
    return minus(f"{x:+.4f}" if abs(x) < 0.001 else f"{x:+.3f}")


# ---- figure: one typical image ------------------------------------------------
def typical_image():
    """The test image closest to the median raw F1@0.5 for both tools at once."""
    r = pd.read_csv(config.RESULTS_DIR / "results.csv")
    w = r[r.cond == "raw"].pivot_table(index="image", columns="seg", values="f1_50")
    # distance from the median, added up over the two tools; smallest wins
    image_id = (w - w.median()).abs().sum(axis=1).idxmin()
    return image_id, w.loc[image_id]


def densest_window(gt, size, step=8):
    """Slide a size x size box over the image (8 px steps) and return the spot
    that holds the most whole nuclei: (count, top row, left column)."""
    boxes = np.array([p.bbox for p in regionprops(gt)])        # r0, c0, r1, c1
    best = (-1, 0, 0)
    for r0 in range(0, gt.shape[0] - size + 1, step):
        for c0 in range(0, gt.shape[1] - size + 1, step):
            inside = ((boxes[:, 0] >= r0) & (boxes[:, 1] >= c0) &
                      (boxes[:, 2] <= r0 + size) & (boxes[:, 3] <= c0 + size)).sum()
            if inside > best[0]:
                best = (inside, r0, c0)
    return best


def outlines(ax, labels, color, lw):
    """Draw each object's outline as a smooth line (vector graphics in the PDF)."""
    for k in np.unique(labels):
        if k:
            ax.contour(labels == k, levels=[0.5], colors=[color], linewidths=lw)


def example_figure():
    """Example figure: raw image, answer key, and both tools' outlines, zoomed in."""
    image_id, f1 = typical_image()
    img, gt = read_image(image_id), read_mask(image_id)
    n_inside, r0, c0 = densest_window(gt, CROP)
    sl = (slice(r0, r0 + CROP), slice(c0, c0 + CROP))
    lo, hi = np.percentile(img, [1, 99.8])
    base = np.clip((img[sl] - lo) / (hi - lo), 0, 1)
    colors = np.random.default_rng(1).uniform(0.25, 1, (gt.max() + 1, 3))
    colors[0] = 0

    fig, axes = plt.subplots(1, 4, figsize=(10, 2.9), layout="constrained")
    axes[0].imshow(base, cmap="gray", vmin=0, vmax=1)
    axes[0].set_title("raw image", fontsize=9)
    # 50 px scale bar in the bottom-right corner
    axes[0].plot([CROP - 62, CROP - 12], [CROP - 12] * 2, color="white", lw=2.5)
    axes[0].text(CROP - 37, CROP - 18, "50 px", color="white", ha="center", fontsize=7)
    axes[1].imshow(colors[gt[sl]], interpolation="nearest")
    axes[1].set_title(f"answer key ({len(np.unique(gt[sl])) - 1} objects)", fontsize=9)
    for ax, seg in zip(axes[2:], SEG_ORDER):
        pred = load_pred(seg, "raw", image_id)[sl]
        ax.imshow(base, cmap="gray", vmin=0, vmax=1)
        outlines(ax, gt[sl], GT_RGB, 1.6)
        outlines(ax, pred, PRED_RGB, 0.9)
        ax.set_title(f"{seg} (image F1@0.5 = {f1[seg]:.2f})", fontsize=9)
    for ax in axes:
        ax.set_xticks([]), ax.set_yticks([])
        ax.grid(False)
        for s in ax.spines.values():
            s.set_visible(False)
    fig.legend([Line2D([], [], color=GT_RGB, lw=1.6), Line2D([], [], color=PRED_RGB, lw=0.9)],
               ["answer key outline", "tool outline"], loc="outside lower center", ncol=2,
               fontsize=8)
    save(fig, "paper_example")
    print(f"  {image_id[:14]}, crop rows {r0}-{r0 + CROP}, cols {c0}-{c0 + CROP}, "
          f"{n_inside} nuclei fully inside; raw F1@0.5 classical {f1['classical']:.3f}, "
          f"cellpose {f1['cellpose']:.3f}")


# ---- figure: A12_s7, 2 clusters ---------------------------------------------------
def a12_figure():
    """A12_s7, one of our two failure cases: its 2 largest clusters, both tools."""
    image_id = full_id("IXMtest_A12_s7")
    img, gt = read_image(image_id), read_mask(image_id)
    preds = {seg: load_pred(seg, "raw", image_id) for seg in SEG_ORDER}
    cluster_figure(image_id, img, gt, preds, "paper_A12_s7", n_clusters=2)


# ---- table: each condition vs raw -----------------------------------------------
def vs_raw_table():
    """Main results table: how much each condition changes F1 compared with raw."""
    s = _need(config.TABLE_DIR / "stats.csv")
    s = s[s.metric.isin(["f1_50", "f1_75"])]
    cols = [(seg, m) for seg in SEG_ORDER for m in ("f1_50", "f1_75")]
    name = {c: f"{SEG_NAME[c[0]]} {METRIC_NAME[c[1]]}" for c in cols}
    ref = {"Condition": "raw (median F1)"}
    for seg, m in cols:
        ref[name[seg, m]] = f"{s[(s.seg == seg) & (s.metric == m)].raw_median.iloc[0]:.3f}"
    rows = [ref]
    for cond in COND_ORDER[1:]:
        row = {"Condition": cond}
        for seg, m in cols:
            x = s[(s.seg == seg) & (s.metric == m) & (s.cond == cond)].iloc[0]
            d = diff(x.median_diff)
            if x.p_holm < 0.05:
                d = f"**{d}**"
            p = sci(x.p_holm) if x.p_holm < 0.05 else "ns"
            row[name[seg, m]] = f"{d}; {x.n_better}/{x.n_worse}; {p}"
        rows.append(row)
    s[["seg", "metric", "cond", "raw_median", "cond_median", "median_diff", "n_better",
       "n_worse", "p_holm"]].to_csv(config.TABLE_DIR / "paper_vs_raw.csv", index=False)
    path = config.TABLE_DIR / "paper_vs_raw.md"
    write_md(pd.DataFrame(rows), path)
    path.write_text(path.read_text() + "\nKey: median difference vs raw (bold if p_holm < "
                    "0.05); images better / worse, ties left out; Holm-adjusted p, ns = "
                    "p_holm ≥ 0.05. n = 50 images.\n")
    print(path.read_text())


# ---- table: classical vs Cellpose, raw ------------------------------------------
def tools_table():
    """Classical vs Cellpose on raw images, gathered from several earlier tables."""
    t = _need(config.TABLE_DIR / "tool_comparison.csv")
    t = t[t.cond == "raw"].set_index("metric")
    sp = _need(config.TABLE_DIR / "spacing_breakdown.csv")
    sp = sp[sp.cond == "raw"].set_index("seg")
    sm = _need(config.TABLE_DIR / "summary.csv")
    sm = sm[sm.cond == "raw"].set_index("seg")
    r = pd.read_csv(config.RESULTS_DIR / "results.csv")
    r = r[r.cond == "raw"]
    ob = pd.read_csv(config.RESULTS_DIR / "objects.csv")
    ob = ob[(ob.cond == "raw") & (ob.gt_area >= 300)]

    rows = []
    for m in ("f1_50", "f1_75", "dice"):
        x = t.loc[m]
        rows.append((f"{METRIC_NAME[m]}, median per image", f"{x.classical_median:.3f}",
                     f"{x.cellpose_median:.3f}",
                     f"{diff(x.median_diff)}; Cellpose better on {x.cellpose_better}, "
                     f"worse on {x.cellpose_worse}; p_holm = {sci(x.p_holm)}"))
    n_true = r[r.seg == "classical"].n_gt.sum()
    rows.append((f"Objects found, total (answer key {n_true:,})",
                 *[f"{r[r.seg == s].n_pred.sum():,}" for s in SEG_ORDER], ""))
    rows.append(("Count error per image, mean",
                 *[minus(f"{sm.loc[s, 'count_err_mean']:+.1f}") for s in SEG_ORDER], ""))
    for col, label in [("matched", "Correct matches (IoU ≥ 0.5), total"),
                       ("false_alarms", "False alarms (unmatched outlines), total"),
                       ("misses", "Misses (unmatched true objects), total")]:
        rows.append((label, *[f"{sp.loc[s, col]:,}" for s in SEG_ORDER], ""))
    n_big = (ob.seg == "classical").sum()
    rows.append((f"Misses among nuclei ≥ 300 px² (of {n_big:,})",
                 *[f"{(~ob[ob.seg == s].matched).sum():,} "
                   f"({(~ob[ob.seg == s].matched).mean():.1%})" for s in SEG_ORDER], ""))
    for col, label in [("nn_err", "Spacing error, median per image (px)"),
                       ("nn_err_matched_only", "Spacing error, matched objects only (px)")]:
        rows.append((label, *[minus(f"{sp.loc[s, col]:+.2f}") for s in SEG_ORDER], ""))

    df = pd.DataFrame(rows, columns=["Raw images", "Classical", "Cellpose",
                                     "Cellpose − classical, paired (50 images)"])
    df.to_csv(config.TABLE_DIR / "paper_tools_raw.csv", index=False)
    path = config.TABLE_DIR / "paper_tools_raw.md"
    write_md(df, path)
    path.write_text(path.read_text() + "\nKey: spacing error = predicted minus true median "
                    "nearest-neighbour distance; it uses all predicted objects unless "
                    "marked. Holm correction across the 7 conditions within each metric.\n")
    print(path.read_text())


def main():
    config.TABLE_DIR.mkdir(exist_ok=True)
    example_figure()
    a12_figure()
    vs_raw_table()
    tools_table()


if __name__ == "__main__":
    main()
