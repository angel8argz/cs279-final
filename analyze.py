"""analyze.py: turns the results CSVs into our tables, statistics and figures.

CS 279 final project, Autumn 2026. Theresa Jiao, Angel Ochoa Rodriguez.

Run this after run_experiments.py. It only reads the CSVs (and, for the
overlays, the cached masks), so it never re-segments and takes seconds.

The main statistical test: for each condition, we compare its per-image
score with raw on the SAME 50 images (paired), using a Wilcoxon signed-rank
test. We use Wilcoxon instead of a paired t-test because it does not assume
the per-image differences are normally distributed. With 6 conditions tested against
raw, some small p-values would show up by chance, so we Holm-correct them.

    python analyze.py                # everything
    python analyze.py --no-overlays  # skip overlays (they need data/ + cached masks)
    python analyze.py --suffix _min30  # size-filtered run: reads results_min30.csv etc.
                                       # and writes every table/figure name + "_min30"

Tables (tables/):
    summary.csv / .md     mean +/- SD of Dice, IoU, F1@0.5, F1@0.75, count error
    stats.csv / .md       each condition vs raw, per segmenter and metric:
                          median paired difference, # images better/worse,
                          Wilcoxon signed-rank p, Holm-adjusted p (family =
                          the conditions tested within one segmenter x metric)
    morph_summary.csv     morphology error per condition (bias and mean |error|)
    misses_by_size.csv/.md  share of true nuclei left unmatched, by true size
    runtime.csv           mean segmentation time per image (s)
    degradation.csv       mean F1@0.5 clean vs degraded (only if those runs exist)
Figures (figures/, PNG + PDF):
    f1_boxplot            per-image F1@0.5 and F1@0.75 by condition x segmenter
    morph_error           area error (%), centroid displacement, eccentricity error
    nn_distance_error     predicted minus true median nearest-neighbour distance
    degradation           mean F1@0.5 clean vs degraded (only if those runs exist)
    overlays_<segmenter>  best / worst raw image, and the largest per-image change
                          vs raw (GT outline = aqua, prediction outline = orange)

Statistics: scipy.stats.wilcoxon, statsmodels multipletests (Holm).
Plots: matplotlib + seaborn.
Code drafted with AI assistance (Claude, Anthropic) and reviewed, edited, and revised by the team.
"""
import argparse

import matplotlib
matplotlib.use("Agg")       # save figures to files without opening a window
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy.stats import wilcoxon
from statsmodels.stats.multitest import multipletests

import config
from preprocessing import CONDITIONS

# Shared plot settings. diagnostics.py and paper_figures.py import these too,
# so every figure uses the same colors and order.
COND_ORDER = list(CONDITIONS)
SEG_ORDER = ["classical", "cellpose"]
SEG_COLORS = {"classical": "#2a78d6", "cellpose": "#eb6834"}
GT_RGB, PRED_RGB = (0.106, 0.686, 0.478), (0.922, 0.408, 0.204)   # aqua, orange
INK, INK_2, GRID = "#0b0b0b", "#52514e", "#e6e5e1"
METRICS = ["dice", "iou", "f1_50", "f1_75", "count_err"]
TEST_METRICS = ["f1_50", "f1_75", "dice"]
SUFFIX = ""     # set by --suffix; added to every table / figure name

plt.rcParams.update({
    "font.size": 9, "axes.titlesize": 10, "axes.labelsize": 9,
    "axes.edgecolor": INK_2, "axes.labelcolor": INK, "text.color": INK,
    "xtick.color": INK_2, "ytick.color": INK_2,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "axes.grid.axis": "y", "grid.color": GRID, "grid.linewidth": 0.6,
    "legend.frameon": False, "savefig.dpi": 200, "figure.dpi": 100,
})


def save(fig, name):
    """Save a figure as PNG and PDF (the PDF stays sharp when zoomed), then close it."""
    config.FIG_DIR.mkdir(exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(config.FIG_DIR / f"{name}{SUFFIX}.{ext}", bbox_inches="tight")
    plt.close(fig)
    print("figure:", name)


def write_md(df, path, floatfmt="{:.3f}"):
    """Minimal markdown table writer (avoids the optional 'tabulate' dependency)."""
    cols = [str(c) for c in df.columns]
    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for _, row in df.iterrows():
        cells = [floatfmt.format(v) if isinstance(v, (float, np.floating)) else str(v) for v in row]
        lines.append("| " + " | ".join(cells) + " |")
    path.write_text("\n".join(lines) + "\n")


def ordered(df):
    """Sort rows by segmenter, then condition, in our fixed order (not alphabetical)."""
    df = df.copy()
    df["cond"] = pd.Categorical(df["cond"], [c for c in COND_ORDER if c in set(df["cond"])], ordered=True)
    df["seg"] = pd.Categorical(df["seg"], [s for s in SEG_ORDER if s in set(df["seg"])], ordered=True)
    return df.sort_values(["seg", "cond"])


# ---- tables ---------------------------------------------------------------
def summary_table(df):
    """Mean and SD of each metric over the 50 images, per segmenter x condition."""
    g = df.groupby(["seg", "cond"], observed=True)[METRICS]
    mean, sd = g.mean(), g.std()
    mean.round(4).add_suffix("_mean").join(sd.round(4).add_suffix("_sd")).to_csv(
        config.TABLE_DIR / f"summary{SUFFIX}.csv")
    pretty = mean.copy().astype(object)
    for m in METRICS:
        pretty[m] = [f"{a:.3f} ± {b:.3f}" for a, b in zip(mean[m], sd[m])]
    pretty["n_images"] = g.size()
    write_md(pretty.reset_index(), config.TABLE_DIR / f"summary{SUFFIX}.md")
    print(pretty.to_string())


def stats_table(df):
    """Each condition vs raw, paired by image (see the test described at the top)."""
    out = []
    for seg in [s for s in SEG_ORDER if s in set(df["seg"])]:
        for metric in TEST_METRICS:
            # one row per image, one column per condition
            wide = df[df.seg == seg].pivot_table(index="image", columns="cond",
                                                 values=metric, observed=True)
            conds = [c for c in COND_ORDER if c in wide.columns and c != "raw"]
            rows = []
            for c in conds:
                pair = wide[["raw", c]].dropna()
                diff = pair[c] - pair["raw"]
                # Wilcoxon fails if every difference is 0; that case is "no change" (p = 1)
                p = 1.0 if np.allclose(diff, 0) else wilcoxon(pair[c], pair["raw"]).pvalue
                rows.append(dict(seg=seg, metric=metric, cond=c, n=len(diff),
                                 raw_median=pair["raw"].median(), cond_median=pair[c].median(),
                                 median_diff=diff.median(), n_better=int((diff > 0).sum()),
                                 n_worse=int((diff < 0).sum()), p=p))
            if rows:
                # Holm correction across the conditions for this segmenter x metric
                adj = multipletests([r["p"] for r in rows], method="holm")[1]
                for r, a in zip(rows, adj):
                    r["p_holm"] = a
                out.extend(rows)
    st = pd.DataFrame(out)
    st.to_csv(config.TABLE_DIR / f"stats{SUFFIX}.csv", index=False)
    write_md(st, config.TABLE_DIR / f"stats{SUFFIX}.md", floatfmt="{:.4g}")
    return st


def morph_table(mo):
    """Shape errors of matched nuclei. "bias" keeps the sign (do we shrink or
    grow nuclei on average?); "abs_err" ignores it (how far off are we?).
    Area bias is a median, so a few nuclei with huge errors can't dominate it."""
    mo = mo.assign(abs_area_rel=mo.area_rel_err.abs(), abs_ecc=mo.ecc_err.abs(),
                   abs_solidity=mo.solidity_err.abs())
    g = mo.groupby(["seg", "cond"], observed=True)
    t = pd.DataFrame({
        "n_matched": g.size(),
        "area_bias_pct": 100 * g.area_rel_err.median(),
        "area_abs_err_pct": 100 * g.abs_area_rel.mean(),
        "centroid_err_px": g.centroid_err.mean(),
        "ecc_bias": g.ecc_err.mean(), "ecc_abs_err": g.abs_ecc.mean(),
        "solidity_bias": g.solidity_err.mean(), "solidity_abs_err": g.abs_solidity.mean(),
    }).round(4)
    t.to_csv(config.TABLE_DIR / f"morph_summary{SUFFIX}.csv")
    print(t.to_string())


# ---- figures --------------------------------------------------------------
def _box(ax, data, y, ylabel, zero_line=False, points=True):
    """Boxes per condition x segmenter. points=True overlays one dot per row
    (use for per-image data; per-nucleus data is too dense for dots)."""
    order = [c for c in COND_ORDER if c in set(data["cond"])]
    hue_order = [s for s in SEG_ORDER if s in set(data["seg"])]
    sns.boxplot(data=data, x="cond", y=y, hue="seg", order=order, hue_order=hue_order,
                palette=SEG_COLORS, showfliers=False, width=0.7, linewidth=0.9,
                gap=0.15, ax=ax)
    if points:
        sns.stripplot(data=data, x="cond", y=y, hue="seg", order=order, hue_order=hue_order,
                      palette=SEG_COLORS, dodge=True, size=2, alpha=0.45, jitter=0.15,
                      legend=False, ax=ax)
    if zero_line:
        ax.axhline(0, color=INK_2, lw=0.8, ls="--", zorder=0)
    ax.set_xlabel("preprocessing condition")
    ax.set_ylabel(ylabel)
    ax.tick_params(axis="x", rotation=30)


def _one_legend(fig, axes):
    """Replace each subplot's legend with one shared legend above the figure."""
    handles, labels = axes[0].get_legend_handles_labels()
    for ax in axes:
        if ax.get_legend():
            ax.get_legend().remove()
    fig.legend(handles, labels, title=None, loc="lower center", ncol=len(labels),
               bbox_to_anchor=(0.5, 1.0))


def fig_f1(df):
    """Our main figure: per-image F1 at both IoU thresholds."""
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8), sharey=True, layout="constrained")
    _box(axes[0], df, "f1_50", "instance F1 (per image)")
    _box(axes[1], df, "f1_75", "instance F1 (per image)")
    axes[0].set_title("Matched at IoU ≥ 0.5")
    axes[1].set_title("Matched at IoU ≥ 0.75")
    _one_legend(fig, axes)
    save(fig, "f1_boxplot")


def fig_morph(mo):
    """Boxes summarize all matched nuclei; whiskers 1.5 IQR, outliers not drawn."""
    mo = mo.assign(area_pct=100 * mo.area_rel_err)
    fig, axes = plt.subplots(1, 3, figsize=(14, 3.8), layout="constrained")
    _box(axes[0], mo, "area_pct", "area error, pred − true (%)", zero_line=True, points=False)
    _box(axes[1], mo, "centroid_err", "centroid displacement (px)", points=False)
    _box(axes[2], mo, "ecc_err", "eccentricity error, pred − true", zero_line=True, points=False)
    axes[0].set_title("Nuclear area")
    axes[1].set_title("Nuclear position")
    axes[2].set_title("Nuclear shape")
    _one_legend(fig, axes)
    save(fig, "morph_error")


def fig_nn(df):
    """Spacing error per image: positive means the tool's nuclei look farther
    apart than they really are (for example, because it missed some)."""
    df = df.assign(nn_err=df.nn_pred - df.nn_gt)
    fig, ax = plt.subplots(figsize=(6.5, 3.6), layout="constrained")
    _box(ax, df, "nn_err", "pred − true (px)", zero_line=True)
    ax.set_title("Median nearest-neighbour nucleus distance, per image")
    ax.legend(title=None, loc="best")
    save(fig, "nn_distance_error")


def fig_degradation():
    """Clean vs degraded images (optional experiment; skipped if not run)."""
    frames = [pd.read_csv(p) for p in [config.RESULTS_DIR / "results.csv",
                                       config.RESULTS_DIR / "results_noise.csv",
                                       config.RESULTS_DIR / "results_illum.csv"] if p.exists()]
    if len(frames) < 2:
        return
    d = ordered(pd.concat(frames))
    t = d.groupby(["seg", "degrade", "cond"], observed=True).f1_50.agg(["mean", "std"]).round(4)
    t.to_csv(config.TABLE_DIR / f"degradation{SUFFIX}.csv")
    deg_order = [k for k in ("clean", "noise", "illum") if k in set(d.degrade)]
    deg_colors = {"clean": INK_2, "noise": "#1baf7a", "illum": "#6250d6"}
    segs = [s for s in SEG_ORDER if s in set(d.seg)]
    fig, axes = plt.subplots(1, len(segs), figsize=(5.5 * len(segs), 3.6), sharey=True,
                             squeeze=False, layout="constrained")
    for ax, seg in zip(axes[0], segs):
        sns.pointplot(data=d[d.seg == seg], x="cond", y="f1_50", hue="degrade",
                      order=[c for c in COND_ORDER if c in set(d.cond)], hue_order=deg_order,
                      palette=deg_colors, dodge=0.4, linestyle="none", errorbar=("ci", 95),
                      markersize=5, err_kws={"linewidth": 1}, ax=ax)
        ax.set_title(seg)
        ax.set_xlabel("preprocessing condition")
        ax.set_ylabel("mean F1 at IoU 0.5 (95% CI)")
        ax.tick_params(axis="x", rotation=30)
    _one_legend(fig, list(axes[0]))
    save(fig, "degradation")


def fig_overlays(df):
    """Outlines drawn on the images, so we can see what the scores mean:
    best and worst raw image, and the image that changed the most vs raw."""
    from skimage.segmentation import find_boundaries
    from data import read_image, read_mask

    def panel(ax, image_id, cond, seg, tag="clean"):
        # one image with the answer key outlined in aqua and the prediction in orange
        cache = config.mask_path(tag, seg, cond, image_id)
        if not cache.exists():
            ax.axis("off")
            return
        img, gt = read_image(image_id), read_mask(image_id)
        pred = np.load(cache)["mask"].astype(np.int32)
        lo, hi = np.percentile(img, [1, 99.8])
        rgb = np.repeat(np.clip((img - lo) / (hi - lo), 0, 1)[..., None], 3, axis=2)
        rgb[find_boundaries(gt, mode="inner")] = GT_RGB
        rgb[find_boundaries(pred, mode="inner")] = PRED_RGB
        f1 = df[(df.image == image_id) & (df.cond == cond) & (df.seg == seg)].f1_50.iloc[0]
        ax.imshow(rgb)
        ax.set_title(f"{image_id[:16]} · {cond} · F1@0.5 = {f1:.2f}", fontsize=8)
        ax.axis("off")

    for seg in [s for s in SEG_ORDER if s in set(df.seg)]:
        d = df[df.seg == seg]
        raw = d[d.cond == "raw"].set_index("image").f1_50
        wide = d.pivot_table(index="image", columns="cond", values="f1_50", observed=True)
        others = [c for c in wide.columns if c != "raw"]
        if raw.empty or not others:
            continue
        # the (image, condition) whose F1 moved the most away from raw, in either direction
        delta = wide[others].sub(wide["raw"], axis=0)
        img_x, cond_x = delta.abs().stack().idxmax()
        fig, axes = plt.subplots(2, 2, figsize=(10, 8.4), layout="constrained")
        panel(axes[0, 0], raw.idxmax(), "raw", seg)
        panel(axes[0, 1], raw.idxmin(), "raw", seg)
        panel(axes[1, 0], img_x, "raw", seg)
        panel(axes[1, 1], img_x, cond_x, seg)
        fig.suptitle(f"{seg}: best raw (top left), worst raw (top right), largest change "
                     f"vs raw (bottom)\nGT outline aqua, prediction outline orange", fontsize=9)
        save(fig, f"overlays_{seg}")


def misses_table(ob):
    """Share of TRUE nuclei left unmatched (IoU < 0.5), by true nucleus size."""
    edges = list(config.MISS_SIZE_BINS) + [np.inf]
    names = [f"{a}-{b} px" if np.isfinite(b) else f">={a} px" for a, b in zip(edges, edges[1:])]
    ob = ob.assign(size=pd.Categorical(pd.cut(ob.gt_area, edges, labels=names, right=False),
                                       names, ordered=True))
    g = ob.groupby(["seg", "cond", "size"], observed=False)
    t = pd.DataFrame({"n_true": g.size(), "n_missed": g.matched.apply(lambda m: int((~m).sum())),
                      "share_missed": 1 - g.matched.mean()}).round(4)
    t.to_csv(config.TABLE_DIR / f"misses_by_size{SUFFIX}.csv")
    wide = t.share_missed.unstack("size").reset_index()
    write_md(wide, config.TABLE_DIR / f"misses_by_size{SUFFIX}.md")
    print(wide.to_string(index=False))


def main():
    global SUFFIX
    ap = argparse.ArgumentParser()
    ap.add_argument("--suffix", default="",
                    help='which run to analyze, e.g. "_min30" reads results_min30.csv '
                         'and writes tables/figures ending in _min30')
    ap.add_argument("--no-overlays", action="store_true")
    args = ap.parse_args()
    SUFFIX = args.suffix
    config.TABLE_DIR.mkdir(exist_ok=True)

    df = ordered(pd.read_csv(config.RESULTS_DIR / f"results{SUFFIX}.csv"))
    mo = ordered(pd.read_csv(config.RESULTS_DIR / f"morph{SUFFIX}.csv"))
    ob_path = config.RESULTS_DIR / f"objects{SUFFIX}.csv"

    summary_table(df)
    print(stats_table(df).to_string())
    morph_table(mo)
    if ob_path.exists():
        misses_table(ordered(pd.read_csv(ob_path)))
    # runtime: mean seconds per image for each segmenter x condition
    rt = df.groupby(["seg", "cond"], observed=True).seg_time.mean().round(3)
    rt.to_csv(config.TABLE_DIR / f"runtime{SUFFIX}.csv")

    fig_f1(df)
    fig_morph(mo)
    fig_nn(df)
    if not SUFFIX:
        fig_degradation()
    if not args.no_overlays and not SUFFIX:   # overlays show the unfiltered masks
        fig_overlays(df)


if __name__ == "__main__":
    main()
