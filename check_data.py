"""check_data.py: one-time check that the dataset loads the way data.py expects.

CS 279 final project, Autumn 2026. Theresa Jiao, Angel Ochoa Rodriguez.

Run it once after downloading BBBC039:

    python check_data.py

It prints:
  - how many images are in each split (expect 100 / 50 / 50)
  - whether any test image is missing its mask
  - how many nuclei the first few masks decode to (regions per mask value),
    which is how we confirmed our fix to the mask decoding
  - the median nucleus diameter on the TRAINING split. We copied this
    number into config.CELLPOSE_DIAMETER (28.3 px).
It also writes figures/data_check.png: two test images with ground-truth
outlines (top), and the decoded masks with one random color per nucleus
(bottom). Touching nuclei should get different colors.

Code drafted with AI assistance (Claude, Anthropic) and reviewed, edited, and revised by the team.
"""
import matplotlib
matplotlib.use("Agg")       # save figures to files without opening a window
import matplotlib.pyplot as plt
import numpy as np
from skimage import io
from skimage.segmentation import find_boundaries

import config
from data import decode_mask, mask_values, read_image, read_mask, split_ids


def main():
    for split in ("training", "validation", "test"):
        print(f"{split:>10}: {len(split_ids(split))} images")

    test = split_ids("test")
    missing = [i for i in test if not (config.IMAGE_DIR / f"{i}.tif").exists()
               or not (config.MASK_DIR / f"{i}.png").exists()]
    print(f"test images missing an image or mask: {len(missing)}", missing[:3])

    print("\nmask decoding (first 3 test masks):")
    for image_id in test[:3]:
        m = io.imread(config.MASK_DIR / f"{image_id}.png")
        vals, lab = mask_values(m), decode_mask(m)
        per_value = {int(v): len(np.unique(lab[vals == v])) for v in np.unique(vals) if v}
        areas = np.bincount(lab.ravel())[1:]
        print(f"  {image_id[:32]}: png {m.dtype} {m.shape}, regions per mask value "
              f"{per_value} -> {lab.max()} nuclei, area min/median/max "
              f"{areas.min()}/{int(np.median(areas))}/{areas.max()} px")
    print("  Expect roughly 50-200 nuclei per image with a median area of a few hundred px.\n"
          "  In figures/data_check.png, touching nuclei should have different colors.")

    # Cellpose needs the typical nucleus diameter. We measure it on the training
    # split (not the test split) so the test images never influence a setting.
    diam = []
    for image_id in split_ids(config.CALIB_SPLIT):
        areas = np.bincount(read_mask(image_id).ravel())[1:]
        # diameter of a circle with the same area: area = pi * d^2 / 4
        diam.extend(np.sqrt(4 * areas[areas > 0] / np.pi))
    print(f"\nmedian nucleus diameter, {config.CALIB_SPLIT} split: {np.median(diam):.1f} px "
          f"(config.CELLPOSE_DIAMETER is {config.CELLPOSE_DIAMETER})")

    fig, axes = plt.subplots(2, 2, figsize=(10, 8))
    rng = np.random.default_rng(0)
    for col, image_id in enumerate(test[:2]):
        img, gt = read_image(image_id), read_mask(image_id)
        # stretch brightness for display only, then make it RGB so outlines can be colored
        lo, hi = np.percentile(img, [1, 99.8])
        rgb = np.repeat(np.clip((img - lo) / (hi - lo), 0, 1)[..., None], 3, axis=2)
        rgb[find_boundaries(gt, mode="inner")] = (0.106, 0.686, 0.478)
        axes[0, col].imshow(rgb)
        axes[0, col].set_title(f"{image_id[:24]}  ({gt.max()} GT nuclei)", fontsize=9)
        colors = rng.uniform(0.25, 1.0, (gt.max() + 1, 3))
        colors[0] = 0
        axes[1, col].imshow(colors[gt])
        axes[1, col].set_title("decoded GT: one random color per nucleus", fontsize=9)
    for ax in axes.ravel():
        ax.axis("off")
    fig.tight_layout()
    config.FIG_DIR.mkdir(exist_ok=True)
    fig.savefig(config.FIG_DIR / "data_check.png", dpi=150, bbox_inches="tight")
    print(f"wrote {config.FIG_DIR / 'data_check.png'}")


if __name__ == "__main__":
    main()
