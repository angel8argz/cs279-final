"""Run once after downloading BBBC039. Confirms the data matches what data.py
assumes, and prints the Cellpose diameter to put in config.py.

    python check_data.py

Checks: split sizes; every test image has a mask; how the PNG masks are
encoded and how many nuclei they decode to; whether any decoded nucleus is
split into disconnected pieces; median nucleus diameter on the TRAINING split.
Writes figures/data_check.png (two test images with GT outlines) for a visual check.

Code drafted with AI assistance (Claude, Anthropic) and reviewed by the team.
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from skimage import io, measure
from skimage.segmentation import find_boundaries

import config
from data import decode_mask, read_image, read_mask, split_ids


def main():
    for split in ("training", "validation", "test"):
        print(f"{split:>10}: {len(split_ids(split))} images")

    test = split_ids("test")
    missing = [i for i in test if not (config.IMAGE_DIR / f"{i}.tif").exists()
               or not (config.MASK_DIR / f"{i}.png").exists()]
    print(f"test images missing an image or mask: {len(missing)}", missing[:3])

    print("\nmask encoding (first 3 test masks):")
    for image_id in test[:3]:
        m = io.imread(config.MASK_DIR / f"{image_id}.png")
        flat = m.reshape(-1, m.shape[-1]) if m.ndim == 3 else m.reshape(-1, 1)
        n_colors = len(np.unique(flat, axis=0))
        lab = decode_mask(m)
        n_obj = lab.max()
        pieces = sum(measure.label(lab == k).max() > 1 for k in range(1, n_obj + 1))
        areas = np.bincount(lab.ravel())[1:]
        print(f"  {image_id[:32]}: png {m.dtype} {m.shape}, {n_colors} distinct values "
              f"-> {n_obj} nuclei, {pieces} split into pieces, area min/median "
              f"{areas.min()}/{int(np.median(areas))} px")
    print("  If 'distinct values' is only 2-4, the masks are class maps, not instance\n"
          "  labels, and data.decode_mask needs changing before going further.")

    diam = []
    for image_id in split_ids(config.CALIB_SPLIT):
        areas = np.bincount(read_mask(image_id).ravel())[1:]
        diam.extend(np.sqrt(4 * areas[areas > 0] / np.pi))
    print(f"\nmedian nucleus diameter, {config.CALIB_SPLIT} split: {np.median(diam):.1f} px "
          f"(config.CELLPOSE_DIAMETER is {config.CELLPOSE_DIAMETER})")

    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    for ax, image_id in zip(axes, test[:2]):
        img, gt = read_image(image_id), read_mask(image_id)
        lo, hi = np.percentile(img, [1, 99.8])
        rgb = np.repeat(np.clip((img - lo) / (hi - lo), 0, 1)[..., None], 3, axis=2)
        rgb[find_boundaries(gt, mode="inner")] = (0.106, 0.686, 0.478)
        ax.imshow(rgb)
        ax.set_title(f"{image_id[:24]}  ({gt.max()} GT nuclei)", fontsize=9)
        ax.axis("off")
    config.FIG_DIR.mkdir(exist_ok=True)
    fig.savefig(config.FIG_DIR / "data_check.png", dpi=150, bbox_inches="tight")
    print(f"wrote {config.FIG_DIR / 'data_check.png'}")


if __name__ == "__main__":
    main()
