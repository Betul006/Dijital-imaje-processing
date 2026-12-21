"""
Interpolation quality experiment (Project 05).

Hypothesis: inside the valid region, bicubic rotation is closer to the true
rotated image than bilinear, and bilinear closer than nearest neighbor.
Rotations by multiples of 90 degrees lose nothing with any method.

Two tests, for each image, angle (0-180, 15 degree steps) and method:

1. Reference test (main result): rotate ONCE and compare with a reference
   rotation made at 4x resolution (see quality.reference_test).
   OpenCV's warpAffine with the same geometry is the baseline.

2. Round trip: rotate by +theta, back by -theta, compare with the original.
   Used to separate cropping from interpolation:
     cropped_whole  : same-size canvas, whole image  (cropping + edges + interpolation)
     expanded_whole : expanded canvas, whole image   (edges + interpolation)
     interior       : expanded canvas, valid interior (interpolation only)
   It also shows a trap: nearest neighbor sends most pixels back to their
   own source pixel, so its round-trip error looks smaller than it is.

Run from this folder:  python test_quality.py
Outputs: results/quality/
"""

import csv
import math
import os

import cv2
import matplotlib

matplotlib.use("Agg")  # save figures without opening a window
import matplotlib.pyplot as plt
import numpy as np

from quality import psnr, reference_test, round_trip, ssim
from rotation import METHODS

OUT = os.path.join("results", "quality")
ANGLES = list(range(0, 181, 15))
IMAGES = {
    "illustration": os.path.join("..", "input.jpg"),
    "document": os.path.join("..", "alignment", "sayfa.jpg"),
    "checkerboard": os.path.join("images", "test.jpg"),
}
DETAIL_ANGLE = 45
COLORS = {"nearest": "tab:red", "bilinear": "tab:blue", "bicubic": "tab:green"}

os.makedirs(OUT, exist_ok=True)


def load(path):
    image = cv2.imread(path)
    if image is None:
        raise FileNotFoundError(f"Image not found: {path}")
    return cv2.cvtColor(image, cv2.COLOR_BGR2RGB)


def fmt(value):
    return "inf" if math.isinf(value) else f"{value:.2f}"


# --------------------------------------------------
# Run both tests
# --------------------------------------------------
rows = []
for image_name, path in IMAGES.items():
    image = load(path)
    print(f"\n{image_name} ({image.shape[1]}x{image.shape[0]})   reference-test PSNR (dB)")
    for angle in ANGLES:
        for method in METHODS:
            _, test, ref, mask = reference_test(image, angle, method)
            _, test_cv, _, _ = reference_test(image, angle, method, backend="opencv")
            cropped, _ = round_trip(image, angle, method, expand=False)
            restored, interior = round_trip(image, angle, method)
            rows.append({
                "image": image_name,
                "angle": angle,
                "method": method,
                "ref_psnr": psnr(ref, test, mask),
                "ref_ssim": ssim(ref, test, mask),
                "ref_psnr_opencv": psnr(ref, test_cv, mask),
                "ref_ssim_opencv": ssim(ref, test_cv, mask),
                "rt_psnr_cropped_whole": psnr(image, cropped),
                "rt_psnr_expanded_whole": psnr(image, restored),
                "rt_psnr_interior": psnr(image, restored, interior),
                "rt_ssim_interior": ssim(image, restored, interior),
            })
        print(f"  {angle:3} deg  " + "  ".join(
            f"{r['method']}={fmt(r['ref_psnr'])}" for r in rows[-3:]))


def rounded(row):
    return {k: (round(v, 4) if isinstance(v, float) and not math.isinf(v) else v)
            for k, v in row.items()}


with open(os.path.join(OUT, "quality.csv"), "w", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=rows[0].keys())
    writer.writeheader()
    writer.writerows(rounded(r) for r in rows)


def select(image_name, method, skip_right=True):
    return [r for r in rows if r["image"] == image_name and r["method"] == method
            and not (skip_right and r["angle"] % 90 == 0)]


# --------------------------------------------------
# Summary: mean over angles that are not multiples of 90
# (those are exact for every method, PSNR = inf)
# --------------------------------------------------
keys = [k for k in rows[0] if k not in ("image", "angle", "method")]
summary = []
print("\nMean over non-right angles      reference test        |  round trip, interior")
print("                                ours PSNR/SSIM   OpenCV  |  PSNR")
for image_name in IMAGES:
    for method in METHODS:
        sel = select(image_name, method)
        entry = {"image": image_name, "method": method}
        entry.update({k: round(float(np.mean([r[k] for r in sel])), 4) for k in keys})
        summary.append(entry)
        print(f"  {image_name:12} {method:8}  {entry['ref_psnr']:6.2f} / {entry['ref_ssim']:.3f}"
              f"   {entry['ref_psnr_opencv']:6.2f}  |  {entry['rt_psnr_interior']:6.2f}")

with open(os.path.join(OUT, "summary.csv"), "w", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=summary[0].keys())
    writer.writeheader()
    writer.writerows(summary)

plot_angles = [a for a in ANGLES if a % 90 != 0]

# Figure 1 (main): reference-test PSNR against angle, one panel per image
fig, axes = plt.subplots(1, len(IMAGES), figsize=(5 * len(IMAGES), 4))
for ax, image_name in zip(axes, IMAGES):
    for method in METHODS:
        sel = select(image_name, method)
        ax.plot(plot_angles, [r["ref_psnr"] for r in sel], "o-",
                color=COLORS[method], label=f"{method} (ours)")
        ax.plot(plot_angles, [r["ref_psnr_opencv"] for r in sel], "x--",
                color=COLORS[method], alpha=0.6, label=f"{method} (OpenCV)")
    ax.set_title(image_name)
    ax.set_xlabel("rotation angle (degrees)")
    ax.set_xticks(plot_angles)
    ax.tick_params(axis="x", labelrotation=90)
    ax.grid(alpha=0.3)
axes[0].set_ylabel("PSNR vs reference, valid region (dB)")
axes[0].legend(fontsize=8)
fig.suptitle("One rotation compared with a 4x-resolution reference "
             "(0, 90, 180 are exact and left out)")
fig.tight_layout()
fig.savefig(os.path.join(OUT, "psnr_vs_angle.png"), dpi=100)
plt.close(fig)

# Figure 2: cropping vs interpolation at one angle (round trip)
settings = [("rt_psnr_cropped_whole", "cropped canvas,\nwhole image"),
            ("rt_psnr_expanded_whole", "expanded canvas,\nwhole image"),
            ("rt_psnr_interior", "expanded canvas,\nvalid interior")]
fig, axes = plt.subplots(1, len(IMAGES), figsize=(5 * len(IMAGES), 4), sharey=True)
for ax, image_name in zip(axes, IMAGES):
    for i, method in enumerate(METHODS):
        row = next(r for r in rows if r["image"] == image_name
                   and r["method"] == method and r["angle"] == DETAIL_ANGLE)
        x = np.arange(len(settings)) + (i - 1) * 0.25
        ax.bar(x, [row[k] for k, _ in settings], 0.25, color=COLORS[method], label=method)
    ax.set_xticks(np.arange(len(settings)))
    ax.set_xticklabels([label for _, label in settings], fontsize=8)
    ax.set_title(f"{image_name}, round trip {DETAIL_ANGLE} deg")
    ax.grid(axis="y", alpha=0.3)
axes[0].set_ylabel("PSNR (dB)")
axes[0].legend()
fig.tight_layout()
fig.savefig(os.path.join(OUT, f"cropping_vs_interpolation_{DETAIL_ANGLE}deg.png"), dpi=100)
plt.close(fig)

# Figure 3: the round-trip trap. Same methods, two tests.
fig, axes = plt.subplots(1, len(IMAGES), figsize=(5 * len(IMAGES), 4), sharey=True)
for ax, image_name in zip(axes, IMAGES):
    entries = [e for e in summary if e["image"] == image_name]
    x = np.arange(len(METHODS))
    ax.bar(x - 0.2, [e["ref_psnr"] for e in entries], 0.4, color="tab:gray",
           label="reference test (one rotation)")
    ax.bar(x + 0.2, [e["rt_psnr_interior"] for e in entries], 0.4, color="tab:orange",
           label="round trip (+theta, -theta)")
    ax.set_xticks(x)
    ax.set_xticklabels(METHODS)
    ax.set_title(image_name)
    ax.grid(axis="y", alpha=0.3)
axes[0].set_ylabel("mean PSNR, valid region (dB)")
axes[0].legend(fontsize=8)
fig.suptitle("Round trip flatters nearest neighbor: most pixels go back to their own source")
fig.tight_layout()
fig.savefig(os.path.join(OUT, "reference_vs_round_trip.png"), dpi=100)
plt.close(fig)

# Figure 4: where the error is (reference test, checkerboard, detail angle)
image = load(IMAGES["checkerboard"])
fig, axes = plt.subplots(1, len(METHODS) + 1, figsize=(16, 3.6))
for ax, method in zip(axes[1:], METHODS):
    _, test, ref, mask = reference_test(image, DETAIL_ANGLE, method)
    error = np.abs(ref.astype(float) - test.astype(float)).mean(axis=2)
    error[~mask] = np.nan  # outside the valid region
    shown = ax.imshow(error, cmap="magma", vmin=0, vmax=40)
    ax.set_title(f"{method}: PSNR {psnr(ref, test, mask):.1f} dB")
axes[0].imshow(ref)
axes[0].set_title(f"reference, {DETAIL_ANGLE} deg")
for ax in axes:
    ax.axis("off")
fig.colorbar(shown, ax=axes[1:], fraction=0.02, label="mean abs error (0-255)")
fig.savefig(os.path.join(OUT, f"error_maps_{DETAIL_ANGLE}deg.png"), dpi=100, bbox_inches="tight")
plt.close(fig)

print(f"\nSaved to {OUT}/")
