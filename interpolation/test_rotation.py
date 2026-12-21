"""
Rotate input.jpg at 15 degree steps with nearest, bilinear and bicubic
interpolation, time each run, and save comparison figures.

Run from this folder:  python test_rotation.py
Outputs: results/rotation/
"""

import csv
import os
import time

import cv2
import matplotlib

matplotlib.use("Agg")  # save figures without opening a window
import matplotlib.pyplot as plt

from rotation import METHODS, rotate

INPUT = os.path.join("..", "input.jpg")  # same image as the rotation report
OUT = os.path.join("results", "rotation")
ANGLES = list(range(0, 181, 15))
ZOOM_ANGLE = 30

os.makedirs(OUT, exist_ok=True)

image = cv2.imread(INPUT)
if image is None:
    raise FileNotFoundError(f"Image not found: {INPUT}")
image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
height, width = image.shape[:2]
print(f"Input: {width}x{height}")

# 1) Rotate at every angle with every method, and time it
rows = []
results = {}
for angle in ANGLES:
    for method in METHODS:
        start = time.perf_counter()
        rotated, valid = rotate(image, angle, method)
        seconds = time.perf_counter() - start
        results[angle, method] = rotated
        rows.append({
            "angle": angle,
            "method": method,
            "width": rotated.shape[1],
            "height": rotated.shape[0],
            "valid_pixels": int(valid.sum()),
            "seconds": round(seconds, 4),
        })
    print(f"{angle:4} deg -> {rotated.shape[1]}x{rotated.shape[0]}")

with open(os.path.join(OUT, "timing.csv"), "w", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=rows[0].keys())
    writer.writeheader()
    writer.writerows(rows)

print("\nMean time per rotation")
for method in METHODS:
    times = [r["seconds"] for r in rows if r["method"] == method]
    print(f"  {method:8}: {sum(times) / len(times):.3f} s")

# 2) All angles with bilinear interpolation
cols = 5
n_rows = -(-len(ANGLES) // cols)
plt.figure(figsize=(cols * 3, n_rows * 3))
for i, angle in enumerate(ANGLES):
    plt.subplot(n_rows, cols, i + 1)
    plt.imshow(results[angle, "bilinear"])
    plt.title(f"{angle} deg")
    plt.axis("off")
plt.tight_layout()
plt.savefig(os.path.join(OUT, "all_angles_bilinear.png"), dpi=80)
plt.close()

# 3) Zoomed crop at one angle: the methods differ on edges, so crop the
#    window with the most edges (flat areas look the same in all methods)
size = 60
gray = cv2.cvtColor(results[ZOOM_ANGLE, "bilinear"], cv2.COLOR_RGB2GRAY)
_, valid = rotate(image, ZOOM_ANGLE, "nearest")
edges = cv2.magnitude(cv2.Sobel(gray, cv2.CV_64F, 1, 0), cv2.Sobel(gray, cv2.CV_64F, 0, 1))
edges[cv2.erode(valid.astype("uint8"), None, iterations=size) == 0] = 0  # stay inside the image
density = cv2.boxFilter(edges, -1, (size, size))
cy, cx = divmod(int(density.argmax()), density.shape[1])
top, left = cy - size // 2, cx - size // 2

plt.figure(figsize=(12, 4))
for i, method in enumerate(METHODS):
    crop = results[ZOOM_ANGLE, method][top:top + size, left:left + size]
    plt.subplot(1, 3, i + 1)
    plt.imshow(crop, interpolation="nearest")  # show the real pixels
    plt.title(f"{method}, {ZOOM_ANGLE} deg")
    plt.axis("off")
plt.tight_layout()
plt.savefig(os.path.join(OUT, f"zoom_{ZOOM_ANGLE}deg.png"), dpi=100)
plt.close()

print(f"\nSaved to {OUT}/")
