"""
Demo: rotate a page, find the angle without looking at the original, and
straighten it.

    python demo.py                              # alignment/sayfa.jpg, 23 degrees, bicubic
    python demo.py my_scan.jpg 12 bilinear      # any image, angle, method

Saves sonuclar/demo.png with four panels: original, rotated, detected lines,
straightened.

Lines look the same after 180 degrees, so the demo assumes the page is tilted
by less than 90 degrees either way (as with a normal scan). A page that is
more than 90 degrees off comes out upside down.
"""

import os
import sys

import cv2
import matplotlib

matplotlib.use("Agg")  # save the figure without opening a window
import matplotlib.pyplot as plt
import numpy as np

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.append(os.path.join(ROOT, "evaluation"))

from robustness import angle_error, detected_lines, estimate_hough, rotate  # noqa: E402

path = sys.argv[1] if len(sys.argv) > 1 else os.path.join(ROOT, "alignment", "sayfa.jpg")
angle = float(sys.argv[2]) if len(sys.argv) > 2 else 23.0
method = sys.argv[3] if len(sys.argv) > 3 else "bicubic"

# cv2.imread cannot open paths with Turkish letters on Windows, so read the bytes
page = cv2.imdecode(np.fromfile(path, np.uint8), cv2.IMREAD_GRAYSCALE)
if page is None:
    raise SystemExit(f"Could not read {path}")

# 1) Rotate (white fill, like paper)
rotated, _ = rotate(page, angle, method, fill=255)

# 2) Find the angle from the straight lines
found = estimate_hough(rotated)
if found is None:
    raise SystemExit("No straight lines found, the angle cannot be estimated.")

# 3) Choose the tilt between -90 and 90 degrees and turn back
tilt = found if found <= 90 else found - 180
straight, _ = rotate(rotated, -tilt, method, fill=255,
                     output_size=(page.shape[1], page.shape[0]))

print(f"Rotated by {angle:g} degrees with {method} interpolation")
print(f"Estimated tilt: {tilt:.2f} degrees (error {angle_error(found, angle):.2f})")

# 4) Figure
edges, lines = detected_lines(rotated)
overlay = cv2.cvtColor(edges, cv2.COLOR_GRAY2RGB) // 3
for x1, y1, x2, y2 in lines:
    cv2.line(overlay, (int(x1), int(y1)), (int(x2), int(y2)), (255, 60, 60), 3)

panels = [
    (page, "original", "gray"),
    (rotated, f"rotated {angle:g} deg ({method})", "gray"),
    (overlay, f"Canny + {len(lines)} Hough lines", None),
    (straight, f"straightened (estimate {tilt:.2f} deg)", "gray"),
]
fig, axes = plt.subplots(1, 4, figsize=(18, 6))
for ax, (img, title, cmap) in zip(axes, panels):
    ax.imshow(img, cmap=cmap, vmin=0 if cmap else None, vmax=255 if cmap else None)
    ax.set_title(title)
    ax.axis("off")
fig.tight_layout()

out_dir = os.path.join(ROOT, "sonuclar")
os.makedirs(out_dir, exist_ok=True)
out = os.path.join(out_dir, "demo.png")
fig.savefig(out, dpi=80, bbox_inches="tight")
print(f"Saved {out}")
