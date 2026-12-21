"""
Robustness of the angle estimation (Project 05, common requirements).

Question: how well does the project's Hough method find the rotation angle
when the page is noisy, blurred, unevenly lit or partly covered, and is it
better than a simpler, classic baseline (projection profile)?

Data separation: the Hough settings were chosen on alignment/sayfa.jpg, so
that page is reported as "validation". The 5 synthetic pages (fixed seeds)
were never used for tuning and are the "test" set. Nothing is tuned here.

Each page is rotated at 0-165 degrees in 15 degree steps (line directions
repeat after 180), a condition is applied, and both methods estimate the
angle. A run counts as a success if the error is 1 degree or less.

Run from this folder:  python test_robustness.py
Outputs: results/
"""

import csv
import os
import time

import cv2
import matplotlib

matplotlib.use("Agg")  # save figures without opening a window
import matplotlib.pyplot as plt
import numpy as np

from robustness import (CONDITIONS, ESTIMATORS, ROOT, angle_error, detected_lines,
                        make_page, make_test_image, rotate)

OUT = "results"
ANGLES = list(range(0, 180, 15))
TEST_SEEDS = [1, 2, 3, 4, 5]
SUCCESS_DEG = 1.0

os.makedirs(OUT, exist_ok=True)


def load_gray(path):
    image = cv2.imdecode(np.fromfile(path, np.uint8), cv2.IMREAD_GRAYSCALE)
    if image is None:
        raise FileNotFoundError(path)
    return image


pages = {"sayfa.jpg": ("validation", load_gray(os.path.join(ROOT, "alignment", "sayfa.jpg")))}
for seed in TEST_SEEDS:
    pages[f"synthetic {seed}"] = ("test", make_page(seed))

# --------------------------------------------------
# Run
# --------------------------------------------------
rows = []
for p_index, (page_name, (split, page)) in enumerate(pages.items()):
    print(f"{page_name} ({split})")
    for c_index, condition in enumerate(CONDITIONS):
        for angle in ANGLES:
            seed = 1000 * p_index + 100 * c_index + angle
            img = make_test_image(page, angle, condition, seed)
            for method, estimate in ESTIMATORS.items():
                start = time.perf_counter()
                found = estimate(img)
                seconds = time.perf_counter() - start
                error = float("nan") if found is None else angle_error(found, angle)
                rows.append({
                    "page": page_name, "split": split, "condition": condition,
                    "angle": angle, "method": method, "seed": seed,
                    "estimate": "" if found is None else round(found, 3),
                    "error": round(error, 3),
                    "success": bool(found is not None and error <= SUCCESS_DEG),
                    "seconds": round(seconds, 4),
                })

with open(os.path.join(OUT, "robustness.csv"), "w", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=rows[0].keys())
    writer.writeheader()
    writer.writerows(rows)


def stats(sel):
    errors = np.array([r["error"] for r in sel], float)
    found = errors[~np.isnan(errors)]
    return {
        "success": 100 * np.mean([r["success"] for r in sel]),
        "median": float(np.median(found)) if len(found) else float("nan"),
        "mean": float(np.mean(found)) if len(found) else float("nan"),
        "none": int(np.isnan(errors).sum()),
        "seconds": float(np.mean([r["seconds"] for r in sel])),
    }


# --------------------------------------------------
# Summary
# --------------------------------------------------
summary = []
print(f"\nSuccess = error <= {SUCCESS_DEG} degree.   success % | median error | mean error | no answer")
for split in ("validation", "test"):
    print(f"\n[{split}]")
    for condition in CONDITIONS:
        line = f"  {condition:13}"
        for method in ESTIMATORS:
            sel = [r for r in rows if r["split"] == split and r["condition"] == condition
                   and r["method"] == method]
            s = stats(sel)
            summary.append({"split": split, "condition": condition, "method": method,
                            **{k: round(v, 4) if isinstance(v, float) else v for k, v in s.items()}})
            line += f" | {method.split()[0]:10} {s['success']:5.1f}% {s['median']:6.2f} {s['mean']:6.2f} {s['none']:3d}"
        print(line)

print("\nMean time per estimate")
for method in ESTIMATORS:
    print(f"  {method:30} {stats([r for r in rows if r['method'] == method])['seconds']:.3f} s")

with open(os.path.join(OUT, "summary.csv"), "w", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=summary[0].keys())
    writer.writeheader()
    writer.writerows(summary)

# --------------------------------------------------
# Figure 1: success rate and median error per condition (test pages)
# --------------------------------------------------
colors = {"hough (project)": "tab:blue", "projection profile (baseline)": "tab:orange"}
names = list(CONDITIONS)
x = np.arange(len(names))
fig, axes = plt.subplots(2, 1, figsize=(11, 7), sharex=True)
for i, method in enumerate(ESTIMATORS):
    sel = [next(s for s in summary if s["split"] == "test" and s["condition"] == c
                and s["method"] == method) for c in names]
    axes[0].bar(x + (i - 0.5) * 0.4, [s["success"] for s in sel], 0.4,
                color=colors[method], label=method)
    axes[1].bar(x + (i - 0.5) * 0.4, [s["median"] for s in sel], 0.4, color=colors[method])
axes[0].set_ylabel(f"success % (error <= {SUCCESS_DEG:g} deg)")
axes[0].set_ylim(0, 105)
axes[0].legend()
axes[1].set_ylabel("median angle error (deg, log)")
axes[1].set_yscale("log")
axes[1].set_xticks(x)
axes[1].set_xticklabels(names)
for ax in axes:
    ax.grid(axis="y", alpha=0.3)
fig.suptitle("Angle estimation on 5 synthetic test pages, 12 angles each")
fig.tight_layout()
fig.savefig(os.path.join(OUT, "robustness.png"), dpi=100)
plt.close(fig)

# --------------------------------------------------
# Figure 2: failure examples with intermediate outputs
# --------------------------------------------------
def straighten(img, estimate, truth):
    """Turn back by the estimate. 0/180 cannot be told apart, so the
    candidate nearer to the true angle is used, for display only."""
    turn = min((estimate, estimate + 180), key=lambda a: abs((a - truth + 180) % 360 - 180))
    return rotate(img, -turn, "bilinear", fill=255)[0]


hough = [r for r in rows if r["split"] == "test" and r["method"] == "hough (project)"]
failed = [r for r in hough if not r["success"]]
failed.sort(key=lambda r: -1 if np.isnan(r["error"]) else -r["error"])
examples = []
for r in failed:  # one example per condition, worst first
    if r["condition"] not in [e["condition"] for e in examples]:
        examples.append(r)
    if len(examples) == 3:
        break

illustration = load_gray(os.path.join(ROOT, "input.jpg"))
cases = [(r["page"], r["condition"], r["angle"], r["seed"]) for r in examples]
cases.append(("input.jpg (not a page)", "clean", 30, 0))

fig, axes = plt.subplots(len(cases), 3, figsize=(12, 4 * len(cases)))
for row_axes, (page_name, condition, angle, seed) in zip(axes, cases):
    page = illustration if page_name.startswith("input") else pages[page_name][1]
    img = make_test_image(page, angle, condition, seed)
    found = ESTIMATORS["hough (project)"](img)
    edges, lines = detected_lines(img)
    overlay = cv2.cvtColor(edges, cv2.COLOR_GRAY2RGB) // 3
    for x1, y1, x2, y2 in lines:
        cv2.line(overlay, (int(x1), int(y1)), (int(x2), int(y2)), (255, 60, 60), 3)
    found_text = "no lines" if found is None else f"{found:.1f} deg"
    row_axes[0].imshow(img, cmap="gray", vmin=0, vmax=255)
    row_axes[0].set_title(f"{page_name}, {condition}, true {angle} deg")
    row_axes[1].imshow(overlay)
    row_axes[1].set_title(f"Canny edges + {len(lines)} Hough lines")
    if found is None:
        row_axes[2].text(0.5, 0.5, "no estimate", ha="center", va="center")
    else:
        row_axes[2].imshow(straighten(img, found, angle), cmap="gray", vmin=0, vmax=255)
    row_axes[2].set_title(f"estimate {found_text} -> turned back")
    for ax in row_axes:
        ax.axis("off")
fig.tight_layout()
fig.savefig(os.path.join(OUT, "failures.png"), dpi=70)
plt.close(fig)

print(f"\nSaved to {OUT}/")
