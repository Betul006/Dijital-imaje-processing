"""
Tools for testing the angle estimation under controlled conditions.

- make_page():          synthetic text pages with a fixed random seed, used as
                        test pages (the Hough settings were chosen on
                        alignment/sayfa.jpg, never on these).
- CONDITIONS:           noise, blur, uneven lighting and an occluding patch.
- estimate_hough():     the project's method (alignment/gun3.py, unchanged).
- estimate_projection(): a simpler, classic baseline for scanned pages.
"""

import os
import string
import sys

import cv2
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.append(os.path.join(ROOT, "interpolation"))
sys.path.append(os.path.join(ROOT, "alignment"))

from gun3 import aci_hatasi, aci_tahmin  # noqa: E402  (Betul's method)
from rotation import rotate              # noqa: E402

# Same settings as aci_tahmin() in alignment/gun3.py, used only to draw
# the detected lines in the failure figures.
CANNY = (50, 150)
HOUGH = dict(rho=1, theta=np.pi / 180, threshold=100, maxLineGap=10)


def angle_error(estimate, truth):
    """Error in degrees for line directions (0 and 180 look the same)."""
    return aci_hatasi(estimate, truth, 180)


# --------------------------------------------------
# Synthetic test pages
# --------------------------------------------------

def random_word(rng):
    length = int(rng.integers(2, 10))
    return "".join(rng.choice(list(string.ascii_lowercase), length))


def make_page(seed, width=850, height=1100):
    """A white page with a title, paragraphs in 1 or 2 columns and maybe a box."""
    rng = np.random.default_rng(seed)
    page = np.full((height, width), 255, np.uint8)
    margin = 70
    font = cv2.FONT_HERSHEY_SIMPLEX

    # Title
    title = " ".join(random_word(rng) for _ in range(3)).capitalize()
    cv2.putText(page, title, (margin, 110), font, 1.3, 0, 3, cv2.LINE_AA)

    columns = int(rng.integers(1, 3))
    gap = 40
    col_width = (width - 2 * margin - (columns - 1) * gap) // columns
    scale = float(rng.uniform(0.55, 0.8))
    line_step = int(rng.integers(26, 36))
    bottom = height - margin

    # Optional figure box in the first column
    box_bottom = 0
    if rng.random() < 0.5:
        top = 170
        box_bottom = top + int(rng.integers(120, 220))
        cv2.rectangle(page, (margin, top), (margin + col_width, box_bottom), 0, 2)
        box_bottom += 30

    for col in range(columns):
        x0 = margin + col * (col_width + gap)
        y = max(180, box_bottom) if col == 0 else 180
        while y < bottom:
            x = x0
            if rng.random() < 0.12:          # paragraph break
                y += line_step
                continue
            line_end = x0 + col_width * float(rng.uniform(0.6, 1.0))
            while True:
                word = random_word(rng)
                (w, _), _ = cv2.getTextSize(word + " ", font, scale, 1)
                if x + w > line_end:
                    break
                cv2.putText(page, word, (x, y), font, scale, 0, 1, cv2.LINE_AA)
                x += w
            y += line_step
    return page


# --------------------------------------------------
# Controlled conditions (applied after rotation, like a scan)
# --------------------------------------------------

def add_noise(sigma):
    def apply(img, rng):
        noisy = img.astype(np.float64) + rng.normal(0, sigma, img.shape)
        return np.clip(noisy, 0, 255).astype(np.uint8)
    return apply


def add_blur(sigma):
    def apply(img, rng):
        return cv2.GaussianBlur(img, (0, 0), sigma)
    return apply


def uneven_light(img, rng):
    """Brightness falls from 100% on one side to 40% on the other."""
    ramp = np.linspace(1.0, 0.4, img.shape[1])
    return np.clip(img.astype(np.float64) * ramp[None, :], 0, 255).astype(np.uint8)


def occlusion(img, rng):
    """A dark patch (e.g. a sticky note or photo) over a quarter of the image."""
    out = img.copy()
    h, w = img.shape
    ph, pw = h // 2, w // 2
    y = int(rng.integers(0, h - ph))
    x = int(rng.integers(0, w - pw))
    out[y:y + ph, x:x + pw] = 60
    return out


CONDITIONS = {
    "clean": lambda img, rng: img,
    "noise 10": add_noise(10),
    "noise 25": add_noise(25),
    "noise 50": add_noise(50),
    "blur 1": add_blur(1),
    "blur 2": add_blur(2),
    "blur 4": add_blur(4),
    "uneven light": uneven_light,
    "occlusion": occlusion,
}


def make_test_image(page, angle, condition, seed):
    """Rotate the page (white fill, like paper) and apply a condition."""
    rotated, _ = rotate(page, angle, "bilinear", fill=255)
    rng = np.random.default_rng(seed)
    return CONDITIONS[condition](rotated, rng)


# --------------------------------------------------
# Angle estimators. Both return degrees in [0, 180), or None.
# --------------------------------------------------

def estimate_hough(img):
    """The project's method: Canny + Hough lines, most common direction.

    Newer OpenCV versions return an empty array instead of None when Hough
    finds no line; aci_tahmin() then gives NaN. Treat that as "no answer".
    """
    with np.errstate(all="ignore"):
        found = aci_tahmin(img)
    if found is None or np.isnan(found):
        return None
    return float(found)


def estimate_projection(img, work_width=200, fine_step=0.1):
    """Baseline: projection profile.

    Turn the page by each candidate angle and add up the ink in every row.
    When the text lines are level, rows alternate between full lines and
    empty gaps, so the row sums vary the most. Coarse search every 1 degree,
    then a fine search around the best one.
    """
    scale = work_width / img.shape[1]
    small = cv2.resize(img, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    _, ink = cv2.threshold(small, 0, 1, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)

    def score(angle):
        level, _ = rotate(ink, -angle, "nearest", fill=0)
        return float(np.var(level.sum(axis=1)))

    coarse = np.arange(0, 180, 1.0)
    best = coarse[int(np.argmax([score(a) for a in coarse]))]
    fine = np.arange(best - 1, best + 1 + 1e-9, fine_step)
    best = fine[int(np.argmax([score(a) for a in fine]))]
    return float(best % 180)


ESTIMATORS = {
    "hough (project)": estimate_hough,
    "projection profile (baseline)": estimate_projection,
}


def detected_lines(img):
    """Canny edges and Hough segments with the gun3.py settings (for figures)."""
    edges = cv2.Canny(img, *CANNY)
    lines = cv2.HoughLinesP(edges, minLineLength=img.shape[1] // 8, **HOUGH)
    return edges, (lines.reshape(-1, 4) if lines is not None else np.zeros((0, 4), int))
