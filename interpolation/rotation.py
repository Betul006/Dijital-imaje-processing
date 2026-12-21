"""
Image rotation with nearest-neighbor, bilinear and bicubic interpolation.

The per-pixel loops in interpolation.py show each method step by step.
This module does the same math on whole coordinate grids with NumPy, so
rotating a 605x605 image takes well under a second instead of minutes.

Convention: a positive angle rotates the image counter-clockwise on screen,
the same as cv2.getRotationMatrix2D. Rotation is around the image center
c = ((W - 1) / 2, (H - 1) / 2), using inverse mapping:
for every output pixel p', the source position is p = R(-theta)(p' - c') + c.
"""

import math

import numpy as np

METHODS = ("nearest", "bilinear", "bicubic")


# --------------------------------------------------
# Sampling an image at real-valued positions
# --------------------------------------------------

def cubic_weights(t, a=-0.5):
    """Keys cubic kernel weights for the 4 neighbors at offsets -1, 0, 1, 2.

    t is the fractional part (0 <= t < 1). Returns an array of shape (4, ...).
    """
    distances = np.stack([1 + t, t, 1 - t, 2 - t])
    d = np.abs(distances)
    near = (a + 2) * d**3 - (a + 3) * d**2 + 1
    far = a * d**3 - 5 * a * d**2 + 8 * a * d - 4 * a
    return np.where(d <= 1, near, np.where(d < 2, far, 0.0))


def sample(image, source_x, source_y, method="bilinear"):
    """Read the image at real-valued positions (source_x, source_y).

    Positions outside the image are clamped to the nearest edge pixel here;
    rotate() decides which output pixels are valid.
    Returns float64 values with the shape of source_x (plus channels).
    """
    height, width = image.shape[:2]
    img = image.astype(np.float64)

    if method == "nearest":
        xi = np.clip(np.floor(source_x + 0.5).astype(int), 0, width - 1)
        yi = np.clip(np.floor(source_y + 0.5).astype(int), 0, height - 1)
        return img[yi, xi]

    x0 = np.floor(source_x).astype(int)
    y0 = np.floor(source_y).astype(int)
    tx = source_x - x0
    ty = source_y - y0

    if img.ndim == 3:  # broadcast the weights over the color channels
        tx = tx[..., None]
        ty = ty[..., None]

    if method == "bilinear":
        xa = np.clip(x0, 0, width - 1)
        xb = np.clip(x0 + 1, 0, width - 1)
        ya = np.clip(y0, 0, height - 1)
        yb = np.clip(y0 + 1, 0, height - 1)
        top = img[ya, xa] * (1 - tx) + img[ya, xb] * tx
        bottom = img[yb, xa] * (1 - tx) + img[yb, xb] * tx
        return top * (1 - ty) + bottom * ty

    if method == "bicubic":
        wx = cubic_weights(tx)
        wy = cubic_weights(ty)
        result = 0.0
        for m in range(4):          # rows y0-1 .. y0+2
            yi = np.clip(y0 + m - 1, 0, height - 1)
            row = 0.0
            for n in range(4):      # columns x0-1 .. x0+2
                xi = np.clip(x0 + n - 1, 0, width - 1)
                row = row + img[yi, xi] * wx[n]
            result = result + row * wy[m]
        # The Keys weights already sum to 1; dividing keeps the same result
        # as the loop version in interpolation.py.
        return result / (wx.sum(axis=0) * wy.sum(axis=0))

    raise ValueError(f"Unknown method: {method}. Use one of {METHODS}.")


def to_image_dtype(values, like):
    """Round and clip float values back to the dtype of the input image."""
    if np.issubdtype(like.dtype, np.integer):
        limits = np.iinfo(like.dtype)
        values = np.rint(np.clip(values, limits.min, limits.max))
    return values.astype(like.dtype)


# --------------------------------------------------
# Resize (same result as the loop functions in interpolation.py)
# --------------------------------------------------

def resize(image, new_width, new_height, method="bilinear"):
    height, width = image.shape[:2]
    xs = (np.arange(new_width) + 0.5) * width / new_width - 0.5
    ys = (np.arange(new_height) + 0.5) * height / new_height - 0.5
    source_x, source_y = np.meshgrid(xs, ys)
    return to_image_dtype(sample(image, source_x, source_y, method), image)


# --------------------------------------------------
# Rotation
# --------------------------------------------------

def rotated_size(width, height, angle):
    """Canvas size that holds the whole rotated image (no cropping)."""
    t = math.radians(angle)
    c, s = abs(math.cos(t)), abs(math.sin(t))
    new_width = math.ceil(width * c + height * s - 1e-9)
    new_height = math.ceil(height * c + width * s - 1e-9)
    return new_width, new_height


def rotate(image, angle, method="bilinear", expand=True, fill=0, output_size=None):
    """Rotate the image counter-clockwise by angle degrees around its center.

    expand=True  -> canvas grows so no corner is cut off.
    expand=False -> output keeps the input size (corners are cropped).
    output_size=(width, height) sets the canvas size directly; the centers of
    input and output still line up. Used to rotate back into the original frame.

    Returns (rotated_image, valid_mask). valid_mask is True where the output
    pixel comes from inside the input image; other pixels get `fill`.
    """
    height, width = image.shape[:2]
    if output_size is not None:
        new_width, new_height = output_size
    elif expand:
        new_width, new_height = rotated_size(width, height, angle)
    else:
        new_width, new_height = width, height

    cx, cy = (width - 1) / 2, (height - 1) / 2
    ncx, ncy = (new_width - 1) / 2, (new_height - 1) / 2

    t = math.radians(angle)
    cos_t, sin_t = math.cos(t), math.sin(t)

    # Output pixel grid, relative to the output center
    dx, dy = np.meshgrid(np.arange(new_width) - ncx, np.arange(new_height) - ncy)

    # Inverse mapping. With y pointing down, a counter-clockwise rotation on
    # screen is p' - c' = [[cos, sin], [-sin, cos]] (p - c), so its inverse is:
    source_x = cos_t * dx - sin_t * dy + cx
    source_y = sin_t * dx + cos_t * dy + cy

    # A source position is inside the image if it falls on a pixel's area
    valid = (
        (source_x >= -0.5) & (source_x <= width - 0.5)
        & (source_y >= -0.5) & (source_y <= height - 0.5)
    )

    values = sample(image, source_x, source_y, method)
    output = to_image_dtype(values, image)
    output[~valid] = fill
    return output, valid
