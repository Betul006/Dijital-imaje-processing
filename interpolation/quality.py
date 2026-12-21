"""
Measuring interpolation quality with a round trip: rotate by +theta, rotate
back by -theta, and compare with the original image.

A rotated image loses quality for two different reasons:
  1. Cropping: with a canvas of the original size, the corners leave the
     picture and come back black. Near the edge of the picture, bilinear and
     bicubic also mix real pixels with the black fill.
  2. Interpolation: every pixel is rebuilt from its neighbors.
To measure only (2), the metrics are computed on the "valid interior": pixels
whose whole interpolation neighborhood stayed inside the picture in both
rotations.
"""

import math

import cv2
import numpy as np
from skimage.metrics import structural_similarity

from rotation import rotate, rotated_size

# How far a method looks around a position: bicubic uses 2 pixels on each
# side, bilinear 1, nearest none. An extra pixel covers rounding at the edge.
MARGIN = {"nearest": 1, "bilinear": 2, "bicubic": 3}

OPENCV_FLAGS = {
    "nearest": cv2.INTER_NEAREST,
    "bilinear": cv2.INTER_LINEAR,
    "bicubic": cv2.INTER_CUBIC,
}


def erode(mask, pixels):
    """Shrink a True/False mask by the given number of pixels."""
    if pixels <= 0:
        return mask
    kernel = np.ones((2 * pixels + 1, 2 * pixels + 1), np.uint8)
    return cv2.erode(mask.astype(np.uint8), kernel).astype(bool)


def rotate_opencv(image, angle, method, output_size):
    """OpenCV baseline with the same center and canvas as rotate()."""
    height, width = image.shape[:2]
    new_width, new_height = output_size
    cx, cy = (width - 1) / 2, (height - 1) / 2
    matrix = cv2.getRotationMatrix2D((cx, cy), angle, 1.0)
    matrix[0, 2] += (new_width - 1) / 2 - cx
    matrix[1, 2] += (new_height - 1) / 2 - cy
    return cv2.warpAffine(image, matrix, (new_width, new_height),
                          flags=OPENCV_FLAGS[method], borderValue=0)


def round_trip(image, angle, method, expand=True, backend="ours"):
    """Rotate by +angle and back by -angle into the original frame.

    Returns (restored_image, interior_mask).
    expand=False crops the corners in the first rotation.
    """
    height, width = image.shape[:2]
    if expand:
        middle_size = rotated_size(width, height, angle)
    else:
        middle_size = (width, height)

    if backend == "ours":
        middle, _ = rotate(image, angle, method, output_size=middle_size)
        restored, _ = rotate(middle, -angle, method, output_size=(width, height))
    elif backend == "opencv":
        middle = rotate_opencv(image, angle, method, middle_size)
        restored = rotate_opencv(middle, -angle, method, (width, height))
    else:
        raise ValueError(f"Unknown backend: {backend}")

    # The geometry is the same for both backends, so the mask comes from ours:
    # valid after the first rotation, shrunk by the method's reach, carried
    # back with the second rotation, and shrunk again.
    margin = MARGIN[method]
    ones = np.ones((height, width), np.uint8)
    _, valid1 = rotate(ones, angle, "nearest", output_size=middle_size)
    carried, valid2 = rotate(erode(valid1, margin).astype(np.uint8), -angle,
                             "nearest", output_size=(width, height))
    interior = erode((carried > 0) & valid2, margin)
    return restored, interior


def area_downsample(image, factor):
    """Shrink by an integer factor, averaging each factor x factor block."""
    height, width = image.shape[:2]
    return cv2.resize(image, (width // factor, height // factor),
                      interpolation=cv2.INTER_AREA)


def reference_test(image, angle, method, factor=4, truth_method="bicubic",
                   backend="ours"):
    """Rotate once and compare with a reference ("ground truth") rotation.

    The round trip favors nearest neighbor: going back by -theta lands most
    pixels on their own source pixel again, so its errors cancel. Here the
    error is measured after ONE rotation instead:
      - the test image is the input shrunk by `factor` (block averages);
      - the reference is the input rotated at full size, then shrunk the
        same way. Rotating at 4x the resolution and averaging 4x4 blocks
        leaves almost no interpolation error in the reference.
    Pixel centers line up because the shrink maps the center of a W-pixel
    row to the center of its W/factor-pixel row.

    Returns (low_res_input, rotated_test, reference, valid_mask).
    """
    height, width = image.shape[:2]
    height, width = height - height % factor, width - width % factor
    image = image[:height, :width]
    low = area_downsample(image, factor)

    out_size = rotated_size(low.shape[1], low.shape[0], angle)
    big_size = (out_size[0] * factor, out_size[1] * factor)

    big, big_valid = rotate(image, angle, truth_method, output_size=big_size)
    reference = area_downsample(big, factor)
    test, test_valid = rotate(low, angle, method, output_size=out_size)
    if backend == "opencv":  # same geometry, so the mask above still holds
        test = rotate_opencv(low, angle, method, out_size)

    # Valid: the reference block is fully inside the picture, and the test
    # pixel's interpolation neighborhood is too.
    big_valid = erode(big_valid, MARGIN[truth_method])
    block_inside = area_downsample(big_valid.astype(np.float32), factor) > 0.999
    mask = erode(block_inside, 1) & erode(test_valid, MARGIN[method])
    return low, test, reference, mask


def psnr(original, restored, mask=None):
    """Peak signal-to-noise ratio in dB (higher is better). inf = identical."""
    diff = original.astype(np.float64) - restored.astype(np.float64)
    if mask is not None:
        diff = diff[mask]
    mse = np.mean(diff ** 2)
    if mse == 0:
        return math.inf
    return 10 * math.log10(255.0 ** 2 / mse)


def ssim(original, restored, mask=None):
    """Structural similarity on the gray image, averaged over the mask (1 = identical)."""
    gray_a = cv2.cvtColor(original, cv2.COLOR_RGB2GRAY)
    gray_b = cv2.cvtColor(restored, cv2.COLOR_RGB2GRAY)
    _, ssim_map = structural_similarity(gray_a, gray_b, data_range=255, full=True)
    if mask is not None:
        # SSIM looks at a 7x7 window: keep windows fully inside the mask
        return float(ssim_map[erode(mask, 3)].mean())
    return float(ssim_map.mean())
