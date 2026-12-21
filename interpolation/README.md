# Resampling: rotation with nearest, bilinear and bicubic interpolation

| File | What it does |
| --- | --- |
| `interpolation.py` | The three methods written pixel by pixel (resize), to read step by step |
| `rotation.py` | The same math on NumPy grids: `rotate()` (inverse mapping around the center) and `resize()` |
| `quality.py` | Quality tests: `reference_test()`, `round_trip()`, masked `psnr()` and `ssim()` |
| `test_interpolation.py` | 2x resize with the loop functions |
| `test_rotation.py` | 0-180 degrees in 15 degree steps, timing and comparison figures |
| `test_quality.py` | The quality experiment below |

Run from this folder (needs numpy, opencv-python, matplotlib, scikit-image):

```bash
python test_rotation.py
python test_quality.py
```

A positive angle turns the image counter-clockwise, as in OpenCV.

## Checks
- `resize()` gives the same pixels as the loop functions in `interpolation.py`.
- 90 and 180 degrees with nearest equal `np.rot90` and a double flip.
- Against `cv2.warpAffine` with the same geometry: nearest and bilinear match (mean difference about 0).
  Bicubic differs by about 1.6 gray levels because OpenCV uses the kernel parameter a = -0.75, here a = -0.5.

## Quality experiment
Hypothesis: inside the valid region, bicubic rotation is closer to the true rotated image than
bilinear, and bilinear closer than nearest neighbor.

**Reference test (main result).** The test image is the input shrunk 4x (block averages).
It is rotated once and compared with a reference: the full-size input rotated, then shrunk the same way.
The reference hardly depends on how it was made (bicubic vs bilinear references differ by 45-52 dB),
so it stands in for the true rotation. Only pixels whose whole neighborhood lies inside the picture count.

Mean over 15, 30, ..., 165 degrees (0, 90 and 180 are exact for every method):

| Image | Nearest PSNR / SSIM | Bilinear | Bicubic | Bicubic, OpenCV |
| --- | --- | --- | --- | --- |
| illustration (`../input.jpg`) | 24.16 dB / 0.897 | 28.37 / 0.939 | 29.94 / 0.945 | 30.16 |
| document (`../alignment/sayfa.jpg`) | 24.41 / 0.886 | 27.25 / 0.932 | 27.70 / 0.943 | 27.74 |
| checkerboard (`images/test.jpg`) | 21.34 / 0.938 | 36.07 / 0.996 | 39.76 / 0.999 | 40.24 |

The hypothesis holds on all three images. The gain is largest on sharp, clean edges (checkerboard)
and smallest on the noisy scanned page. Errors sit on edges (`results/quality/error_maps_45deg.png`).

**Cropping vs interpolation.** In a round trip (+theta, then -theta) with a canvas of the original
size, the corners are lost and PSNR drops to 7-13 dB for every method: that is cropping, not
interpolation. With an expanded canvas the methods separate again
(`results/quality/cropping_vs_interpolation_45deg.png`).

**Why not judge by the round trip?** Going back by -theta sends most pixels to their own source pixel
again: nearest neighbor restores 83-90% of pixels exactly, so its errors cancel and it even beats
bilinear on two images. One rotation against a reference shows the real order
(`results/quality/reference_vs_round_trip.png`).

Results: `results/rotation/` and `results/quality/` (CSV files hold every angle).
