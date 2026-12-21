---
title: "Image Rotation, Resampling and Alignment"
subtitle: "FEE311 Digital Image Processing · Project 05 · Group FEE311-G03"
author: "Betül Alkan · Emirhan Karaaslan · Mehmethan Ural"
---

## Abstract

We rotate images around their center with inverse mapping and three interpolation methods
(nearest neighbor, bilinear, bicubic), measure how much quality each method keeps, and estimate the
unknown rotation of a scanned page from its straight lines. On the valid region of three test images,
one rotation compared with a reference made at four times the resolution gives a mean PSNR of
21.3–24.4 dB for nearest neighbor, 27.3–36.1 dB for bilinear and 27.7–39.8 dB for bicubic. A common
shortcut, rotating forward and back, makes nearest neighbor look better than it is, because 83–90% of
its pixels return to their own source. The Hough-based angle estimate has a mean error of 0.01° on
clean pages and cannot tell 0° from 180° (a square: 0° from 90°). On five unseen synthetic pages it
survives uneven light and occlusion but fails under strong noise and blur, where a simpler projection
profile method succeeds; the two methods fail in opposite places.

## 1. Introduction and research questions

Rotating a digital image is not a pure geometric operation: every output pixel lands between input
pixels, so its value must be rebuilt from neighbors, and the canvas either grows or cuts the corners.
Undoing an unknown rotation, as when straightening a scanned page, also needs an estimate of the angle.
Following the project brief, we asked three questions:

- **Q1 – Interpolation.** Inside the region that stays valid after rotation, does bicubic interpolation
  keep more quality than bilinear, and bilinear more than nearest neighbor? Are multiples of 90° exact?
- **Q2 – Angle estimation.** Can the rotation of a text page be found from its straight lines, and
  when is the orientation ambiguous?
- **Q3 – Robustness.** How does the estimate behave under noise, blur, uneven light and occlusion,
  compared with a simpler conventional method?

## 2. Methods

### 2.1 Rotation by inverse mapping

Pixel centers lie on integer coordinates and the image center is
$c = \big(\tfrac{W-1}{2}, \tfrac{H-1}{2}\big)$. Forward mapping (sending each input pixel to its new
place) leaves holes and collisions, so we use inverse mapping: for every output pixel $p'$ we compute
its source position

$$p = R(-\theta)\,(p' - c') + c,$$

where $c'$ is the center of the output canvas. With the image $y$ axis pointing down and a positive
angle meaning counter-clockwise on screen (as in OpenCV), this is
$x = \cos\theta\,dx - \sin\theta\,dy + c_x$, $y = \sin\theta\,dx + \cos\theta\,dy + c_y$ with
$(dx, dy) = p' - c'$. The canvas grows to $W' = \lceil |W\cos\theta| + |H\sin\theta| \rceil$ and
$H' = \lceil |H\cos\theta| + |W\sin\theta| \rceil$, so no corner is cut (605 px at 0°, 741 px at 15°,
827 px at 30°, 856 px at 45°). A source position is valid if it lies on the area of an input pixel,
$-0.5 \le x \le W - 0.5$ (likewise for $y$); other output pixels get a fill value. The function also
returns this valid-pixel mask. The first version (`main.py`) loops over pixels with nearest neighbor
and turns clockwise; the final version (`interpolation/rotation.py`) turns counter-clockwise and
evaluates whole coordinate grids with NumPy.

### 2.2 Interpolation

For a source position with integer part $(x_0, y_0)$ and fractional part $(t_x, t_y)$:

- **Nearest neighbor** takes the pixel at $\lfloor x + 0.5 \rfloor$. It creates no new values and
  makes slanted edges jagged.
- **Bilinear** mixes the four neighbors:
  $f = (1-t_x)(1-t_y)p_{00} + t_x(1-t_y)p_{10} + (1-t_x)t_y p_{01} + t_x t_y p_{11}$.
  Being an average, it softens edges.
- **Bicubic** mixes a 4×4 neighborhood with the Keys cubic kernel [3], $a = -0.5$:
  $w(d) = (a+2)|d|^3 - (a+3)|d|^2 + 1$ for $|d| \le 1$,
  $w(d) = a|d|^3 - 5a|d|^2 + 8a|d| - 4a$ for $1 < |d| < 2$, and 0 otherwise.
  Some weights are negative, which keeps edges sharp but can overshoot, so results are clipped to
  0–255 and rounded.

Neighbors outside the image are clamped to the nearest edge pixel. The three methods are also written
pixel by pixel for readability (`interpolation/interpolation.py`).

**Validation of the implementation.** The vectorized code gives exactly the same pixels as the
pixel-by-pixel version for all three methods; rotations by 90° and 180° with nearest neighbor equal
`np.rot90` and a double flip; the loop version in `main.py`, turned the other way, differs in 0 of
6,724 pixels. Against OpenCV's `warpAffine` with the same geometry the mean absolute difference is
below 0.03 gray levels for nearest neighbor and bilinear and 1.6 for bicubic, because OpenCV uses
$a = -0.75$.

**Runtime.** For a 605×605 color image the vectorized rotation takes on average 0.02 s (nearest),
0.06 s (bilinear) and 0.28 s (bicubic). The pixel loops need 0.6 s, 1.6 s and 10.7 s just to enlarge a
200×200 crop to 400×400.

### 2.3 Angle estimation (Hough)

The page is converted to gray, Canny [5] finds the edges (thresholds 50 and 150) and the probabilistic
Hough transform [6] finds straight segments (threshold 100, minimum length 1/8 of the image width,
maximum gap 10 px). Each segment gives a direction in $[0°, 180°)$. A length-weighted histogram with
1° bins gives the dominant direction; the median of the segments within 5° of the peak refines it.
To straighten, the page is turned back by the estimate. Because lines cannot distinguish $\alpha$ from
$\alpha + 180°$, the combined program (`proje.py`) tries both and keeps the one closer to the original
page; the demonstration (`demo.py`) instead assumes the page is tilted by less than 90°, which needs no
original.

### 2.4 Baseline: projection profile

As a simpler conventional comparator we use the projection profile common for scanned documents. A
200 px wide copy is binarized with Otsu's threshold; for every candidate angle the ink is turned level
and summed per row. When the text lines are level, rows alternate between full lines and empty gaps,
so the variance of the row sums is largest. The search runs every 1° and then every 0.1° around the
best angle.

## 3. Experimental setup

**Images.** A drawing (`input.jpg`, 605×605), a scanned journal page (`alignment/sayfa.jpg`, 850×1203)
and a checkerboard (`interpolation/images/test.jpg`, 640×448).

**Reference test (Q1).** A single rotation is compared with a reference rotation. The test image is the
input shrunk 4× by block averaging; the reference is the full-size input rotated with bicubic
interpolation and shrunk the same way. Block averaging over 4×4 pixels removes almost all
interpolation error of the large rotation, and the pixel centers of both canvases line up exactly.
References made with bilinear instead of bicubic differ from these by only 45–52 dB, far less than the
errors being measured. Only pixels whose whole interpolation neighborhood lies inside the picture are
counted (margin 1, 2 and 3 px for nearest, bilinear and bicubic). Metrics are PSNR on the color image
and SSIM [4] on the gray image, averaged over the mask. Angles 15°–165° in 15° steps; 0°, 90° and 180°
are exact for every method and left out of the means. OpenCV is the baseline.

**Round trip (Q1).** The image is rotated by $+\theta$ and back by $-\theta$ into the original frame and
compared with the original in three settings: a canvas of the original size (cropping, edges and
interpolation), an expanded canvas (edges and interpolation) and the valid interior of the expanded
canvas (interpolation only).

**Alignment (Q2).** `proje.py` rotates the scanned page at 0°–345° in 15° steps with each interpolation
method, estimates the angle, turns the page back and reports the angular error (period 180°) and the
mean absolute gray-level difference to the original over the valid region. A filled square and a
filled disk test ambiguous shapes.

**Robustness (Q3).** The Hough settings were chosen on the scanned page, so it serves as the validation
page. Five synthetic pages (title, one or two columns of text, sometimes a box; fixed seeds 1–5) form
the test set and were never used for tuning. Each page is rotated at 0°–165° in 15° steps and one of
nine conditions is applied, as a scanner would: none, Gaussian noise ($\sigma$ = 10, 25, 50), Gaussian
blur ($\sigma$ = 1, 2, 4 px), brightness falling from 100% to 40% across the page, or a dark patch over a
quarter of the image. A run succeeds if the angular error is at most 1°. Every random step has a fixed
seed. Software: Python 3.11, NumPy 2.4, OpenCV 5.1, scikit-image 0.26.

## 4. Results

### 4.1 Rotation and interpolation quality (Q1)

![Figure 1. The drawing rotated from 0° to 180° in 15° steps (bilinear, expanded canvas).](../interpolation/results/rotation/all_angles_bilinear.png){width=82%}

![Figure 2. The region with the most edges at 30°: nearest neighbor is jagged, bilinear soft, bicubic sharper.](../interpolation/results/rotation/zoom_30deg.png){width=82%}

| Image | Nearest | Bilinear | Bicubic | Bicubic (OpenCV) |
| --- | --- | --- | --- | --- |
| Drawing | 24.16 / 0.897 | 28.37 / 0.939 | 29.94 / 0.945 | 30.16 / 0.944 |
| Scanned page | 24.41 / 0.886 | 27.25 / 0.932 | 27.70 / 0.943 | 27.74 / 0.946 |
| Checkerboard | 21.34 / 0.938 | 36.07 / 0.996 | 39.76 / 0.999 | 40.24 / 0.999 |

Table: Table 1. Reference test, mean over 15°–165° (PSNR in dB / SSIM, valid region).

Bicubic is best and nearest neighbor worst on every image and at every angle (Figure 3). The gap is
largest on clean, sharp edges (18 dB on the checkerboard) and smallest on the noisy scan (3 dB), where
the page's own noise hides part of the difference. The errors sit on edges, not in flat areas
(Figure 4). The curves are nearly flat over the angles and symmetric ($\theta$ and $180° - \theta$ give
the same result). Rotations by 0°, 90° and 180° are exact for all methods, because every source
position falls on a pixel center. OpenCV's bicubic ($a = -0.75$) is 0.04–0.5 dB better than ours
($a = -0.5$).

![Figure 3. PSNR of one rotation against the reference. Solid: our implementation; dashed: OpenCV.](../interpolation/results/quality/psnr_vs_angle.png){width=100%}

![Figure 4. Where the error is: checkerboard at 45°, absolute error against the reference (white: outside the valid region).](../interpolation/results/quality/error_maps_45deg.png){width=100%}

**Cropping versus interpolation.** In the round trip at 45°, a canvas of the original size loses the
corners and every method drops to 7–13 dB (Figure 5). With an expanded canvas the methods separate
again, and the whole image and the valid interior give almost the same values. The large loss is
therefore caused by cropping, not by interpolation.

![Figure 5. Round trip at 45°: cropped canvas, expanded canvas and valid interior.](../interpolation/results/quality/cropping_vs_interpolation_45deg.png){width=100%}

**The round-trip trap.** Judged by the round trip alone, nearest neighbor beats bilinear on the drawing
and the scan (Figure 6). Turning back by $-\theta$ sends most output pixels to their own source pixel:
nearest neighbor restores 90.0% (15°), 84.7% (30°) and 83.1% (45°) of the drawing's pixels exactly, so
its errors cancel, while bilinear blurs twice. A single rotation against a reference shows the real
order. **Q1: supported**, with the condition that quality must be measured against an independent
reference.

![Figure 6. Mean PSNR of the same methods in the two tests.](../interpolation/results/quality/reference_vs_round_trip.png){width=100%}

### 4.2 Angle estimation and ambiguous orientations (Q2)

On the scanned page the estimate has a mean error of 0.01° and a maximum of 0.03° over the 24 angles,
for all three interpolation methods. After straightening, the mean gray-level difference to the
original is 1.69 (nearest), 5.39 (bilinear) and 3.14 (bicubic) on a 0–255 scale. These numbers come
from a round trip, so they show that the page is aligned but must not be used to rank the methods
(section 4.1). Figure 7 shows the demonstration: the page is rotated by 23°, the tilt is found as
22.99° without the original, and the page is straightened.

![Figure 7. Demonstration (`demo.py`): original, rotated by 23°, Canny edges with Hough lines, straightened.](figures/demo.png){width=100%}

**Ambiguity.** Straight lines carry a direction, not an orientation: a page turned by $\alpha$ and by
$\alpha + 180°$ gives the same lines, so the estimate is defined only modulo 180°; `proje.py` resolves
this with the original page, `demo.py` with the assumption of a tilt below 90°. A filled square is
symmetric under 90° turns: its estimate is always in $[0°, 90°)$, so for true angles of 90°–165° the
error is about 90° measured with period 180° but at most 0.11° with period 90°. A disk has no straight
edges and gives no estimate at all. **Q2: supported** for text pages, with these limits.

### 4.3 Robustness and the baseline (Q3)

| Condition | Hough (project) | Projection profile (baseline) |
| --- | --- | --- |
| none | 100% | 100% |
| noise $\sigma$ = 10 | 100% | 100% |
| noise $\sigma$ = 25 | 17% | 100% |
| noise $\sigma$ = 50 | 13% | 100% |
| blur $\sigma$ = 1 | 100% | 100% |
| blur $\sigma$ = 2 | 100% | 100% |
| blur $\sigma$ = 4 | 5% (no lines in 57 runs) | 83% |
| uneven light | 100% | 8% |
| occlusion | 100% | 0% |

Table: Table 2. Success rate (error ≤ 1°) on the five test pages, 60 runs per cell.

When they succeed, the median error is about 0.01° for Hough and 0.1° or less for the projection
profile; Hough needs 0.03 s per estimate, the baseline 0.23 s. The validation page shows the same
pattern; there the baseline also fails at blur $\sigma$ = 2 (33%), probably because its 200 px working
copy loses the small print.

![Figure 8. Success rate and median angular error per condition on the test pages.](../evaluation/results/robustness.png){width=88%}

The two methods fail in opposite places (Figure 9). Hough works on edges: strong noise produces
thousands of false edges and segments, and strong blur leaves no edges at all. The projection profile
works on dark pixels: uneven light turns the dark side of the page into "ink", and a dark patch
dominates the row sums, so it follows the patch instead of the text. On a picture that is not a page
(the drawing) the Hough lines come from the drawing and the angle is meaningless. **Q3: mixed.** The
project's method is more accurate, faster and robust to light and occlusion, but not to strong noise
or blur, where the simpler baseline is better.

![Figure 9. Failures of the Hough method: input, Canny edges with Hough lines, page turned back by the estimate.](../evaluation/results/failures.png){width=68%}

## 5. Discussion

**Why interpolation matters.** Any angle other than a multiple of 90° maps output pixels between input
pixels. Nearest neighbor keeps the original values but moves edges by up to half a pixel, which makes
them jagged; bilinear removes the steps but blurs; bicubic uses a wider, partly negative kernel and
comes closest to the true rotation. The differences concentrate on edges, which are exactly what the
angle estimation relies on.

**Why some images are ambiguous.** The estimate depends on what the image looks like after rotation.
If the image looks the same after a turn of $\phi$ (180° for text lines, 90° for a square, any angle
for a disk), no method that looks only at the rotated image can recover the turn beyond $\phi$. Extra
knowledge is needed: the original image, an assumption about the range of tilt, or the reading
direction of the text.

**Limitations.** The real test material is one scanned page, one drawing and one checkerboard; the
robustness test uses synthetic pages, and more real scans would strengthen it. The reference test
shrinks the images (the drawing to 151×151 px). The reference is itself made with bicubic
interpolation, although its sensitivity to that choice is small (45–52 dB). SSIM is computed on gray
values only. The inputs are JPEG files with compression artefacts. The Hough parameters were tuned by
hand on one page and not re-tuned for noise or blur; denoising before Canny or combining both
estimators would be natural next steps. Translation and scale, which the brief lists as optional,
were not studied.

## 6. Conclusion

Inverse mapping with an expanded canvas rotates images without holes or cut corners, and the choice of
interpolation decides how much detail survives: bicubic is consistently best and nearest neighbor
worst, as long as quality is measured against an independent reference rather than by rotating back.
Straight lines give the tilt of a text page to about 0.01°, but only modulo 180°, and they break down
under strong noise or blur, where a projection profile still works; the two approaches complement each
other.

## Contributions

- **Emirhan Karaaslan:** first rotation program with inverse mapping and nearest neighbor (`main.py`)
  and its technical description.
- **Betül Alkan:** angle estimation and alignment (`alignment/`), the combined program (`proje.py`) and
  the README.
- **Mehmethan Ural:** interpolation methods and fast rotation (`interpolation/`), the quality
  experiments, the robustness tests with the projection-profile baseline (`evaluation/`) and the
  demonstration (`demo.py`).

Code, results and instructions: <https://github.com/Betul006/Dijital-imaje-processing>

## References

1. D. A. Forsyth and J. Ponce, *Computer Vision: A Modern Approach*, 2nd ed., Pearson, 2012.
2. R. C. Gonzalez and R. E. Woods, *Digital Image Processing*, 4th ed., Pearson, 2018.
3. R. G. Keys, "Cubic convolution interpolation for digital image processing," *IEEE Trans. Acoustics,
   Speech, and Signal Processing*, vol. 29, no. 6, pp. 1153–1160, 1981.
4. Z. Wang, A. C. Bovik, H. R. Sheikh and E. P. Simoncelli, "Image quality assessment: from error
   visibility to structural similarity," *IEEE Trans. Image Processing*, vol. 13, no. 4, pp. 600–612, 2004.
5. J. Canny, "A computational approach to edge detection," *IEEE Trans. Pattern Analysis and Machine
   Intelligence*, vol. 8, no. 6, pp. 679–698, 1986.
6. J. Matas, C. Galambos and J. Kittler, "Robust detection of lines using the progressive probabilistic
   Hough transform," *Computer Vision and Image Understanding*, vol. 78, no. 1, pp. 119–137, 2000.
