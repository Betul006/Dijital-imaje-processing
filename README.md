# Image Rotation, Resampling and Alignment
 
This project rotates an image around its center, then finds how many degrees it was rotated and straightens it. It was made for the Digital Image Processing course.

## Research question

1. Inside the part of the image that stays valid after rotation, does bicubic interpolation keep more quality than bilinear, and bilinear more than nearest? (Section 2: yes, on all three test images.)
2. Can the rotation angle of a text page be found from its straight lines, and when is it ambiguous? (Sections 3-6: the error is about 0.01 degrees on clean pages, but lines cannot tell 0 from 180 degrees, and strong noise or blur breaks it.)
 
The full report is in [Final_Report.pdf](Final_Report.pdf).
 
## How to run
 
```bash
pip install -r requirements.txt
python proje.py
```
 
If `python` is not found on Windows, use `py` instead. It takes about 1-2 minutes. The results are printed as tables, and example images are saved in the `sonuclar` folder.
 
The other parts can also be run alone:
 
```bash
python main.py
 
cd alignment
python gun3.py
```
 
For a demonstration, `demo.py` rotates a page, finds the angle without looking at the original and straightens it (`sonuclar/demo.png`):

```bash
python demo.py
python demo.py my_scan.jpg 12 bilinear
```

The tests in the `interpolation` and `evaluation` folders are explained in [interpolation/README.md](interpolation/README.md) and [evaluation/README.md](evaluation/README.md).

Tested with Python 3.11, NumPy 2.4, OpenCV 5.1, Matplotlib 3.11 and scikit-image 0.26.
 
## Files
 
| File | What it does |
| --- | --- |
| `proje.py` | Main program, runs rotation, interpolation and alignment together |
| `main.py` | Rotates `input.jpg` pixel by pixel with inverse mapping (0-180 degrees, clockwise) |
| `interpolation/rotation.py` | Faster rotation with nearest, bilinear and bicubic |
| `interpolation/interpolation.py` | The three methods written step by step |
| `interpolation/quality.py` | Measures the quality of the three methods |
| `alignment/gun3.py` | Finds the rotation angle, also tests a square and a circle |
| `alignment/gun1.py`, `gun2.py`, `gun2b.py` | First tries for the alignment part |
| `evaluation/test_robustness.py` | Angle estimation under noise, blur, uneven light and occlusion, against a simpler method |
| `demo.py` | Rotate, find the angle and straighten one page, saves a figure |
 
## 1. Rotation
 
For every pixel in the new image, we calculate where it was in the old image and take the color from there (inverse mapping). This way there are no empty pixels inside the image. The new image is made bigger so the corners are not cut.

Direction: `main.py` turns the image clockwise. `interpolation/rotation.py` and `proje.py` turn it counter-clockwise for a positive angle, the same as OpenCV, so the angle found in section 3 can be used directly.
 
![Drawing rotated from 0 to 180 degrees](interpolation/results/rotation/all_angles_bilinear.png)
 
## 2. Why interpolation matters
 
The position we find in the old image is usually between pixels, so the color has to be calculated from the neighbors. Nearest uses 1 pixel, bilinear 4 and bicubic 16. This changes how the edges look.
 
![Nearest, bilinear and bicubic at 30 degrees](interpolation/results/rotation/zoom_30deg.png)
 
We rotated each image once and compared it with a reference made from the full-size image. Higher PSNR is better.
 
| Image | Nearest | Bilinear | Bicubic |
| --- | --- | --- | --- |
| Drawing (`input.jpg`) | 24.16 dB | 28.37 dB | 29.94 dB |
| Text page (`sayfa.jpg`) | 24.41 dB | 27.25 dB | 27.70 dB |
| Checkerboard (`test.jpg`) | 21.34 dB | 36.07 dB | 39.76 dB |
 
Bicubic gives the best quality but it is also the slowest.
 
## 3. Finding the angle
 
Canny finds the edges and the Hough transform finds the straight lines. The most common line angle is the rotation angle. Then the page is rotated back by that angle.
 
| Rotated page (30°) | Straightened page |
| --- | --- |
| ![Rotated page](alignment/gun3_donmus.png) | ![Straightened page](alignment/gun3_duzeltilmis.png) |
 
These two images come from `gun3.py`, which keeps the original image size, so the corners are cut. `proje.py` does not cut them.
 
## 4. Results of the combined program
 
`proje.py` tests `alignment/sayfa.jpg` at 24 angles (0-345, every 15 degrees).
 
| Method | Average angle error | Average alignment error (0-255) |
| --- | --- | --- |
| Nearest | 0.01° | 1.69 |
| Bilinear | 0.01° | 5.39 |
| Bicubic | 0.01° | 3.15 |
 
Nearest has the lowest alignment error only because most pixels go back to their old places when the page is rotated back. The table in section 2 is better for comparing quality.
 
## 5. Why some images have ambiguous orientations
 
A square looks the same every 90 degrees and a circle looks the same at every angle, so their real rotation cannot be known from the image. Text lines look the same after 180 degrees, so the program needs the original page to know if the page is upside down.
 
## 6. Robustness and a simpler baseline

We tested the angle estimation on 5 new synthetic pages that were not used to choose any setting, with noise, blur, uneven light and a dark patch, and compared it with a classic method for scans, the projection profile.

| Condition | Hough (ours) | Projection profile |
| --- | --- | --- |
| clean, light noise, light blur | 100% | 100% |
| strong noise (sigma 25-50) | 13-17% | 100% |
| strong blur (sigma 4) | 5% | 83% |
| uneven light | 100% | 8% |
| dark patch | 100% | 0% |

Success means an error of 1 degree or less. The two methods fail in opposite places: Hough needs clean edges, the projection profile needs evenly lit ink. Details and failure examples are in [evaluation/README.md](evaluation/README.md).

![Failure examples](evaluation/results/failures.png)

## Limits
 
The angle is found from straight lines, so it works on text pages but not on every image. We tested it with one real page and five synthetic pages; more real scans would make the results stronger. Strong noise and strong blur make it fail (section 6).
 
 
