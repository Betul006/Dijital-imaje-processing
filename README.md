# Image Rotation, Resampling and Alignment
 
This project rotates an image around its center, then finds how many degrees it was rotated and straightens it. It was made for the Digital Image Processing course.
 
| Rotated page (30°) | Straightened page |
| --- | --- |
| ![Rotated page](alignment/gun3_donmus.png) | ![Straightened page](alignment/gun3_duzeltilmis.png) |
 
These two images come from `gun3.py`, which keeps the original image size, so the corners are cut. `proje.py` makes the image bigger and does not cut them.
 
## How to run
 
```bash
pip install opencv-python numpy
python proje.py
```
 
If `python` is not found on Windows, use `py` instead. It takes about 1-2 minutes. The results are printed as tables, and example images are saved in the `sonuclar` folder.
 
## Files
 
| File | What it does |
| --- | --- |
| `proje.py` | Main program, runs all the parts together |
| `main.py` | Rotates `input.jpg` pixel by pixel with inverse mapping (0-180 degrees) |
| `interpolation/rotation.py` | Faster rotation with nearest, bilinear and bicubic |
| `interpolation/interpolation.py` | The three methods written step by step |
| `interpolation/quality.py` | Measures the quality of the three methods |
| `alignment/gun3.py` | Finds the rotation angle, also tests a square and a circle |
| `alignment/gun1.py`, `gun2.py`, `gun2b.py` | First tries for the alignment part |
 
There is more about the quality tests in [interpolation/README.md](interpolation/README.md).
 
## How it works
 
1. **Rotation:** For every pixel in the new image, we calculate where it was in the old image and take the color from there.
2. **Interpolation:** That position is usually between pixels, so the color is calculated from the neighbors. Nearest uses 1 pixel, bilinear 4 and bicubic 16.
3. **Finding the angle:** Canny finds the edges and the Hough transform finds the straight lines. The most common line angle is the rotation angle.
4. **Straightening:** The page is rotated back by that angle and compared with the original.
 
## Results
 
`proje.py` tests `alignment/sayfa.jpg` at 24 angles (0-345, every 15 degrees).
 
| Method | Average angle error | Average alignment error (0-255) |
| --- | --- | --- |
| Nearest | 0.01° | 1.69 |
| Bilinear | 0.01° | 5.39 |
| Bicubic | 0.01° | 3.15 |
 
Nearest has the lowest alignment error only because most pixels go back to their old places when the page is rotated back. When we rotate once and measure, bicubic is the best and nearest is the worst.
 
## Limits
 
- The angle is found from straight lines, so it works on text pages but not on every image.
- Lines look the same after 180 degrees. The program needs the original page to know if the page is upside down.
- A square looks the same every 90 degrees and a circle at every angle, so their real rotation cannot be known from the image.
 
