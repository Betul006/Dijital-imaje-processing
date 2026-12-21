# Robustness of the angle estimation

| File | What it does |
| --- | --- |
| `robustness.py` | Synthetic test pages, test conditions, the project's Hough method and a baseline |
| `test_robustness.py` | The experiment below (about 4 minutes) |

```bash
python test_robustness.py
```

## Setup
- **Methods.** The project's method (`aci_tahmin()` in `alignment/gun3.py`, unchanged: Canny + Hough
  lines, most common direction) and a simpler, classic baseline for scanned pages: the
  **projection profile**. It turns the page by each candidate angle and adds up the ink in every row;
  when the text lines are level the row sums vary the most (1 degree search, then 0.1 degree).
- **Data separation.** The Hough settings were chosen on `alignment/sayfa.jpg`, so that page is the
  validation page. Five synthetic pages (`make_page()`, seeds 1-5: title, 1 or 2 columns, sometimes a
  box) are the test set; nothing was tuned on them.
- **Conditions,** applied after rotation like a scan: Gaussian noise (sigma 10, 25, 50), Gaussian blur
  (sigma 1, 2, 4 px), uneven light (brightness 100% to 40% across the page) and a dark patch over a
  quarter of the image. Every random step has a fixed seed.
- **Angles** 0-165 degrees in 15 degree steps (line directions repeat after 180). Success: error of
  1 degree or less.

## Results (test pages, 60 runs per cell)

| Condition | Hough (project) | Projection profile (baseline) |
| --- | --- | --- |
| clean | 100% | 100% |
| noise 10 | 100% | 100% |
| noise 25 | 17% | 100% |
| noise 50 | 13% | 100% |
| blur 1 | 100% | 100% |
| blur 2 | 100% | 100% |
| blur 4 | 5% (no lines found in 57 runs) | 83% |
| uneven light | 100% | 8% |
| occlusion | 100% | 0% |

Median error when it works: Hough about 0.01 degrees, projection profile 0.1 degrees or less.
Time per estimate: Hough 0.03 s, projection profile 0.23 s. The validation page gives the same
picture; the baseline also fails there at blur 2, probably because its small working copy
(200 px wide) loses the small text of that page.

**Reading.** The two methods fail in opposite places. Hough uses edges: strong noise creates thousands
of false edges and lines (`results/failures.png`, rows 1-2), and strong blur leaves no edges at all
(row 3). The projection profile uses dark pixels: uneven light turns the dark side of the page into
"ink" and a dark patch dominates the row sums, so it follows the patch instead of the text. On a
picture that is not a page (`input.jpg`, row 4) the Hough lines come from the drawing and the angle
means nothing.

## Notes
- With newer OpenCV versions `HoughLinesP` returns an empty array instead of `None` when it finds no
  line, and `aci_tahmin()` then returns NaN. `estimate_hough()` treats this as "no answer".
- The failure figure turns the page back by the estimate that is nearer to the true angle, because
  lines cannot tell 0 from 180 degrees; this is for display only.
- Results: `results/robustness.csv` (every run, with seeds), `results/summary.csv`,
  `results/robustness.png`, `results/failures.png`.
