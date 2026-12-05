# IXMtest_A12_s7_w1EAEEA614-51ED-43B3-A4FF-088730911E4C

69 annotated objects, median area 131 px². Raw condition unless stated. Made by `python diagnostics.py inspect IXMtest_A12_s7`.

## Compared with the other test images

- Share of objects under 300 px²: 76.8% (test-set median 14.5%; rank 1 of 50).
- Median object area: 131 px² (test-set median of per-image medians 638 px²).

## Outcome of every true object, by size

**classical**: 21 outlines, 11 correct, 10 false alarms; 13 outlines cover 2+ true objects [9, 8, 7, 6, 4, 4, 4, 4, 3, 2, 2, 2, 2].

| size | found | merged into one outline | outlined too poorly | not detected |
|---|---|---|---|---|
| <30 px | 0 | 9 | 0 | 3 |
| 30-100 px | 0 | 16 | 0 | 3 |
| 100-300 px | 2 | 20 | 0 | 0 |
| >=300 px | 9 | 5 | 2 | 0 |
| all | 11 | 50 | 2 | 6 |

**cellpose**: 20 outlines, 18 correct, 2 false alarms; 3 outlines cover 2+ true objects [3, 2, 2].

| size | found | merged into one outline | outlined too poorly | not detected |
|---|---|---|---|---|
| <30 px | 0 | 3 | 1 | 8 |
| 30-100 px | 1 | 2 | 7 | 9 |
| 100-300 px | 8 | 0 | 2 | 12 |
| >=300 px | 9 | 0 | 2 | 5 |
| all | 18 | 5 | 12 | 34 |

## F1 at IoU 0.5 by condition

| cond | classical | cellpose |
|---|---|---|
| raw | 0.244 | 0.404 |
| norm | 0.247 | 0.404 |
| bgsub | 0.22 | 0.368 |
| gauss | 0.242 | 0.435 |
| nlm | 0.244 | 0.44 |
| rescale | 0.227 | 0.244 |
| combined | 0.2 | 0.333 |

## Diagnostic sweep (this image only; not a pipeline change)

Median true object diameter in this image: 12.9 px.

| setting | outlines | f1_50 |
|---|---|---|
| Cellpose diameter 28.3 (pipeline) | 20 | 0.404 |
| Cellpose diameter 20 | 33 | 0.549 |
| Cellpose diameter 14 | 46 | 0.609 |
| Cellpose diameter 10 | 48 | 0.684 |
| classical min_distance 7 (pipeline) | 21 | 0.244 |
| classical min_distance 4 | 28 | 0.247 |
| classical min_distance 2 | 43 | 0.214 |
