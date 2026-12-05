# IXMtest_F12_s8_w1DBD80811-5297-4415-ACD1-EC9286BE76A4

7 annotated objects, median area 648 px². Raw condition unless stated. Made by `python diagnostics.py inspect IXMtest_F12_s8`.

## Compared with the other test images

- Share of objects under 300 px²: 28.6% (test-set median 14.5%; rank 4 of 50).
- Median object area: 648 px² (test-set median of per-image medians 638 px²).

## Outcome of every true object, by size

**classical**: 9 outlines, 6 correct, 3 false alarms; 0 outlines cover 2+ true objects [].

| size | found | merged into one outline | outlined too poorly | not detected |
|---|---|---|---|---|
| <30 px | 0 | 0 | 0 | 0 |
| 30-100 px | 0 | 0 | 0 | 0 |
| 100-300 px | 2 | 0 | 0 | 0 |
| >=300 px | 4 | 0 | 1 | 0 |
| all | 6 | 0 | 1 | 0 |

**cellpose**: 1 outlines, 1 correct, 0 false alarms; 0 outlines cover 2+ true objects [].

| size | found | merged into one outline | outlined too poorly | not detected |
|---|---|---|---|---|
| <30 px | 0 | 0 | 0 | 0 |
| 30-100 px | 0 | 0 | 0 | 0 |
| 100-300 px | 0 | 0 | 0 | 2 |
| >=300 px | 1 | 0 | 0 | 4 |
| all | 1 | 0 | 0 | 6 |

## F1 at IoU 0.5 by condition

| cond | classical | cellpose |
|---|---|---|
| raw | 0.75 | 0.25 |
| norm | 0.933 | 0.25 |
| bgsub | 1.0 | 0.25 |
| gauss | 0.75 | 0.25 |
| nlm | 0.75 | 0.25 |
| rescale | 0.571 | 0.444 |
| combined | 0.8 | 0.222 |

## Diagnostic sweep (this image only; not a pipeline change)

Median true object diameter in this image: 28.7 px.

| setting | outlines | f1_50 |
|---|---|---|
| Cellpose diameter 28.3 (pipeline) | 1 | 0.25 |
| Cellpose diameter 20 | 1 | 0.25 |
| Cellpose diameter 14 | 1 | 0.0 |
| Cellpose diameter 10 | 1 | 0.0 |
| classical min_distance 7 (pipeline) | 9 | 0.75 |
| classical min_distance 4 | 9 | 0.75 |
| classical min_distance 2 | 20 | 0.296 |
