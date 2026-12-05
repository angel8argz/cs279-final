| Raw images | Classical | Cellpose | Cellpose − classical, paired (50 images) |
|---|---|---|---|
| F1@0.5, median per image | 0.863 | 0.953 | +0.086; Cellpose better on 48, worse on 2; p_holm = 2.4 × 10⁻⁸ |
| F1@0.75, median per image | 0.754 | 0.942 | +0.170; Cellpose better on 49, worse on 1; p_holm = 3.4 × 10⁻¹⁰ |
| Dice, median per image | 0.937 | 0.964 | +0.030; Cellpose better on 46, worse on 4; p_holm = 1.6 × 10⁻⁶ |
| Objects found, total (answer key 5,720) | 5,401 | 5,204 |  |
| Count error per image, mean | −6.4 | −10.3 |  |
| Correct matches (IoU ≥ 0.5), total | 4,760 | 5,159 |  |
| False alarms (unmatched outlines), total | 641 | 45 |  |
| Misses (unmatched true objects), total | 960 | 561 |  |
| Misses among nuclei ≥ 300 px² (of 4,825) | 407 (8.4%) | 67 (1.4%) |  |
| Spacing error, median per image (px) | +0.85 | +2.45 |  |
| Spacing error, matched objects only (px) | +3.58 | +2.78 |  |

Key: spacing error = predicted minus true median nearest-neighbour distance; it uses all predicted objects unless marked. Holm correction across the 7 conditions within each metric.
