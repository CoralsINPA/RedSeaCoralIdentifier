# Blur measures: which one sees the crops a reviewer called blurred (2026-12-11)

**Question.** The pipeline's blur filter (masked-crop Laplacian variance >= 80, `sharpness`) does not see the crops a reviewer called blurred (AUC 0.44, see `../2026-12-11_dinovdeau_label_check/`). Which measure does, where should it cut, and what does the cut cost?

**Decision record:** `docs/blur_filter.md` (cut-offs approved 2026-12-11).

**Status.** Steps 1-7 of the plan done on two local samples (below). The full pass over all 16,080 kept crops (`compute_focus.py`, a Colab cell) has not run yet; the numbers for the whole run are estimates from the 150 random photos.

## Code

| File | What |
|---|---|
| `coralid.focus` (branch `feat/dinovdeau-head`) | the measures, read only inside the eroded mask on the unmasked photo, so the mask outline does not count as sharp |
| `compute_focus.py` | Colab cell: all kept crops, in parts of 100 photos (not run yet) |
| `compute_local.py` | the same measures off Colab, on photos copied from Drive |
| `analyse_local.py` | steps 1-5: AUCs, size and genus checks, logistic regression, cut-offs; prints `results_local_2026-12-11.txt`, writes `measure_auc_2026-12-11.csv` |
| `sample_1000.py` | the 1,000-crop check by outcome and genus; counts in `sample1000_counts.csv` |
| `audit_grid.py` | step 6: the 40 crops nearest the cut-off; `audit_grid_2026-12-11.csv` lists them (the picture itself stays on Drive / with the reviewer, not in the public repo) |

## Data

- **Labelled sample:** the 107 photos that hold the reviewer's 92 answers and Assaf's 77 expert rows: 1,534 kept crops.
- **Random sample:** 150 other photos (seed 20261211, from the 1,602 photos with no labelled crop): 1,422 kept crops. Used for flag rates, never for tuning.
- **Positives:** the 12 answers whose note says blurred. 8 of them are among Assaf's 16 unidentifiable rows; his other 8 unidentifiable rows are not blurred by the reviewer's notes, so they are not positives (12, not 21).
- **Negatives:** the other 77 answers (3 answers that are expert hard corals are held out).
- **Held out:** Assaf's 54 hard corals (expert genus not soft, `correct` or `incorrect`), only to set the cut-off's cost.

## Results (`results_local_2026-12-11.txt`)

**Ranking (blurred = low value; 12 vs 77, bootstrap 95% interval).**

| Measure | AUC | 95% |
|---|---|---|
| `lap_norm_224` (Laplacian variance / contrast, 224 px) | 0.79 | 0.65-0.91 |
| same, size-adjusted | 0.80 | 0.67-0.91 |
| `hf_ratio_224` | 0.77 | 0.61-0.91 |
| `lap_224` | 0.74 | 0.60-0.87 |
| `tenengrad_224`, `lap_full`, relative-to-photo versions | 0.65-0.70 | |
| crop / whole-photo ratio, whole-photo sharpness | 0.65 | |
| DinoVdeau head's `Blurred` class (3 crop formats) | 0.51-0.62 | |
| pipeline `sharpness` (in use) | 0.45 | 0.28-0.64 |

No logistic regression (leave-one-out, 2-3 measures) beat `lap_norm_224` alone (0.75-0.78), so the choice is **`lap_norm_224`, one measure**. The size-adjusted version is not worth the extra step at n = 12.

**Size.** `lap_norm_224` falls as crops get bigger (median 0.42 in the smallest fifth by interior pixels, 0.18 in the largest; Spearman -0.26). Blurred crops are smaller (median area 41k vs 72k px), but size alone gives AUC 0.68 (area) / 0.56 (interior pixels), and within each half by size the measure still separates (0.79 small, 0.86 big). **Minimum interior: 2,000 px at 224** (6 of 2,956 crops; the smallest blurred crop has 9,096): below it, blur is "unknown".

**Genus (texture confound).** Smooth-surfaced genera read as less sharp. Median `lap_norm_224` by predicted genus: Millepora 0.11, Echinopora 0.16, Porites 0.18 ... Favia 0.43, Acropora 0.44. At the cut-off below, 24% of Millepora and 21% of Porites crops are flagged against 5% of Acropora.

**Cut-off (at most 2 of 54 hard corals lost).** `lap_norm_224 < 0.055` flags P1300554#9 (Pavona, 0.034) and IMG_7067#23 (Millepora, 0.049). At that line:

- blurred crops caught: **3 of 12** (25%);
- other answers flagged: 6 of 77;
- random crops flagged: 12.2% (about 2,000 of the 16,080 if the random photos are typical).

Other measures at the same cost catch 2-5 of 12 (`hf_ratio_224` 5 of 12 at 13% of random crops): within noise at n = 12. Raising the line to 0.08 catches 5 of 12 at 3 hard corals and 19% of random crops; 0.10 loses 8 hard corals.

**Extreme tail.** `lap_norm_224 < 0.016` (the lowest 1.1% of random crops): no hard coral, none of the 12, 1 of 77 other answers. The 16 lowest crops, looked at one by one, are all heavily out of focus.

**Audit grid (step 6).** 40 crops at 0.053-0.058: many just below the line look soft or hazy, several just above look as soft, and some sharp, smooth corals (e.g. a Millepora) fall just below. The line is fuzzy, as the AUC says.

## Reading

The measure ranks blurred crops well (AUC about 0.8, far above the pipeline's 0.45), but at a cost of 1-2 hard corals it catches only a quarter of them, and its errors follow coral texture. So it should **flag, not filter**: route crops under 0.055 to "unidentifiable" and drop only the extreme tail (< 0.016). Flags cluster in a few photos (IMG_4108, 4207, 4291, 4470), which points to whole-photo focus problems.

**Limits.** 12 positives (wide intervals); one non-expert reviewer; "blurred" is her note, not a measured property; texture confound not removed.
