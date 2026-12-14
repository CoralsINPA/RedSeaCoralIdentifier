# Blur filter: decision record

**Decided 2026-12-11, approved by Arielle (project lead) the same day.** Crops whose `lap_norm_224` is below **0.055** are answered **"unidentifiable"**. Only crops below **0.016** are removed. Crops too small to judge keep their answer. The code is on branch `feat/blur-flag`. The evidence is in `docs/experiments/2026-12-11_blur_measures/`.

**Update 2026-12-14:** kept by the lead. Its first honest test, the blind check (`docs/experiments/2026-12-13_blind_check/`), found it flags 10.7% of the run, catches 27% of too-blurred or can't-tell crops for 5.3% of the rest, and raises usable genus answers from 54.7% to 56.6%. The blur classifier on stored embeddings did not beat it clearly (`docs/experiments/2026-12-13_blur_classifier/`). See `docs/output_decisions.md`.

**Superseded later on 2026-12-14:** the gatekeeper (`coralid.gatekeeper`, `docs/experiments/2026-12-14_usable_classifier/`) now decides which crops are answered, blurred ones included; `lap_norm_224` is one of its inputs. Blur routing stays in `coralid.focus` for comparison. This page remains the record of how the blur measure was chosen.

## The problem

The pipeline's blur filter keeps a crop when the Laplacian variance of the **masked crop on a black background** is at least 80 (`coralid.filters.laplacian_variance`, `configs/iou60_sta55_pts32.yaml`). The edge between the mask and the black background is itself a strong, sharp edge. It raises the variance of every crop, blurred or not, so the filter removed only 117 of 16,197 candidates (0.7%).

A reviewer noted 12 crops as blurred. On those 12 against her other 77 answers, this measure scores **AUC 0.45**, which is no better than chance. Most of Assaf's "unidentifiable" crops had looked blurred, which is why blur was a priority. 8 of those 16 crops are among the 12. Of the rest, 7 were portrait mis-cuts.

## What was tried

All measures are read on the **unmasked photo**, and only at pixels of the mask **eroded away from its outline**, so the outline cannot count as sharpness. The code is `coralid.focus`.

| Measure | What it is | AUC (12 blurred vs 77 others) |
|---|---|---|
| `lap_full` | Laplacian variance at full resolution | 0.68 |
| `lap_224` | Laplacian variance after resizing to 224 px, the size the model sees | 0.74 |
| `tenengrad_224` | mean squared Sobel gradient at 224 px | 0.68 |
| **`lap_norm_224`** | **`lap_224` divided by the crop's own intensity variance (contrast)** | **0.79** (95% interval 0.65-0.91) |
| `hf_ratio_224` | energy left after a Gaussian blur (sigma 1.5), divided by contrast | 0.77 |
| `photo_lap` | Laplacian variance of the whole photo at 1024 px | 0.65 |

Also tried:

- **Ratios to the photo** (crop over whole photo, crop over the photo's median crop): 0.65-0.70.
- **Size-adjusted versions:** 0.80 at best.
- **DinoVdeau's own `Blurred` class:** 0.51-0.62.
- **Leave-one-out logistic regressions on 2-3 measures:** 0.75-0.78. None beat `lap_norm_224` alone.

Positives are the 12 crops whose review note says blurred. Negatives are her other 77 answers. Assaf's 54 hard corals were held out of the choice of measure, but **not** of the cut-off (see below).

## Why `lap_norm_224`

- **It is the variance of the Laplacian.** This is the standard focus measure from microscope autofocus (Pech-Pacheco et al., 2000). Its raw value depends on the image content, so no single threshold suits every scene.
- **Dividing by the crop's own contrast removes most of that content dependence.** A dark or hazy crop that is in focus is no longer penalised for being low-contrast. This gave the best AUC of everything tried.
- **It is measured at 224 px, the size the model sees.** At full resolution, mild blur that the model never notices still lowers the value.
- **It is one number.** No combination did better on 12 positives, so nothing more complex is justified.

## How the cut-offs were set

> **Correction (code review, 2026-12-11).** The flag line 0.055 was chosen on Assaf's expert set: it is the highest line that costs at most 2 of his 54 hard corals. That breaks the project rule that the expert set is a fixed test, never used to tune. So the expert comparison of this routing (36 to 34 of 51 on the landscape rows) is not a measurement: it follows from how the line was chosen. 0.055 stays in place for now as a provisional value. It should be re-chosen without the expert set, from the planned ~200-crop review (with a "too blurred" answer) or from the reviewer's labels plus a target flag rate on random photos, and only then scored on the expert set.

- **0.055 (flag):** the highest line that costs at most 2 of Assaf's 54 hard corals. It flags P1300554#9 (Pavona, 0.034) and IMG_7067#23 (Millepora, 0.049). It catches 3 of the 12 blurred crops and 6 of the 77 other answers.
- **0.016 (drop):** about the lowest 1% of crops from 150 random photos. No hard coral and none of the 12 fall below it. The 16 lowest crops were all looked at, and every one is heavily out of focus.
- **2,000 interior pixels at 224 px:** below this a crop is too small to judge (6 of 2,956 crops). The smallest blurred crop has 9,096.

The sweep below shows why the measure flags crops instead of filtering them. Any line that catches most of the blurred crops costs real corals.

| Line | Hard corals lost (of 54) | Blurred caught (of 12) | Other answers flagged (of 77) | Random crops flagged |
|---|---|---|---|---|
| < 0.016 | 0 | 0 | 1 | 1.1% |
| **< 0.055** | **2** | **3** | **6** | **12.2%** |
| < 0.08 | 3 | 5 | 6 | 18.9% |
| < 0.10 | 8 | 5 | 9 | 23.3% |

## The rule

In `coralid.focus`, `blur_status` gives each crop one status. `route_blurred(predictions, focus)` then applies it to a predictions table.

| Status | Condition | Effect |
|---|---|---|
| `ok` | `lap_norm_224 >= 0.055` | answer unchanged |
| `blurred` | `0.016 <= lap_norm_224 < 0.055` | `group_or_genus` becomes **"unidentifiable"** (`predicted_genus` is kept) |
| `drop` | `lap_norm_224 < 0.016` | row removed |
| `unknown_small` | fewer than 2,000 interior pixels at 224 px | answer unchanged, whatever the value |
| `unmeasured` | no focus row for the crop | answer unchanged |

`route_blurred` runs **after** any non-coral call, from a gate or from DinoVdeau's head. A blurred crop is answered "unidentifiable" even where that call said "not coral", because blur is not evidence that a crop is not coral.

## Checks

**Audit at the line** (`audit_grid_2026-12-11.csv`, the 40 crops at 0.053-0.058). The line is fuzzy, as the AUC suggests. Some crops just below it are sharp, smooth corals, and some just above it look soft.

**1,000-crop check** (`sample_1000.py`, `sample1000_counts.csv`). 1,000 of the 2,956 local crops, at most 4 per photo across 257 photos:

| Outcome | Crops | By eye, on a random 30 (or all, if fewer) |
|---|---|---|
| kept | 877 | mostly sharp; about 4 of 30 look soft, all between 0.06 and 0.08 |
| unidentifiable | 115 | about 24 of 30 look soft or hazy; about 6 look sharp enough to name |
| dropped | 6 | all 6 heavily out of focus |
| too small | 2 | not shown |

**Texture effect.** Smooth-surfaced genera read as less sharp. In the 1,000-crop sample the share flagged by predicted genus is:

- Porites 25%, Millepora 23%, Favites 22%, Echinopora 18%;
- Pavona and Montipora 13%;
- Acropora 2%.

Even so, the flagged crops of each genus that were looked at mostly do look blurred.

## Known limits

- **Only 12 positives,** all from one non-expert reviewer. Every AUC has a wide interval, and "blurred" is her note, not a measured property.
- **Genus labels here are the model's predictions,** not checked. The texture effect is therefore only roughly measured, and no per-genus line was tried.
- **The full 16,080-crop pass has not run.** `compute_focus.py`, the Colab cell, is ready. All rates above come from 2,956 local crops (107 labelled photos and 150 random ones), and about 12% unidentifiable for the whole run is an estimate.
- **The routing waits for the full blur scores.** The old `sharpness >= 80` manifest filter is still in place. The last cell before *Next* in `notebooks/02_zero_shot.ipynb` calls `route_if_measured`. Once `<reports>/focus_measures_2026-12-11/focus.parquet` covers at least 99% of the crops, it adds the variant `merged+groups+blur` to the expert comparison and saves `predictions_blur_routed.parquet` in that run's `label_free_variants` folder. Until then it prints that it skipped, and nothing changes. A check on the local crops: on the 51 landscape expert rows, routing sets aside exactly the two hard corals named above (36 to 34 of 51 exact; by construction, see the correction above). Since the review, the comparison table counts those rows as `unidentifiable` (and removed rows as `no_answer`), not as `wrong`, and the genus mix leaves out crops set aside as unidentifiable (`postprocess.answered`).

## Full run (2026-12-11)

`compute_focus.py` measured all 16,080 kept crops (Colab CPU, about 80 minutes; `<reports>/focus_measures_2026-12-11/focus.parquet`, every crop covered, no missing value). Routing with the provisional lines:

| Status | Crops | Share |
|---|---|---|
| ok (keeps its label) | 14,098 | 87.7% |
| blurred, answered "unidentifiable" | 1,724 | 10.7% |
| dropped (below 0.016) | 173 | 1.1% |
| too small to judge (keeps its label) | 85 | 0.5% |

Expert landscape rows (51 in-set), computed off Colab with the notebook's code on the same inputs:

| Variant | Exact | Unidentifiable | Wrong |
|---|---|---|---|
| baseline | 34 | 0 | 17 |
| merged+groups | 36 | 0 | 15 |
| merged+groups+blur | 34 | 2 | 15 |

The two set aside are P1300554#9 (Pavona) and IMG_7067#23 (Millepora), as expected (by construction, see the correction above). No row became wrong. Genus mix against the survey (unidentifiable crops left out): Pavona 12.9% to 12.4% (survey 0.4%), Millepora 5.9% to 4.8% (6.1%), Porites 6.9% to 6.3% (3.9%), Dipsastraea 13.6% to 14.4% (11.2%), Acropora 13.8% to 14.8% (13.5%); summed absolute gap 59.8 to 61.4 points. Blur routing does not fix the genus mix; the Pavona over-prediction is a separate problem. Of Assaf's 16 unidentifiable rows, 4 are routed to unidentifiable (3 landscape, 1 portrait): most of his unidentifiable crops are not low on this measure. The "not coral" override could not be checked: no non-coral call is in the pipeline yet.

## Coral audit (2026-12-11): the line re-chosen without the expert set

The 120-crop audit (`docs/experiments/2026-12-11_coral_audit/`, Results) set the line by its rule fixed in advance: the loosest line flagging at most 5% (weighted) of crops answered *sharp*. That gives **0.083**. It is unstable: only 11 crops were answered sharp, and the bootstrap 90% interval is 0.051-0.242. On random crops `lap_norm_224` scores AUC 0.685 for "too blurred to name the genus" (54 of 120 answers; 31.5% of the run, weighted).

Scored once on the expert landscape rows, 0.083 gives 32 exact + 4 unidentifiable + 15 wrong (0.055: 34 + 2 + 15; none: 36 + 0 + 15). All four set aside had been right. **Not adopted.** 0.055 stays the provisional value in `coralid.focus`. Next is a blur classifier on the stored BioCLIP embeddings, trained on the audit's 54 too-blurred answers and cross-validated by photo.

## History

- 2026-10-11: masked-crop Laplacian filter (>= 80) taken over from the legacy code.
- 2026-12-11: the reviewer's notes show that it does not see blur. `coralid.focus`, the measures, the cut-offs and the 1,000-crop check were done the same day, and Arielle approved the cut-offs.
- 2026-12-11, code review of `feat/blur-flag`: found that the flag line was chosen on the expert set (correction above, line kept as provisional); the expert table now counts set-aside rows apart from wrong ones; the genus mix leaves them out; crop keys are normalised before matching the focus table.
- 2026-12-11, coral audit: the rule gave 0.083, which is unstable and costs 4 correct expert answers; not adopted, 0.055 stays provisional (section above).
