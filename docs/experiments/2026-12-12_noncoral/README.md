# Non-coral call in the pipeline (2026-12-12)

The DinoVdeau line set by the coral audit (`../2026-12-11_coral_audit/`, Results: margin > 0.58) is now available in the pipeline as `coralid.noncoral`:
- `route_noncoral` answers `not_coral` for crops above the line. It removes no row, and blur routing applied afterwards overrides it with "unidentifiable".
- `postprocess.answered` leaves `not_coral` rows out of the genus mix.
- `grouped_accuracy` counts in-set expert rows answered `not_coral` in their own column (a miss, kept apart from wrong genera).
- The hook is in `notebooks/02_zero_shot.ipynb` (the expert and mix cell). It runs only once a margin table covers at least 99% of the crops; until then the notebook prints why it skipped.

DinoVdeau lives in the exploration package, which no pipeline module may import, so the margins reach the pipeline as a table: `<run>/reports/dinovdeau_margins_2026-12-12/margins.parquet` (`uid`, `dinovdeau_margin`, the 31 class scores).

| File | What |
|---|---|
| `score_margins.py` | Colab cell (GPU): scores all kept crops with DinoVdeau's head on the masked square crop (same call as the audit), in resumable parts of 50 photos |
| `effect_report.py` | Colab cell (CPU), run after the notebook's expert and mix cell: shares of the run answered not_coral / unidentifiable / dropped, genus mix per variant, which genera lose crops, all 77 expert rows by Assaf's category, and the check against the earlier audit and expert margins; writes `<reports>/noncoral_effect_<date>/summary.txt` |

**Status (2026-12-13): done.** The full-run scoring stopped on 2026-12-12 at 1,100 of 1,709 photos (parts 000-021), when Colab's free GPU allowance ran out (a CPU attempt crashed after loading the model). It was resumed on 2026-12-13 on a T4: parts 022-034, 609 photos in 1,444 s (about 2.4 s per photo). `margins.parquet` covers all 16,080 crops. Adoption is the lead's decision (Results below).

**Check on the partial run** (no GPU; the parts read directly):
- The 98 audit crops and 67 expert crops that it covers got exactly the same margins as before (max difference 0), so the run computes the same score.
- 19.7% of its crops are above the line, against 16.1% (weighted) in the audit. By blur stratum: 23.8 / 19.3 / 18.8% (low / mid / high) against the audit's 22.2 / 13.3 / 15.6%, within the audit's sampling noise. Margin quantiles (10/25/50/75/90%): -0.25 / 0.03 / 0.27 / 0.52 / 0.72 against the audit's -0.28 / 0.09 / 0.32 / 0.50 / 0.79.
- The photos are the first 1,100 in name order, not a random sample.
- Nothing looks off; the run should be finished as it is. Expected on the run, from the audit sample: about 18% of crops answered `not_coral`, and the share of genus answers on usable living hard coral rising from about 41% to 47% (`../2026-12-11_coral_audit/projection.py`).

## Results on the full run (2026-12-13)

Notebook 02's expert and mix cell, then `effect_report.py`, on Drive `<reports>/label_free_variants_2026-12-13/` (`variants.csv`, `fixed_and_broken.csv`) and `<reports>/noncoral_effect_2026-12-13/summary.txt`.

**Same score as before:** all 120 audit crops and all 77 expert crops get exactly the margins recorded earlier (maximum difference 0), the 22 audit and 10 expert crops of the resumed photos included.

**Share of the run** (16,080 crops): 3,236 (20.1%) above the line, none unscored (the audit sample put it at 16.1% weighted). With blur routing (0.055, provisional) applied after it: 17.3% not_coral, 10.7% unidentifiable, 1.1% dropped, 70.9% still answered.

**Expert landscape rows in set (51):**

| Variant | Exact | not_coral | Unidentifiable | Wrong |
|---|---|---|---|---|
| merged+groups | 36 | 0 | 0 | 15 |
| merged+groups+noncoral | 35 | 1 | 0 | 15 |
| merged+groups+noncoral+blur | 34 | 0 | 2 | 15 |

The one row lost is IMG_7067#23 (Millepora), which blur routing sets aside anyway (with both, it answers "unidentifiable"); no other row changes, so no wrong answer is fixed either. Over all 77 rows: 1 of 54 in-set hard corals, 2 of 5 soft corals, 9 of 16 unidentifiable (4 of 9 landscape, 5 of 7 portrait) and 0 of 2 unlabelled rows answer not_coral, as the expert scoring of 2026-12-11 found.

**Genus mix against the survey** (answered crops only; summed absolute gap over the 20 genera): 59.8 points (merged+groups), **56.2** with the non-coral call, 57.3 with blur routing as well. Pavona 12.9% to 11.2% (10.7% with blur; survey 0.4%), Montipora 6.0% to 5.1% (1.7%), Leptastrea 6.0% to 5.4% (1.2%); Acropora 13.8% to 15.3% (13.5%), Platygyra 5.9% to 6.7% (18.1%).

**Which answers it removes:** the over-predicted catch-all genera lose the most crops: Montipora 32%, Pavona 31% (637 of 2,071), Lobophyllia 30%, Leptastrea 29%, Echinopora 27%; the distinctive ones the least: Goniastrea 8%, Platygyra 9%, Acropora 12%, Stylophora 13%.

**Reading.** The call does what the audit said it would: it sets aside a fifth of the run, mostly the answers least likely to be right, and moves the genus mix towards the survey by 3.5 points, for one expert row that blur sets aside anyway. It does not touch the errors on clear corals (15 wrong before and after) and leaves Pavona at about 27 times the survey: in the audit, Pavona answers fall on blurred crops (5.1% of the run) and non-corals (4.4%; the two overlap) far more than on usable hard coral (1.1%), and the line catches only about a fifth of non-corals, so the rest is the blur track's job. The precision gain (genus answers on usable living hard coral, 41% to 47%) is still a projection from the audit sample (`../2026-12-11_coral_audit/projection.py`), not a measurement.

**To run:** Colab with a GPU, `notebooks/02_zero_shot.ipynb` from GitHub, first cell `BRANCH = "feat/blur-flag"`, `EXTRAS = "dino"`, `DATA_ROOT = "/content/drive/MyDrive/CoralsMasking"`. Run setup (approve Drive, restart if asked), then config, then `exec(open(f"{REPO_DIR}/docs/experiments/2026-12-12_noncoral/score_margins.py").read())`. After that, the notebook's expert and mix cell reports the `merged+groups+noncoral` and `merged+groups+noncoral+blur` variants.
