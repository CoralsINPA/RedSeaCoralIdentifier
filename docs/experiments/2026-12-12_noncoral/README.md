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

**Status (2026-12-12):** the full-run scoring stopped at 1,100 of 1,709 photos (11,061 crops, parts 000-021 on Drive), when Colab's free GPU allowance ran out. A CPU attempt crashed after loading the model. Resume on a T4: the script skips parts that already exist.

**Check on the partial run** (no GPU; the parts read directly):
- The 98 audit crops and 67 expert crops that it covers got exactly the same margins as before (max difference 0), so the run computes the same score.
- 19.7% of its crops are above the line, against 16.1% (weighted) in the audit. By blur stratum: 23.8 / 19.3 / 18.8% (low / mid / high) against the audit's 22.2 / 13.3 / 15.6%, within the audit's sampling noise. Margin quantiles (10/25/50/75/90%): -0.25 / 0.03 / 0.27 / 0.52 / 0.72 against the audit's -0.28 / 0.09 / 0.32 / 0.50 / 0.79.
- The photos are the first 1,100 in name order, not a random sample.
- Nothing looks off; the run should be finished as it is. Expected on the run, from the audit sample: about 18% of crops answered `not_coral`, and the share of genus answers on usable living hard coral rising from about 41% to 47% (`../2026-12-11_coral_audit/projection.py`).

**To run:** Colab with a GPU, `notebooks/02_zero_shot.ipynb` from GitHub, first cell `BRANCH = "feat/blur-flag"`, `EXTRAS = "dino"`, `DATA_ROOT = "/content/drive/MyDrive/CoralsMasking"`. Run setup (approve Drive, restart if asked), then config, then `exec(open(f"{REPO_DIR}/docs/experiments/2026-12-12_noncoral/score_margins.py").read())`. After that, the notebook's expert and mix cell reports the `merged+groups+noncoral` and `merged+groups+noncoral+blur` variants.
