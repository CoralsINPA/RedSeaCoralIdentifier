# Session 2026-12-16 (night): genus plan implemented (step 0), steps 1-3 ready to run

Branch `feat/classification`. Prompt: the Project doc `prompt_genus_plan_implementation.md`.
The plan (`docs/experiments/2026-12-16_genus_plan/README.md`) is marked approved (the lead asked
for its implementation on 2026-12-16); its measurements and rules are unchanged.

## Done
- **Step 0 code, with tests on synthetic data (696 pass):** `coralid.logit_adjust` (offsets from
  ReefNet counts; Favia borrows Dipsastraea's, Millepora the median; adjusted probabilities; scale 0
  equals `zero_shot.score` exactly), `coralid.encoders` (`normaliser="openai"` default leaves the
  model's transform object untouched; `"reefnet"` swaps only `Normalize`; `preprocess_square`
  resizes a square whole, no centre crop; `renormalised` shares the loaded model),
  `coralid.crops.context_square` (+ `SquareWindow`, `fill_square`: black only outside the photo,
  `padded_share` reports it), `coralid.plan_metrics` (K1-K10 and the stage 1 / stage 2 rules).
- **ReefNet normaliser checked** against the text of the v1 PDF (arXiv 2510.16822v1, appendix A.3.1,
  "General Settings"): mean [0.385, 0.419, 0.341], std [0.162, 0.177, 0.158], "unless otherwise
  specified"; the BioCLIP paragraph says nothing about normalisation.
- **Step 1 ready:** `docs/experiments/2026-12-16_logit_adjustment/` (README with the plan's rules
  verbatim and how the code reads them; `reefnet_counts.py`, `run_step1.py`). Committed.
- **Steps 2-3 ready:** `docs/experiments/2026-12-16_normaliser_and_context/` (README, `session1.py`
  on CoralscapesV2's stored windows, `session2.py` on Eilat). Committed; GPU needs the lead's go.
- `docs/experiments/2026-12-16_genus_plan/k7_sheet.py` (K7 picture sheet) and `dry_run.py` (runs
  every script on a synthetic data root with the fake encoder, sessions twice to check resuming).
- `notebooks/explore/genus_plan.ipynb` (13 cells, `BOOTSTRAP_CELL` first, held by
  `tests/test_notebooks.py`): setup, config, 1a counts, 1b step 1, K7, S1, S2, each with a tee log.

## Interpretations fixed before any run (in the READMEs; the lead may object)
- Millepora's offset: median of the other 19 offsets as assigned (Favia carrying Dipsastraea's).
- K6: changed answers among today's genus answers (incl. newly set aside) / today's genus answers;
  newly answered crops reported apart. K3: a genus with no answer is left out of the mean.
- Steps 2-3: the comparison baseline is re-encoded from the same stored windows (JPEG, <= 640 px),
  not the stored full-frame features; parity bar 90% same top genus on 50 regions and median
  cosine >= 0.95. Colour-matched and blurred variants are encoded too (about 84,000 passes in
  session 1, above the plan's 31,000 estimate).

## Where it stopped
Colab (built-in browser, the lead's account): the notebook opened on the branch, `BRANCH` and
`DATA_ROOT = /content/drive/MyDrive/CoralsMasking` set in the setup cell, setup started; it stopped
at Google's "Permit this notebook to access your Google Drive files?" prompt, which only the lead
may answer. Nothing has run on real data; no result exists for any step.
