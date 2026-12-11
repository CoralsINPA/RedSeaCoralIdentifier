# 2026-12-07: Label-free round 1 (Favia merge, groups, square crops, rescore)

## Decided (by the user)
- Favia is merged into Dipsastraea (Indo-Pacific Favia is now Dipsastraea).
- Look-alikes are answered as a group with a cut-off of 0.10, fixed before looking at results.
- No new expert labels; the expert set is a fixed test. Changes stay small; one test per behaviour.

## Changed (branch `feat/label-free-round1`, on `fix/baseline-fingerprint` + the literature-sweep docs)
- `configs/genera.yaml`: `merges`, `groups`, `group_cutoff`.
- `coralid.postprocess`: `merge_genera`, `add_group_answer`, `finalize`, `grouped_accuracy`, `fixed_and_broken`.
- `crops.square_pad` (+ `crops.pad_to_square`): its own `..._square` predictions and features files.
- `baseline.rescore(cfg)`: saved features scored with the config's prompts, on CPU.
- `evaluate` keeps `group_or_genus`; `distribution_vs_ground_truth(..., merges=)`.
- Notebook 02: the square-pad run in the baseline-job cell; the variant comparison in the last report cell (the notebook stays at 14 cells).

## Measured (real files: baseline predictions, manifest, expert CSV)
- Expert landscape rows: 34/51 → 36/51 with the merge (two Dipsastraea→Favia errors fixed), nothing broken.
- Dipsastraea share 0.8% → 13.6% (survey, Favia + Dipsastraea: about 11%). Favia, Pavona and Leptastrea calls have median confidence 0.17-0.20.
- Groups at 0.10: 11.3% of all crops, 0 of the 51 expert rows (the set holds confident crops only).
- Centre crop: median crop keeps 78% of its long side; 45% of crops lose over a quarter, 20% over 40%.
- How the expert crops were chosen: see `assaf_review_confusion_matrix.md` (confident crops only).

## Open
- Run notebook 02 on this branch (GPU): square-pad results.
- Round 3: WoRMS-family prompt set via `rescore` (chosen on Al-Wajh), non-coral gate, DinoVdeau head check.
