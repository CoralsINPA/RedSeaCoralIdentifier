# Blur classifier on stored embeddings (designed 2026-12-13)

**Question.** Can a classifier on scores and embeddings we already have for every crop tell "too blurred to name the genus" crops apart better than `lap_norm_224` (AUC 0.685 on the coral audit)? If yes, it replaces the provisional blur line 0.055 (chosen on the expert set by mistake, `docs/blur_filter.md`). If not, switching blur routing off is the honest fallback (`docs/handoff_2026-12-12.md`, track 2).

**Status.** Proposed 2026-12-13 and awaiting the lead's approval; nothing has been trained. If the lead changes the design, this README is changed before anything runs (git history keeps both). Results are added below after the run.

## Design (fixed before training)

- **Labels:** the 120 coral-audit answers (`../2026-12-11_coral_audit/answers.csv`; model-drafted, checked by the lead, not blind). One crop per photo, so cross-validation by crop is cross-validation by photo. **Positive** = answered "too blurred to name" or "can't tell" what it is (56). **Keep** = sharp or "a bit soft, still usable", and not "can't tell" (64). Whole-run rates use each crop's stratum `weight` (`items.parquet`).
- **Scores** (all exist for every kept crop; CPU only):
  - B0 `lap_norm_224` alone (today's measure; lower = blurrier) and B1 1 − BioCLIP top confidence (the low-confidence rule): baselines, nothing fitted.
  - M1 logistic regression on the BioCLIP-FT 512-d embeddings (`<run>/features/finetuned-bioclip__masked.npz`); M2 on the DINOv2-L 1024-d embeddings (`<run>/features/dinovdeau-l__masked_square.npz`); M3 on both plus log `lap_norm_224`. Standardised features, L2, C chosen by inner stratified 5-fold CV (log-loss) from `logspace(-4, 1, 11)`.
- **Evaluation:** out-of-fold scores from stratified 5-fold CV repeated 50 times (seed 20261213), averaged per crop. Weighted AUC (each positive-negative pair weighted by the product of the two weights), bootstrap 90% intervals from 2,000 resamples within strata, out-of-fold scores held fixed.

**Rules:**
1. **Choice.** The fitted candidate with the highest out-of-fold weighted AUC is chosen only if it beats both B0 and B1 by at least 0.05 and the paired bootstrap 90% interval of each difference lies above 0. If it does not, B1 is chosen if it beats B0 the same way. Otherwise nothing is adopted.
2. **Cut-off.** On the chosen score's out-of-fold values: the loosest line that flags at most 5% (weighted) of the keep crops. Reported with the share of the run flagged, the share of positives and of too-blurred crops caught, and the line's bootstrap 90% interval. A fitted model is deployed as the average of its 250 cross-validation fold models, so the line applies on the same scale.
3. **Then, once, no tuning.** Flagged crops answer "unidentifiable" after the non-coral call (`coralid.noncoral`). Reported: Assaf's 51 landscape in-set rows (exact / unidentifiable / not_coral / wrong), how many of all 77 expert rows are flagged by Assaf's status (16 unidentifiable), and the full-run share answered, Pavona share and genus-mix gap to the survey. None of these is used to choose anything.

**Next if a score is chosen:** a second audit (about 150 fresh random crops, same design as the first, drafted by subagents and checked by the lead) would be the honest test before adoption: 56 positives are thin, and choosing among three fitted candidates flatters the winner.

## Files

| File | What |
|---|---|
| `train_blur.py` | Colab cell (CPU): the design and rules above; writes `<reports>/blur_classifier_<date>/` (`summary.txt`, `oof_scores.csv`, and `blur_scores.parquet` if a score is chosen) |

## Results

Not run yet.
