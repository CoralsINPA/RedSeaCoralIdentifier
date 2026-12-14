# Blur classifier on stored embeddings (designed 2026-12-13)

**Question.** Can a classifier on scores and embeddings we already have for every crop tell "too blurred to name the genus" crops apart better than `lap_norm_224` (AUC 0.685 on the coral audit)? If yes, it replaces the provisional blur line 0.055 (chosen on the expert set by mistake, `docs/blur_filter.md`). If not, switching blur routing off is the honest fallback (`docs/handoff_2026-12-12.md`, track 2).

**Status.** Approved as is by the lead on 2026-12-13, before any training. Trained on the coral audit only; its honest test is the blind check drawn afterwards (`../2026-12-13_blind_check/`). Results are added below after the run.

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

**Honest test:** the blind check (`../2026-12-13_blind_check/`, 200 fresh random crops labelled blind by the lead after this was trained), since 56 positives are thin and choosing among three fitted candidates flatters the winner.

## Files

| File | What |
|---|---|
| `train_blur.py` | Colab cell (CPU): the design and rules above; writes `<reports>/blur_classifier_<date>/` (`summary.txt`, `oof_scores.csv`, and `blur_scores.parquet` if a score is chosen) |
| `freeze_exploratory.py` | Colab cell, run after the result and before any blind-check label: freezes M2's and M3's deployed scores and lines (`exploratory_scores.parquet`, `exploratory_lines.json`) so the blind check can test them; not part of the rules |

## Results (2026-12-13, Colab CPU, about 8 min)

Out-of-fold weighted AUC (too blurred or can't tell vs keep), bootstrap 90%: B0 `lap_norm_224` 0.688 (0.591-0.790); B1 1 − confidence 0.638 (0.524-0.741); M1 BioCLIP 0.571 (0.453-0.685); **M2 DINOv2-L 0.784 (0.694-0.870)**; M3 both + lap 0.774 (0.682-0.865). Median C 0.0032 for all three.

**Rule 1: nothing chosen.** M2 vs B0 +0.095 (paired interval -0.020 to +0.210), vs B1 +0.145 (+0.001 to +0.308); B1 vs B0 -0.050. Rule 2 lines (for the record): B0 flags 8.4% of the run and catches 17% of too-blurred crops; M2 flags 16.3% and catches 44%; M3 13.2% and 35%.

**Exploratory test on the blind check** (fresh crops, labelled after the scores were frozen): M2 0.819 vs `lap_norm_224` 0.773 (+0.046, -0.019 to +0.112); at its line M2 catches 33% of positives for 5% of the rest. Consistent with the audit, still not clear of zero.

**Reading.** BioCLIP's embeddings carry little blur signal (it was fine-tuned to ignore image quality); DINOv2's carry more than the Laplacian measure, by about 0.05-0.10 AUC on two samples, which neither sample can confirm alone. Blur routing stays as it is (0.055, provisional); the lead decides between switching it off, keeping it, or pooling both labelled samples (320 crops) for one more fit with a fresh test.
