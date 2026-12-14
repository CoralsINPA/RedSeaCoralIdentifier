# One "usable crop" classifier (designed 2026-12-14)

**Question.** Can one classifier decide which crops get a genus answer (usable living hard coral) better than the two steps adopted on 2026-12-14 (the non-coral call, DinoVdeau margin > 0.58, then blur routing, `lap_norm_224` < 0.055)? On the blind check those two steps answer 70.9% of the run and 56.6% of their answers are usable; the largest remaining error is dead coral named as a genus (26.7% of answers). Proposed and approved by the lead on 2026-12-14 (`../../handoff_2026-12-14.md`, "Next").

**Status.** Design fixed and committed before any training and before the test sample was drawn; amended once, still before training and before the draw (see "Amendment").

## Design (fixed before training)

- **Labels (training):** the lead's 200 blind answers (`../2026-12-13_blind_check/answers_lead.csv`) and the coral audit's 120 (`../2026-12-11_coral_audit/answers.csv`; model-drafted, checked by the lead). 320 crops, one per photo, no photo in both. Three outcomes, in this order: **blurred** (answered "too blurred to name", or "can't tell" what it is); **non-usable** (dead coral, soft coral, clam, other); **usable** (living hard coral, sharp or a bit soft). The score is P(not usable) = 1 − P(usable).
- **Candidates** (inputs exist for every kept crop; CPU only), multinomial logistic regression, standardised inputs, L2, C chosen by inner stratified 5-fold CV (log-loss) from `logspace(-4, 1, 11)`:
  - U0: DinoVdeau's 31 head scores (`margins.parquet`), log `lap_norm_224`, and (amendment) CoralSCOP's `predicted_iou` and `stability_score`, log mask area (manifest), BioCLIP's confidence and its gap to the runner-up (`margin`, baseline predictions): 37 inputs.
  - U1: DinoVdeau's backbone embeddings (DINOv2-L, 1024-d, `features/dinovdeau-l__masked_square.npz`).
  - U2: both.
- **Evaluation for the choice:** out-of-fold scores from stratified 5-fold CV (stratified on the three outcomes) repeated 20 times (seed 20261214), averaged per crop; AUC of the score for not usable vs usable, each crop weighted by its sample weight normalised so that each of the two samples sums to 1. Reported also on the blind-check crops alone.
- **Rule 1, the choice:** the candidate with the highest out-of-fold AUC. (Whether it is better than the adopted pipeline is decided on the test, rule 3.)
- **Rule 2, the cut-off, set without labels:** the line on the deployed score that answers 70.9% of the 16,080 crops, the share the adopted pipeline answers, so that the two are compared at equal coverage. The deployed score is the average of the 100 cross-validation fold models.
- **Fresh test sample:** drawn after the model and the line are frozen: 200 kept crops on photos holding none of the crops labelled before (label check, expert set, coral audit, blind check), one crop per photo, uniformly at random (seed 20261214). The lead labels them blind on a review page (same two questions, db declared before labelling); Claude subagents label them as a second opinion, shown to her only after her blind pass.
- **Test page questions:** what it is and how sharp (as in the blind check), and (amendment) **"Does the mask cover one object?"** yes / partly / no. The third answer is reported only (share of each, and precision by answer); it does not enter rule 3. It measures whether mask boundaries are a real problem, the evidence a re-segmentation decision would need.
- **Rule 3, adoption** (scored once on the test, the lead's blind answers): the classifier replaces the non-coral call and blur routing if, on the crops each answers, its share of usable living hard coral is at least **5 points** higher than the adopted pipeline's and the paired bootstrap 90% interval of the difference lies above 0. Also reported: the share of usable crops each sets aside, the reason classes, and Assaf's expert set (once: landscape in-set rows exact / set aside / wrong).
- **Limits:** one non-expert labeller; 120 of the training labels are model-drafted; 200 test crops give each precision to about ±6 points.

## Amendment (2026-12-14, before training and before the test draw)

The lead asked whether to refine the CoralSCOP masks or use the classification confidence. Before deciding, single inputs were scored against the blind check's 200 labels (weighted AUC, usable vs not): DinoVdeau margin 0.750, CoralSCOP `predicted_iou` 0.716, `stability_score` 0.631, BioCLIP confidence 0.625, `lap_norm_224` 0.628, mask area 0.591, manifest sharpness 0.455. The run's thresholds (pred_iou 0.60, stability 0.55) are far below SAM's defaults (0.88, 0.95), so weak masks get through. Changes: the free signals join U0, and the test page gets the mask-fit question. Re-segmentation was not chosen: hours of GPU, it changes mask ids (the 320 labels and the expert set's 77 rows would need re-matching by overlap), and no evidence yet that boundaries are the problem (3 of 320 notes mention it).

Caveat: these looks were on labels that are also training data, so they influenced which inputs U0 gets. The adoption test (rule 3) is on the fresh sample, drawn after the model is frozen, so it is not affected.

## Files

| File | What |
|---|---|
| `train_usable.py` | Colab cell (CPU): rules 1 and 2; writes `<reports>/usable_classifier_<date>/` (`summary.txt`, `oof_scores.csv`, `usable_scores.parquet` with the score, the three class probabilities and the answer flag of every crop, `line.json`) |
| `analyse_test.py` | rule 3 on the labelled test (run locally on `items.parquet` and the answers) |
| `build_test.py` | Colab cell (CPU), run after `train_usable.py`: the fresh test sample; writes `<reports>/usable_test_<date>/` (`test.zip`, `items.parquet`) |

## Results

Not run yet.
