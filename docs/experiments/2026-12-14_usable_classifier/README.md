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
| `test_page.html` | the review page (three questions; compare mode shows the subagents' answers after the blind pass) |
| `subagent_rubric.md` | the subagents' instructions |
| `build_test.py` | Colab cell (CPU), run after `train_usable.py`: the fresh test sample; writes `<reports>/usable_test_<date>/` (`test.zip`, `items.parquet`) |

## Results

### Training (rules 1 and 2), run 2026-12-14 in Colab (CPU), `<reports>/usable_classifier_2026-12-14/`

Labels: 320 crops; usable 143 (blind 97, audit 46), non-usable 71 (53, 18), blurred 106 (50, 56).

| Candidate | OOF AUC, not usable vs usable | Blind-check crops only | Median C |
|---|---|---|---|
| U0 (37 cheap inputs) | 0.849 | 0.856 | 0.032 |
| U1 (DINOv2-L, 1024-d) | 0.940 | 0.945 | 0.0032 |
| U2 (both) | 0.940 | 0.943 | 0.0032 |

Rule 1 chose U2 (higher in the fourth decimal; U1 and U2 are equal for practical purposes). Rule 2: line 0.8929 on P(not usable), answering 70.9% of the 16,080 crops; set-aside crops by most likely reason: non-usable 2,574, blurred 2,105.

These AUCs are out-of-fold on the training labels, whose classes are mixed by the sampling of two earlier checks; the adoption decision is the test (rule 3).

### Test sample, drawn 2026-12-14 after the model was frozen, `<reports>/usable_test_2026-12-14/`

427 photos excluded; pool 11,156 crops on 1,282 photos; 200 crops picked (one per photo). On the sample the adopted pipeline answers 77% and the classifier 74% (both 125, pipeline only 29, classifier only 23, neither 23). Note on the draw: the code shuffles crops and keeps the first crop of each photo, so a photo's chance of entering grows with its crop count, and within a photo each crop is equally likely; this is close to, but not exactly, uniform over crops. The analysis weights every crop equally, as fixed in the design.

Review page: `test_page.html` (published as a private artifact, database declared before labelling). Second labeller: four Claude subagents, 50 crops each, rubric `subagent_rubric.md`.

Labels and rule 3: pending.

**Change of plan (2026-12-14, before any lead label on the test).** The lead judged a third full pass (after 200 + 120 crops) too tiring and asked to see both gatekeepers' decisions on all 200 test crops, and where they disagree, before labelling anything. A read-only view was published for that (both decisions, the classifier's P(usable) and most likely class, the genus, and the subagents' labels). From then on the lead's labels on these crops are not blind, so rule 3 as fixed above cannot be run on them; any result from this set is descriptive. Descriptive split by the subagents' labels (usable = hard coral, not blurred), computed after the lead had the view: both answer 125 (86 usable), pipeline only 29 (1), classifier only 23 (6), neither 23 (1); usable among answers: pipeline 56.5% of 154, classifier 62.2% of 148.

The lead reviews two sets on that page, marking only where she would label differently from the subagents (a blank card counts as agreement): the 52 crops where the gatekeepers disagree (what it is, sharpness, mask), and a **mask check** of 50 crops the subagents call hard coral: the 37 whose mask they flag (partly or not one object) plus 13 drawn at random (seed 20261214) from the 65 whose mask they accept.


### The lead's review (2026-12-14, not blind; `review_answers.csv`)

The lead gave an explicit call on all 52 crops where the gatekeepers disagree, and reviewed the mask-check tab, marking only where she differed (blank = agrees with the subagents). Labels below: hers on the 52, the subagents' on the other 148. Usable = living hard coral, not too blurred.

| | Crops | Lead: usable | not living hard coral | too blurred | can't tell |
|---|---|---|---|---|---|
| Only the pipeline answers | 29 | 0 | 24 | 4 | 1 |
| Only the classifier answers | 23 | 7 | 5 | 9 | 2 |

Usable among answers: pipeline 55.8% of 154, classifier 62.8% of 148, difference **+7.0 points** (bootstrap 90% +2.6 to +11.4, 2,000 resamples of crops, seed 20261214). Whatever the 125 shared answers hold, the difference stays between +4.7 and +8.0. By the subagents' labels alone: +5.7. The numbers clear rule 3's bar, but the result is descriptive, not the pre-registered test: the lead saw both decisions before labelling, labels are mixed (hers on the disagreements, the subagents' elsewhere), and one non-expert labeller.

Mask fit (lead where she marked, the subagents elsewhere). Mask check: of the 37 hard-coral crops the subagents flagged, the lead kept 33 as "partly", 3 "fits", 1 "doesn't fit"; all 13 random accepted masks stayed "fits". Usable share among answers by fit: pipeline fits 65% (86), partly 52% (56), not one object 8% (12); classifier 68% (91), 62% (48), 11% (9). About a third of hard-coral crops have a partial mask; a partial mask lowers the usable share somewhat, but most non-usable answers have well-fitting masks (dead coral, rock, other). Whether a partial mask also costs genus accuracy is not measured here.

### Assaf's expert set (rule fixed 2026-12-14 before scoring, after the review above)

Scored once, nothing tuned. The 51 in-set rows on landscape photos; the classifier (U2, line 0.893) as gatekeeper on the finalized baseline (Favia merged, look-alike groups), against the adopted pipeline (34 exact, 2 set aside, 15 wrong). **Rule:** adopt the classifier if it keeps at least 33 exact answers (loses at most one); wrong answers it sets aside are reported but do not decide.

**Result** (`expert_check.py`, run locally on the Drive files; the finalized baseline reproduces 36 exact / 15 wrong):

| Gatekeeper | Exact genus | Set aside | Wrong |
|---|---|---|---|
| none (merged + groups) | 36 | 0 | 15 |
| adopted pipeline (non-coral call + blur) | 34 | 2 (1 not_coral, then both routed unidentifiable) | 15 |
| classifier | **35** | 1 (IMG_7067#13, a correct Montipora) | 15 |

Rule met: 35 exact (bar 33). Neither gatekeeper sets aside any of the 15 wrong genus answers: wrong genera on living, sharp coral are a different problem from the one a gatekeeper solves.