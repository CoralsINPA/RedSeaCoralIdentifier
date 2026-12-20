# 2026-12-16: genus plan step 1, logit adjustment (rules FIXED before the run)

**Question:** does taking ReefNet's training mix out of BioCLIP's scores (post-hoc logit
adjustment) give fewer wrong genus names? Step 1 of the approved genus plan
(`../2026-12-16_genus_plan/README.md`). CPU only, on stored features; Assaf's set is not used.

**Status:** run 2026-12-16; **failed stage 1** (recorded, not re-tuned; step 2 next). The rules below are copied verbatim from the plan; the section after them
says how the code reads them. Nothing here changes after a result is seen.

## Run (Colab, CPU, about 15 minutes)

Cells 1a, 1b (and K7 if needed) of `notebooks/explore/genus_plan.ipynb`, or by hand:

1. Bootstrap and config cells of `notebooks/02_zero_shot.ipynb` (`BRANCH = "feat/classification"`).
2. `reefnet_counts.py`: ReefNet's training points per genus from Hugging Face `ReefNet/ReefNet-1.0`
   (`All_ReefNet_annotations.csv`, 2.7 GB, two columns read in chunks) into
   `<reports>/reefnet_counts_<date>/`. Its table is copied into this folder as
   `reefnet_train_counts.csv`. If the counts cannot be had within a day, step 1 is recorded as
   blocked and skipped.
3. `run_step1.py`: stage 1 on CoralscapesV2's stored features
   (`<reports>/bioclip_on_coralscapes_2026-12-15/`), then stage 2 on our stored features
   (`<run>/features/finetuned-bioclip__masked.npz`) only if stage 1 passes. Output: one new folder
   `<reports>/genus_step1_logit_adjust_<date>/`.
4. If K6 is over 40%: `../2026-12-16_genus_plan/k7_sheet.py` with `STEP_FOLDER` set to that folder;
   the step stops there for the lead.

Each cell runs with a tee to `<reports>/colab_log_genus_step1_<date>.txt`
(`docs/handoff_2026-12-14.md`, "Reading Colab output"). Dry run on a synthetic root:
`python docs/experiments/2026-12-16_genus_plan/dry_run.py counts step1 k7` (passes, 2026-12-16).

## How the code reads the rules (fixed before the run)

- **Code:** `coralid.logit_adjust` (offsets, adjusted probabilities, label counts) and
  `coralid.plan_metrics` (K1-K10, pass rules), both with tests on synthetic data. Today's numbers
  and the variants are computed by the same code from the stored features: scale 0 is today.
- **ReefNet counts:** rows of `All_ReefNet_annotations.csv` with `Train_or_Test` = "train"; the
  genus is the first word of `Sorted_ReefNet_label`. The script prints the columns, the splits
  and the 40 most frequent labels, and stops without writing if a column is missing or a genus
  we need has no training point (then: ask the lead).
- **Offsets:** log(count / total of the 18 genera with their own count). Only differences between
  offsets matter (the total cancels in the softmax). Favia takes Dipsastraea's offset. Millepora
  takes the median of the other 19 offsets as assigned (Favia included, carrying Dipsastraea's).
- **Parity before any number:** re-scoring the stored features at scale 0 must reproduce the
  stored top genus for at least 99.9% of CoralscapesV2 regions (both colour versions) and of our
  crops; otherwise the script stops.
- **K1-K4, K10 on CoralscapesV2:** each region's top genus after the Favia merge (no group
  answer, no Pavona rule, no gatekeeper). K1's classes are taken from the data (at least 40
  regions) and must be the plan's 8, else the script stops. K3: a genus with no answers is left
  out of the mean (its count is shown). K10: mean merged top probability.
- **Stage 1 decides on raw colours at scale 1**; colour-matched and scale 0.5 are reported.
- **Eilat:** `finalize` (merge, close-call flag, Pavona >= 0.95 rule, low-reliability flag) runs
  unchanged on the new probabilities, then the gatekeeper's stored decisions
  (`usable_scores.parquet`; it is not re-run). Genus answers = answers naming one of the 19 genera.
- **K6:** changed answers among today's genus answers (another genus, or newly set aside) over
  today's genus answers. Crops set aside today that now get a genus are reported apart
  ("newly answered"), not in the share. From-to table saved.
- **K7** (only if K6 > 40%): 24 random changed crops (seed 20261216), masked crop beside its
  surroundings with old and new names; read by Claude, shown to the lead. More than 8 of 24
  with an obvious growth-form clash stops the step.
- **K9:** Pavona's share of genus answers; close-call rate = share of genus answers flagged
  `uncertain`. Pavona above 1% means a look before going on.
- **K10 on Eilat:** mean merged top probability over the gatekeeper's answered crops.

## Amendments by the lead (2026-12-16, before any run)

- The readings above (Millepora's median offset over the other 19; K6's denominator; K3 without
  genera that have no answers) and, for steps 2-3, the comparison baseline re-encoded from the
  stored windows with its parity bar: **accepted**.
- **K7 trigger:** crops newly answered (set aside today, a genus now) count toward the 40%
  trigger: `trigger_share` = (changed + newly answered) / today's genus answers. The K6 share and
  its 2% rule are unchanged.
- **K3:** any genus with no answers is printed by name (it stays out of the mean).

## Rules copied from the plan (verbatim)

## Goal and what stays fixed

**Goal:** fewer wrong genus names among the crops the pipeline already answers. Not more answers.

**Fixed in every step:**
- The gatekeeper's decisions: the 11,401 crops it answers today (10,626 genus answers after the
  Pavona rule). It reads BioCLIP's confidence, so it is frozen at today's values; otherwise a naming
  change would also change which crops are answered.
- The 20 genera, the `taxonomy_v1` prompts and the Favia merge.
- The Pavona >= 0.95 rule and the close-call flag run unchanged after each change; their counts are
  reported.
- The output is a genus.
- Assaf's 51 rows are scored once, at the end, on the final candidate.


## Measurements

CoralscapesV2 decides whether a change goes on to Eilat; Eilat decides whether it becomes a
candidate; Assaf's set is a last guard.

| | Measurement | Today | Use |
|---|---|---|---|
| K1 | **Balanced right-genus share, CoralscapesV2.** For each of the 8 classes with at least 40 regions (Porites 2,871, Acropora 1,474, Pocillopora 1,017, Lobophylliidae 477, Millepora 194, Stylophora 149, Galaxea 90, Pavona 78), the share of its regions whose top genus is right (after the Favia merge; no gatekeeper, no Pavona rule); then the mean of the 8. Raw colours decide; colour-matched is reported. | 0.33 (Pavona 0.60, Millepora 0.49, Porites 0.39, Acropora 0.37, Lobophylliidae 0.37, Stylophora 0.34, Pocillopora 0.07, Galaxea 0.03; 2026-12-15) | Go / no-go |
| K2 | **Per-class change** on K1's classes. | none | Guard: no class falls more than 10 points |
| K3 | **Answer precision, CoralscapesV2.** For each of the 8 genera (Lobophyllia and Acanthastrea together for Lobophylliidae), the share of its answers that fall on its class; then the mean of the 8. | Recomputed by each step's script from the stored predictions (2026-12-15: Porites 0.78, Pocillopora 0.70, Acropora 0.60, Millepora 0.05, Pavona 0.03) | Guard: the mean falls no more than 5 points. K1 alone can be raised by spreading answers thin. |
| K4 | **Where CoralscapesV2's unnamed classes go** (brain coral, massive, encrusting, soft corals): the share answered Pavona, Millepora or Echinopora (today's fallbacks); for brain coral, the share answered Platygyra. | As on 2026-12-15 (brain coral: Platygyra 43%) | Reported only: the one outside view near the massive genera |
| K5 | **Survey distance, Eilat** (the 20 genera, genus answers). | 0.210 | Guard: rises no more than 0.02. Never optimised. |
| K6 | **Churn, Eilat:** the share of genus answers that change (an answer newly set aside counts), with a from-to table by genus. | 0 | Under 2%: too small to matter; record and stop the step. Over 40%: K7 before anything else. |
| K7 | **A look at 24 changed crops** (a picture sheet, about 10 minutes, as on 2026-12-15): random changed answers, shown with their surroundings and the old and new names, read by Claude and seen by the lead, for an obvious growth-form clash (a branching genus named on a rounded mound, a mound genus on branches, a meandering genus with no valleys). | none | Warning: more than a third with a clash stops the step for a discussion. |
| K8 | **Assaf's set, once, at the end:** exact / set aside / wrong of 51, with the fixed and broken rows. | 35 / 1 / 15 | Guard: wrong at most 15. Not a measure of gain: its rows are mostly confident crops. |
| K9 | **Pavona share and close-call rate, Eilat.** | Pavona 0.37% (survey 0.4%); close calls about 11% | Reported; Pavona above 1% means a look before going on |
| K10 | **Mean top probability**, CoralscapesV2 and Eilat. | Recomputed | Reported only, for step 2: a hint, not evidence |

K7 is a non-expert growth-form reading, a warning light and not a label. It worked once: on
2026-12-15, Claude's reading of 24 changed crops (12 of 12 brain or massive corals turned into
Acropora) led the lead to drop the Acropora hint. It asks nothing of the lead beyond looking.

## Steps

### Step 1. Take out ReefNet's training mix (logit adjustment)

- **What:** each genus's score becomes 100 x cosine minus the log of its share among ReefNet's
  training points of our 19 genera. Favia gets Dipsastraea's offset; Millepora, which is not a
  ReefNet label, gets the median offset. Scale 1 decides; scale 0.5 is reported only.
- **Cost:** Colab CPU, about 15 minutes, on stored features (CoralscapesV2's from 2026-12-15, ours
  from the baseline). No GPU.
- **Stage 1, CoralscapesV2:** pass if K1 rises at least 5 points and K2 and K3 hold. Otherwise
  record and go to step 2.
- **Stage 2, Eilat:** pass if K5 and K6 hold (with K7 when churn is over 40%); K9 reported. A pass
  makes candidate A.
- **Expectation:** most likely fails stage 1; my estimate is about 1 chance in 3 of passing. Four of
  the eight CoralscapesV2 classes (Porites, Acropora, Pocillopora, Pavona) are among ReefNet's five
  most frequent labels, so the correction takes right answers from them and should give some to
  Lobophylliidae, Stylophora and Galaxea. The related survey-prior rule R7 lost 3.4 points
  (2026-12-15). Expected K1 change: between -3 and +6 points. On Eilat it moves answers away from
  Acropora (17.5% against 13.5% in the survey), Montipora (several times its 1.7%) and Porites
  (about twice its share), the right direction for K5. Worth 15 minutes because it settles whether
  the training mix is a lever at all.


## When to move on

- A step ends in one of four ways: **passed** (candidate kept), **failed** a stage (recorded and never
  re-tuned; a new variant needs a new reason and is marked as designed after seeing results),
  **blocked** for more than a day (recorded, skipped), or **stopped** by K6 or K7 (recorded, discussed).
- Move to the next step as soon as one ends; adoption waits for step 4.
- No threshold, scale or factor in this plan changes after a result is seen. Scale 0.5 (step 1) and
  blurred surroundings (step 3) are reported, never chosen.
- If the T4 is refused, run step 1 and S1 (CPU) meanwhile.


## Results (run 2026-12-16, Colab CPU)

Drive: `<reports>/reefnet_counts_2026-12-16/`, `<reports>/genus_step1_logit_adjust_2026-12-16/`; log
`<reports>/colab_log_genus_step1_2026-12-16.txt`. Counts copied here: `reefnet_train_counts.csv`.

**ReefNet counts.** `All_ReefNet_annotations.csv`: 5,935,899 rows (train 4,762,555, test 1,173,344).
Training points of our genera: Porites 311,918, Montipora 126,962, Acropora 115,427, Pocillopora
52,731, Millepora 16,991, Pavona 14,177, Goniastrea 10,488, Favites 5,884, Favia 5,218, Leptastrea
4,787, Platygyra 4,070, Dipsastraea 3,718, Cyphastrea 3,671, Galaxea 3,564, Echinopora 2,528,
Hydnophora 2,519, Stylophora 2,394, Lobophyllia 2,032, Acanthastrea 443, Seriatopora 425.
**Finding against the plan's premise:** Millepora *is* a label in ReefNet's annotation file
(16,991 training points). Whether the BioCLIP fine-tune was trained on it is still unknown (the
paper's hard-coral task lists scleractinian genera). As fixed, Millepora took the median offset
(-5.19); its own share would have given about -3.7. This does not change the verdict below
(the failure comes from Porites, Acropora and Pavona).

**Parity:** re-scoring the stored features at scale 0 reproduces the stored top genus for 100.00%
of CoralscapesV2 regions (raw and colour-matched).

**Stage 1, CoralscapesV2** (top genus after the Favia merge; no gatekeeper, no Pavona rule):

| | K1 (mean of 8) | K3 (mean precision) | K10 | K2 holds | Stage 1 |
|---|---|---|---|---|---|
| raw, today | 0.334 | 0.328 | 0.587 | | |
| raw, scale 1 (decides) | 0.255 (-7.8 pts) | 0.395 (+6.8) | 0.565 | no | **failed** |
| raw, scale 0.5 (reported) | 0.300 (-3.4) | 0.354 (+2.7) | 0.561 | no | (reported) |
| matched, today | 0.305 | 0.306 | 0.577 | | |
| matched, scale 1 | 0.217 (-8.8) | 0.366 (+6.0) | 0.576 | no | (reported) |
| matched, scale 0.5 | 0.269 (-3.6) | 0.326 (+1.9) | 0.561 | no | (reported) |

K1 by class, raw (today / scale 1 / scale 0.5): Acropora 0.374 / 0.211 / 0.284; Galaxea 0.033 /
0.033 / 0.033; Lobophylliidae 0.371 / 0.562 / 0.474; Millepora 0.485 / 0.428 / 0.448; Pavona 0.603
/ 0.346 / 0.462; Pocillopora 0.072 / 0.036 / 0.054; Porites 0.389 / 0.157 / 0.270; Stylophora 0.342
/ 0.268 / 0.376. K2 fails at scale 1: Porites -23 points, Pavona -26, Acropora -16 (bar: -10).

K3 by genus, raw (today / scale 1): Acropora 0.60 / 0.76, Pocillopora 0.70 / 0.95, Porites 0.78 /
0.84, Galaxea 0.11 / 0.27, Lobophylliidae 0.30 / 0.15, Stylophora 0.07 / 0.10, Millepora 0.05 /
0.05, Pavona 0.03 / 0.04. Every genus had answers.

K4, raw (today -> scale 1): share answered Pavona / Millepora / Echinopora together: brain coral
0.37 -> 0.21 (Platygyra 0.43 -> 0.36), massive 0.63 -> 0.50, encrusting 0.78 -> 0.66, soft corals
0.61 -> 0.55. Pavona as a fallback falls sharply (e.g. massive 0.25 -> 0.12), Echinopora rises.

**Reading (Claude):** as the plan expected for the four classes among ReefNet's most frequent
labels, the correction takes right answers from Porites, Acropora, Pavona (and Pocillopora) and
gives them to Lobophylliidae; answers become more precise (fewer, surer answers for the frequent
genera) but each class is found less often. The net is a clear loss, outside the plan's expected
range (-3 to +6 points). Stage 2 was not run, per the rule. Training-mix correction is not a lever
on its own; scale 0.5 also loses (-3.4). Nothing here is re-tuned.
