# 2026-12-16: genus plan steps 2 and 3, ReefNet normaliser and context squares (rules FIXED before the run)

**Questions:** does BioCLIP name genera better when its input is normalised with ReefNet's
statistics instead of OpenAI's (step 2)? Does a context square with real surroundings, resized
whole, do better than today's masked crop (step 3)? Steps 2 and 3 of the approved genus plan
(`../2026-12-16_genus_plan/README.md`). Assaf's set is not used.

**Status:** session 1 run 2026-12-20 (T4, arielle222): **stopped at parity** (rule fixed before the run); nothing encoded beyond the 50 parity regions. The lead's post-hoc parity check (below, fixed before it ran) **also failed** on 2026-12-20: **steps 2 and 3 are stopped for good** (decision D). Two T4 sessions; each needs the lead's go-ahead. The rules below are copied
verbatim from the plan; the section after them says how the code reads them. Nothing here
changes after a result is seen.

## Run (Colab, T4)

`notebooks/explore/genus_plan.ipynb`, cells S1 and S2 (bootstrap with
`BRANCH = "feat/classification"`). Logs: `<reports>/colab_log_genus_session1_<date>.txt` and
`..._session2_...`.

- **Session 1** (`session1.py`, about 30 minutes): on CoralscapesV2's stored windows
  (`<DATA_ROOT>/external_data/coralscapes_v2/`): parity; masked crops under the OpenAI and the
  ReefNet normaliser (step 2); then context squares and blurred context squares under the
  normaliser step 2's rule picks (step 3). Raw and colour-matched. Output: a new
  `<reports>/genus_session1_<date>/` (scores, verdicts, K1-K4 tables, features of every variant,
  `result.json`); progress in `<reports>/genus_session1_parts/`.
- **Session 2** (`session2.py`, about 40 minutes), only for what passed stage 1: the 11,401 crops
  the gatekeeper answers, both crop types cut from one read of each photo; candidate B (masked,
  ReefNet normaliser) and / or C (context square, session 1's normaliser). Output: a new
  `<reports>/genus_session2_<date>/` (K5, K6, K9, K10, from-to tables, changed crops, K7 sample per
  candidate); progress in `<reports>/genus_session2_parts/`. If K6 is over 40%:
  `../2026-12-16_genus_plan/k7_sheet.py` on that candidate's subfolder, then stop for the lead.

Dry run on a synthetic root: `python docs/experiments/2026-12-16_genus_plan/dry_run.py session1
session2` (passes 2026-12-16; both sessions also re-run once to check that they resume without
encoding anything again).

## How the code reads the rules (fixed before the run)

- **Code:** `coralid.encoders` (`normaliser="reefnet"`: only the `Normalize` step changes, values
  checked against the ReefNet v1 PDF; `preprocess_square`: the whole square resized to 224, no
  centre crop; `renormalised`: the second normaliser on the same loaded model),
  `coralid.crops.context_square` (centred on the box, side 1.2 x its longer side, rounded half up;
  black only where the square leaves the image, `SquareWindow.padded_share` reports how much),
  `coralid.plan_metrics` (K1-K10, pass rules). All with tests on synthetic data.
- **Blurred variant (reported only):** `coralid.explore.head.blurred_crop` on the square's part
  inside the image (sharp inside the mask, Gaussian blur outside), then placed in the square like
  the context square. Called from the experiment script, never from a pipeline module.
- **Parity (session 1, first):** 50 random regions (seed 20261216), masked crop cut from the
  stored window, OpenAI normaliser, raw colours, against the stored features of 2026-12-15 (cut
  from the full frames). The windows are JPEG copies shrunk to at most 640 px, so exact equality is
  not expected. Pass: the same top genus for at least 90% of the 50 and median cosine at least
  0.95; otherwise the session stops before encoding anything else.
- **The comparison baseline is re-encoded from the same windows** (masked crop, OpenAI normaliser),
  so a variant differs from its baseline only in the one thing the step changes. The K numbers of
  the stored features (full frames) are printed beside it for reference
  (`stored_masked_openai_raw`). All variants are compared on the same regions (a region any
  variant cannot cut, e.g. under 500 visible pixels, is left out of all).
- **Step 2, stage 1:** masked crop, ReefNet vs OpenAI normaliser, raw colours decide (K1 +5 points,
  K2, K3). Colour-matched reported. Step 2's rule picks the ReefNet normaliser for step 3 only if
  step 2 passes stage 1; otherwise OpenAI's.
- **Step 3, stage 1:** context square vs masked crop under that normaliser, raw colours decide (K1
  +10 points, K2, K3). Blurred context square and colour-matched reported, never chosen.
- **Colour matching:** `coralid.coralscapes.match_colour` with the statistics printed on
  2026-12-15 (CoralscapesV2 mean 93.4, 126.2, 107.7 / spread 50.7, 48.4, 46.5; ours 134.7, 133.9,
  110.6 / 55.5, 52.1, 48.2), applied to the window before cutting.
- **Stage 2 (Eilat):** the gatekeeper's stored decisions (not re-run); `finalize` unchanged on the
  new probabilities; crops the gatekeeper sets aside keep today's scores (their answer does not
  depend on them). Today = the stored masked features, scored by the same code. K5, K6, K9, K10
  as in `../2026-12-16_logit_adjustment/README.md`; stage 2's verdict per candidate.
- **Cost:** session 1 encodes 8 variants x 10,543 regions (about 84,000 passes, more than the
  plan's 31,000 estimate because the colour-matched versions and the blurred variant are also
  encoded); session 2 at most 2 x 11,401.

## Amendments by the lead (2026-12-16, before any run)

- The readings above (Millepora's median offset over the other 19; K6's denominator; K3 without
  genera that have no answers) and, for steps 2-3, the comparison baseline re-encoded from the
  stored windows with its parity bar: **accepted**.
- **K7 trigger:** crops newly answered (set aside today, a genus now) count toward the 40%
  trigger: `trigger_share` = (changed + newly answered) / today's genus answers. The K6 share and
  its 2% rule are unchanged.
- **K3:** any genus with no answers is printed by name (it stays out of the mean).
- **Both T4 sessions approved.** Colour-matched versions kept. The blurred variant is encoded
  last in session 1, after step 3's verdict is saved (`verdicts_before_blurred.json`), and is
  dropped (`RUN_BLURRED = False`) if the session runs short; it never decides anything.

## Post-hoc parity rule (the lead, 2026-12-20, after the parity failure and before this check ran)

**Marked post hoc:** the original bar (90% same top genus) failed at 84% with median cosine
0.995. The lead chose to check whether the flips are near-ties before deciding. Fixed now, before
the check is run:

- Same 50 regions (seed 20261216), same crops, same encoder.
- For each region, the stored prediction's top two genera after the Favia merge and their margin
  (top probability minus runner-up's).
- **Continue** (encode steps 2 and 3) only if median cosine >= 0.95 **and** every flipped region
  had a stored margin under **0.10** and its new top genus is the stored **runner-up**.
  Otherwise steps 2 and 3 stop for good (decision D).
- Why this is a fair test of the code path: each variant is compared with a baseline re-encoded
  from the same stored windows, never with the stored predictions; parity only has to show that
  the crop, normaliser and model are the same as on 2026-12-15, and near-tie flips from JPEG
  noise do not say otherwise. Every other rule of the step is unchanged.
- Run with `PARITY_POST_HOC = True` set before the session 1 cell (it prints the flips, their
  stored margins and the verdict).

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

### Step 2. ReefNet's normalisation

- **What:** today's masked crops, encoded with ReefNet's mean (0.385, 0.419, 0.341) and spread
  (0.162, 0.177, 0.158) instead of OpenAI's; nothing else changes. Parity first: with OpenAI's
  values, 50 CoralscapesV2 regions must reproduce their stored predictions.
- **Cost:** about 15 minutes at the start of the first T4 session (10,543 regions); the Eilat stage
  shares a second session with step 3.
- **Stage 1, CoralscapesV2:** pass if K1 rises at least 5 points and K2 and K3 hold. K10 reported.
- **Stage 2, Eilat:** the 11,401 answered crops re-encoded; pass if K5, K6 (and K7 if needed) hold;
  K9 reported. A pass makes candidate B.
- **Expectation:** about 1 chance in 3 of passing (my estimate). BioCLIP's own training code
  (open_clip) uses OpenAI's values unless told otherwise, and the checkpoint's config names OpenAI's,
  though that file was copied from upstream BioCLIP. If ReefNet's values are the ones it was trained
  with, expect a clear gain across classes and higher K10; if not, a clear loss. Churn will be large
  either way: a colour shift changed 46% of answers on CoralscapesV2.

### Step 3. Context squares

- **What:** a square centred on the colony's box, side 1.2 times its longer side, real surroundings
  kept, resized to 224 with no centre crop, under the normaliser step 2 chose (OpenAI's unless step 2
  passed). Reported only, never chosen: the same square with the surroundings blurred
  (`coralid.explore.head.blurred_crop`), to tell "less black" apart from "neighbours visible".
- **Cost:** about 30 minutes after step 2 in the first T4 session, on CoralscapesV2's stored windows
  (the square, 10% per side, fits inside their 15% margin).
- **Stage 1, CoralscapesV2:** pass if K1 rises at least 10 points over the masked crop under the same
  normaliser, and K2 and K3 hold. The bar is higher than in steps 1 and 2 because the input changes
  more, which leaves more room for gains that do not carry over to Eilat.
- **Stage 2, Eilat:** context squares of the 11,401 answered crops, cut in the mask frame
  (`coralid.images.load_in_mask_frame`) in the same second session as step 2; pass if K5, K6 (and K7,
  likely needed) hold; K9 reported. A pass makes candidate C.
- **Expectation:** the widest range; K1 anywhere from -10 to +15 points, about 1 chance in 3 of
  passing (my estimate). For: ReefNet trained on squares with surroundings, and more black (square
  padding) hurt. Against: unmasked crops did worse for generic CLIP and for our DinoVdeau non-coral
  call (AUC 0.64 against 0.84 masked), and CoralscapesV2's colonies sit in dense reef. If it passes,
  look first at Pocillopora and Galaxea, today's worst classes.


## When to move on

- A step ends in one of four ways: **passed** (candidate kept), **failed** a stage (recorded and never
  re-tuned; a new variant needs a new reason and is marked as designed after seeing results),
  **blocked** for more than a day (recorded, skipped), or **stopped** by K6 or K7 (recorded, discussed).
- Move to the next step as soon as one ends; adoption waits for step 4.
- No threshold, scale or factor in this plan changes after a result is seen. Scale 0.5 (step 1) and
  blurred surroundings (step 3) are reported, never chosen.
- If the T4 is refused, run step 1 and S1 (CPU) meanwhile.


## Results

**2026-12-20, session 1 (T4), parity:** 10,543 stored windows, 10,543 stored predictions, all
matched. On the 50 parity regions (seed 20261216), masked crop from the stored window, OpenAI
normaliser, raw colours, against the stored full-frame features: **same top genus 0.840 (42 of
50; bar 0.90: failed)**, cosine median **0.9953** (bar 0.95: passed), minimum 0.9195. By the rule,
the session stopped before encoding anything else. Log:
`<reports>/colab_log_genus_session1_2026-12-16.txt` (the log name keeps the notebook's date).

**2026-12-20, post-hoc parity check** (same 50 regions, rule above): the 8 flips, with the stored
top two genera and their margin:

| region | stored top | stored runner-up | stored margin | new top | cosine |
|---|---|---|---|---|---|
| 450 | Stylophora | Lobophyllia | 0.029 | Pocillopora | 0.993 |
| 5639 | Acropora | Echinopora | 0.007 | Echinopora | 0.997 |
| 6117 | Platygyra | Acanthastrea | 0.022 | Acanthastrea | 0.999 |
| 6965 | Leptastrea | Echinopora | 0.039 | Echinopora | 0.997 |
| 7162 | Acropora | Pavona | 0.067 | Pavona | 0.956 |
| 9717 | Millepora | Echinopora | 0.215 | Lobophyllia | 0.944 |
| 10222 | Echinopora | Pavona | 0.007 | Platygyra | 0.985 |
| 10362 | Millepora | Hydnophora | 0.014 | Hydnophora | 0.991 |

Median stored margin over all 50 regions: 0.318. Five flips are near-ties that went to the
runner-up; three are not (450 and 10222 went to a third genus; 9717 had a margin of 0.215 and the
lowest cosine, 0.944). **Post-hoc rule: failed.** By the rule fixed before the check, steps 2 and
3 stop for good; nothing beyond the 50 parity regions was encoded, and session 2 is not run.

Reading (Claude): the stored windows are close to the full frames (median cosine 0.995), but not
close enough for this model's answers, which flip on small image changes even outside near-ties.
That instability is itself a finding: a JPEG copy at most 640 px wide changes 16% of top answers
on CoralscapesV2, so input changes far larger than that (a new normaliser, a context square)
could not have been judged on these windows. Testing them would need the full CoralscapesV2
frames (6.75 GB) re-downloaded, a new design under decision D.

An earlier start the same evening ended at once on a script bug (the CoralscapesV2 store was
looked up from `cfg.paths.data_root`, which is empty in Colab, where the data root comes from the
environment); fixed in commit 058c70c (`cfg.data_root`), the dry run now finds the store the same
way. Nothing was read or written by that start.
