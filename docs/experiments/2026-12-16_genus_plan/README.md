# 2026-12-16: genus plan after the rethink (approved)

**Approved by the lead on 2026-12-16** (she asked for its implementation); the measurements and
rules below are fixed from that date. Nothing in this plan has run. Background and evidence: `docs/research/2026-12-16_rethink_genus.md`.
Once the lead approves it, this README fixes the measurements and rules below. Each step still gets
its own experiment folder, with these rules copied into its README before it runs, and an entry in
`docs/attempts_log.md` afterwards.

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

Cheapest first, one cause per step. Steps 1, 2 and 3 do not depend on each other passing, except that
step 3 uses the normaliser step 2 chooses. The CPU steps come first, so a refused T4 blocks nothing.

### Step 0. Set up (half a day, no GPU)

**Code done 2026-12-16** (tests on synthetic data): `coralid.logit_adjust` (offsets, adjusted
probabilities, ReefNet label counts), `coralid.encoders` normaliser option (`openai` default,
unchanged; `reefnet`) and `OpenClipEncoder.preprocess_square` (whole square, no centre crop),
`coralid.crops.context_square`, `coralid.plan_metrics` (K1-K10 and the pass rules). ReefNet's
normalisation values checked against the v1 PDF text (appendix A.3.1): they match.

- Approve and commit this plan.
- Read ReefNet's per-genus training counts in Colab from Hugging Face `ReefNet/ReefNet-1.0`
  (`All_ReefNet_annotations.csv` or its metadata workbook). If this stays blocked for more than a
  day, step 1 is skipped and recorded.
- Code, with tests on synthetic data: the logit offsets; a `context_square` crop; a normaliser
  option in `encoders`; one exploration notebook for steps 2 and 3.
- Optional, the lead's call: ask the ReefNet authors which run the Hugging Face checkpoint is and
  which normaliser it was trained with. An answer would settle step 2 without running it.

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

### Step 4. Choose, check, guard (CPU, half a day)

- No candidate: go to decision D.
- One candidate: it is the final one.
- Several: combine them (logit offsets added to the new scores; step 3 already runs on step 2's
  normaliser). Keep the combination only if its K1 is at least 2 points above the best single
  candidate's and K2 and K3 hold; otherwise take the candidate with the highest K1.
- The final candidate on Eilat: K5, K6, K7 and K9 on its final scores, and S2's table if it exists;
  then **Assaf's set, once** (K8). Wrong at most 15: offered to the lead for adoption.
- Adoption is a separate change with tests. If the normaliser or the crop changes, so do the
  gatekeeper's BioCLIP inputs: either keep today's BioCLIP features for the gatekeeper (stored beside
  the new ones) or refit it on its 320 labels with a rule fixed first. Decided at adoption.

### Side checks (independent of the steps; any time)

- **S1. Fragments from the overlap filter** (CPU, under an hour; needs the lead's go-ahead). From the
  mask JSONs and the manifest: the share of answered crops whose mask was kept while a larger mask
  containing it was removed, and their genus mix, confidence and gatekeeper score against the rest.
  Rule: if they are at least 15% of genus answers and their genus mix is at least 0.10 away from the
  rest's (the survey-distance measure), a "keep the larger mask" variant is designed as a later step,
  its rules fixed then. Expectation: about a third of coral masks were partial on 2026-12-14, so a
  noticeable share; whether their names differ is unknown.
- **S2. Growth-form check** (the lead, about an hour; only if she agrees, since it goes beyond the
  four labels). Calibration on 40 CoralscapesV2 regions, continuing only at 80% agreement or better;
  then 120 answered Eilat crops stratified by genus, names hidden. It gives each genus a lower bound
  on wrong answers and can re-score every candidate in step 4. Expectation: impossible answers
  mostly among the fallback genera and Acropora; none visible inside the massive complex, whose
  genera share growth forms.

### Decision D (the lead's; after step 4, or when steps 1 to 3 all fail stage 1)

- If nothing passes: our BioCLIP, used as trained, is close to what it can give on these photos. The
  remaining routes are Eilat expert labels for the massive complex (150-200 blind labels from Assaf
  or a second expert, or the Raphael et al. data) followed by the linear probe on stored features
  (`coralid.probe`); or reporting the massive genera with their limits (flagged answers) and building
  per-site shares from the distinctive genera only.
- Even if steps pass: CoralscapesV2 cannot see the massive complex, so steps 1 to 3 give no evidence
  about Dipsastraea, Favites, Goniastrea, Leptastrea or Cyphastrea. That still needs Eilat expert labels.

## When to move on

- A step ends in one of four ways: **passed** (candidate kept), **failed** a stage (recorded and never
  re-tuned; a new variant needs a new reason and is marked as designed after seeing results),
  **blocked** for more than a day (recorded, skipped), or **stopped** by K6 or K7 (recorded, discussed).
- Move to the next step as soon as one ends; adoption waits for step 4.
- No threshold, scale or factor in this plan changes after a result is seen. Scale 0.5 (step 1) and
  blurred surroundings (step 3) are reported, never chosen.
- If the T4 is refused, run step 1 and S1 (CPU) meanwhile.

## Expectations at a glance

| Step | Cost | Passes CoralscapesV2? (my estimate) | If it passes | Cannot fix |
|---|---|---|---|---|
| 1 Logit adjustment | CPU, 15 min | about 1 in 3 | Fewer Acropora, Montipora and Porites answers on Eilat; K1 up a few points | Massive complex |
| 2 ReefNet normalisation | T4, 15 min plus the Eilat pass | about 1 in 3 | Broad change, gains across classes if the checkpoint was trained that way | Massive complex |
| 3 Context squares | T4, 30 min plus the Eilat pass | about 1 in 3 | Today's worst classes (Pocillopora, Galaxea) | Massive complex; small colonies in dense reef |
| Assaf's set | once, at the end | not applicable | Most likely 35 / 1 / 15, or within 2 rows of it | Not applicable |

Overall, about 2 chances in 3 that at least one step passes CoralscapesV2, and fewer that it also
holds on Eilat: the CoralscapesV2 classifier gained 47 points there and fixed nothing on Eilat. A
realistic best case is K1 from 0.33 to about 0.40-0.50, a slightly lower survey distance, Assaf's set
unchanged and the massive complex unchanged. The worst case is that nothing passes after about two
days of work and two T4 sessions; decision D then follows, with the zero-shot route closed on evidence.

**Effort:** two to three days of work and two T4 sessions of about an hour each. The lead's time: up
to three 10-minute looks at K7's sheets, an optional hour (S2), and the adoption decision.
