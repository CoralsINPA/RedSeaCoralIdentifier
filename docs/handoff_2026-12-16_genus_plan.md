# Handoff, 2026-12-16 (night): genus plan implemented, ready to run

Read this, then `handoff_2026-12-16.md` (ground rules, Colab notes still hold). Branch
`feat/classification`; `ruff check .`, `ruff format --check .`, `pytest -q` (696 pass) before every
commit. Session note: `agent_memory/sessions/2026-12-16_genus_plan_implementation.md`.

## State per step of `experiments/2026-12-16_genus_plan/README.md` (approved)

| Step | State | Where |
|---|---|---|
| 0 Set up | **done**: code + tests; ReefNet normaliser checked against the paper | `coralid.logit_adjust`, `plan_metrics`, `encoders`, `crops.context_square` |
| 1 Logit adjustment (CPU) | **failed stage 1** (run 2026-12-16): K1 0.334 -> 0.255; recorded, not re-tuned | `experiments/2026-12-16_logit_adjustment/` |
| 2-3 Normaliser, context squares (T4) | **stopped for good** (2026-12-20): parity on the stored windows failed (42/50 same top genus), and the lead's post-hoc near-tie check failed too (3 of 8 flips were not near-ties) | `experiments/2026-12-16_normaliser_and_context/` |
| 4 Choose, check, guard | **no candidate**: steps 1-3 all ended without one; Assaf's set not scored. Next: decision D (the lead's) | plan |
| S1 fragments (CPU) | **closed, rule not met** (2026-12-20): 18.2% of genus answers are fragments, genus-mix distance 0.061 (bar 0.10) | `experiments/2026-12-16_fragments/` |
| S2 growth-form check | not started; needs the lead's explicit go-ahead | plan |

## How to run
`notebooks/explore/genus_plan.ipynb` in Colab (open it from the branch; set `BRANCH =
"feat/classification"` and `DATA_ROOT` in the first code cell). Cells 1a then 1b (CPU). If a K6
fires (> 40%), set `STEP_FOLDER` and run the K7 cell, read the sheet, show it to the lead, stop.
S1 then S2 on a T4 after the lead says go. Paste results into each step's README ("Results"),
add an `attempts_log.md` row (rows marked "designed" exist for steps 1 and 2-3), update this
handoff. Dry run of every script: `python docs/experiments/2026-12-16_genus_plan/dry_run.py`.

## Answered by the lead (2026-12-16, before any run)
All proposals accepted; both T4 sessions approved; colour-matched kept, blurred dropped if short; newly
answered crops count toward the 40% K7 trigger; K3 prints genera with no answers. DATA_ROOT:
`/content/drive/MyDrive/CoralsMasking` with arielle222 (or the team account with
`/content/drive/MyDrive/colab notebooks/CoralsMasking`).

## Questions asked (now answered)
- Steps 2-3: is a comparison baseline re-encoded from the stored windows (not the full-frame
  features) acceptable, and the parity bar (90% same top genus on 50 regions, median cosine
  >= 0.95)? Colour-matched and blurred variants raise session 1 to about 84,000 image passes.
- Interpretations fixed in the step READMEs: Millepora's median offset over the 19 others; K6's
  denominator (today's genus answers; newly answered reported apart).

## Where it ended (2026-12-20)
Every step of the plan ended without a candidate: step 1 failed stage 1, steps 2-3 stopped at
parity (twice), S1 did not meet its rule. Assaf's set was never scored. The plan's decision D is
next and is the lead's: Eilat expert labels for the massive complex (150-200 blind labels) and the
linear probe on stored features, or reporting the massive genera with their limits. A fair test of
steps 2-3 would need the full CoralscapesV2 frames, not the stored windows (a new design).
