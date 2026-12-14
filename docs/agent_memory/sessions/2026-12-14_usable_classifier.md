# 2026-12-14: one gatekeeper (usable-crop classifier) adopted

Second half of 2026-12-14, after `2026-12-14_blind_check.md`. Branch `feat/blur-flag`. Details and numbers: `docs/experiments/2026-12-14_usable_classifier/README.md`.

## What was done

- **Design first.** The lead asked why not one classifier for dead + blurred. The design (targets usable / non-usable / blurred; candidates U0 cheap inputs, U1 DINOv2-L, U2 both; rule 1 highest out-of-fold AUC; rule 2 a line answering 70.9% of the run, label-free; rule 3 adoption on a fresh sample at +5 points) was committed before training. The lead then asked whether to refine the CoralSCOP masks or use the classification confidence; single signals were checked on the blind labels (DinoVdeau margin 0.75, CoralSCOP `predicted_iou` 0.72, BioCLIP confidence 0.63) and the design was amended before training: the free signals joined U0, and the test page got a mask-fit question. Recorded as a caveat (those looks used training labels).
- **Training** (Colab, CPU, about 15 minutes): U0 0.849, U1 0.940, U2 0.940; U2 chosen; line 0.8929 on P(not usable).
- **Test sample:** 200 fresh crops (one per photo, earlier labelled photos excluded). Note: the draw favours photos with many crops slightly.
- **Labelling changed:** the lead found a third pass of 200 (after 200 + 120) too tiring, and asked to see both gatekeepers' decisions first. So the test is **not blind**: her calls on the 52 disagreements (all given explicitly) plus a mask check of 50 hard-coral crops (blank = agrees with the subagents), the subagents' labels elsewhere.
- **Result:** pipeline-only answers 0 of 29 usable; classifier-only 7 of 23; usable among answers 62.8% vs 55.8% (+7.0, 90% +2.6 to +11.4). Masks: about a third of coral masks partial; partial masks lower the usable share a little, but most junk has a good mask, and CoralSCOP's scores barely separate partial masks on coral (AUC 0.62-0.64), so no re-segmentation.
- **Assaf's set** (rule fixed before: at least 33 exact): 35 exact, 1 set aside (a correct Montipora), 15 wrong; old steps 34, 2, 15. Neither gatekeeper sets aside any wrong genus answer.
- **Adopted by the lead:** `coralid.gatekeeper` (`route_gatekeeper`, `route_gatekeeper_if_scored`, `full_usable_table`, tests); notebook 02 variant; `noncoral` and `focus.route_blurred` kept for comparison. Docs updated (README, ONBOARDING, CLAUDE.md, output_decisions, attempts_log, algorithm_ideas, blur_filter, handoff). PR to main opened at the lead's request.

## Lessons

- The lead is not a coral expert and tires after about 300 labels. Plan labelling to target the crops that decide the question (here: the disagreements), and say up front what will make a test non-blind.
- She can get lost in the layers. Explain the pipeline as: CoralSCOP cuts, the gatekeeper decides what to answer, BioCLIP names. Keep "cheap inputs", "U0/U2" and similar jargon out of explanations to her.
- Colab outputs can be read as text from the cell's `.output` element. Wrap an exec'd script so it also appends its stdout to a log file on Drive.

## Next

Classification of clear corals (handoff, "Next").
