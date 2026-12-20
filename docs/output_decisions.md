# What the pipeline answers, and why (updated 2026-12-14)

> **2026-12-20:** all of this is applied by one command, `python -m coralid final` (notebook 06); the agreed pipeline end to end is [`final_pipeline.md`](final_pipeline.md), and the full record of what was tried is [`project_record.md`](project_record.md).

The decisions on what a crop's answer is, after the 20-genus zero-shot baseline, with the evidence behind each. The lead decided all of them on 2026-12-14: steps 1, 2 and 4 after the blind check, step 3 (the gatekeeper) after the usable-crop test, in place of the non-coral call and blur routing adopted earlier that day. Every number links to the experiment that produced it; the full list of attempts is `attempts_log.md`.

## The answer, step by step

| Step | What it does | Status | Code | Evidence |
|---|---|---|---|---|
| 1. Merge | Favia's probability is added to Dipsastraea's | adopted 2026-12-07 | `coralid.postprocess.merge_genera`, `configs/genera.yaml` `merges` | `handoff_2026-12-11.md` |
| 2. Close calls flagged | when the top genus is in a look-alike group and leads the group's next member by under 0.10, the answer **stays the genus** and `uncertain = True`, `uncertain_group` = the group (until 2026-12-14 the group name was the answer) | **changed 2026-12-14** (lead: the output must be a genus) | `add_group_answer(mode="flag")`, `genera.yaml` `groups`, `group_cutoff`, `group_mode: flag` | `handoff_2026-12-11.md`; `experiments/2026-12-14_classification_plan/` |
| 3. Gatekeeper | one classifier decides which crops get a genus answer; the rest answer `not_coral` (not living hard coral: dead or soft coral, clam, rock) or "unidentifiable" (too blurred); it answers 70.9% of the run | **adopted 2026-12-14** | `coralid.gatekeeper`; scores from [`experiments/2026-12-14_usable_classifier/train_usable.py`](experiments/2026-12-14_usable_classifier/train_usable.py) into `<reports>/usable_classifier_2026-12-14/usable_scores.parquet` | below |
| 4. Low-reliability flag | answers Pavona, Montipora, Echinopora, Leptastrea carry `low_reliability = True`; the answer itself is kept | **adopted 2026-12-14** | `coralid.postprocess.mark_low_reliability` (applied by `finalize`), `low_reliability_share`; `genera.yaml` `low_reliability` | below |
| 5. Unsure Pavona set aside | a Pavona answer with P(Pavona) < 0.95 becomes "unidentifiable" (the genus is not swapped for the runner-up, which was mostly wrong); on our run 775 crops, Pavona 7.1% -> 0.37% of answers (survey 0.4%) | **adopted 2026-12-15** (lead, after seeing the results: cleaning over keeping rare real Pavona) | `coralid.postprocess.set_aside_unsure` (applied by `finalize`), `genera.yaml` `min_confidence` | [`experiments/2026-12-15_answer_rules/`](experiments/2026-12-15_answer_rules/), [`experiments/2026-12-15_why_pavona/`](experiments/2026-12-15_why_pavona/) |

Notebook 02's expert and mix cell reports every variant: the baseline, merged + groups (close calls now flagged, not answered as a group), the two superseded steps (non-coral call, blur routing) and the gatekeeper, with the share of answers on low-reliability genera.

**Superseded 2026-12-14, kept in the package for comparison:** the non-coral call (`coralid.noncoral`, DinoVdeau margin > 0.58) and blur routing (`coralid.focus.route_blurred`, `lap_norm_224` < 0.055). Their evidence is kept below.

## Evidence

**The gatekeeper** ([`experiments/2026-12-14_usable_classifier/`](experiments/2026-12-14_usable_classifier/README.md); design, rules and code committed before training and before the test was drawn):
- What it is: a multinomial logistic regression (usable living hard coral / not usable / blurred) on DINOv2-L embeddings plus DinoVdeau's 31 head scores, `lap_norm_224`, CoralSCOP's mask scores, mask area and BioCLIP's confidence and margin; trained on the 320 labelled crops of the blind check and the coral audit; out-of-fold AUC 0.94 (usable vs not). Its line answers 70.9% of the run, the share the two earlier steps answered, so the two are compared at equal coverage.
- Test: 200 fresh crops. The lead chose to look at both gatekeepers' decisions before labelling (a third blind pass of 200 was too tiring), so the result is **descriptive, not blind**: her calls on the 52 crops where the two disagree, the Claude subagents' labels on the rest. Of the 29 crops only the earlier steps answered, 0 were usable coral (24 not living hard coral, 4 too blurred); of the 23 only the classifier answered, 7 were. Usable among answers **62.8% vs 55.8%, +7.0 points** (90% +2.6 to +11.4; +4.7 to +8.0 whatever the shared answers hold; +5.7 on the subagents' labels alone).
- Assaf's expert set (rule fixed before scoring: at least 33 exact): **35 exact, 1 set aside (a correct Montipora), 15 wrong**, against 34, 2, 15 for the earlier steps. Neither sets aside any of the 15 wrong genus answers: those are clear, living corals misnamed, a classification problem.
- Masks: about a third of hard-coral masks cover the colony only partly (the lead confirmed 33 of the subagents' 37 flags). A partial mask lowers the usable share of answers somewhat (52-62% vs 65-68%), but most non-usable answers have well-fitting masks, and CoralSCOP's own scores barely separate partial from good masks on coral (AUC 0.62-0.64). Re-segmentation is not indicated.


**The output, measured blind** ([`experiments/2026-12-13_blind_check/`](experiments/2026-12-13_blind_check/README.md); 200 fresh random crops, design fixed before drawing, the lead labelled blind, Claude subagents as second labeller): **54.7% (90% 48.0-61.3%)** of genus answers fall on usable living hard coral. The rest: dead coral 26.7%, can't tell 12.0%, other 1.3%; 15.3% too blurred. Agreement with the subagents: kappa 0.40 on what it is, 0.42 on sharpness.

**Non-coral call** ([`experiments/2026-12-12_noncoral/`](experiments/2026-12-12_noncoral/README.md), [`experiments/2026-12-11_coral_audit/`](experiments/2026-12-11_coral_audit/README.md)):
- Gain: +5.0 points of usable answers (49.7% without it, blind check), as the audit projected (+5.6); genus-mix gap to the survey 59.8 to 56.2 points; Pavona 12.9% to 11.2% of answers.
- Cost: 20.1% of the run answers `not_coral`, and on the blind check 36% of these are living hard coral, **13% of all living hard coral in the run** (the audit rule aimed at at most 5%). The 18 such crops in the sample are spread over 9 predicted genera, so it thins the counts more than it skews the shares. On the expert set: 1 of 54 hard corals (IMG_7067#23, which blur sets aside anyway).
- Why provisional: worth it for a genus mix, not for absolute colony counts; whether the survey counts dead colonies is an open question for the expert.

**Blur** ([`experiments/2026-12-13_blur_classifier/`](experiments/2026-12-13_blur_classifier/README.md)):
- 0.055 on fresh blind labels: flags 10.7% of the run, catches 27% of too-blurred or can't-tell crops while flagging 5.3% of the rest, and raises usable answers from 54.7% to 56.6%. It was chosen on the expert set (a broken rule, `blur_filter.md`); the blind check is its first honest test, and it passed.
- The blur classifier (logistic regression on stored embeddings, rules fixed before training) did not clear its bar. DINOv2-L embeddings did best on both samples (AUC 0.784 vs 0.688 on the audit, 0.819 vs 0.773 on the blind check) but neither gain is clear of zero. **Not adopted**; blur is a 2-3 point lever.

**Low-reliability genera** (blind check, by predicted genus, added after the results; small counts): usable living hard coral in 2 of 13 Pavona, 1 of 8 Montipora, 2 of 11 Echinopora and 2 of 8 Leptastrea answers, mostly dead coral (Pavona 8 of 13, Montipora 6 of 8). For comparison: Stylophora 10 of 11, Platygyra 7 of 8, Hydnophora 5 of 5. The over-prediction of Pavona and Montipora is mostly dead coral named as a genus, not blur.

## Not adopted

- Re-segmenting with stricter CoralSCOP settings (see the gatekeeper's mask evidence above).

- The blur line 0.083 from the audit rule (unstable; costs 4 correct expert answers): `blur_filter.md`.
- The distractor gate (catches giant clams, not substrate): `coralid.gate`, `attempts_log.md`.
- The blur classifier's candidates M1-M3: see above.
