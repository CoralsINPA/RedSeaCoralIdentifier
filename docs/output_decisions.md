# What the pipeline answers, and why (decided 2026-12-14)

The decisions on what a crop's answer is, after the 20-genus zero-shot baseline, with the evidence behind each. The lead decided all of them on 2026-12-14 after the blind check. Every number links to the experiment that produced it; the full list of attempts is `attempts_log.md`.

## The answer, step by step

| Step | What it does | Status | Code | Evidence |
|---|---|---|---|---|
| 1. Merge | Favia's probability is added to Dipsastraea's | adopted 2026-12-07 | `coralid.postprocess.merge_genera`, `configs/genera.yaml` `merges` | `handoff_2026-12-11.md` |
| 2. Groups | look-alikes answered as a group when the lead inside the group is under 0.10 | adopted 2026-12-07 | `add_group_answer`, `groups`, `group_cutoff` | `handoff_2026-12-11.md` |
| 3. Non-coral call | DinoVdeau margin > 0.58 answers `not_coral` | **adopted provisionally 2026-12-14**; the mix without it is always reported beside | `coralid.noncoral`; margins from [`experiments/2026-12-12_noncoral/score_margins.py`](experiments/2026-12-12_noncoral/score_margins.py) | below |
| 4. Blur routing | `lap_norm_224` below 0.055 answers "unidentifiable" (overrides `not_coral`) | **kept** 2026-12-14 | `coralid.focus` | `blur_filter.md`, below |
| 5. Low-reliability flag | answers Pavona, Montipora, Echinopora, Leptastrea carry `low_reliability = True`; the answer itself is kept | **adopted 2026-12-14** | `coralid.postprocess.mark_low_reliability` (applied by `finalize`), `low_reliability_share`; `genera.yaml` `low_reliability` | below |

Notebook 02's expert and mix cell reports every variant (with and without steps 3 and 4) and the share of answers on low-reliability genera.

## Evidence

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

- The blur line 0.083 from the audit rule (unstable; costs 4 correct expert answers): `blur_filter.md`.
- The distractor gate (catches giant clams, not substrate): `coralid.gate`, `attempts_log.md`.
- The blur classifier's candidates M1-M3: see above.
