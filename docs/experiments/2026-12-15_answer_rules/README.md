# 2026-12-15: answer rules for Pavona and Millepora (design FIXED before the run)

**Why:** on CoralscapesV2 (`../2026-12-15_bioclip_on_coralscapes/`) BioCLIP's Pavona and Millepora answers are mostly wrong even when confident (8% and 6% right at confidence >= 0.85), and our run gives Pavona 16x and Porites 2x their survey share. The lead asked for confidence-based rules (2026-12-15). The output stays a genus.

**Rules (all fixed now; `coralid.answer_rules`)**, applied to the answer after the Favia merge and the gatekeeper (set-aside answers are untouched):

| id | rule |
|---|---|
| R0 | none (the current output) |
| R1, R2, R3 | Pavona or Millepora answers stand only at probability >= 0.90 / 0.95 / 0.99; otherwise BioCLIP's best genus other than Pavona and Millepora |
| R4, R5, R6 | the same for Pavona only, at 0.90 / 0.95 / 0.99 |
| R7 | survey-prior correction: each genus's probability times (its survey share / its mean BioCLIP probability on our answered crops), renormalised; the answer is the new top genus |

Survey shares: `ground_truth_genus_counts.csv`, the 20 genera, Favia counted as Dipsastraea. Mean BioCLIP probabilities: over our crops that the gatekeeper answers. The same weights are used on CoralscapesV2.

## Choice (on CoralscapesV2, raw colours, all 10,543 regions; fixed now)

A rule is **eligible** if, compared with R0: (a) the regions of the CoralscapesV2 pavona class still given Pavona are at least 90% of R0's, and the same for millepora / Millepora; and (b) the mean over the 9 checkable classes of the share given a right genus does not fall.
Among eligible rules, the **chosen** one removes the most wrong Pavona and Millepora answers (answers of Pavona on regions not of the pavona class, plus answers of Millepora on regions not of the millepora class). Ties: fewer answers changed. If no rule besides R0 is eligible, no rule is chosen.

Reported for every rule: the 9 right shares, the mean, right Pavona / Millepora kept, wrong Pavona / Millepora answers, answers changed.

## Checks on our crops (after the choice)

1. **Survey mix:** total variation distance between our answered genus mix and the survey (`label_free.survey_distance`), every rule. The chosen threshold rule must not increase it. For R7 it is reported only: R7 uses the survey, so the survey cannot judge it.
2. **Assaf's set, once, chosen rule only** (51 in-set landscape rows; now 35 exact / 1 set aside / 15 wrong): wrong must not rise above R0's count in the same run (15 expected). Guard, not proof: those rows were opened on 2026-12-14.

**Adopted** only if a rule is chosen and passes both checks; adoption would add it to `genera.yaml` and `postprocess`, as a separate change.

## Limits

- On CoralscapesV2 a changed answer on a massive, encrusting or soft-coral region cannot be judged right or wrong beyond "no longer Pavona / Millepora".
- Thresholds found on CoralscapesV2 may not carry over to our photos (colour shifts changed 46% of answers there).
- R7's weights come from our crops and the survey; on CoralscapesV2 the class mix is different (Porites 27% there, 3.9% in the survey).

## Run

`run_rules.py`, Colab CPU, after the bootstrap and config cells of notebook 02. Output: `<reports>/answer_rules_<date>/`.

## Results (run 2026-12-15, Colab, under a minute)

Drive `<reports>/answer_rules_2026-12-15/rules_on_coralscapes_and_survey.csv`; log `<reports>/colab_log_answer_rules_2026-12-15.txt`.

| rule | real Pavona kept (of 47) | real Millepora kept (of 94) | wrong Pavona + Millepora answers | mean right, 9 classes | ours: Pavona / Millepora share | ours: survey distance |
|---|---|---|---|---|---|---|
| R0 none | 47 | 94 | 3,584 | 0.338 | 7.1% / 5.8% | 0.235 |
| R1 P+M >= 0.90 | 23 | 58 | 1,001 | 0.305 | 0.4% / 2.9% | 0.237 |
| R2 P+M >= 0.95 | 17 | 46 | 782 | 0.295 | 0.3% / 2.5% | 0.240 |
| R3 P+M >= 0.99 | 5 | 36 | 554 | 0.274 | 0.2% / 1.7% | 0.248 |
| R4 P >= 0.90 | 23 | 97 | 2,043 | 0.309 | 0.4% / 6.0% | 0.216 |
| R5 P >= 0.95 | 17 | 97 | 1,945 | 0.301 | 0.3% / 6.0% | 0.217 |
| R6 P >= 0.99 | 5 | 97 | 1,931 | 0.284 | 0.2% / 6.0% | 0.218 |
| R7 survey prior | 25 | 95 | 2,217 | 0.304 | 0.6% / 5.8% | 0.165 (circular) |

**No rule is eligible, so none is chosen and nothing is adopted**: every rule keeps fewer than 90% of the real Pavona (at best 25 of 47), which also lowers the 9-class mean (Pavona is one of the nine). Assaf's set was not scored (no chosen rule).

**Reading (Claude):** real and false Pavona answers overlap in confidence, so no threshold separates them: removing most false Pavona costs about half the real ones. The Pavona-only rules remove about 1,540 wrong Pavona answers on CoralscapesV2, leave Millepora alone, nudge Porites, Stylophora and Lobophylliidae up, bring our Pavona share from 7.1% to 0.4% (the survey's share is 0.4%) and lower the survey distance (0.235 to 0.216). Millepora rules hurt real Millepora badly (94 to 58 at 0.90) and worsen the survey distance. Whether trading half the real Pavona for removing most false ones is acceptable is the lead's decision; taking it now would be a choice made after seeing the results and must be recorded as such.

### Follow-up (post hoc, asked by the lead): do removed false Pavona answers become right?

Colab cell on the kernel of the run above (results not saved to a file; printed numbers copied here). Of the 1,583 false Pavona answers that R4 (Pavona >= 0.90) replaces on CoralscapesV2:

| true class of the region | count | new answer right |
|---|---|---|
| one of the 9 named genus classes | 553 | 24 (4%) |
| soft coral (Xeniidae etc.; should be "not coral") | 263 | 0 (wrong either way) |
| hard coral, genus not named | 767 | cannot be judged |

Most replacements become **Echinopora** (e.g. 234 of the massive-coral regions, 207 of the Xeniidae, 108 of the Porites). The rule mainly moves the error from Pavona to Echinopora. It does not make the answers right. R5, R6, R1 and R7 behave the same way (19 to 24 become right).

## Adopted (2026-12-15, the lead's decision after seeing the results)

No rule passed the fixed criterion. After the follow-up (swapped answers were mostly wrong,
mostly Echinopora) and `2026-12-15_why_pavona/` (Pavona is BioCLIP's fallback answer), the lead chose
cleaning over keeping the rare real Pavona: **a Pavona answer below P(Pavona) 0.95 is set aside as
"unidentifiable"**, not swapped. This choice was made after seeing the CoralscapesV2 numbers; it is
not a pre-registered result. On CoralscapesV2 (Pavona >= 0.95): recall 17 of 78 real Pavona (22%,
was 60%), precision 17 of 36 Pavona answers (47%, was 3%); small counts (precision roughly 32-63%).

One-time check (`assaf_guard.py`, Colab, same run with and without the rule): Assaf's set exact 35,
set aside 1, wrong 15 of 51 in both; no expert row changed. **Guard passed.** Our run: genus answers
11,401 -> 10,626 (775 set aside), Pavona 7.14% -> 0.37% of answers (survey 0.4%), survey distance
0.235 -> 0.210. Code: `coralid.postprocess.set_aside_unsure`, `configs/genera.yaml` `min_confidence`.
