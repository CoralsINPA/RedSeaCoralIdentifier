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

## Results

(after the run)
