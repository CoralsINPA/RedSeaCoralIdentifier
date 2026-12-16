# A CoralscapesV2 classifier as a hint for BioCLIP (design, 2026-12-15)

**Status: design fixed and committed before any training** (DinoVdeau candidate added the same day,
still before any training). It replaces the design of option 1 in
[`2026-12-14_classification_plan/README.md`](../2026-12-14_classification_plan/README.md) and settles
its two open problems (too few validation / test regions for some classes; the colour cast). Changes
from that design are listed at the end. Decided with the lead on 2026-12-15.

## The idea in plain words

BioCLIP turns every crop into 512 numbers that describe the picture; today the genus comes from
comparing those numbers with text descriptions of the 20 genera. CoralscapesV2 has 10,543 coral
patches ("regions") painted and named by its annotators on 41 Red Sea dive sites. A small classifier
(one logistic-regression layer; BioCLIP itself is not changed) learns from those regions which
patterns in the 512 numbers mean Porites, Pocillopora, soft coral, and so on. On our crops it is used
only as a hint: when it is sure, BioCLIP's genus must agree with it.

Three ways of building the hint are compared, all fixed now:
- **Candidate A:** BioCLIP's 512 numbers + logistic regression.
- **Candidate B (the lead's idea):** DinoVdeau's numbers (a DINOv2-large model trained on underwater
  reef images), shrunk by PCA, + nearest neighbours: a crop gets the labels of the CoralscapesV2
  regions that look most like it.
- **Candidate C (both, added 2026-12-15 by the lead):** the average of A's and B's confidences for
  each label.

The validation sites choose between them; only the chosen one is scored on the test sites and goes
on to the checks on our photos. Either way, the genus itself still comes from BioCLIP.

## Data

- **Regions:** the 10,543 CoralscapesV2 living-coral regions stored on Drive
  (`external_data/coralscapes_v2/regions_<split>.parquet`, made 2026-12-15): one per connected patch
  of a living class, at least our area floor. Splits are CoralscapesV2's own, by dive site:
  train 8,570, validation 571, test 1,402. No new download.
- **Colour:** CoralscapesV2 regions are used **colour-matched** (shifted toward our photos'
  colours: `coralscapes.match_colour`, the same shift as on 2026-12-15); our crops keep their own
  colours.
- **Candidate A features:** BioCLIP (finetuned-bioclip, masked crop, as ours):
  `<reports>/bioclip_on_coralscapes_2026-12-15/bioclip_features_matched.npz` (already computed, from
  the full frames). Ours: `<run>/features/finetuned-bioclip__masked.npz`.
- **Candidate B features:** DinoVdeau-large (`coralid.explore.dino`, `dinovdeau-l`, masked square
  crop, 518 px, the same model, crop and code as ours). Ours exist:
  `<run>/features/dinovdeau-l__masked_square.npz` (2026-10-14). The CoralscapesV2 regions need
  **one T4 run** (about 15-20 minutes), cut from the stored windows (long side up to 640 px, so the
  crop is about the model's input size; A's features came from the full frames). Saved to
  `<reports>/coralscapes_classifier_<date>/dinovdeau_features_matched.npz`.

## Classifier labels

Every used living class is a label, so the classifier has somewhere to put everything; a few are
pooled:

| Label | CoralscapesV2 classes | Allowed genera | Changes answers? | Test regions |
|---|---|---|---|---|
| porites | porites alive | Porites | yes | 415 |
| pocillopora | pocillopora alive | Pocillopora | yes | 142 |
| acropora | acropora alive, table acropora alive | Acropora | **no** (dropped 2026-12-15, see the amendment below) | 81 |
| lobophylliidae | lobophylliidae alive | Acanthastrea, Lobophyllia | yes | 146 |
| millepora | millepora | Millepora | yes | 58 |
| galaxea | galaxea alive | Galaxea | yes | 41 |
| soft coral | soft coral (malacalcyonacea), xeniidae, nephtheidae, leather coral | none: `not_coral` | yes | see the run |
| pavona | pavona alive | Pavona | **no** (0 test regions) | 0 |
| seriatopora | seriatopora alive | Seriatopora | **no** (0 test regions) | 0 |
| stylophora | stylophora alive | Stylophora | **no** (7 test regions) | 7 |
| every other living class (massive, brain, meandering, branching, thin plate / encrusting, hard coral, other coral, goniopora, turbinaria, fungiidae, ...) | each its own label | no constraint | no | |

**A label changes answers only if it has at least 20 test regions**, so that its effect can be
measured. (Any floor between 8 and 41 picks the same labels.) The table is not changed after training.

## Models and choice (R1)

All fitted on the **train** sites only. Scored on the **validation** sites by **macro-F1 over the
labels that change answers and have at least 20 validation regions** (porites, pocillopora,
acropora, lobophylliidae, millepora, soft coral; galaxea has 1 validation region and is left out of
the choice).

- **A:** multinomial logistic regression, standardised inputs, L2, class-balanced weights; C from
  {0.01, 0.1, 1, 10}. `p` = the predicted probability of the top label.
- **B:** features L2-normalised; PCA fitted on the train regions, kept dimensions d from
  {32, 64, 128}; nearest neighbours by cosine similarity among the train regions, k from
  {5, 15, 31}; each neighbour's vote weighted by 1 / (its label's train count), so that Porites
  (2,330 train regions) does not drown the rest. `p` = the top label's share of the weighted votes.
  (PCA, not UMAP: UMAP is for pictures; its map changes between runs and is not meant for
  classifying new points.)
- **C:** for every label, the plain average of A's probability and B's weighted vote share, each
  with its own best validation setting; `p` = the top label's average. No weight between A and B is
  tuned (the validation set is small: 571 regions).
- **Choice:** the candidate (A, B or C) with the highest validation macro-F1. If another is within
  0.01 of the best, the simpler one is taken, in the order A, B, C. Only the chosen candidate, with
  its chosen setting, is ever scored on the test sites.

## The rule on a crop (fixed)

Applied to crops the gatekeeper answers, after the Favia merge and the close-call flag, before the
Pavona cut-off. Let `c` be the classifier's top label and `p` its probability.
1. `p >= 0.5` and `c` allows genera: the answer is BioCLIP's highest-probability genus **within that
   set** (may equal BioCLIP's own answer).
2. `p >= 0.5` and `c` is soft coral: the answer is `not_coral`.
3. Otherwise: BioCLIP's answer, unchanged (then the Pavona cut-off of 2026-12-15 applies as usual).

Outputs keep `coralscapes_class`, `coralscapes_p`, `answer_source` (`bioclip` / `coralscapes`); the
close-call and low-reliability flags are recomputed on the final answer.

## Step 1: test-site gate (scored once, on the test sites)

Reported once, for the chosen candidate: per-label recall and precision on the test sites; and, on
all test regions, the right-genus share of BioCLIP alone vs BioCLIP + rule (both with the
colour-matched regions), per
CoralscapesV2 class, with the regions the rule turned right and turned wrong.

**Go on to step 2 only if both hold:**
- (a) the mean right-genus share over the six genus labels that change answers (porites, pocillopora,
  acropora, lobophylliidae, millepora, galaxea) rises by **at least 10 percentage points** over
  BioCLIP alone; and
- (b) of the test regions the rule sends to `not_coral`, **at least 80%** are CoralscapesV2 soft coral.

If not, the round stops, is recorded as failed, and nothing changes.

## Step 2 (R2): does it work on our photos? Blind pair choices by the lead

Drawn after step 1 passes, before anyone looks at the crops:
- up to 100 crops **whose answer the rule changes**, at most 25 per new answer (each of the six genera
  and `not_coral`), one per photo, seed 20261215, from photos nobody has labelled before (the 200 +
  200 + 120 crops of earlier checks and Assaf's photos are excluded);
- each shown as a pair: the crop, and the two candidate answers (BioCLIP's and the rule's) in random
  order, each illustrated by 6 reference crops: CoralscapesV2 **train**-site regions for its labels,
  and our own crops BioCLIP names with confidence >= 0.95 for genera CoralscapesV2 does not name.
  Choices: A, B, neither, can't tell. She does not know which model proposed which;
- 20 calibration pairs mixed in: CoralscapesV2 **test**-site regions of the labels that change
  answers, whose true label is one of the two candidates.

**Adopted only if:** she is right on at least 16 of the 20 calibration pairs (else inconclusive,
nothing changes), **and**, among the changed crops she can decide, the rule's answer is chosen more
often than BioCLIP's, with the bootstrap 90% interval of the rule's share above one half. Reported
per new answer; an answer whose own share is below one half is removed from the rule (its label
becomes "no constraint") before step 3.

Load: at most 120 choices (about 30 minutes), on a review page.

## Step 3 (R3): guard on Assaf's set (once)

The 51 in-set landscape rows, with the final rule. Wrong answers must not rise above 15 (now 35 exact,
1 set aside, 15 wrong, with the Pavona cut-off).

## What would make the checks not blind (avoided by design)

Choosing a candidate or its setting (C, d, k), the labels, the 0.5 or the gates after seeing
test-site results; scoring both candidates on the test sites; showing which model
proposed which answer; using a crop from a photo she labelled before; choosing the pair crops after
looking at them; scoring Assaf's set more than once.

## Also reported (not criteria)

Our genus mix against the survey (survey distance) before and after the rule; how many crops the rule
changes, by new answer.

## Not in this round

- Pavona, Seriatopora, Stylophora (too few test regions) and the massive genera (Dipsastraea, Favites,
  Goniastrea, Platygyra, ...: CoralscapesV2 does not name them).

## Steps and cost

Run from `notebooks/explore/coralscapes_hint.ipynb` (one cell per step).

0. **T4, about 15-20 minutes (the lead is asked first; `v2_dinovdeau.py`):** DinoVdeau features of the 10,543
   colour-matched CoralscapesV2 regions. On 2026-12-15 Colab refused a GPU (usage limit), so this
   waits. Until then only A's validation scores may be computed; **nothing is scored on the test
   sites before B's and C's validation scores exist**.
1. CPU, minutes: fit A and B, form C, R1 on validation, choose (`choose.py`), test-site gate for the chosen one. Code
   `train.py` in this folder; the rule and the neighbour vote in `src/coralid/` with tests.
2. If the gate passes: apply the rule to our crops, draw the R2 sample, build the review page.
3. The lead's pair choices.
4. R2, then R3 once. Adoption into the pipeline is a separate change.

## Changes from the 2026-12-14 design

1. Labels that change answers: only those with at least 20 test regions (Pavona, Seriatopora,
   Stylophora no longer change answers). Replaces the open "pool validation and test" question.
2. Colour: trained on the colour-matched regions. Settles the colour-cast question.
3. Inputs: two candidates, A (BioCLIP + logistic regression) and B (DinoVdeau + PCA + nearest
   neighbours, the lead's idea), and C (their average), chosen on validation; DINOv2-L dropped. C grid extended with 0.01.
4. Order with the Pavona cut-off of 2026-12-15: the rule first, the cut-off after.
5. Calibration pairs only from the labels that change answers; reference crops from the train sites.
6. A test-site gate (step 1) before any labelling, so the lead labels only if the rule works on
   CoralscapesV2's own held-out sites.

## Results so far

### Candidate A, validation sites only (2026-12-15, Colab CPU, about 4 minutes)

`a_validation.py`; Drive `<reports>/coralscapes_classifier_2026-12-15/` (`A_validation_by_C.csv`,
`A_validation_per_label.csv`, `A_choice.json`); log `<reports>/colab_log_coralscapes_classifier_2026-12-15.txt`.
The test sites were not read. Train 8,570 regions, validation 571.

Validation macro-F1 by C: 0.01 0.611, **0.1 0.682**, 1 0.669, 10 0.648. Best C = 0.1.

| label | validation regions | precision | recall | sure (p >= 0.5) | precision when sure |
|---|---|---|---|---|---|
| porites | 126 | 0.73 | 0.76 | 104 | 0.79 |
| pocillopora | 47 | 0.63 | 0.79 | 48 | 0.71 |
| acropora | 102 | 0.77 | 0.47 | 39 | 0.90 |
| lobophylliidae | 29 | 0.73 | 0.76 | 25 | 0.80 |
| millepora | 20 | 0.83 | 0.50 | 8 | 1.00 |
| soft coral | 107 | 0.80 | 0.61 | 52 | 0.81 |

Not yet comparable with BioCLIP alone (that comparison, on the right genus, is the test-site gate,
after B and C). Validation is 3 dive sites; small counts for millepora and lobophylliidae.

### Candidate A on our crops, numbers only (2026-12-15, Colab CPU)

`a_on_ours.py` (refitted on the train sites, C = 0.1; no pictures, no test sites, not Assaf's set);
Drive `A_on_ours_answers.parquet`, `A_on_ours_mix.csv` in the same folder.

- Gatekeeper-answered crops 11,401. Sure hints (p >= 0.5) on labels that change answers: acropora
  843, pocillopora 742, porites 521, soft coral 316, millepora 263, lobophylliidae 122, galaxea 19.
- **Answers changed vs today's pipeline: 1,455 (13.7% of genus answers):** Pocillopora 553, Acropora
  330, not_coral 316, Porites 100, Lobophyllia 52, Millepora 47, Acanthastrea 39, Galaxea 18.
- Most common changes: Acropora -> Pocillopora 280, Platygyra -> Acropora 107, Goniastrea -> Acropora
  89, Echinopora -> Pocillopora 58, Stylophora -> Pocillopora 54, Hydnophora -> not_coral 50.
- Genus mix (share of genus answers; survey / today / with A): Pocillopora 2.1 / 2.9 / **8.0**;
  Acropora 13.5 / 17.5 / 18.2; Porites 3.9 / 9.0 / 9.7; Platygyra 18.1 / 8.8 / 7.5; Stylophora
  12.3 / 9.7 / 9.0; Echinopora 5.1 / 7.2 / 5.7.
- **Survey distance: today 0.210, with A 0.256 (further from the survey).**

Reading (Claude): a warning sign, not a verdict (our crops are not a random sample of the survey).
Pocillopora at almost 4x its survey share, and massive / brain genera (Platygyra, Goniastrea) turned
into Acropora, are hard to believe. Likely causes: CoralscapesV2 holds 5x more Pocillopora than the
survey, and its Stylophora class is small (139 train regions), so our Stylophora and branching
Acropora may be pulled to Pocillopora. Nothing is changed in the design because of this; the blind
pair choices judge each new answer separately and would drop one that is mostly wrong.

### Look by eye at 24 changed crops (2026-12-15)

`a_sheet.py`; Drive `A_look_massive_to_acropora.jpg`, `A_look_acropora_to_pocillopora.jpg`; the 24
photos are listed in `exclude_from_R2.csv` and are never used in the blind pair choices.

- **12 Platygyra / Goniastrea -> Acropora:** all 12 are rounded massive or brain corals with meandering
  valleys (Claude's reading), not branching Acropora. **These changes look wrong.** Hint confidence
  0.55-0.99.
- **12 Acropora -> Pocillopora:** knobby, bumpy branching colonies; Claude cannot tell Acropora,
  Pocillopora and Stylophora apart on these. Undecided.

Reading (Claude): A's "acropora" hint fires on our massive and brain corals, so its transfer from
CoralscapesV2 to our photos is shaky at least for that label. The design is not changed by this look;
the blind pair choices judge each new answer separately and would drop Acropora if it is mostly wrong.

### Did we apply A wrongly? Sanity check (2026-12-15, `a_sanity.py`, numbers only)

1. **No bookkeeping bug:** CoralscapesV2's validation regions put through the same code path as our
   crops give exactly the validation recall above (porites 0.76, pocillopora 0.79, acropora 0.47, ...).
2. **Our features are on the same footing:** norms 1.000 both; median similarity to the nearest
   CoralscapesV2 train region 0.976 for our crops vs 0.969 for CoralscapesV2's own validation regions
   (no large gap in BioCLIP's space overall).
3. **A's label for our crops that BioCLIP names with confidence >= 0.95:** Porites (508) -> porites
   81%; Pocillopora (148) -> pocillopora 91%; Stylophora (83) -> stylophora 72%; Millepora (286) ->
   millepora 57%; Acropora (1,015) -> acropora 62%, pocillopora 28%; Platygyra (299) -> brain coral
   69%, **acropora 27%**; **Goniastrea (80) -> acropora 84%**; Dipsastraea (83) -> other coral 51%,
   massive 41%.

Reading (Claude): the head is applied correctly and agrees with BioCLIP's confident answers for most
corals. The failure is specific: CoralscapesV2's "acropora" label absorbs our Goniastrea and part of
our Platygyra (honeycomb / meandering surfaces), and a quarter of confident Acropora go to Pocillopora.


## Amendment 2026-12-15 (the lead, after seeing candidate A on our crops): Acropora hint dropped

Decided **after** looking at results, and recorded as such. Evidence: of A's 330 new Acropora answers
on our crops, 233 came from massive or brain genera (Platygyra 107, Goniastrea 89, Echinopora 37);
12 of 12 sampled Platygyra / Goniastrea -> Acropora crops are massive or brain corals by eye; A labels
84% of our confident Goniastrea and 27% of our confident Platygyra "acropora". No code bug (sanity check).

What changes, for every candidate (A, B, C):
- The "acropora" label is still learned but **never changes an answer** (`coralscapes_hint.CHANGING`).
- The validation choice (macro-F1 over porites, pocillopora, acropora, lobophylliidae, millepora,
  soft coral) is **unchanged**: it was fixed before training and A's C was chosen with it.
- Test-site gate (a): the mean right-genus share over the **five** genus labels that still change
  answers (porites, pocillopora, lobophylliidae, millepora, galaxea) must rise by at least 10 points.
- Blind pair choices: new answers are Porites, Pocillopora, Acanthastrea / Lobophyllia, Millepora,
  Galaxea and `not_coral`; calibration pairs only from those labels.

### A vs BioCLIP alone, like for like (2026-12-15, `a_compare.py`; validation sites only)

Share of CoralscapesV2 **validation** regions given a right genus (colour-matched), BioCLIP alone vs
BioCLIP + A's hint (Acropora hint dropped): Porites 0.20 -> 0.69 (126 regions), Pocillopora 0.00 ->
0.72 (47), Lobophylliidae 0.41 -> 0.72 (29), Millepora 0.85 -> 0.85 (20), Galaxea 0 -> 1 (1 region).
Mean over the five 0.29 -> 0.80. 106 regions turned right, **0 turned wrong**. Sent to `not_coral`:
52, of which 42 (81%) are CoralscapesV2 soft coral. A changes 198 of 571 validation answers.
(Validation sites also chose A's C, so this is optimistic; the test-site gate is the real check.)

Our crops without the Acropora hint: 1,125 answers changed (Pocillopora 553, not_coral 316, Porites
100, Lobophyllia 52, Millepora 47, Acanthastrea 39, Galaxea 18). Pocillopora 2.9% -> 8.1% of genus
answers (survey 2.1%); Acropora 17.5% -> 15.0% (survey 13.5%); survey distance 0.210 -> 0.231
(0.256 with the Acropora hint).

### Step 0 and step 1 (2026-12-16, `notebooks/explore/coralscapes_hint.ipynb`, T4)

**Step 0, DinoVdeau features:** parity check: three of our crops through the new code path give
cosine 1.0000 with the features stored on 2026-10-14 (same model, crop and preprocessing). 10,543
CoralscapesV2 regions encoded (1024 numbers each) in 1,013 s; `dinovdeau_features_matched.npz`.

**Step 1, choice on the validation sites (test sites not read):**

| candidate | best setting | validation macro-F1 |
|---|---|---|
| A: BioCLIP + logistic regression | C = 0.1 | 0.682 |
| B: DinoVdeau + PCA + nearest neighbours | d = 64, k = 5 | 0.647 |
| **C: mean of A and B** | | **0.737** |

B by setting (d / k: F1): 32/5 0.616, 32/15 0.582, 32/31 0.549, 64/5 0.647, 64/15 0.613,
64/31 0.589, 128/5 0.631, 128/15 0.614, 128/31 0.602. **Chosen: C** (more than 0.01 above A).
Files: `ABC_validation.csv`, `B_validation_by_setting.csv`, `ABC_choice.json`.

### Step 2, test-site gate, scored once (2026-12-16, `gate.py`): **PASS**

Candidate C (mean of A and B), fitted on the train sites; 1,402 test regions (5 dive sites never used
before). Share of test regions given a right genus, BioCLIP alone -> with the hint:

| class | test regions | BioCLIP alone | with hint | turned right | turned wrong |
|---|---|---|---|---|---|
| Porites | 415 | 0.243 | 0.773 | 220 | 0 |
| Pocillopora | 142 | 0.028 | 0.817 | 112 | 0 |
| Lobophylliidae | 146 | 0.329 | 0.863 | 78 | 0 |
| Millepora | 58 | 0.466 | 0.741 | 16 | 0 |
| Galaxea | 41 | 0.024 | 0.244 | 10 | 1 |

- (a) mean gain over the five: **47.0 points** (bar 10): pass.
- (b) sent to `not_coral`: 66, of which 56 soft coral = **85%** (bar 80%): pass.
- The hint changes 535 of 1,402 test answers.
- Per label, sure hints (p >= 0.5): precision Porites 0.93, Pocillopora 0.92, Lobophylliidae 0.96,
  Millepora 1.00 (36), Galaxea 0.83 (12), soft coral 0.85; recall 0.74 / 0.82 / 0.80 / 0.62 / 0.24 / 0.51.

Files: `test_gate.json`, `test_gate_by_class.csv`, `test_gate_per_label.csv`. The test sites are now
spent. This is CoralscapesV2's own photos; whether it carries over to ours is step R2 (the lead's
blind pair choices), then R3 (Assaf's set, once).

### Step 3, candidate C on our crops vs the survey (2026-12-16, `c_on_ours.py`; numbers only)

- **Answers changed vs today's pipeline: 1,113 (10.5% of 10,626 genus answers):** Pocillopora 571,
  not_coral 344, Porites 102, Acanthastrea 34, Lobophyllia 27, Millepora 19, Galaxea 16.
- Most common changes: Acropora -> Pocillopora 302, Stylophora -> Pocillopora 101, Stylophora ->
  not_coral 74, Acropora -> not_coral 50, Hydnophora -> not_coral 46, Porites -> not_coral 41.
- Genus mix, % of genus answers (survey / today / with C): Pocillopora 2.1 / 2.9 / **8.3**;
  Acropora 13.5 / 17.5 / 14.5; Stylophora 12.3 / 9.7 / **8.2**; Porites 3.9 / 9.0 / 9.6; Echinopora
  5.1 / 7.2 / 6.7; Hydnophora 4.6 / 3.1 / 2.4; Galaxea 1.0 / 0.1 / 0.3; the rest within 0.5 points.
- **Survey distance: today 0.210, with C 0.233** (A alone, no Acropora hint: 0.231).

Reading (Claude): on our photos C behaves like A: most of its effect is turning Acropora and
Stylophora into Pocillopora (now 4x its survey share) and sending some hard-coral answers to
not_coral. Stylophora, the survey's third commonest genus, loses answers. Whether those changes are
right is what the blind pair choices measure; the survey says many of the new Pocillopora are not.

### Step 4, the blind pair-choice sample (2026-12-16, `build_r2.py`, drawn once)

- Photos excluded: 571 (every photo in an earlier labelling sample `<reports>/*/items.parquet`,
  Assaf's photos, and the 24 of `exclude_from_R2.csv`).
- Pool of changed crops by new answer: Pocillopora 344, not_coral 194, Porites 63, Acanthastrea 23,
  Lobophyllia 21, Millepora 14, Galaxea 8. Drawn round-robin (one per answer per round, one per
  photo) to 100: Acanthastrea, Lobophyllia, Pocillopora, not_coral, Porites 16 each, Millepora 13,
  Galaxea 7. Plus 20 calibration pairs from CoralscapesV2 test sites. 120 pairs in all.
- Reference pictures: 6 per answer, except Seriatopora 3 and **Leptastrea 0** (no confident
  Leptastrea crop outside the excluded photos, and CoralscapesV2 has no Leptastrea): a Leptastrea
  option shows its name only.
- The review runs in the notebook (step 5, `review.py`); answers go to `r2_answers.csv`; the key
  (`r2_key.csv`) says which option is which and is not shown.

## Amendment 2026-12-16 (the lead, before any labelling or scoring on Eilat): how C is judged on Eilat

**Why:** the blind genus pair choices cannot validate genus: the lead is not a coral expert, and the
contrasts that matter (Acropora / Stylophora vs Pocillopora) are beyond a non-expert. The only genus
validation on Eilat is Assaf's set. Its labels (not any result) were counted: among the 51 in-set rows,
14 are corals C could fix (Porites 6, Millepora 4, Pocillopora 2, Acanthastrea 2; no Galaxea) and 6
are corals C could break (Acropora 5, Stylophora 1); 4 more rows are soft corals (out of set).
Words: an "override rule" is one label of `CHANGING` (porites, pocillopora, lobophylliidae,
millepora, galaxea, soft coral): when C is sure (p >= 0.5) of it, BioCLIP's answer must agree.

**R2 replaced:** the genus pair choices are dropped (not done). Instead the lead answers one question,
"what is inside the red outline? hard coral / soft coral / something else / can't tell", for the 16
crops of the R2 sample that the soft-coral rule sends to not_coral (`soft_review.py`). The soft-coral
rule is kept only if at least 75% of her decided answers are not "hard coral" (`score_soft_check.py`).

**R3 replaced (`assaf_rules.py`, once):** each rule alone on top of today's pipeline, on Assaf's
landscape rows. Fixed = not right today and right with the rule; broken = right today and not right
with it. Right: an in-set row answered with the expert's genus; a soft-coral row answered not_coral.
A rule is kept only if fixed > broken (no change on the set = no evidence = not kept). With the kept
rules together, the in-set rows must have at most 15 wrong (today 15), else none is kept. The survey
mix is reported beside it as supporting evidence. The design is dry-run tested on made-up data.

### Step 7, each rule on Assaf's set, scored once (2026-12-16, `assaf_rules.py`): **no rule kept**

| rule | Assaf rows changed | fixed | broken | kept |
|---|---|---|---|---|
| porites | 0 | 0 | 0 | no |
| pocillopora | 1 | 0 | 0 | no |
| lobophylliidae | 0 | 0 | 0 | no |
| millepora | 2 | 0 | **2** | no |
| galaxea | 0 | 0 | 0 | no |
| soft coral | 1 | 0 | 0 | no |

Changes: Pocillopora rule, IMG_8891#39 Acropora -> Pocillopora (expert: Litophyton, a soft coral;
neither answer right); Millepora rule, IMG_4320#33 and IMG_7054#35 Seriatopora -> Millepora (expert:
Seriatopora both, so two right answers broken); soft-coral rule, IMG_8931#63 Lobophyllia -> not_coral
(expert: Acanthastrea, a hard coral; wrong before, set aside after). None of Assaf's 4 soft corals was
set aside by the soft-coral rule. In-set rows unchanged: 35 exact, 1 set aside, 15 wrong.

**Verdict: candidate C is not adopted.** On the only expert genus set from Eilat it fixes nothing and
breaks two answers, although it was far better than BioCLIP on CoralscapesV2's own test sites (+47
points). The lead's soft-coral check (step 5) is no longer needed: the soft-coral rule failed here.

Reading (Claude): the classifier learned CoralscapesV2's photos well but does not carry over to Eilat
(also seen in the survey mix: Pocillopora 4x its survey share). Assaf's set is small and was drawn
mostly from confident crops, so it is a weak test of gains, but it gives no sign of any.
