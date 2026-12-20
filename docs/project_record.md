# Project record: everything we tried, what is in the code, and why the rest is not (December 2026)

The one-document summary of the coral genus project for the team meeting of 2026-12-23. Every
number links to the experiment that produced it; the row-by-row list with all details is
[`attempts_log.md`](attempts_log.md). What the pipeline answers today, step by step, is
[`final_pipeline.md`](final_pipeline.md); what to do next is [`future_work.md`](future_work.md).

## In one paragraph

We built a pipeline that finds coral colonies in about 1,700 Red Sea photos from Eilat and names
each one's genus among 20 hard-coral genera, with no labelled training data of our own. It
segments colonies (CoralSCOP), keeps the usable masks, names each with a coral-trained
vision-language model used zero-shot (BioCLIP fine-tuned on ReefNet), and then applies a set of
rules and one small classifier, each adopted only after a test fixed in advance. Those rules made
the output much cleaner: they set aside dead coral, soft coral, rock and blurred crops, stopped
the model from naming Pavona for everything it was unsure about, and merged a genus that
taxonomy no longer separates. **Making the genus names themselves more accurate did not work**:
seven separate attempts, all without new labels, either failed their pre-registered test or could
not be tested fairly. The model's genus answers are fragile (a slightly compressed copy of a
photo changes about 1 in 6 of them), and nothing short of examples from our own reef is likely
to fix that. The next step is a small expert labelling round; the tool for it is ready.

## The output today

| | |
|---|---|
| Photos / kept crops | 16,080 kept crops in 1,709 photos |
| Answered with a genus | 10,626 (66%) |
| Set aside | 2,574 `not_coral` (dead or soft coral, clam, rock), 2,880 `unidentifiable` (blurred, or an unsure Pavona) |
| Usable living hard coral among genus answers | about 63% (200 fresh crops, not blind); 54.7% with the filters the gatekeeper replaced (measured blind) |
| Assaf's 51 landscape test crops | 35 named exactly, 1 set aside, 15 wrong (the raw baseline: 34 right) |
| Genus mix against the survey | total variation distance 0.210 (0 = identical mixes; the raw baseline was about 0.40) |
| Close calls flagged / low-reliability genera | 8.9% / 15.6% of genus answers |

Made by `python -m coralid final` (notebook 06), 2026-12-20: `reports/final_2026-12-20/` on Drive.

## What is in the code (adopted)

Each was tested before it was adopted, with the rule written down first.

| Piece | What it does | Evidence | Since |
|---|---|---|---|
| CoralSCOP segmentation + filters | masks per photo; keeps masks of 25,000 px or more, aspect 3 or less, the smaller of two nested masks, sharpness 80 or more | parity with the legacy notebooks (`notebooks/parity_check.ipynb`) | 2026-10 |
| Portrait fix | every photo loaded in its mask JSON's frame; the legacy code mis-cut all 221 portrait photos | `onboarding_errata.md` | 2026-10 |
| 20-genus zero-shot baseline | BioCLIP fine-tuned on ReefNet, `taxonomy_v1` prompts, masked crops; saves embeddings for later training | 34/51 on Assaf's landscape rows, same as the legacy notebook | 2026-10-12 |
| Favia merged into Dipsastraea | the two names are one genus in current taxonomy | 34/51 → 36/51 (then 35 with the gatekeeper), nothing broken | 2026-12-07 |
| Close calls flagged | a top genus inside a look-alike group (massive; lobophylliid) leading the next by under 0.10 is flagged `uncertain`; the answer stays the genus (the output must be a genus) | group rule fixed in advance | 2026-12-14 |
| Gatekeeper | one classifier (DINOv2-L, DinoVdeau, blur, mask and BioCLIP scores; trained on 320 labelled crops) decides which crops get a genus answer | usable coral among answers 62.8% vs 55.8% for the filters it replaced (+7.0 points); Assaf's set 35/1/15 | 2026-12-14 |
| Low-reliability flag | Pavona, Montipora, Echinopora, Leptastrea answers are flagged; mostly dead coral in the blind check | blind check of 200 crops | 2026-12-14 |
| Unsure Pavona set aside | a Pavona answer below 95% becomes `unidentifiable`; Pavona falls from 7.1% to 0.37% of answers (survey 0.4%) | answer-rules experiment; the lead chose cleaning over keeping the rare real Pavona | 2026-12-15 |
| Final answers step | one table per run with all of the above, the genus mix, per-photo counts | reproduces every number above | 2026-12-20 |
| Labelling round tooling | draws a blind, stratified set; labelling page; reads answers back into probe labels | tests; set exported 2026-12-20 | 2026-12-20 |

Also in the code for later use: the linear probe on stored features (`coralid.probe`, waits for
labels), the blind review sheets, and the measurement code of the December plan
(`coralid.plan_metrics`, `coralid.logit_adjust`, the ReefNet normaliser and context squares in
`coralid.encoders` / `coralid.crops`), kept so the experiments can be reproduced.

## What we tried that is not in the pipeline, and why

### 1. Getting genera from images without a classifier (Sep-Oct 2026)

| Attempt | Result | Why it is not used |
|---|---|---|
| DINOv2 embeddings + clustering (K-Means, HDBSCAN) | clusters follow colour, light and texture, not genus; one cluster of substrate, one of giant clams | generic image features do not separate coral genera |
| The 24-genus "v2" pipeline (soft corals added, tiers, a classifier on expert corrections) | its Millepora audit was made by someone who saw the model's answers | dropped 2026-10-11; not a reference for anything |

### 2. Making the genus names better without new labels (Dec 2026)

| Attempt | Result | Why it failed |
|---|---|---|
| Other prompt sets (WoRMS families, ReefNet-style) | 36/51 and 37/51 vs 36/51; the mix moved further from the survey | prompts are not the bottleneck |
| Square-padded crops (more black around the colony) | 26/45 vs 31/45: 5 right answers broken, Acropora inflated | the model was trained on crops with surroundings, not black borders |
| Answer rules for Pavona and Millepora (thresholds) | no rule passed its bar; the Pavona one became the adopted "unsure Pavona set aside" by the lead's choice | rules trade wrong answers for lost right ones |
| CoralscapesV2 classifier as a hint (another Red Sea dataset with labelled colonies) | +47 points right genus on CoralscapesV2's own test reefs; on Eilat, no rule fixed anything on Assaf's set and one broke 2 answers | what works on another reef did not carry over to ours |
| Full-resolution windows (use the photos' full detail) | only 10% of genus answers have room for a 512 px window (bar 25%) | colonies are small in the frame; the extra detail reaches too few crops |
| Genus plan step 1: correct for ReefNet's training mix | right-genus share on CoralscapesV2 0.334 → 0.255; Porites, Pavona, Acropora fell 16-26 points | the model's lean toward common genera is not what holds it back |
| Genus plan steps 2-3: ReefNet's colour normalisation; colony with its real surroundings | stopped at the parity check: compressed stored copies change 16% of top answers (8 of 50), and 3 of the 8 flips were not near-ties | the stored copies cannot judge changes this size; a fair test needs the full CoralscapesV2 frames again |

### 3. Deciding which crops should get an answer (Dec 2026)

| Attempt | Result | Why it is not used |
|---|---|---|
| Legacy sharpness filter (Laplacian variance ≥ 80) | removes 0.7% of crops; the mask outline reads as sharp | still in the filters, known not to work; the gatekeeper does the job |
| Distractor prompts ("rock", "sand", ...) beside the 20 genera | sent 46% of crops to "other", including 6 of 54 expert hard corals | cannot tell substrate from coral |
| DinoVdeau non-coral call (margin > 0.58) | +5 points of usable answers, but set aside 13% of living hard coral | replaced by the gatekeeper on 2026-12-14 |
| Blur routing (`lap_norm_224` < 0.055) and a blur classifier | routing +2-3 points; the classifier did not clear its bar | replaced by the gatekeeper |
| "None of these" check on BioCLIP features | 88.9% of in-list regions kept (bar 95%) | signal present, not strong enough |
| Fragments check (S1): kept masks inside a larger removed mask | 18% of genus answers, but their genus mix is close to the rest's (0.061, bar 0.10) | not a separate source of error |
| Stricter re-segmentation | about a third of hard-coral masks are partial, but most bad answers have good masks | not indicated |

### 4. Blocked or not tried

- **Al-Wajh external test** (ReefNet's Red Sea test set): withdrawn by ReefNet on 2026-11-14.
- **Eilat expert labels for training**: none so far; Assaf's 51 rows are kept as the untouched test set.
- **Raphael et al. 2020 data** (Eilat, 11 genera): not requested so far, now recommended
  ([`future_work.md`](future_work.md)).

## What we learned

1. **The output got cleaner, the names did not get more accurate.** Every adopted step decides
   *whether* to answer or *which label to report*; none changes what the model sees.
2. **The model is near its limit on these photos.** Seven independent attempts to improve its
   genus names failed. Its answers are fragile: a JPEG copy at 640 px changes 16% of top answers
   on CoralscapesV2, and 8 of Assaf's 15 wrong answers are confident answers on mostly clear crops.
3. **Other reefs do not transfer.** A classifier that gained 47 points on CoralscapesV2's own test
   reefs fixed nothing on Eilat.
4. **The massive look-alikes are the core problem.** Dipsastraea, Favites, Goniastrea,
   Leptastrea, Cyphastrea and Platygyra look alike, share growth forms, and no outside dataset we
   could use separates them; those 8 confident wrong answers are all inside the look-alike groups (6 massive, 2 lobophylliid).
5. **Rules fixed before results saved us from fooling ourselves** more than once (e.g. the
   CoralscapesV2 hint looked excellent until the Eilat check, fixed in advance, was run).

## Where everything is

- Code: `src/coralid/` (the package), tests in `tests/` (synthetic data only), the notebooks
  `notebooks/01_...` to `07_...`; `CLAUDE.md` maps every module.
- Experiments: one folder each in `docs/experiments/<date>_<topic>/` with its rules, code and
  results; the attempts log links them.
- Data and outputs: the shared Drive folder `CoralsMasking` (map in `CLAUDE.md`); the final answers
  in `results_all/iou60_sta55_pts32/reports/final_2026-12-20/`.
