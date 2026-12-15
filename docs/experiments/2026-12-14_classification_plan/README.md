# Classification plan (2026-12-14)

The pipeline in three steps: **CoralSCOP cuts** each colony out of the photo, **the gatekeeper decides** which cuts get an answer, **BioCLIP names** them. This plan changes only the naming step. **The output is a genus by definition** (the lead, 2026-12-14): every answered crop gets one of the 20 genera, never a group or a growth form.

Starting point: the 15 wrong expert answers ([`../2026-12-14_expert_errors/`](../2026-12-14_expert_errors/README.md)). 8 are confident answers inside a look-alike group, mostly on clear crops; 5 are poor crops; Porites is missed with near-zero probability.

**Caveat on Assaf's set:** that look opened his rows one by one, so a rule chosen because of them cannot be tested blind on them. Every choice below is justified from other evidence; Assaf's set is scored once at the end as a guard (it must not get worse), not as proof.

## Decided 2026-12-14 (the lead)

- **Close calls: genus kept, flagged** (done, `group_mode: flag` in `genera.yaml`): when the top genus is in a look-alike group and leads the group's next member by under 0.10, the answer stays the genus and `uncertain = True`, `uncertain_group` names the group. Until now the group name was the answer (11.3% of crops). Assaf's set is unchanged (none of its rows is a close call).
- **Part A (always answer the group) rejected:** a group is not a genus.
- **Order of the three genus options:** (1) CoralscapesV2, (2) full-resolution patches, (3) ReefNet. No data request to the Raphael et al. authors.

## Option 1: CoralscapesV2 picks the family, BioCLIP the genus (design FIXED before any training)

**Superseded 2026-12-15 by the updated design in [`2026-12-15_coralscapes_classifier/`](../2026-12-15_coralscapes_classifier/README.md)** (settles the two problems below; kept here as the record).

**Data:** CoralscapesV2 (Hugging Face `josauder/coralscapesV2`, Apache-2.0, not gated; checked 2026-12-14): 2,433 labelled frames, 1024x2048, 41 Red Sea dive sites, 95 classes alive / bleached / dead. Labelled frames only (`data/`, 6.75 GB: train 4.95, validation 0.41, test 1.39); the 220 GB `sequences/` and `instances/` are not used. Downloaded into the Colab runtime, not to Drive.

**Classes used and the genera each one allows** (living classes only; bleached and dead are left to the gatekeeper):

| CoralscapesV2 class | Allowed genera (of our 20) |
|---|---|
| porites alive | Porites |
| pavona alive | Pavona |
| galaxea alive | Galaxea |
| acropora alive, table acropora alive | Acropora |
| pocillopora alive | Pocillopora |
| stylophora alive | Stylophora |
| seriatopora alive | Seriatopora |
| millepora | Millepora |
| lobophylliidae alive | Acanthastrea, Lobophyllia |
| soft coral (malacalcyonacea, xeniidae, nephtheidae, leather coral) | none: soft coral |
| every other living class (brain, massive, meandering, branching, thin plate / encrusting, other hard coral, goniopora, fungiidae, turbinaria) | no constraint |

The table is the mapping; it is not changed after training. Classes with no constraint are trained on (so the classifier has somewhere to put them) but never change an answer.

**Crops:** one crop per connected polygon of a living class, at least 25,000 px after scaling the frame's long side to 2560 (our area filter), cut exactly like ours: the masked crop for BioCLIP-FT, the masked square for DINOv2-L, the same models and settings as our stored embeddings.

**Classifier:** multinomial logistic regression (class-balanced, L2) on three inputs: BioCLIP-FT 512-d, DINOv2-L 1024-d, both. C from {0.1, 1, 10}, chosen together with the input on the validation split (R1).

*Amendment 2026-12-14, before any training or download:* the design first said C by cross-validation grouped by site within the train split, but CoralscapesV2 has no site column (only its train / validation / test splits, which hold different sites), so C is chosen on the validation split.

**Combination rule (applied after the gatekeeper and the Favia merge):** let `c` be the classifier's top class and `p` its probability.
1. If `p >= 0.5` and `c` allows a set of genera: the answer is BioCLIP's highest-probability genus **within that set** (for a one-genus class, that genus). It may equal BioCLIP's own answer.
2. If `p >= 0.5` and `c` is a soft coral: the answer is `not_coral` (soft corals have no genus class; the gatekeeper already answers `not_coral` for them).
3. Otherwise: BioCLIP's answer, unchanged.

Every output keeps `coralscapes_class`, `coralscapes_p` and `answer_source` (`bioclip` or `coralscapes`). The close-call flag and the low-reliability flag are recomputed on the final answer.

**Rules (fixed now, before any training or labelling):**
- **R1, model:** the input and C with the highest macro-F1 on CoralscapesV2's validation split (its own sites). Its test-site macro-F1 and per-class recall are reported once.
- **R2, does it work on our photos?** Scored on the crops whose answer the rule changes (the crops that decide the question), drawn after R1, before anyone looks at them:
  - up to 100 changed crops on photos nobody labelled before, at most 25 per new genus (or `not_coral`), one per photo, seed 20261214;
  - each shown as a pair choice: the crop, and the two candidate answers (BioCLIP's genus and the rule's) in random order, each illustrated by 6 reference crops. The references come from CoralscapesV2 for its classes and from our own crops that BioCLIP names with confidence 0.95 or more otherwise. The lead picks A, B, neither or can't tell, without knowing which model proposed which;
  - 20 calibration pairs mixed in: CoralscapesV2 test-site crops, whose true class is one of the two candidates. They measure how well a non-expert does on this task.
  - **Adopted only if:** she is right on at least 16 of the 20 calibration pairs (else the test is inconclusive and nothing changes), **and** among the changed crops she can decide, the rule's answer is chosen more often than BioCLIP's with the paired bootstrap 90% interval above one half. Reported per new answer; one whose own share is below one half is left out of the rule (its row in the table is struck before Assaf's set is scored).
- **R3, guard on Assaf's set** (once, after R1 and R2): the 51 in-set landscape rows. Wrong answers must not rise above 15 (now 35 exact / 1 set aside / 15 wrong). Reported with the caveat above; the two Porites rows (#14, #15 of the look) are among the rows seen.

**What would make R2 not blind** (avoided by design): showing her which model proposed which answer, a crop from a photo she labelled before (the 200 + 200 + 120 earlier crops and Assaf's photos are excluded), or choosing the crops after looking at them.

**Labelling load:** at most 120 pair choices (100 + 20), about 30 minutes.

**What it can and cannot do:** it can move answers to Porites, Pavona, Galaxea, Acropora, Pocillopora, Stylophora, Seriatopora, Millepora or the likelier lobophylliid when the outside classifier is sure; it cannot choose between Dipsastraea, Favites, Goniastrea, Leptastrea and Cyphastrea (no outside labels for them).

**Steps and cost:**
1. Colab CPU: download `data/` (6.75 GB), cut the crops, save 20 per class as a picture sheet for a look by eye next to ours (up to an hour). Code into `src/coralid/` (cutting, mapping, combination rule, with tests) and this folder.
2. Colab T4 (about an hour): BioCLIP-FT and DINOv2-L embeddings of the CoralscapesV2 crops. **The lead is asked before this run.**
3. Colab CPU: train, R1, apply the rule to our 16,080 crops, draw the R2 sample.
4. The lead's pair choices (review page with the `db` capability declared first); R2, then R3.

## Option 1, step 1 result (2026-12-14, Colab CPU, about 25 minutes)

`cut_crops.py`; Drive `<reports>/coralscapes_v2_crops_2026-12-14/` (`components.parquet`, `counts.csv`, `cs_<class>.jpg`, `ours_<genus>.jpg`); log `<reports>/colab_log_coralscapes_v2_2026-12-14.txt`. Labels are 2-D uint8 class ids (0 = unlabelled); 24 classes used.

**10,543 regions** (test 1,402, train 8,570, validation 571; `counts.csv`). By class, train / validation / test: porites 2330 / 126 / 415; massive 1340 / 68 / 139; pocillopora 828 / 47 / 142; acropora 649 / 83 / 70 + table acropora 642 / 19 / 11; thin plate/encrusting 589 / 31 / 94; xeniidae 448 / 82 / 92; lobophylliidae 302 / 29 / 146; millepora 116 / 20 / 58; stylophora 139 / 3 / 7; **pavona 77 / 1 / 0**; **galaxea 48 / 1 / 41**; **seriatopora 17 / 7 / 0**; other classes smaller or no-constraint.

**By eye (Claude, 20 per class next to 20 of ours):**
- **Colour:** CoralscapesV2 regions are strongly blue-green (GoPro video, little colour correction); ours are warmer (yellow-brown). Shapes and textures match (Porites lumpy and smooth; lobophylliidae meandering valleys; Pavona leafy ridges). A classifier on embeddings may learn the colour cast.
- **Our Pavona answers mostly do not look like CoralscapesV2's Pavona** (ours: smooth blobs, a brain coral, pale dead-looking crops), as the blind check found.
- **About a third of our Lobophyllia answers are giant clams** (iridescent wavy mantles) that the gatekeeper let through.

**Mix against the survey counts** (`ground_truth_genus_counts.csv`; computed 2026-12-15 in a Claude Science cell; CoralscapesV2 counts are regions over the area floor, the survey's are its counts, so shares only): of the survey's 4,256, 52.6% fall in taxa CoralscapesV2 names, 47.4% do not (Platygyra 661, Favites 222, Dipsastraea 205, Favia 204, Echinopora 187, Hydnophora 168, Cyphastrea 118, Goniastrea 98, Montipora 61, Leptastrea 45). Share in CoralscapesV2 / share in the survey: Porites 27.2% / 3.3% (8.2x), Pocillopora 9.6 / 1.8 (5.3x), Acropora 14.0 / 11.6, Lobophylliidae 4.5 / 4.3, Galaxea 0.9 / 0.8, Pavona 0.7 / 0.4, soft corals 9.0 / 12.1, Millepora 1.8 / 5.3 (0.34x), Stylophora 1.4 / 10.5 (0.13x), Seriatopora 0.2 / 2.0 (0.10x).

**Two problems with the fixed rules, found before training** (to be settled by the lead before step 2):
1. R1 and R2's calibration pairs use the validation / test splits, but Pavona has 1 / 0 regions there, Seriatopora 7 / 0, Galaxea 1 / 41, Stylophora 3 / 7: macro-F1 on validation is unstable and Pavona / Seriatopora calibration pairs are impossible.
2. The colour cast.

## Option 2: full-resolution patches (outline; its design will be fixed before it runs)

The massive genera differ in corallite size and shape, which a crop shrunk to 224 px loses. BioCLIP scores several 224 px patches cut at full resolution inside each mask, and the patch probabilities are averaged. No training. Applies to crops whose answer is one of the massive or lobophylliid genera. Needs a GPU run and a test that does not rest on Assaf's seen rows (to be designed).

## Option 3: ReefNet patches (outline)

ReefNet's public genus point labels (about 925k, 76 CoralNet sources plus Al-Wajh) include the massive genera. BioCLIP-FT was already fine-tuned on them, so the new signal would be a classifier on DINOv2-L features trained on ReefNet point patches, tested on held-out ReefNet sources. Point patches, not colony crops, and mostly not Red Sea.
