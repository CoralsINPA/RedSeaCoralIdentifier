# Classification plan (PROPOSED 2026-12-14, waiting for the lead's answer; nothing trained)

The pipeline in three steps: **CoralSCOP cuts** each colony out of the photo, **the gatekeeper decides** which cuts get an answer, **BioCLIP names** them. This plan changes only the last step: how fine an answer is given (genus, look-alike group or growth form) and with what outside evidence.

Starting point: the 15 wrong expert answers ([`../2026-12-14_expert_errors/`](../2026-12-14_expert_errors/README.md)). 8 are confident answers inside a look-alike group, mostly on clear crops; 5 are poor crops; Porites is missed with near-zero probability. **Caveat:** that look opened Assaf's rows one by one, so Assaf's set cannot test blind any rule chosen because of it. Below, every choice is justified from other evidence, and Assaf's score is reported as a guard (it must not get worse), not as proof.

New fact (checked 2026-12-14): **CoralscapesV2 is public** (Hugging Face `josauder/coralscapesV2`, Apache-2.0, not gated): 2,433 labelled frames from 41 Red Sea sites, 95 classes, with its own classes for **porites, pavona**, galaxea, goniopora, lobophylliidae, seriatopora, stylophora, pocillopora, acropora, table acropora, millepora, turbinaria, fungiidae, soft corals (malacalcyonacea, xeniidae, nephtheidae, leather coral), and growth forms (brain, massive, meandering, branching, thin plate / encrusting, other hard coral), each alive / bleached / dead. It has **no** Dipsastraea, Favites, Goniastrea, Leptastrea, Cyphastrea or Platygyra classes. The repo is 220 GB in all; the size of the labelled frames alone (`data/`, without `sequences/`) is not shown on the page and must be checked first. V1 (`EPFL-ECEO/coralscapes`, 5.9 GB, 39 classes) is marked deprecated in its favour.

## Part A: always answer the look-alike groups (no training) — REJECTED by the lead, 2026-12-14

**Decision:** the output must be a genus by definition; a group answer is not acceptable. Kept below for the record.

**Rule:** when BioCLIP's genus is in the massive group (Dipsastraea, Favites, Goniastrea, Leptastrea, Cyphastrea) or the lobophylliid group (Acanthastrea, Lobophyllia), the answer is the group, whatever the confidence. `group_cutoff` becomes "always" for these two groups. One line in `configs/genera.yaml` plus `coralid.postprocess`.

**Why (evidence outside Assaf's set):** no outside labelled data can check these genera (Coralscapes V1 and V2 have no class for any of them; V2 has lobophylliidae only as a family); the survey mix shows the model cannot apportion them (Leptastrea 5.5x, Cyphastrea 0.28x, Dipsastraea 0.14x before the merge); they are told apart by corallite detail that a 224 px crop loses (`algorithm_ideas.md` idea 7).

**Cost:** every answer whose top genus is one of these seven becomes a group answer. Not yet counted on the full run; likely well above today's 11.3% group answers (Dipsastraea alone is 13.6% of crops after the merge). Count it first.

**On Assaf's set (computed during the look, so not blind):** wrong 15 to 7, exact genus 35 to 28, right group 0 to 15.

## Part B: an outside classifier from CoralscapesV2 (training; needs approval and a T4)

**Target:** for each answered crop, the CoralscapesV2 class of the living coral: porites, pavona, galaxea, goniopora, lobophylliidae, acropora (incl. table), pocillopora, stylophora, seriatopora, millepora, turbinaria, fungiidae, brain/meandering, massive, branching (other), thin plate/encrusting, soft coral, other hard coral. Bleached and dead classes are left out (the gatekeeper handles them).

**Sample:** colony crops cut from V2's polygons (one connected polygon = one crop, at least 25,000 px in our 2560 frame, like our area filter); split by dive site (V2's own train / validation / test).

**Model:** multinomial logistic regression on the same two embeddings we store for our crops (BioCLIP-FT 512-d on the masked crop, DINOv2-L 1024-d on the masked square), cut and embedded exactly as ours.

**Combination with BioCLIP (fixed in advance):**
1. Both agree (BioCLIP's genus belongs to the V2 class, e.g. Porites and porites, Platygyra and brain/meandering): BioCLIP's answer as now (genus, or group under Part A).
2. They disagree and V2's class is a genus (porites, pavona, galaxea, acropora, pocillopora, stylophora, seriatopora, millepora): V2's genus if its probability is at least 0.5, else the V2 growth form.
3. They disagree and V2's class is a growth form or family: the V2 class (e.g. "massive", "thin plate/encrusting", "lobophylliidae").
4. V2 says soft coral: `not_coral` (soft corals have no genus class).

**Rules fixed before training:**
- R1 (choose the model): highest macro-F1 on V2's validation sites among BioCLIP, DINOv2-L, both. V2's test sites are scored once afterwards and reported.
- R2 (does it transfer to our photos?): the lead labels **120 crops blind, growth form only** (branching / rounded massive / brain-meandering / plate-encrusting / soft coral / other / can't tell; a one-page picture guide first; about 20-30 minutes). Adopt only if the V2 classifier's growth form agrees with her on at least **75%** of the crops she can tell, and at least **5 points** more than BioCLIP's genus mapped to its growth form (paired bootstrap 90% interval above 0).
- R3 (guard on Assaf's set, scored once after R1-R2): wrong answers (at the level answered) must not rise above Part A's count. Reported with the non-blind caveat.

**What would make R2 not blind** (avoided by design): showing her any model answer or the stratum; crops from photos she labelled before (the 200 + 200 + 120 earlier crops and Assaf's photos are excluded); drawing the sample after seeing the classifier's output. The sample is drawn and frozen (seed in this README) before training: 120 random answered crops, one per photo.

**Cost:** Colab CPU to check V2's size and cut crops (download of `data/` only, size unknown, probably 5-10 GB); T4 for about an hour to embed V2 crops (BioCLIP + DINOv2-L); her 120 labels. I ask before each long run.

**What it can and cannot fix:** at best Porites (2 of the 15, and the main source of over-predicted Pavona in the run if V2's pavona class transfers) and a few growth-form level answers (#11-13). It cannot name genera inside the massive group: no outside labels exist for them.

## Order

1. Part A (code + tests, minutes), its share of group answers on the full run (Colab CPU).
2. Check V2's `data/` size; cut 20 V2 crops of each class and compare with ours by eye (CPU).
3. Draw and freeze the 120-crop sample; the lead labels it.
4. Train (T4), apply R1-R3, score once.
