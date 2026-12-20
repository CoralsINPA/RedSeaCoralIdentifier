# Algorithm improvement ideas

Collected on 2026-10-11, during the code organization, for the algorithm-planning step that follows it.
- **Nothing here is decided or started.** Each idea gives its evidence (with how solid it is), how to try it, what it costs, and what it needs: expert time, analyst time, GPU, or code only.
- **Baseline:** the 20-genus zero-shot run over all images, with correct crops and saved embeddings, from refactor Stage B. It ran on 2026-10-12 (`docs/agent_memory/sessions/2026-10-12_baseline_run.md`). Ideas are compared against it.
- **Background:** `docs/agent_memory/README.md` ("Current understanding"), `docs/agent_memory/assaf_review_confusion_matrix.md`, `docs/agent_memory/sessions/2026-10-11_parity_run_1.md`, `docs/agent_memory/sessions/2026-10-12_baseline_run.md`, and plan §6 of `docs/organization_plan.md`.

## Assets and evidence (read before proposing anything; updated 2026-12-14)

What exists for all 16,080 kept crops, and what each piece is good for. Check every new idea against this list first.

| Asset | Where | Good for | Known limits |
|---|---|---|---|
| BioCLIP-FT zero-shot predictions (20 genera) + 512-d embeddings | `<run>/predictions/…hard20__all.parquet`, `<run>/features/finetuned-bioclip__masked.npz` | the genus answer; reliable on distinctive genera (Acropora, Porites, Platygyra, Millepora, Montipora, Stylophora, Hydnophora, Echinopora, Pocillopora) | massive complex (13 of 23 expert errors); Pavona is a low-confidence fallback for blurred and featureless crops (16% of too-blurred crops, 0 of 11 sharp; median confidence 0.21 vs 0.42) |
| DinoVdeau-large 1024-d embeddings (`pooler_output`, masked square, 518 px) | `<run>/features/dinovdeau-l__masked_square.npz` (61 MB, 2026-10-14) | **growth form**: its clusters separate branching, brain, Porites, Favites and agree with BioCLIP's labels; they also isolate non-coral (substrate, clams) (`docs/clustering_results.md`) | does not separate genera within a growth form; cannot feed DinoVdeau's own head (that needs class token + mean patch token) |
| DinoVdeau head non-coral margin + its 31 class scores | `<reports>/dinovdeau_margins_2026-12-12/margins.parquet` (all 16,080 crops, 2026-12-13) | non-coral call at margin > 0.58 (AUC 0.82 on the audit; 1 of 54 hard corals on the expert set): 20.1% of the run, genus-mix gap 59.8 to 56.2 points | catches about a fifth of non-corals; needs a GPU per new crop |
| Blur measure `lap_norm_224` | `<reports>/focus_measures_2026-12-11/focus.parquet` | sees blur better than the old filter | weak on random crops (AUC 0.685) |
| Coral audit (120 random crops: what is it, sharp enough?) | `docs/experiments/2026-12-11_coral_audit/answers.csv` | coral / non-coral and sharpness labels, weighted to the run | model-drafted, checked by the lead (not blind); 11 sharp answers only |
| Blind check (200 fresh random crops, 150 answered + 50 not_coral, labelled blind by the lead; subagents' answers beside) | `docs/experiments/2026-12-13_blind_check/answers_lead.csv`, `answers_model.csv`; Drive `<reports>/blind_check_2026-12-13/items.parquet` | the output's precision (54.7%), the non-coral call's cost, a fresh test for blur scores | used once as a test; one non-expert labeller; training on it needs a new test sample |
| **Gatekeeper scores** (usable-crop classifier, adopted 2026-12-14): P(usable / not usable / blurred) | `<reports>/usable_classifier_2026-12-14/usable_scores.parquet`; `coralid.gatekeeper` | which crops get a genus answer (70.9% of the run); usable coral among answers 62.8% vs 55.8% for the earlier two steps (descriptive test); expert set 35 / 1 / 15 | trained on 320 labels from one non-expert; the test was not blind; does nothing about wrong genera on clear corals |
| Usable-crop test (200 fresh crops: subagents' labels incl. mask fit; the lead's calls on the 52 gatekeeper disagreements and a mask check) | `docs/experiments/2026-12-14_usable_classifier/answers_model.csv`, `review_answers.csv`; Drive `<reports>/usable_test_2026-12-14/` | mask quality (about a third of coral masks partial), gatekeeper comparisons | not blind; mostly the subagents' labels |
| Assaf's expert set | `assaf_expert_test_set.csv` | **the only genus test** (51 in-set landscape rows) | never train or tune on it; no more expert labels will come |
| Survey counts | `ground_truth_genus_counts.csv` | the genus mix to aim for | a target, not per-crop truth; tuning to it removes it as a check |

## External labelled data (checked 2026-12-12)

No more expert labels will come, so outside expert-labelled data is the way to train beyond zero-shot. The expert set stays the only test.

| Dataset | Access | Labels | Fit for us |
|---|---|---|---|
| **Eilat fluorescence** (Beijbom et al. 2016, Sci. Rep. 6:23166; Dryad doi:10.5061/dryad.t4362) | public; Dryad asks for a login to download; 22 GB (reflectance + fluorescence) | 212 photos × 200 random points = 42,400 points, by coral experts (97.8% agreement on a re-check): Faviidae, Stylophora, Platygyra, Acropora, Pocillopora, Millepora, bare substrate, unknown, other hard coral, other invertebrates. 0.35 m² per photo, 3-15 m, night dives, Canon 5D | **rejected (lead, 2026-12-12): night dives**, strobe lighting too far from our daylight survey; also points, not colony crops, and only 212 photos |
| **Coralscapes v1** (EPFL, ICCV-W 2025) | open: Hugging Face `EPFL-ECEO/coralscapes` (Apache-2.0), Zenodo 15061505 | 2,075 images (1024×2048) from 35 Red Sea sites (Djibouti, Eritrea, Sudan, Jordan, Israel), 174k expert polygons, 39 classes: growth form × alive / bleached / dead (branching, massive/meandering, meandering, table Acropora), plus acropora, pocillopora, stylophora, millepora, turbinaria, clam, sponge, rubble, algae-covered substrate, unknown hard substrate, background (too far or too blurry) | **growth form, alive vs dead, non-coral, blur-like "background"**; polygons allow colony crops like ours. GoPro video frames. Marked deprecated in favour of V2 |
| **CoralscapesV2** (arXiv 2609.12826, Sept 2026) | release not stated in the paper | 2,433 images, about 270k polygons, 95 classes incl. lobophyllidae, porites, fungiidae, **pavona**, galaxea, goniopora, seriatopora, soft-coral families, brain coral, thin plate/encrusting | would add genus classes we lack (Pavona as a real class); only part of the class list was read |
| ReefNet (Hugging Face `ReefNet/ReefNet-1.0`, CC-BY-4.0) | annotations public; images fetched per CoralNet source | about 925k genus point labels, 76 CoralNet sources (mostly not Red Sea) | BioCLIP-FT was already fine-tuned on it, so little new signal |
| EILAT texture patches (Shihavuddin 2017) | public | 1,123 patches of 64×64 px, 8 classes (branched I-III, brain, favid, dead, sand, urchin) | too small to compare with colony crops |
| CoralNet source 1944 (Eilat North Beach 2020, 649 images) | public | 7 labels, a single "Hard coral" | no genus; other public Eilat sources (IUI, 120 and 57 images) not checked |
| Raphael et al. 2020 (Sci. Rep., Eilat, 11 genera incl. Favia, Cyphastrea, Goniastrea, Pavona) | **on request** from the corresponding author | over 5,000 images | the closest match for the massive complex, if shared |
| Gulf of Eilat competition study (J. Mar. Sci. Eng. 14:955, 2026) | **on request** | 5,500 images; boxes around Acropora, Favia, Platygyra, Stylophora colonies | colony boxes in the same gulf, if shared |

The workspace shell cannot reach Hugging Face, Dryad or CoralNet; downloads go through Colab.

## Genus plan without new expert labels (2026-12-12)

1. ~~Finish the non-coral call and a better blur call first.~~ Done 2026-12-14: both replaced by one gatekeeper (`coralid.gatekeeper`, `docs/output_decisions.md`). What is left is classification: the 15 wrong expert answers are clear, living corals misnamed.
2. **Growth-form level** (likely the most defensible output): a small classifier on DinoVdeau + BioCLIP embeddings, trained on Coralscapes colony crops (growth form × alive/dead, plus its acropora / pocillopora / stylophora / millepora classes), optionally checked by a growth-form audit of our own crops (drafted, checked by the lead, rules fixed in advance).
3. **Genus where it is supported** (superseded 2026-12-14 by `experiments/2026-12-14_classification_plan/`: the output is always a genus; CoralscapesV2, now public, constrains BioCLIP's genus): Coralscapes' named classes (acropora, pocillopora, stylophora, millepora) and its "meandering" class (Platygyra, Lobophyllia, Symphyllia), on the same embeddings. Output a genus where the classifier and zero-shot agree, the group otherwise. The massive complex has no outside label (Coralscapes puts it with Porites under "massive/meandering alive"); CoralscapesV2, if released, would add Porites, Pavona, Galaxea, Goniopora and others.
4. Score once on Assaf's 51 landscape rows, after every choice is fixed. Expect domain shift (other cameras, video frames, point patches).
5. Optional: ask the authors of Raphael et al. 2020 and the 2026 competition study for their data (the lead's decision).

## Where we stand

- **Pipeline:**
  - CoralSCOP masks (run `iou60_sta55_pts32`): 44,211 masks.
  - Filters (area, aspect, containment, blur): **16,080** crops kept.
  - BioCLIP-FT zero-shot over the **20 hard genera** with `taxonomy_v1` prompts; confidence = softmax(100 · cosine).
  - Since December: Favia merged into Dipsastraea, look-alike groups, and the gatekeeper (2026-12-14), which answers 70.9% of crops; the expert landscape rows go from 34 to 35 exact (1 set aside, 15 wrong). See `docs/output_decisions.md`; the October numbers below are the baseline's.
- **Baseline files:** `<run>/predictions/finetuned-bioclip__taxonomy_v1__hard20__all.parquet` and `<run>/features/finetuned-bioclip__masked.npz` (16,080 × 512).
  - Mean confidence 0.494; 25.8% of crops at 0.85 or more.
- **Expert test set** (`assaf_expert_test_set.csv`): 77 rows, 67 on landscape photos and 10 on portrait photos.
  - The v1 run got **36/54 = 66.7%** on crops whose genus is in the label set (95% interval 53-78%).
  - **The baseline gets 34/51 = 66.7% on the landscape rows**, identical to v1 (no prediction changed).
  - The 10 portrait rows can't score it: Assaf labeled the legacy crops, which were cut from the wrong place.
  - Error structure (from the review's matrix):
    - 13 of 23 errors are the massive / merulinid complex (Dipsastraea alone 6 of 7 wrong);
    - 5 are soft corals with no class;
    - 5 are other.
- **Strengths:** the model is reliable on distinctive genera (Acropora, Platygyra, Porites, Millepora, Montipora, Stylophora, Hydnophora, Echinopora, Pocillopora). They are 67% of colonies in the survey counts (2,463 of 3,659).
- **Biases** (baseline genus mix against the survey, the 20 genera only):
  - **over-predicted:** Pavona 15.1% vs 0.44% (34.5×), Leptastrea 5.5×, Montipora 3.7×, Porites 1.8×, Favia 1.6×;
  - **under-predicted:** Dipsastraea 0.14×, Galaxea 0.13×, Cyphastrea 0.28×, Platygyra 0.33×;
  - soft corals get forced into hard genera (Acropora precision 5/9 on the landscape expert rows, mostly because of them).
- **Known data defects, now fixed in code:**
  - the legacy code mis-cropped the 221 portrait photos (13%);
  - some expert labels were therefore given on mis-cut crops.

## Proposed plan (2026-10-14): gate → probe → agreement → blind evaluation

*Status 2026-12-14: the gate step is done (the gatekeeper, `coralid.gatekeeper`). The probe still lacks labels: no more expert labels will come, so it needs outside labelled data ("External labelled data" above).*

**Why it changed:** clustering the crops with an independent, reef-trained model (DinoVdeau) showed that the largest errors are **non-coral objects forced into a genus**: bare substrate as "Pavona", giant clams as "Lobophyllia". It also showed that the clusters follow growth forms (branching, brain) that the classifier also sees. Details: `docs/clustering_results.md`. The plan below combines the clusters, the classifier and a few hours of expert time.

| Step | What | Labels from | Cost |
|---|---|---|---|
| 0 | **Confirm cluster contents.** Assaf looks at one grid per DINO cluster (about 20) and names it: "substrate", "giant clam", "brain coral (Platygyra)", "branching, mixed", and so on. Only clearly pure clusters get a cluster-level label. | Assaf, from grids | Minutes per cluster |
| 1 | **Gate: coral or not.** A small classifier (logistic regression on DinoVdeau and/or BioCLIP features) with classes coral / substrate / giant clam / other, trained on the confirmed non-coral clusters and coral clusters. Rejected crops get "other" instead of a genus. | Step 0 | Code, CPU |
| 2 | **Genus: linear probe** (idea 4) on the BioCLIP embeddings (optionally with DINO features added). Trained on whole confirmed pure clusters (thousands of crops), plus crop-by-crop labels inside mixed clusters (branching genera, the massive complex). Grouped by photo. | Step 0, plus targeted crop labels | Code, CPU |
| 3 | **Agreement flag.** Accept a genus when the probe, the zero-shot model and the crop's confirmed cluster agree. Otherwise mark it "uncertain" for review instead of guessing. | — | Code |
| 4 | **Blind evaluation (idea 1.1):** about 300 crops, stratified by cluster and confidence, plus a random part, labeled blind by Assaf and never used for training. Report accuracy on accepted crops, the share rejected, and per-genus precision and recall, split by photo. | Assaf, blind | A few hours |

**Expected effect:**
- Most false Pavona and Lobophyllia disappear at the gate.
- Platygyra recall rises through the probe.
- The remaining hard cases (the massive complex, branching genera) are flagged, not guessed.

**Limits:**
- Clusters give growth form, not genus.
- A cluster label is only as good as the cluster's purity.
- "Reliable" is claimed only from step 4.

**Ideas below that fold into this plan:**
- 1 (step 4);
- 2 (crop quality: blurred and edge-cut crops can join the gate's "other");
- 3 (step 1);
- 4 (step 2);
- 5 (calibration: re-measure Pavona after the gate before correcting any prior);
- 6 (taxonomy: ask Assaf about the brain-coral and branching clusters in step 0).

## Decided and done (2026-12-07)

- **Favia is merged into Dipsastraea** (`merges` in `configs/genera.yaml`): Favia's probability is added to Dipsastraea's after scoring, and the survey counts are merged the same way. Expert set, landscape rows: 34/51 → 36/51, nothing broken.
- **Look-alike groups** (`groups`, cut-off 0.10 fixed in advance): `group_or_genus` is the group (`massive`: Dipsastraea, Favites, Goniastrea, Leptastrea, Cyphastrea; `lobophylliid`: Acanthastrea, Lobophyllia) when the top genus is in it and leads the next member by less than 0.10. 11.3% of all crops get a group answer; none of the 51 expert rows does, because that set holds confident crops only (see `agent_memory/assaf_review_confusion_matrix.md`). **Changed 2026-12-14 (lead: the output must be a genus):** the genus stays the answer and the close call is flagged (`uncertain`, `uncertain_group`; `group_mode: flag`).
- **Square-padded crops** (`crops.square_pad`): the CLIP preprocessing centre-crops the long side, and 45% of kept crops lose over a quarter of it. The option pads to a square first; it writes its own `..._square` files. **Tried 2026-12-10, rejected**; the option was removed on 2026-12-11 (commit 1199539 has it): on the 1,200 photos done (70%, 11,756 crops; 45 of the 51 landscape expert rows) it scored 26/45 against the baseline's 31/45, with 5 rows broken and none fixed (27 against 33 after merge and groups: 2 fixed, 6 broken). Acropora rose from 13.8% to 21.1% of crops; the top genus changed on 44% of crops. The padded black margin likely reads as background to a model fine-tuned on centre-cropped reef images. The remaining 30% was not run.
- **WoRMS-family prompt sets** (`worms_v1`, `reefnet_v1` in `configs/genera.yaml`; `coralid.label_free`). **Tried 2026-12-11, no gain.** Rule fixed in advance: the set whose genus mix is closest to the survey (total variation distance), only if it beats `taxonomy_v1`. Distances: taxonomy_v1 0.396, worms_v1 0.395, reefnet_v1 0.438. Expert landscape rows after merge and groups: 36, 36 and 37 of 51 (reefnet_v1 fixes IMG_8930 #0, breaks none). The rule picks worms_v1 by 0.001, which is noise; `taxonomy_v1` stays the default. The planned selection set, ReefNet's Al-Wajh test set, was withdrawn by ReefNet on 2026-11-14 and was not used.
- **Non-coral gate** (`coralid.gate`: 15 named distractors scored next to the genera, "other" when their summed probability exceeds 0.5). **Tried 2026-12-11, rejected as specified.** At 0.5 it sends 46% of all crops to "other", 52% of the substrate cluster (8) but also 45% of the other clusters, and 6 of 54 in-set expert hard corals (11%); it catches 4 of 5 soft-coral rows. Diagnostic at stricter cut-offs (0.8 / 0.9 / 0.95): giant clams (cluster 14) 94 / 92 / 91%, other clusters 14 / 10 / 8%, substrate 5 / 1 / 0.4%. So the prompts separate giant clams and soft corals, not substrate. Not tried: a gate with the giant-clam distractor only.
- **DinoVdeau's own classifier head as a non-coral filter** (`coralid.explore.dino.DinoVdeauClassifier`, `coralid.explore.head`). **Tried 2026-12-11: open, promising on real labels.** The head loads strictly and reads whole photos sensibly; its backbone is plain DINOv2-large. Against the October clusters (substrate = cluster 8) it looked weak (AUC 0.65-0.72), but on the expert set it flags 1 of 54 confirmed hard corals and separates the soft-coral and unidentifiable rows from the hard corals with AUC 0.84 (masked crop, non-coral margin = best non-coral class minus best coral class). The clusters are a poor yardstick. How much substrate it catches needs a coral / not-coral audit of about 200 crops. A visual check by a reviewer (92 answers, non-expert) found that the non-corals are mostly dead coral and giant clams, that the margin separates them from corals with AUC 0.80 (0.87 within the coral clusters), that margin 0 flags 59% of corals (the cut-off must come from labels), and that it fails on blurred living corals. Details: `docs/agent_memory/sessions/2026-12-11_dinovdeau_head.md`, `docs/experiments/2026-12-11_dinovdeau_label_check/README.md`.
- **`rescore(cfg)`** scores saved features with another prompt set on CPU: the route for prompt changes (next: a WoRMS-family prompt set, chosen on Al-Wajh, not on the expert set).
- Code: `coralid.postprocess` (`finalize` = merge + groups). Session: `agent_memory/sessions/2026-12-07_label_free_round1.md`.

## Proposed (2026-12-06): a label-free plan

*Proposed, not decided. Working assumption: no new expert labels will come. The existing expert set (`assaf_expert_test_set.csv`) stays usable, but only as a fixed test: nothing is trained or tuned on it. Sources and what was verified: `docs/agent_memory/sessions/2026-12-06_literature_sweep_label_free.md`.*

**Why:** steps 0 and 2 of the plan above need new expert labels, and step 4 shrinks to the existing set (51 scorable landscape rows, 1-7 crops per genus: too few to train on, and training on them would use up the only test). Step 3 (agreement flag) has no known error rate even with labels, because the probe, the zero-shot model and the clusters share the same embeddings.

| Step | What | Needs | Cost |
|---|---|---|---|
| 1 | **Label space.** Merge Favia into Dipsastraea (prompts and survey counts). Add named non-coral prompts, 3-5 phrasings each, summed into `p_other`: Xenia, Heteroxenia, Ovabunda, Sinularia, Sarcophyton, Lobophytum, Rhytisma, Litophyton, Cladiella (Red Sea soft corals), giant clam (Tridacna), sand, rubble / bare rock, turf algae, crustose coralline algae, sponge. Named, in-domain distractors are preferred over generic negative vocabularies, which reject true classes near the boundary. | Code only | Seconds: re-score the saved embeddings |
| 2 | **Gate.** The team (no expert) marks only plainly non-coral clusters: 8 (substrate), 14 (giant clams), and whichever of the six unviewed Pavona-led clusters (0, 9, 10, 11, 12, 15) are substrate. Logistic regression on the core members (closest half to the centroid), combined with `p_other`. | A few hours of team viewing | Seconds, CPU |
| 3 | **ZLaP label propagation** (Stojnić et al., CVPR 2024) on the gate-passed crops: kNN graph of the saved 512-d BioCLIP-FT embeddings plus one text node per class; defaults k=5, γ=5, α=0.3. Preferred over TransCLIP, which assumes balanced classes (StatA, CVPR 2025, reports such methods losing zero-shot robustness on skewed data). | Code only; the official code needs cupy / faiss, so a T4 or a scipy rewrite | Minutes (estimate) |
| 4 | **External check on ReefNet Al-Wajh** (Red Sea, CC BY-NC-SA 4.0, 1.3K images, 4,624 expert points). Run our pipeline on its images and match masks to points: labeled colony crops for the 11 genera it shares with `hard20`. Compare variants 1-3, fit one temperature, and set an ATC threshold to estimate accuracy on our crops. It has none of Dipsastraea, Favia, Platygyra, Pavona, Leptastrea, Cyphastrea, Hydnophora, Acanthastrea, Millepora. | T4 | One segmentation run on 1.3K images |
| 5 | **Grouped output** (replaces the agreement flag): a visual group label (e.g. "massive, polygonal corallites") when the top genus is in the massive complex and its margin over the other members is small. Group by appearance, not family: Leptastrea and Acanthastrea are not merulinids (check in WoRMS). | Code only; group names agreed once with the ecologists | Seconds |

**Checks** (report all for every change; never tune to the check that judges it):
- **the expert set as a fixed test:** for each change, the scorable rows it fixes and breaks (51 landscape rows), where the 5 soft corals and the 16 unidentifiable crops go, and a paired McNemar test. Overall, only about a 17-point change is statistically clear. Leave out the 10 portrait rows (labeled on mis-cut crops). It is the only local test of the massive complex: count how many of its 13 complex errors become correct group calls in step 5;
- genus mix against the survey and the Eilat monitoring dominants (Acropora, Montipora, Stylophora, Goniastrea, Echinopora): Pavona should fall toward 0.44%, Dipsastraea rise from 0.14×;
- clusters 8 and 14 sent to "other" (should approach 100%); branching and brain-coral clusters sent to "other" (should stay near 0%);
- team spot checks: 50 random "other" crops and 50 accepted crops, coral or not;
- Al-Wajh macro recall over the 11 shared genera (step 4), and an ATC accuracy estimate learned on Al-Wajh, compared with the measured expert-set accuracy.

Settings that need tuning (temperature, the group margin) are fixed in advance or set on Al-Wajh, never on the expert set. ZLaP keeps the paper's defaults.

**Not claimable with the labels we have:** a per-genus accuracy, an overall gain smaller than about 17 points as significant, per-site proportions with confidence intervals.

**Drop:** per-genus logit bias toward the survey prior (idea 5; it would also remove our only check on the genus mix) and per-genus thresholds. For per-site proportions, use plain classify-and-count; adjusted counts and EM made coral-survey estimates worse when appearance shifted between sites (Beijbom et al., "Quantification in-the-wild").

**If labels appear later, in this order:** settle idea 1.5 (per colony or per site) first; time one labeling session (CoralNet experts took about 1 minute per image for 10 points, so a few hours may mean 1,000+ labels); sample photos, not crops, with recorded inclusion probabilities; a zero-shot-initialised probe (CLAP-style) with cross-fitting; PPI++ (`ppi_py`) with standard errors by photo for site proportions; the native-resolution tiling test once about 40 massive-complex crops are labeled. On ReefNet's Red Sea test, BioCLIP 2 with 5 labels per class scored below zero-shot, so expect no gain below about 10 per genus.

## Suggested priority

*The list below predates the proposed plan above (2026-10-14), which now sets the order.*

| # | Idea | Why first | Needs |
|---|---|---|---|
| 1 | A bigger, better evaluation set | Today's set can't show a gain under about 10 points | Assaf's time |
| 2 | A real crop-quality gate (blur) | Unidentifiable crops looked blurred and passed (7 of the 16 were mis-cuts; check the other 9) | Code + existing labels |
| 3 | A reject / "other" outcome | Soft corals and junk inflate false positives | Code |
| 4 | Linear probe on the embeddings | The standard big jump over zero-shot once labels exist | Labels from #1 |
| 5 | Calibration and prior correction | Fixes Pavona over-prediction; makes thresholds mean something | Labels from #1 |
| 6 | Taxonomy decisions with Assaf | Favia vs Dipsastraea, grouping the massive complex | 30 min with Assaf |
| 7 | Resolution: patches for massive corals | Corallite detail is lost at 224 px | GPU, code |
| 8 | Prompt and backbone comparison, done properly | Earlier comparisons used 842 non-representative crops | GPU |
| 9 | Segmentation: audit, then cheap knobs, then sweeps | Not the visible error source yet; audit first | Analyst time, then GPU |

## 1. Measurement first

**1.1 A larger, stratified expert set.**
- **Size:** about 300 crops from the new baseline.
  - About 12-15 per *predicted* genus, random within each genus rather than the most confident. This measures precision.
  - Plus a purely random sample. This measures recall and the real genus mix.
- **Review conditions:** blind (no prediction shown), with correct crops.
- **Record a reason when a crop is unidentifiable:** blurry, partial colony, several colonies, not coral, other. Those reasons feed ideas 2 and 9 directly.
- Already on the project's horizon ("~300 crops, 12-15 per genus" in `docs/agent_memory/project_context.md`).

**1.2 Re-review the expert crops from portrait photos.**
- Assaf saw mis-cut crops for these: 10 rows, listed in `<run>/reports/portrait_impact_2026-10-12/expert_portrait_rows.csv`. Re-show them, correctly cut.
- **7 of the 10 are "unidentifiable"**, against 9 of 67 on landscape photos (one-sided Fisher p = 0.0004). Two of them got the same legacy probability vector, most likely from an empty crop. The bad cut, not blur, explains these 7.

**1.3 Calibrate the non-expert analyst against Assaf.**
- About 40 crops labeled by both people.
- If they agree at roughly 90% or better on a genus or task, the analyst can do that labeling and save Assaf's time.
- The blind Millepora review (idea 10) is the first instance.

**1.4 Standard report for every experiment.**
- Accuracy and per-genus precision and recall, with intervals.
- Paired comparison on the same crops (McNemar), which is more sensitive than separate intervals.
- Broken down by photo orientation, crop size and confidence.
- The genus mix against `ground_truth_genus_counts.csv`.

**1.5 Settle the end goal with the ecologists.**
- **Option A, a label per colony:** per-crop accuracy matters.
- **Option B, genus proportions or counts per site:**
  - per-crop errors can be corrected in aggregate (adjusted classify-and-count with the confusion matrix);
  - segmentation (merged or split colonies) and the size filter matter much more.
- The answer changes the priorities of ideas 7 and 9.

## 2. Crop-quality gate (blur and size)

**Evidence.**
- With correct crops, the blur filter (Laplacian variance ≥ 80 on the masked crop) rejects only **117 of 16,197** candidates (0.7%). The threshold sits below the 1st percentile of kept crops (108; median 558).
- The mask's edge against the black background reads as sharpness, so blurry corals pass.
- The user reports that **most crops Assaf couldn't identify were simply blurred.**
- **But 7 of the 16 unidentifiable expert crops were mis-cut portrait crops** (see 1.2), and their correct cuts aren't unusually blurry by the current measure (10th-87th percentile).
  - That leaves **9 landscape crops** as the evidence.
  - First step, minutes: join them to the manifest's `sharpness` and look at them next to the 51 identified landscape crops.
  - If they are blurred, build the gate.
- **2026-12-11:** in the DinoVdeau label check, the 12 crops a reviewer called blurred sat at a median 70th percentile of the current sharpness measure (AUC 0.44, chance level): the measure does not see blur. Those 12 crops (`docs/experiments/2026-12-11_dinovdeau_label_check/answers_2026-12-11_final.csv`) plus Assaf's unidentifiable rows are a first labelled set for choosing a better measure. If not, find out what else makes a crop unidentifiable (partial colony, several colonies, distance) using the reasons recorded in 1.1.

**Ideas.**
- **Measure focus only on the coral:** inside an eroded mask, so the outline doesn't count; or on the unmasked crop.
- **Measure at the model's resolution.** Every crop is resized to 224×224:
  - large crops are shrunk (up to several times), which hides mild blur;
  - crops near the minimum size are enlarged, which exposes it.
  
  So measure blur after resizing, or make the threshold depend on crop size.
- **Compare focus measures:** Laplacian variance, Tenengrad (gradient energy), high-frequency energy (FFT or wavelet).
- **Photo-level blur.** Some whole photos are out of focus, and a per-photo score could gate all their crops.
- **Choose the measure and threshold from data:**
  - Assaf's unidentifiable crops are the positive class and his identified crops the negative class;
  - exclude the mis-cut portrait crops;
  - pick the threshold on the ROC curve;
  - then check the cost (crops dropped out of 16,080) and the benefit (accuracy on what remains).
- **A learned quality gate.** A small classifier on the BioCLIP embeddings (and/or focus features) predicting "identifiable vs not", trained on the expert's unidentifiable flags. It could also catch other junk: partial colonies, sand, shadows.

**Size filter interplay.**
- `MIN_AREA` 25,000 px (in the 2560 frame, about 0.5% of the photo, roughly 158×158 px) removes **24,754 of 44,211 masks (56%)**. It is the biggest filter.
- It excludes most small colonies. That's fine for per-colony labels, but a bias if counts per genus matter (1.5).
- Tune size and blur together. A small, sharp colony may be more identifiable than a large, blurry one.
- Minor: a pure-black photo pixel inside a mask counts as "not visible" in `visible_px`.

## 3. A reject / "other" outcome

**Evidence.**
- 5 of 59 identifiable expert crops are soft corals (Cladiella 3, Litophyton 1, Sinularia 1).
- With only 20 classes they land on Acropora, Porites or Millepora. Acropora precision would rise from 56% to about 83% if they were rejected.

**Ideas.**
- **Confidence or margin threshold:** below it, output "other / uncertain". Needs calibration first (idea 5).
- **Soft-coral prompts as distractors (prompts to write and compare; no such prompt set exists yet).** Score against the 20 hard genera plus prompts for the soft corals seen in the expert set (Cladiella, Sinularia, Litophyton). If a soft coral wins, output "other". The output stays 20 hard genera.
- **"Other" as a class in the linear probe** (idea 4), trained on soft-coral and non-coral crops.
- **Open-set check:** distance to the nearest genus prototype in embedding space.

## 4. Supervised linear probe on the embeddings

**What:** a logistic regression (or similar) on the saved 512-d BioCLIP-FT embeddings. `coralid.probe` implements it (notebook `04_supervised_probe`).

**How (Stage C's `probe.py` provides it):**
- labels joined by `(image_name, coral_id)`;
- cross-validation grouped by image, because crops from one photo are correlated;
- held-out evaluation only;
- class weights;
- no auto-accepted zero-shot labels for genera whose precision is unknown or low (Millepora).

**Expected:** usually a large gain over zero-shot once there are a few hundred labeled crops. Needs idea 1's labels.

**Variants:**
- **Few-shot prototypes:** class means of labeled embeddings, which work with very few labels.
- **Combine with zero-shot:** use zero-shot text embeddings as a prior for classes with few labels.
- **Active learning:** send Assaf the crops with the smallest margin, or with probe/zero-shot disagreement, next.

## 5. Calibration and prior correction

**Evidence.**
- Confidence is softmax(100 · cosine) for every backbone, so a threshold such as 0.85 is arbitrary and not comparable across models.
- Several wrong predictions had confidence above 0.9.
- Pavona is 15.1% of the baseline's crops (2,425) vs 0.44% of the survey's colonies. The expert set has a single Pavona row, so its precision is unknown.
- At the other end, Dipsastraea is 0.14× and Platygyra 0.33× its survey share. Platygyra is right 5 of 5 times on the expert set, so its shortfall is missed colonies.

**Ideas.**
- **Temperature scaling** (one parameter) fitted on expert labels, which makes confidence meaningful.
- **Prior / bias correction:** subtract a per-genus bias from the logits so the predicted mix matches a prior (survey counts or the labeled sample). This directly targets Pavona over-prediction.
- **Per-genus thresholds** for auto-accepting labels, chosen from measured precision instead of one global 0.85.
- **Look at the Pavona predictions:** what the model calls Pavona (probably flat or encrusting textures), to understand the bias before correcting it.

## 6. Taxonomy decisions (with Assaf)

- **Favia vs Dipsastraea.** Most Indo-Pacific *Favia* were reclassified to *Dipsastraea* (2012-2016 revisions), yet the label set and the survey keep both. The model may be asked to separate what are now synonyms, and Dipsastraea is the worst genus (1 of 7 correct, errors spread across Favia, Leptastrea, Favites, Acanthastrea).
  - **Ask Assaf:** merge them? Which name for Red Sea specimens?
- **Group the massive / merulinid complex.** Dipsastraea, Favites, Goniastrea, Favia, Leptastrea, Cyphastrea and Acanthastrea/Lobophyllia cause 13 of 23 errors.
  - Option: hierarchical output. A group label when the genus is uncertain, the genus when confident. Ecologists may accept the group level.
- **Taxonomy prompt version (a prompt set to write and compare; it does not exist yet).** `taxonomy_v1` files the genera under older families (e.g. Faviidae). A version that follows the current classification (Merulinidae, incertae sedis) would be a new, versioned prompt set in `configs/genera.yaml`. The best choice depends on BioCLIP's training text and must be measured (idea 8).

## 7. Resolution and crop design

**Evidence.**
- Massive corals are told apart by corallite structure (walls, size, spacing).
- A whole colony crop is shrunk to 224 px, which erases exactly that detail.

**Ideas.**
- **Patch / tile classification:** classify several patches inside the mask at native resolution and aggregate (mean of probabilities, or of embeddings). Likely most useful for the massive complex.
- **Multi-scale input:** whole-colony crop plus zoomed texture patches.
- **Background treatment:** compare masked-on-black (today), the bbox crop with context, and a blurred or grey background. The black outline may also bias the model.
- **Test-time augmentation:** flips and small rotations, averaged.

## 8. Prompt and backbone comparison, done properly

- **Earlier comparisons can't be trusted:**
  - all used the same 842 crops from the 50 densest images (not representative);
  - two of the six used an older 10-genus label set;
  - none was scored against the expert set.
- **Redo the comparison on the new baseline's crops, scored with the standard report (1.4):**
  - prompt formats: `taxonomy_v1` (and any new taxonomy set from idea 6), descriptive, common, ensemble;
  - backbones: BioCLIP-FT, BioCLIP-2, SigLIP-2 (with its own logit scale and bias, not ×100 softmax).
- Every run records its configuration in a `*.meta.json` sidecar, so results stay comparable.

## 9. Segmentation

**Why not first.** The visible errors are mostly classification errors, and there is no segmentation ground truth. A SAM rerun also costs hours of GPU and changes `coral_id`s, which breaks the link to existing labels until they are re-matched by mask IoU.

**Order:**
1. **Mask-quality audit** (analyst, 1-2 h). About 100 random kept masks, each tagged: one whole colony / fragment / several colonies merged / not coral. If roughly 85% are whole colonies, segmentation isn't the bottleneck. Otherwise this becomes the yardstick for comparing settings.
2. **Cheap knobs on the existing masks** (minutes each, no SAM rerun):
   - **Containment rule:** today it keeps the *smaller* mask, so a colony can lose to its own fragment, and the fragment may then be rejected as blurry, losing the colony entirely. Try keeping the larger mask, or IoU-based de-duplication.
   - **`MIN_AREA`:** see idea 2.
   - **CoralSCOP's own coral/background score** (`cate_preds`) and its per-mask feature vector (`fc_features`). Both are computed and then discarded. Use the score as a filter and the features as extra classifier input. Stage C's segmentation module can keep them behind a config flag.
3. **SAM sweeps, only if the audit shows real problems.** On `data_50`, scored with the audit tags:
   - `points_per_side` 48-64 for small colonies;
   - `pred_iou_thresh` / `stability_score_thresh` if merges or fragments dominate.
   
   Re-match existing labels by mask IoU before adopting a new run.

Minor: SAM's bbox is one pixel short (`w = right - left` on inclusive indices); the 5% padding hides it.

## 10. Millepora

- **There is no valid Millepora precision figure.** An earlier check was made on the predictions of a pipeline that is no longer used, by a non-expert who saw the model's answer; it is discarded and no number from it is evidence.
- **The blind review redoes it on the 20-genus baseline** (notebook `03_expert_review`, on hold, `coralid.genus_audit`):
  - drawn only from `<run>/predictions/finetuned-bioclip__taxonomy_v1__hard20__all.parquet`; the export refuses unless its meta file says label set `hard20` and the config's model and prompt set, and the source is recorded in the answer key (scoring stops if the baseline was made again);
  - blind and mixed with non-Millepora crops;
  - sampled across confidence levels;
  - `actual_genus` recorded for every "no";
  - about 40 crops double-labeled by Assaf, to measure how well the analyst agrees with him.
- **Likely confusers to watch:** Echinopora, Seriatopora, Pavona, and the soft corals of the expert set (Cladiella, Sinularia, Litophyton). With the 20-genus label set and no reject option, soft corals may land on Millepora.

## 11. Exploring embeddings

Embeddings and clustering (DINO features, K-Means, HDBSCAN, maps) are a separate direction that the pipeline never depends on: see [`exploration_embeddings.md`](exploration_embeddings.md).
