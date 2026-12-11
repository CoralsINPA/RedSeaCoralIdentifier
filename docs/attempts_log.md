# Attempts log

Every approach tried on this project, successful or not, newest first, with its result, its status and where the code and the details are. **Read this before trying something: it may have been done.** Add an entry for every new attempt, including failed and abandoned ones, and keep the status up to date.

Conventions: "expert landscape rows" = the 51 in-set rows of `assaf_expert_test_set.csv` on landscape photos, a fixed test that nothing is tuned on. `<run>` = Drive `CoralsMasking/results_all/iou60_sta55_pts32`. Code of one-off Colab cells is in `docs/experiments/<date>_<topic>/` (see its README).

Dates marked "before 2026-09" predate the project memory (exact dates unknown).

Status words: **adopted** (in the pipeline), **rejected** (tried, did not work, do not repeat without a new reason), **open** (result not settled), **in progress**, **blocked**, **excluded** (not to be used as a reference).

## Non-coral detection (giant clams, substrate, dead coral, soft corals)

| Date | Attempt | Result | Status | Code | Details |
|---|---|---|---|---|---|
| 2026-12-11 | **DinoVdeau head, visual check by a reviewer** (non-expert). 88 crops (cluster sample + expert unidentifiable) on a review page: is it a living coral, do the head's labels fit? | 92 answers: 32 coral, 45 not (37 dead coral, 8 clams), 15 unsure. Margin AUC 0.80 on the cluster sample, 0.87 within coral clusters; margin 0 flags 59% of corals, so the cut-off must come from labels. Weak on blurred living corals. Head beats the clusters (53 vs 48 of 62); coral clusters hold much dead coral. The pipeline's sharpness does not see the crops she called blurred (AUC 0.44). | done; head open (promising for dead coral / clams) | `docs/experiments/2026-12-11_dinovdeau_label_check/` (`build_gallery.py`, `review_page.html`, `summarize.py`, `items_103.json`, `answers_*.csv`) | that folder's README |
| 2026-12-11 | **DinoVdeau head on the expert set** (round 4, step 1b). Margin = best non-coral class minus best coral class; cut-offs from the cluster sample. | Flags 1 of 54 hard corals; soft + unidentifiable vs hard corals AUC 0.84 (masked crop), 0.64 (bbox), 0.70 (blurred surroundings). Almost no substrate in the expert set, so substrate catch unmeasured. | open | `coralid.explore.head`; Colab cell not recovered (see `docs/experiments/2026-12-11_dinovdeau_head/round4_scratch.py` header) | `sessions/2026-12-11_dinovdeau_head.md`; Drive `<run>/reports/dinovdeau_head_expert_2026-12-11/` |
| 2026-12-11 | **DinoVdeau head against the October clusters** (round 4, steps 1-2). Head rebuilt from SeatizenDOI's `create_head`; 365 crops (150 substrate cluster 8, 65 clams cluster 14, 150 other clusters) x 3 crop formats. | Head loads strictly (after mapping transformers-5 attention names); backbone = plain DINOv2-large. AUC substrate vs other clusters 0.645 / 0.685 / 0.717; clams 0.70-0.76. Misses the pre-set bar (80% of cluster 8 at 5% of other clusters). The clusters turned out to be a poor yardstick (see the two rows above). | superseded by the rows above | `coralid.explore.dino.DinoVdeauClassifier`, `coralid.explore.head`; `docs/experiments/2026-12-11_dinovdeau_head/round4_scratch.py` (partial) | `sessions/2026-12-11_dinovdeau_head.md`; Drive `<run>/reports/dinovdeau_head_2026-12-11/` |
| 2026-12-11 | **Distractor-prompt gate** (round 3): 15 non-coral text prompts next to the 20 genera with BioCLIP-FT; "other" when p_other > 0.5 (fixed in advance). | Sends 45.7% of all crops to "other", 6 of 54 expert hard corals. Giant clams 98.5%, substrate 52%, other clusters 45%: does not tell substrate from coral. | rejected (kept for a giant-clam-only test) | `coralid.gate`, `coralid.label_free.round3_report`; diagnostic cell `docs/experiments/2026-12-11_label_free_round3/p_other_diagnostic.py` | `sessions/2026-12-11_label_free_round3.md` |
| 2026-10-14 | **DINO clustering of all kept crops** (exploration). K-Means 20 on 16,080 crops. Features labelled "DinoVdeau-large" are really DINOv2-large (found 2026-12-11). | Cluster 8 = bare substrate / dead coral (12 crops viewed), cluster 14 = giant clams (65 crops). Most other clusters were never looked at; the 2026-12-11 review found much dead coral inside the "coral" clusters. | open (a poor coral / not-coral stand-in) | `coralid.explore` (`embed`, `clustering`, `analysis`), `notebooks/explore/embeddings.ipynb` | `docs/clustering_results.md`; Drive `<run>/reports/embeddings_dinovdeau-l__masked_square_2026-10-14/` |

## Genus accuracy (label-free, expert set as fixed test)

| Date | Attempt | Result | Status | Code | Details |
|---|---|---|---|---|---|
| 2026-12-11 | **Al-Wajh external test** (ReefNet's Red Sea set). | ReefNet withdrew it on 2026-11-14; not taken from git history (needs the authors' permission). | blocked | none | `sessions/2026-12-11_label_free_round3.md` |
| 2026-12-11 | **WoRMS-family and ReefNet-style prompt sets** (round 3), scored on saved features with `rescore`. | taxonomy_v1 36/51, worms_v1 36/51 (0 fixed / 0 broken), reefnet_v1 37/51 (1 / 0) but further from the survey mix (0.438 vs 0.396). | rejected (taxonomy_v1 stays) | `configs/genera.yaml` (`worms_v1`, `reefnet_v1`), `coralid.baseline.rescore`, `coralid.label_free` | `sessions/2026-12-11_label_free_round3.md`; Drive `<run>/reports/label_free_round3_2026-12-11/` |
| 2026-12-10 | **Square-padded crops** (round 2): pad the crop to a square with black instead of CLIP's centre crop. | On the 45 landscape rows reached: 26/45 vs 31/45, 5 broken, 0 fixed; Acropora inflated 13.8% to 21.1%. Run stopped at 70% (Colab dropped). | rejected; option removed | removed in e901516; the code is in 1199539 (`crops.square_pad`) | `sessions/2026-12-10_square_pad_result.md` |
| 2026-12-07 | **Favia merged into Dipsastraea; look-alike groups** (round 1), group cut-off 0.10 fixed in advance. | 34/51 to 36/51 (the merge), nothing broken; Dipsastraea share 0.8% to 13.6% (survey about 11%). Groups: 11.3% of crops, none of the expert rows. | adopted | `coralid.postprocess`, `configs/genera.yaml` (`merges`, `groups`) | `sessions/2026-12-07_label_free_round1.md` |
| 2026-12-06 | **Literature sweep** for a label-free plan. | Proposed plan (label space, gate, ZLaP, Al-Wajh, grouped output). ZLaP and BioCLIP 2 not tried: round 3 showed no headroom to justify them. | done (plan partly run) | none | `sessions/2026-12-06_literature_sweep_label_free.md`, `docs/algorithm_ideas.md` |

## Crop quality (blur)

| Date | Attempt | Result | Status | Code | Details |
|---|---|---|---|---|---|
| 2026-12-11 | **Blur measures inside the eroded mask** (`coralid.focus`: Laplacian variance at full size and 224 px, Tenengrad, Laplacian / contrast, high-frequency ratio, whole-photo and relative versions; logistic regression), on 1,534 crops of the labelled photos + 1,422 of 150 random photos. 12 blurred vs 77 other answers; Assaf's 54 hard corals held out. | Best: `lap_norm_224` AUC 0.79 (0.65-0.91); no combination beats it; head's Blurred class 0.51-0.62. Cut at 0.055 (2 of 54 hard corals): catches 3 of 12 blurred, flags 12% of random crops, Millepora / Porites 21-24% vs Acropora 5% (texture). Tail < 0.016: 1% of crops, all heavily blurred, no hard coral. | adopted 2026-12-11 (approved): flag (route to unidentifiable), not filter; `coralid.focus.route_blurred`, branch `feat/blur-flag`; wired into `02_zero_shot` (runs once the full focus table exists), not yet run on the full set; decision record `docs/blur_filter.md` | `docs/experiments/2026-12-11_blur_measures/`, `coralid.focus` | that folder's README; `sessions/2026-12-11_blur_measures.md` |
| 2026-12-11 | **Does the pipeline's sharpness catch crops a reviewer calls blurred?** 12 blur-noted crops vs 80 others from the label check. | No: median sharpness percentile 70 vs 61, AUC 0.44. | done (see the row above) | `docs/experiments/2026-12-11_dinovdeau_label_check/deeper.py` | that folder's README |
| 2026-10-11 | **Blur filter: masked-crop Laplacian variance >= 80** (from the legacy code); option `sharpness_crop: bbox` (threshold 150) added in Stage B, not used. | Removes 117 of 16,197 candidates (0.7%); the mask outline reads as sharp. 7 of Assaf's 16 unidentifiable crops were portrait mis-cuts, not blur. | in use, known not to work | `coralid.filters`, `configs/iou60_sta55_pts32.yaml` | `docs/algorithm_ideas.md` idea 2, `sessions/2026-10-12_baseline_run.md` |

## Pipeline and baselines

| Date | Attempt | Result | Status | Code | Details |
|---|---|---|---|---|---|
| 2026-10-12 | **20-genus baseline** (BioCLIP-FT zero-shot, taxonomy_v1 prompts, all 16,080 kept crops). | 34/51 = 66.7% on expert landscape rows, identical to legacy. Pavona 15.1% of crops vs 0.44% in the survey. | adopted (the reference) | `coralid.baseline`, `notebooks/02_zero_shot.ipynb` | `sessions/2026-10-12_baseline_run.md` |
| 2026-10-11 | **Parity with the legacy notebooks.** | Exact on landscape photos (773/773). Legacy code mis-cut every portrait photo (221 of 1,714). | done | `coralid.parity*`, `notebooks/parity_check.ipynb` | `sessions/2026-10-11_parity_run_1.md` |
| 2026-10 | **Old Millepora audit** (made on V2 predictions, analyst saw the model's answer). | Discarded; to be redone blind from the 20-genus baseline. | excluded | `notebooks/legacy/Millepora_Analysis.ipynb` (history) | `CLAUDE.md` Key facts |
| before 2026-09 | **V2 (iteration 3): 24-genus pipeline.** | Never scored on the expert set. | excluded (2026-10-11) | not in `coralid`; Drive `v2_pipeline/` (archived) | `sessions/2026-10-13_detach_exploration_remove_v2.md` |
| before 2026-09 | **v1 (iteration 2): zero-shot BioCLIP-FT, 20 genera** (`weak_classification.ipynb`). | 36/54 = 66.7% in-set on the expert CSV. Errors: massive merulinid complex, soft corals, Pavona over-prediction. | superseded by the baseline | `notebooks/legacy/weak_classification.ipynb` | `agent_memory/assaf_review_confusion_matrix.md`, `agent_memory/pipeline_history.md` |
| before 2026-09 | **Iteration 1: DINOv2 clustering of all 44,211 masks** (with mis-cut portrait crops). | "No genus separation". | superseded | `notebooks/legacy/CoralMasking.ipynb` | `agent_memory/pipeline_history.md` |

## Ideas not tried yet

- A visual purity check of the October clusters (does cluster 8 hold only substrate, what do the never-viewed clusters 0, 9-12, 15 hold), like the DinoVdeau label check. Suggested 2026-12-11.
- A giant-clam-only gate (distractor prompts or the head's classes).
- A coral / not-coral audit of about 200 crops stratified by cluster and the head's margin, with answers live coral / dead coral / giant clam / other / too blurred (the label check above is a first, smaller version). Would also give labels to pick the head's cut-off and a blur measure.
- A working blur gate: focus measured inside an eroded mask or at the model's 224 px, Tenengrad or FFT energy, chosen on labelled blurred crops (`docs/algorithm_ideas.md` idea 2).
- Ask Assaf whether dead coral should be excluded (does the survey count only living colonies?).
- Everything else, with evidence and cost: `docs/algorithm_ideas.md`.
