# Agent memory

This folder holds project memory and conclusions that should outlive a single agent session: who is involved, what has been tried, what the expert reviews showed, and what each session concluded. It doesn't replace the code docs. `CLAUDE.md` covers the repo and Drive layout, and `docs/organization_plan.md` covers the refactor.

## Read order

1. **Current understanding** (below): the short version, updated every session. **`docs/attempts_log.md`** lists every attempt (successful or failed) with its status and code; read it before trying something.
2. `sessions/`, newest first: what each session did, verified and concluded.
   - `sessions/2026-12-16_rethink_genus_research.md`: research only, nothing run. Why BioCLIP misnames clear massive corals, tested against the record and the literature; ranked directions: correct for ReefNet's training mix (logit adjustment, CPU), give the model the input it was trained on (context squares and ReefNet's normalisation, T4; texture patches dropped, they repeated the stopped window idea), build a yardstick before choosing (CoralscapesV2 go/no-go, blind growth-form check); Eilat expert labels for the massive complex is the lead's call. Doc: `docs/research/2026-12-16_rethink_genus.md`; plan with rules and expectations: `docs/experiments/2026-12-16_genus_plan/README.md`.
   - `sessions/2026-12-16_pavona_and_coralscapes_classifier.md`: Pavona set aside below 0.95 (adopted); answer rules, the Pavona look and the none-of-these regression (rejected); the CoralscapesV2 classifier (A, B, C; +47 points on its test sites, nothing on Assaf's set: not adopted); lessons on working with the lead.
   - `sessions/2026-12-07_label_free_round1.md`: Favia merge, look-alike groups, square-padded crops, rescore; how the expert crops were chosen.
   - `sessions/2026-12-14_usable_classifier.md`: the usable-crop classifier, its (non-blind) test, the mask check, Assaf's set, adoption as the gatekeeper; lessons on labelling load.
   - `sessions/2026-12-14_blind_check.md`: the blind check of the output and the blur classifier's result.
   - `sessions/2026-12-13_noncoral_full_run.md`: the non-coral call on all 16,080 crops (20.1% not_coral, expert 36 to 35 + 1 not_coral, genus-mix gap 59.8 to 56.2 points); the blur classifier proposed with its rules fixed before training.
   - `sessions/2026-12-12_noncoral_and_genus.md`: the non-coral call in the pipeline (partial full-run scoring), Pavona as a blur fallback, the genus plan without new expert labels; handoff `docs/handoff_2026-12-12.md`.
   - `sessions/2026-12-11_coral_audit.md`: the 120-crop audit (model-drafted, checked answers), the DinoVdeau line 0.58, the blur line rejected.
   - `sessions/2026-12-11_dinovdeau_head.md`: DinoVdeau's head as a non-coral filter: weak against the clusters, AUC 0.84 on the expert set's real labels; a reviewer's visual check (92 answers) gives margin AUC 0.80-0.87, mostly dead coral and clams, weak on blurred corals; the blur measure misses blur.
   - `sessions/2026-12-11_label_free_round3.md`: WoRMS prompts no gain; distractor gate rejected (catches giant clams only); Al-Wajh withdrawn.
   - `sessions/2026-12-10_square_pad_result.md`: square padding rejected (26/45 vs 31/45 on the expert rows it reached); running Colab from another Google account.
   - `sessions/2026-12-06_literature_sweep_label_free.md`: literature sweep on the ten plan questions, redone under the assumption of no new expert labels (the existing set is kept as a fixed test); a proposed label-free plan (label space, gate from obvious clusters, ZLaP, an external check on ReefNet's Red Sea Al-Wajh set, grouped output), what was verified and what was not read.
   - `sessions/2026-10-13_detach_exploration_remove_v2.md`: V2 and the old Millepora audit excluded; embeddings and clustering detached into `coralid.explore`; the notebooks renumbered 01-04 plus `notebooks/explore/embeddings.ipynb`; the blind review now draws only from the 20-genus baseline and records its source; the provenance table of what `coralid` took from V2; the end-to-end run to ask the user for.
   - `sessions/2026-10-12_stage_C2.md`: Stage C2 (the five thin notebooks, the segmentation check of the real CoralSCOP, the README quickstart, the stale-clone fix of the bootstrap cell); dry-run on a synthetic Drive only; what each dry run covered and could not; the end-to-end run to do before `notebooks/legacy/` is deleted.
   - `sessions/2026-10-12_stage_C1.md`: Stage C1 (segmentation, DINO embeddings, probe, clustering, plots, the Colab setup and the full CLI); library code with synthetic tests, nothing has run on real data or a GPU yet; the Stage C2 plan.
   - `sessions/2026-10-12_baseline_run.md`: the 20-genus baseline on real data (expert set by orientation, genus mix against the survey, the portrait rows behind 7 of the 16 unidentifiable calls, the old Millepora audit against the baseline, which is discarded since 2026-10-13).
   - `sessions/2026-10-11_stage_B.md`: Stage B (orientation-aware parity, the 20-genus baseline job, portrait-impact report, review sheets and the Millepora re-analysis tools, early notebooks 03 and 04); nothing has run on real data yet.
   - `sessions/2026-10-11_stage_A2.md`: Stage A2 (zero-shot path, evaluation, resumable runner, the Colab parity notebook), what was verified, the real-data check that was skipped, and what to run next.
   - `sessions/2026-10-11_stage_A1.md`: Stage A1 of the refactor (packaging, tooling, core data modules), what was verified, and the bugs found but not fixed.
   - `sessions/2026-10-11_parity_run_1.md`: first Colab parity run (portrait photos, expert CSV vs matrix).
   - `sessions/2026-10-11_code_review_and_org_plan.md`: full code read, organization plan, user decisions.
3. The snapshots, for background:

| File | What it is | Snapshot date |
|---|---|---|
| `project_context.md` | Goal, people, current state, plans | 2026-09-29 |
| `pipeline_history.md` | The three pipeline iterations and what was learned | 2026-09-07 |
| `assaf_review_confusion_matrix.md` | Results of Assaf's 78-crop review of the v1 pipeline | 2026-09-16 |

The snapshots were imported from the claude.ai project memory on 2026-10-11.

## Current understanding

**December 2026 (updated 2026-12-16, night). Start with `docs/handoff_2026-12-16_genus_plan.md`, then `docs/handoff_2026-12-16.md`; what the pipeline answers and why: `docs/output_decisions.md`. Branch `feat/classification` (no PR yet).**
- **Labelling set is now 500 crops (2026-12-23):** `labeling/label_set_2026-12-23/` on Drive extends the 200 of 2026-12-20 (same first 200, same numbers); `export-labels --extend`. See `sessions/2026-12-23_label_set_500.md`.
- **Meeting package (2026-12-20):** `docs/project_record.md` (all attempts, in code or not, why), `docs/final_pipeline.md` (the agreed pipeline; `python -m coralid final` / notebook 06, output on Drive `reports/final_2026-12-20/`), `docs/future_work.md` (labelling round first; Raphael et al. 2020 data request recommended; gatekeeper as a saved model). Labelling round ready: `export-labels` / notebook 07 and the page; 200-crop set on Drive. Handoff `docs/handoff_2026-12-20.md`.
- **Genus plan run, no candidate (2026-12-20):** step 1 (logit adjustment) failed stage 1 (K1 0.334 -> 0.255); steps 2-3 (ReefNet normaliser, context squares) stopped for good at parity on the stored CoralscapesV2 windows (42/50 same top genus; post-hoc near-tie check failed too): the model's answers flip on small image changes; S1 fragments: 18.2% of genus answers, genus mix 0.061 from the rest (bar 0.10), closed. Assaf's set never scored. Next: decision D (the lead's). `docs/handoff_2026-12-16_genus_plan.md`, `sessions/2026-12-20_genus_plan_runs.md`.
- **Genus plan approved and implemented (2026-12-16, night; nothing run yet):** step 0 code with tests (`coralid.logit_adjust`, `coralid.plan_metrics`, the `reefnet` normaliser and `preprocess_square` in `coralid.encoders`, `coralid.crops.context_square`); step 1 (logit adjustment, CPU) and steps 2-3 (ReefNet normaliser, context squares; two T4 sessions) have committed READMEs, scripts, a dry run and `notebooks/explore/genus_plan.ipynb`. ReefNet's normalisation values match the v1 PDF. Next: Drive access in Colab (the lead), then step 1; the T4 sessions wait for her go-ahead. `docs/handoff_2026-12-16_genus_plan.md`.
- **Genus rethink (2026-12-16, research only):** the strongest fixable causes are an input mismatch (ReefNet trained BioCLIP on 512 px point-centred patches; we feed whole masked colonies on black) and ReefNet's training mix (Acropora, Montipora, Porites, Pocillopora are 78% of its labels). Both are training-free to test, first on CoralscapesV2's stored regions. Assaf's set mostly holds confident crops, so it cannot show gains on the hard ones. ReefNet's paper normalised inputs with its own statistics; our checkpoint ships OpenAI's (untested). Proposed plan, in order: logit adjustment (CPU), ReefNet normalisation and context squares (T4), all judged first on CoralscapesV2: `docs/experiments/2026-12-16_genus_plan/README.md`.
- **Pipeline now:** ... -> Favia merge -> close calls flagged `uncertain` (genus kept) -> **Pavona answered only at P >= 0.95, else unidentifiable (adopted 2026-12-15)** -> gatekeeper (answers 70.9%) -> low-reliability flag. Assaf 35 / 1 / 15; Pavona 0.37% of answers (survey 0.4%).
- **Full-resolution windows closed (2026-12-16, option 2 of the classification plan):** 512 px windows fit only 10.4% of genus answers (bar 25%; colonies are small, median short side 289 px in the mask frame); cutting today's crops from the original photos would add 1.3x+ detail to only 3.7% (bar 20%). Every photo is 1.4-1.8x larger than the 2,560 px mask frame (a legacy GPU-memory shrink; CoralSCOP itself sees 1,024 px), but with today's crops BioCLIP barely loses by it. ReefNet's other models (BEiT, ViT, fine-tuned 8B VLMs) do no better than our BioCLIP on Al-Wajh in their paper. `docs/experiments/2026-12-16_full_res_patches/`.
- **CoralscapesV2 classifier not adopted (2026-12-16):** the mean of BioCLIP + logistic regression and DinoVdeau + 5 nearest neighbours gained +47 points on CoralscapesV2's own test reefs, but on Eilat it inflated Pocillopora (2.9% -> 8.3% vs survey 2.1%) and on Assaf's set fixed nothing and broke 2 answers. Transfer from another dataset to Eilat is the bottleneck; check it early.
- **Rejected 2026-12-15:** swapping unsure Pavona / Millepora answers for the runner-up (mostly wrong), a "none of these" regression (signal below the bar), a Millepora cut-off (no precision gain).
- **The lead cannot validate genus** (not an expert); genus evidence on Eilat is Assaf's set only (about 20 of its rows bear on the genera CoralscapesV2 covers).
- **Gatekeeper adopted (lead, 2026-12-14, later that day):** `coralid.gatekeeper`, one usable-crop classifier (DINOv2-L + DinoVdeau scores + blur + CoralSCOP mask scores + BioCLIP confidence; trained on 320 labels) decides which crops are answered, in place of the non-coral call and blur routing (kept for comparison). It answers 70.9% of the run; usable coral among answers 62.8% vs 55.8% on 200 fresh crops (descriptive, not blind); Assaf's set 35 exact / 1 set aside / 15 wrong. About a third of coral masks are partial, but masks are not the main source of junk: no re-segmentation. **Next is classification**: the 15 expert errors are clear corals misnamed.
- **Decisions earlier on 2026-12-14 (lead):** the non-coral call adopted provisionally, blur 0.055 kept, no blur classifier, Pavona / Montipora / Echinopora / Leptastrea answers flagged `low_reliability` (still applied). The first two were superseded by the gatekeeper the same day.
- **Blind check (2026-12-14):** 54.7% (48-61%) of genus answers fall on usable living hard coral (lead's blind labels, 200 fresh crops); the non-coral call adds +5 points but sets aside 13% of living hard coral (36% of its flags are living hard coral). Blur classifier: nothing cleared its bar; DINOv2-L embeddings are the best blur score seen (AUC 0.78-0.82 vs 0.69-0.77 for `lap_norm_224`), unconfirmed.
- **Non-coral call on the full run (2026-12-13):** DinoVdeau margin > 0.58 answers `not_coral` for 20.1% of the 16,080 crops; expert landscape 36 exact to 35 + 1 not_coral (IMG_7067#23, also blur-flagged), 15 wrong before and after; genus-mix gap to the survey 59.8 to 56.2 points, Pavona 12.9% to 11.2% (survey 0.4%). Recommended for adoption; the lead decides. The rest of the Pavona over-prediction is on blurred crops: a blur classifier on stored embeddings is proposed (`docs/experiments/2026-12-13_blur_classifier/`, rules fixed before training, awaiting approval).
- Label-free rounds: Favia merge + look-alike groups adopted (expert landscape 34 to 36/51, on main); square padding, WoRMS prompts and the distractor gate rejected; Al-Wajh blocked.
- Non-coral: DinoVdeau's own head (branch `feat/dinovdeau-head`) separates non-corals, mostly dead coral and giant clams (AUC 0.80-0.87 on reviewed crops, 0.84 on the expert set); its cut-off must come from labels. The October clusters are a poor yardstick.
- Blur: the old filter does not see blur; `lap_norm_224` (AUC 0.79) measured on all 16,080 crops; routing to "unidentifiable" (branch `feat/blur-flag`) flags 10.7%, leaves the genus mix unchanged; its line 0.055 was chosen on the expert set by mistake and is provisional.
- Coral audit done (120 random crops; answers model-drafted, checked by the lead; `docs/experiments/2026-12-11_coral_audit/`): DinoVdeau non-coral line margin > 0.58 (expert set: 1 of 54 hard corals, 9 of 16 unidentifiable), wired in as `coralid.noncoral` on 2026-12-12 (full-run margins still to score in Colab). Pavona acts as a low-confidence fallback for blurred and featureless crops. Genus work without new expert labels: see `docs/algorithm_ideas.md` ("Assets and evidence", "External labelled data", "Genus plan without new expert labels"); public Red Sea labels exist in Coralscapes (the Eilat fluorescence set was rejected: night dives). The audit's blur line (0.083) is unstable and costs 4 correct expert answers, so it is not adopted; 0.055 stays provisional. Next: a blur classifier on BioCLIP embeddings trained on the audit's 54 too-blurred answers.
- Largest open error: Pavona over-prediction (about 12% of crops vs 0.4% in the survey).

**October state (2026-10-13), still valid unless the December block above says otherwise:**

**Pipeline**
- **Decided 2026-10-11:** the final label set is the **20 hard genera**. The main line is the WC path: `weak_classification.ipynb`, BioCLIP-FT zero-shot over CoralSCOP masks from run `iou60_sta55_pts32` (44,211 masks, about 14,224 crops after filtering).
- **V2 is excluded (decided 2026-10-11, enforced 2026-10-13).** The 24-genus V2 pipeline, its outputs (Drive `v2_pipeline/`) and the Millepora audit made on its predictions are no longer a reference. Why: V2 scored 24 genera and was never scored against the expert set, and the audit was made on its predictions, so using either would mix pipelines. The code and the current docs refer only to `coralid` and, for provenance, to `weak_classification.ipynb` and `CoralMasking.ipynb` (`tests/test_no_v2.py` enforces it). The generic engineering that V2 also had (resumable runs, saving embeddings with the predictions, runner-up and margin columns, review sheets) is implemented independently in `coralid`; the table is in the 2026-10-13 session file.
- **Soft corals** still appear in the photos (about 8-12% of crops). The 20-genus classifier needs a reject or "other" outcome, and that is the first algorithm question.
- **The pipeline** is segment -> manifest (filters) -> zero-shot baseline -> evaluation and expert review -> linear probe (on the BioCLIP embeddings the baseline saves). Notebooks `01_segment_and_filter`, `02_zero_shot`, `03_expert_review`, `04_supervised_probe`. The probe (`coralid.probe`) joins labels to features on `(image_name, coral_id)`, cross-validates grouped by photo, reports held-out numbers only, and waits for labels: it never makes its own.
- **Embeddings and clustering are a separate exploration direction**, not part of the pipeline: the `coralid.explore` subpackage, `notebooks/explore/embeddings.ipynb`, the `explore-embed` command (`docs/exploration_embeddings.md`). No pipeline module imports it (`tests/test_structure.py`).

**Accuracy evidence**
- **The new baseline (2026-10-12)** is the reference from now on: 16,080 crops on 1,709 photos, `<run>/predictions/finetuned-bioclip__taxonomy_v1__hard20__all.parquet` and `<run>/features/finetuned-bioclip__masked.npz`.
  - **Expert set, landscape rows:** 34/51 = 66.7% (95% 53-78%), identical to legacy, with no prediction changed.
  - **Portrait rows (10):** Assaf labeled mis-cut crops, so they can't score the baseline. 7 of them are among the 16 unidentifiable calls, so those 7 were bad cuts, not blur.
  - **Genus mix against the survey:** Pavona 15.1% vs 0.44% (34.5×), Leptastrea 5.5×, Montipora 3.7×; Dipsastraea 0.14×, Platygyra 0.33×.
  - Details in `sessions/2026-10-12_baseline_run.md`.
- **v1 on Assaf's review set:** 39/57 = 68.4% on crops whose true genus is in v1's 20 classes (95% interval 55-79%). That drops to 39/62 = 62.9% if the 5 soft corals are counted as errors, and the original 80-crop count was 38/64 = 59.4%. The authoritative matrix is in `assaf_review_confusion_matrix.md`.
- **Where the errors come from:**
  - 13 of 23 are the massive / merulinid complex; Dipsastraea alone has 6 errors from 7 crops.
  - 5 are soft corals. They pull Acropora precision down to 56%.
  - 5 are other.
- **The expert set is too small to show modest improvements.** A larger stratified review of the new baseline is needed.
- **Millepora: there is no valid precision figure.** An earlier check on the excluded V2 pipeline's predictions (a non-expert analyst, the model's answer visible, only the most confident and sharpest slice) is discarded. It is redone only through the blind review sheet built from the 20-genus baseline (notebook `03_expert_review`, on hold behind `RUN_EXPORT = False`): blind, mixed with non-Millepora crops, sampled across confidence levels, `actual_genus` recorded, Assaf labeling a subset to measure how well the analyst agrees with him. The export draws only from `<run>/predictions/finetuned-bioclip__taxonomy_v1__hard20__all.parquet`, refuses unless its meta file says label set `hard20` and the config's model and prompt set, records the source in the answer key, and scoring stops if the baseline was made again.

**Known failure modes**
- The massive-coral complex: Dipsastraea, Favia, Favites, Goniastrea.
- Acanthastrea vs Lobophyllia.
- Soft corals (Cladiella 3, Litophyton 1, Sinularia 1 in the expert set): no class in the 20-genus label set (algorithm idea 3).
- Pavona over-prediction: 15.1% of the new baseline's crops (13.7% of v1 predictions), against 0.44% in the survey counts.
- **Taxonomy drift.** Most Indo-Pacific *Favia* were moved to *Dipsastraea*, yet `ground_truth_genus_counts.csv` lists both, so the survey itself mixes old and new names.

**Code**
- **State (2026-10-13):** Stages A1, A2, B, C1 and C2 of the refactor are written, and on 2026-10-13 V2 was removed and exploration detached. The `coralid` package (`src/coralid/`) has the **pipeline** modules:
  - the data path: `config`, `masks`, `images`, `crops`, `filters` (with a `sharpness_crop` option: `masked` or `bbox`), `manifest`, `orientation` (landscape / portrait, and a way to split any metric by it), `funnel`;
  - segmentation: `segmentation` creates only the missing mask JSONs and never rewrites one; errors go to a failure log, never to an empty JSON; CoralSCOP is loaded from the submodule and checked (`parity_segmentation`, `mask_compare`);
  - the zero-shot path: `genera` (with `configs/genera.yaml`), `encoders` (CLIP-family models only), `zero_shot`, `batch` (resumable runner), `baseline` (the 20-genus job);
  - scoring and reports: `evaluation`, `predictions`, `reports` (also the probe report), `portrait_impact`, and the parity checks (`parity`, `parity_manifest`, `parity_expert`, `parity_report`);
  - review: `labeling`, `genus_audit` (the blind review sheet), `review_source` (the baseline source check), `review_scoring`, `review_export`;
  - supervised learning: `probe`, `probe_labels`; plots: `viz`, `viz_plots`; `colab`, `jobs` and `cli` (`python -m coralid {segment, build-manifest, zero-shot, evaluate, export-review, train-probe, explore-embed}`).
  The **exploration** subpackage `coralid.explore` (`dino`, `embed`, `clustering`, `plots`, `analysis`) is outside the pipeline.
  **The notebooks:** pipeline `01_segment_and_filter`, `02_zero_shot`, `03_expert_review`, `04_supervised_probe`; exploration `notebooks/explore/embeddings.ipynb`. All are thin, start with the bootstrap cell and are written. It has 581 CPU tests (six need torch, umap or hdbscan), CI, ruff and pre-commit. The legacy notebooks `CoralMasking` and `weak_classification` (and `Millepora_Analysis`, kept as history only) are frozen in `notebooks/legacy/`. It reproduces the legacy behavior on landscape photos (real data, see below). **Nothing from C1, C2 or the 2026-10-13 restructuring has run on real data yet** (the notebooks were dry-run on a synthetic Drive with fake generators and encoders).
- **What has run on real data:**
  - the parity notebook (`sessions/2026-10-11_parity_run_1.md`);
  - the baseline notebook (then `03_zero_shot`, now `02_zero_shot`) in full and the first cells of the expert-review notebook (then `04`, now `03_expert_review`: the portrait-impact report) (`sessions/2026-10-12_baseline_run.md`). The 16 / 2 split of `unidentifiable` / `MISSING_LABEL` is confirmed.
  
  The blind review export and its scoring (in `03_expert_review`) haven't run on real data.
- **Found, not fixed (C1, see `sessions/2026-10-12_stage_C1.md`):** CoralSCOP's loader has no `map_location`; it is unknown whether the generator can raise for a photo with no masks. (The submodule's `__pycache__` no longer dirties `git status`: `ignore = untracked` in `.gitmodules`.) **C2:** the segmentation check's PASS / WARN / FAIL limits are guesses, and `data_50` is assumed to hold the same files as `data_all`.
- **Found, not fixed:** SAM's bbox is one pixel short (`w = right - left`), a black photo pixel inside a mask counts as not visible, running WC cell 14 overwrites a CSV and a PNG on Drive, `configs/` is not part of a non-editable install (see the two Stage sessions).
- **Outputs not to trust:** `cleaned_images_crops/`, `cleaned_jsons_filtered/` and the bbox DINOv2 features. All three cut crops from the wrong part of the photo.

**Next**
- The full organization, Stages A1 -> C of `docs/agent_prompts/implement_organization_plan.md` is written, and the baseline has run (2026-10-12). **Next: one end-to-end run in Colab, to ask the user for:** (1) `01_segment_and_filter`, all cells, GPU runtime, about 12 min (paste back the status line, the segmentation check's verdict and table, the funnel); (2) `02_zero_shot`, all cells, about 10 min (it loads the existing baseline; the landscape expert line must read 34/51 = 66.7%); (3) optionally `notebooks/explore/embeddings.ipynb` on the BioCLIP features (about 15-25 min on a CPU). Exact steps and what to paste back are in `sessions/2026-10-13_detach_exploration_remove_v2.md`. After the user confirms it, `notebooks/legacy/` can go. The blind review export of `03_expert_review` is on hold (`RUN_EXPORT = False`), to be combined with the larger expert set of algorithm idea 1.1 so Assaf reviews once.
- The 20-genus run on all images is the **new baseline** (`<run>/predictions/` and `<run>/features/`). It builds on the manifest that Check C saved to `<run>/manifest/`. Report its expert results for landscape and portrait rows apart: Assaf labeled crops cut by the legacy code, which were mis-cut on portrait photos.
- **Millepora, redone:** the blind sheet (drawn only from the 20-genus baseline, source recorded and checked at scoring), the scoring (precision, miss rate and recall with intervals, the analyst against Assaf, what the false positives really are) and the portrait re-review are built. Nothing from the old audit is reused.
- **Parity established (2026-10-11).** On landscape photos, `coralid` reproduces the legacy zero-shot results exactly (773/773 crops, 100% top-1, max probability difference 9e-6).
- **Portrait photos were broken in the legacy code.** 221 of 1,714 photos (13%) are portrait. The legacy classification, review and audit code squashed them to 2560×1920 without moving the boxes:
  - it kept only about 25% of their crops;
  - only 32% of those got the same label as with correct crops.
- **The new image manifest keeps 16,080 crops** (legacy 14,224). Only 117 were dropped for blur, so the blur filter is nearly inactive on masked crops.
- See `sessions/2026-10-11_parity_run_1.md`.
- **The expert CSV is the reference:** 77 rows, **36/54 = 66.7%** in-set. The memory matrix (39/57) is a slightly different version of the same review.
- Then the algorithm plan. **All ideas so far are collected in `docs/algorithm_ideas.md`.** It covers blur filtering, a bigger blind expert set, a reject option, the linear probe, calibration, taxonomy, resolution and segmentation.
  - Blur is a priority because the user saw that most of Assaf's unidentifiable crops were blurred.
  - But 7 of the 16 were mis-cut portrait crops, so check the 9 landscape ones first.

**Update 2026-12-07 (label-free round 1)**
- Decided: Favia merged into Dipsastraea; look-alike groups with a fixed cut-off of 0.10. Expert landscape rows 34/51 → 36/51 (the merge), no row broken.
- The expert set holds confident crops only (page 1: the 2 most confident crops per predicted genus; page 2: 40 random crops at confidence ≥ 0.5; median 0.99, against 0.36 over all crops). It cannot show the effect of a non-coral gate or of group answers; check those on clusters and Al-Wajh.
- The CLIP preprocessing centre-crops: 45% of kept crops lose over a quarter of their long side. `crops.square_pad` was tried on 2026-12-10 and **rejected**: 26/45 against 31/45 on the expert landscape rows it reached, 5 broken, none fixed, and Acropora inflated to 21% of crops.
- Round 3 (2026-12-11): WoRMS-family prompts gave no gain (36/51 as `taxonomy_v1`; survey distance 0.395 vs 0.396); the distractor-prompt gate flagged 46% of all crops and 11% of expert hard corals, and does not separate substrate from coral (only giant clams). ReefNet's Al-Wajh test set was withdrawn by ReefNet on 2026-11-14. Label-free work so far: 34 → 36 of 51 landscape expert rows, all from the Favia merge.
- Round 4 (2026-12-11): DinoVdeau's classifier head (its backbone is plain DINOv2-large). Against the October clusters it looked weak (AUC 0.65-0.72), but on the expert set it flags 1 of 54 hard corals and separates soft-coral and unidentifiable rows from hard corals with AUC 0.84 (masked crop). Then a reviewer's visual check (92 answers, non-expert, `docs/experiments/2026-12-11_dinovdeau_label_check/`): most non-corals are dead coral (37 of 45) or clams (8); the head's margin separates them from corals with AUC 0.80-0.87 but needs a cut-off set from labels (margin 0 flags 59% of corals), and it fails on blurred living corals. The October clusters are a poor coral / not-coral stand-in (their coral clusters hold much dead coral). The pipeline's blur measure does not see the crops she called blurred (AUC 0.44). Every attempt is now listed in `docs/attempts_log.md`, and one-off Colab code is kept in `docs/experiments/`.
- Blur (2026-12-11, `docs/experiments/2026-12-11_blur_measures/`): `coralid.focus.lap_norm_224` (Laplacian / contrast inside the eroded mask) separates the reviewer's 12 blurred crops from her other answers with AUC 0.79; the pipeline's `sharpness` 0.45. At a cost of 2 of 54 hard corals (cut 0.055) it catches only 3 of 12 and flags 12% of crops, more on smooth genera (Millepora, Porites). Decision (approved by Arielle 2026-12-11, `docs/blur_filter.md`): flag to "unidentifiable", hard-drop only below 0.016 (1% of crops); `coralid.focus.route_blurred` (branch `feat/blur-flag`) does this on a predictions table, after any non-coral call. Full 16,080-crop pass not run.
- Colab from another Google account: the account needs edit access to the shared `CoralsMasking` and a shortcut to it; setup now refuses an account's own older copy (Drive ID check).

**Update 2026-12-06 (literature sweep)**
- Working assumption from the user: **no new expert labels.** The existing expert set stays usable, as a fixed test that nothing is trained or tuned on.
- A label-free plan is proposed, not decided, in `docs/algorithm_ideas.md` ("Proposed (2026-12-06)"). Plan steps 0 and 2 of 2026-10-14 need new expert labels and cannot run as written; step 4 shrinks to the existing set.
- A second labeled test is external: ReefNet's public Red Sea set (Al-Wajh), which covers 11 of the 20 genera and none of the massive complex beyond Favites and Goniastrea. The expert set stays the only local test of the massive complex.

**Constraints**
- The repo is **public**, so nothing private goes in this folder.
- The runtime is Colab for now.

## Conventions for adding to this folder

- **One file per session:** `sessions/YYYY-MM-DD_<topic>.md`, with sections for *What was done*, *Verified* (with the evidence), *Conclusions*, *Open questions* and *Next*. Record what was checked, not what was assumed, and say how it was checked: code cell, file, row count.
- **Keep the snapshots as they are.** When later work corrects one, add the correction to the file's "Notes" block at the top, not to the original text.
- **Update "Current understanding"** above at the end of every session. Keep it short; details go in the session file.
- **No secrets.** The repo is public. Never store credentials, tokens, budgets, personal details or private links here.
