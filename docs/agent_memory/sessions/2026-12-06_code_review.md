# 2026-12-06: Code review and debugging of the pipeline

A review of the 20-genus pipeline for bugs that would quietly bias results: the open items from earlier sessions, joins and keys, probe leakage, the filters, confidence scales, resumable jobs, review sheets and notebooks. Each fix has a failing test on synthetic data first and its own `fix/<topic>` branch off `main` (546b41c).

## Baseline
- `main` at 546b41c: ruff clean, **587 passed, 6 skipped** on CPU with the CoralSCOP submodule checked out. That is 593 tests in total. The "593 pass" recorded on 2026-12-02 probably counted the lost branch's tests.
- All seven fix branches merged together: **605 passed, 6 skipped**, ruff clean.
- `fix/data-root-marker` (commit 50d4fd5, 2026-12-02) was not on the remote. It existed only in that session's sandbox and is redone here.

## Real data used (read through the Drive connector, nothing written)
`manifest/manifest.parquet` (44,211 rows), the baseline predictions parquet and its meta, and `assaf_expert_test_set.csv`. The features `.npz` is 30.6 MB, over the connector's 10 MB limit, so the steps that need it are Colab cells (below).

## Findings, ranked by how much each could change a reported number

| # | Finding | Evidence | Status |
|---|---|---|---|
| 1 | **The blur measure measures the mask outline.** Laplacian variance of the masked crop on black. | Synthetic: a flat grey disk scores 475 and a heavily blurred disk (σ=8) 535, both above 80. Inside an eroded mask they score 0 and 2. Real data: the 9 landscape crops Assaf could not identify have median sharpness 996, the 51 identified ones 520. | **Not fixed** (filter change needs a decision). Colab cell 2 measures interior focus on the expert crops. |
| 2 | **Near-duplicate crops across overlapping photos** can leak between CV folds grouped by photo. | 1,698 of 1,714 photos have a neighbour with the next file number (transect sequences). | **Fixed** (check + grouping), `fix/near-duplicate-leakage`. Size on real data: Colab cell 1. |
| 3 | **A stale baseline was reused silently.** `run_baseline` / `load_baseline` returned saved files whenever both existed. The file names don't include background, padding, filters or the manifest. | Changing `crops.background` returned the old predictions as `already_done`. | **Fixed**, `fix/baseline-stale-check`. The real 2026-10-12 baseline passes the new check (its keys equal the 16,080 kept manifest rows). |
| 4 | **Containment keeps the smaller mask**, so a colony can lose to a fragment. | Synthetic: a colony with an inner fragment keeps the fragment; nested C > M > F keeps only F. Real data: of 2,748 containment removals, 628 removed masks were ≥2× their remover and 231 ≥4×. In 24 cases the remover was then dropped as blurry, so nothing is kept there. No kept pair in one photo has bbox IoU ≥ 0.8 (no duplicates survive). | **Not fixed** (rule change; decision needed). |
| 5 | **The resume fingerprint hashed the prompt-set name, not the text.** The HF model has no pinned revision. | An edit of `genera.yaml` between a crash and a resume mixed parts silently. | **Fixed** (prompt text and model id hashed), `fix/baseline-fingerprint` (stacked on `fix/baseline-stale-check`). Pinning the model revision needs Colab cell 4. |
| 6 | **CoralSCOP:** `torch.load(f)` has no `map_location`. A photo where every crop finds no mask raises `IndexError`: `crop_boxes` stays 1-D and `box_area` fails. | Read in `third_party/.../build_sam.py:113` and `automatic_mask_generator.py:213,262`. Such a photo was retried forever, never got a "no masks" JSON, and 5 in a row stopped the job. | **Fixed** in `coralid` (weights loaded with `map_location`; empty crops reshaped to (0, 4)), `fix/coralscop-cpu-and-empty-photo`. Tested with stand-ins; Colab cell 3 confirms on the real model. |
| 7 | **softmax(100·cos) for every backbone.** SigLIP 2's own scale is not used (its bias cancels in a softmax, its scale does not). The 0.85 cut-offs (reports, `review_scoring`, `05_millepora`) assume BioCLIP's scale. | All reported numbers are BioCLIP, so none is affected today. | **Not fixed.** Colab cell 4 prints each model's learned scale and bias. Fix before any SigLIP comparison. |
| 8 | **The features file name leaves out the prompt set.** A second prompt set (e.g. `ensemble`) stops with "Only features exists". | `baseline.py` `baseline_paths`. | **Not fixed.** Blocks idea 8; no bias. |
| 9 | **Data-root marker** (redo of 2026-12-02). | Branch was lost. | **Fixed**, `fix/data-root-marker`. **Do not merge before the marker exists on Drive.** |
| 10 | **Segmentation check:** `data_50` was assumed to hold the same files as `data_all`. | — | **Fixed** (SHA-256 per check photo; a difference fails the check), `fix/segcheck-photo-identity`. The PASS / WARN / FAIL limits stay. The one real run (2026-10-14) gave IoU 1.000 and 109/109 masks found, far from any limit, so they are untested at the margin. |
| 11 | **`configs/genera.yaml` missing from a non-editable install.** | Reproduced in a venv on `main`: `.../lib/python3.13/configs/genera.yaml not found`. | **Fixed** (moved unchanged to `src/coralid/data/genera.yaml`, package data), `fix/genera-package-data`. |
| 12 | **SAM bbox one pixel short** (`box_xyxy_to_xywh`, `w = x1 - x0` on inclusive indices). | Every kept mask has ≥ 25,000 px and aspect ≤ 3, so 5% padding is ≥ 4 px and the crop always holds the whole mask. Only the DINO square crop (exploration) loses a row and column. | **Not a bug in effect.** Stored bboxes are left alone (changing them would break parity). |
| 13 | **A black photo pixel inside a mask counts as not visible.** | The cut-off is 500 px; kept masks have ≥ 25,000. | **Not a bug in effect.** |

## Checked and found sound
- **Joins on `(image_name, coral_id)`.**
  - The expert set joins 77/77 to the manifest and to the predictions.
  - No duplicate keys; `coral_id` is int64 everywhere; every name ends in `.JPG`.
  - Predictions keys equal the kept manifest keys.
  - `evaluate` refuses duplicate keys. The merges in `portrait_impact`, `reports._paired` and `probe._zero_shot_accuracy` don't check for duplicates, but their inputs are unique.
- **Resumable runner (`batch.py`).**
  - A crash between part and state leaves an orphan part, which is ignored and redone.
  - A duplicated part file (a Drive "copy of") is ignored: only parts listed in the done file are merged.
  - Two sessions writing one parts folder could race on part numbers, but the final key-set check in `run_baseline` catches the result.
  - The manifest's resumable run has no input fingerprint, but `build_manifest` compares the saved manifest's settings.
- **Review sheets.**
  - Exports hold only key, blank answers and `#row uid` captions. The answer key and its meta go to `reviews/keys/` only.
  - Scoring refuses a regenerated baseline (`created_utc`, `git_commit`, `n_rows`).
  - Process note: `keys/` sits next to `exports/` on Drive, so anyone with access to the run folder can open it.
- **Notebooks.**
  - All are thin and start with the bootstrap cell (`tests/test_notebooks.py`).
  - 05_millepora writes a CSV and a PNG with plain `to_csv` / `savefig`, but always into a folder its own cell has just created. A re-run of cell 6 stops first at `crop_grid_pdf`'s `FileExistsError`.
  - Only legacy WC cell 14 can overwrite Drive files (frozen; known).

## Not reviewed
- `coralid.explore` (outside the pipeline) and `viz` / `viz_plots` beyond their overwrite guards.
- `parity*.py` and `notebooks/parity_check.ipynb`.
- `cli.py` argument handling beyond the jobs it calls.
- The legacy notebooks and the CoralSCOP code beyond the two paths above.
- Nothing that needs a GPU or the photos was run in this session.

## Colab steps waiting for the user
Run as the team account (`?authuser=2`, check the avatar). None of these cells writes to Drive except cell 5, which needs approval first.

1. **Near-duplicates (CPU, about 2 min).** Open `notebooks/04_supervised_probe.ipynb` with `BRANCH = "fix/near-duplicate-leakage"` and run its first two cells, then add the cell in the reply of this session. Paste back the threshold profile, the summary, and the by-photo / by-group lines. It also writes a crop sheet of sample pairs into a new `reports/near_duplicates_<date>/` (a new folder only).
2. **Interior focus of the expert crops (CPU, same session).** It prints the median `sharpness`, interior focus and interior focus at 224 px for each orientation × status. Paste back the table.
3. **CoralSCOP on CPU (CPU runtime, about 5 min).** Open `notebooks/01_segment_and_filter.ipynb` with `BRANCH = "fix/coralscop-cpu-and-empty-photo"`, `EXTRAS = "segment"`, run only the setup cell, then the check cell. Expect "patched: 0 masks" and, for the unpatched generator, an `IndexError` (or 0 masks if the black photo still yields masks in some crop).
4. **Learned logit scales and model revisions (CPU, about 10 min with downloads).** Prints each model's `logit_scale`, `logit_bias` and the Hugging Face commit to pin.
5. **Marker file (only after the user approves).** Creates `coralid_data_root.json` in the team folder, once. Then `fix/data-root-marker` can be merged.

## Next
- Decisions for the user:
  - the blur measure (finding 1), with cell 2's table;
  - the containment rule (finding 4);
  - the marker, then merging `fix/data-root-marker`;
  - opening PRs for the other branches.
- After cell 1: choose the near-duplicate threshold from the crop sheet, and pass the pairs to `train_probe` for every probe report from then on.
- After cell 4: pin the model revision, and give SigLIP its own scale before comparing backbones.
