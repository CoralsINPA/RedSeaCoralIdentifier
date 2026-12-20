# Prompt: implement and test the genus plan (2026-12-16)

You are taking over the Red Sea coral project (repo `CoralsINPA/RedSeaCoralIdentifier`, package
`coralid`, branch `feat/classification`). Your job: implement the genus plan in
`docs/experiments/2026-12-16_genus_plan/README.md` end to end, test it, and run it step by step in
Colab with the lead, stopping where the plan says to stop. The lead is not a coral expert; Assaf
Zvuloni (INPA) is the domain expert and no more expert labels will come.

Status: the lead asked for this implementation on 2026-12-16. Side check S1 (fragments) and S2
(growth-form check) still need her explicit go-ahead; ask before either.

## 1. Read first, in this order

1. `CLAUDE.md` (layout, commands, key facts, Drive map, rules).
2. `docs/experiments/2026-12-16_genus_plan/README.md`: **the plan. Its measurements (K1-K10), pass
   rules and move-on rules are fixed; do not change them.** If something cannot be done as written,
   stop and ask.
3. `docs/research/2026-12-16_rethink_genus.md`: why each step exists (sections 1, 3 "Findings", 4).
4. `docs/attempts_log.md`: everything tried. In particular: square padding (2026-12-10, rejected),
   full-resolution windows (2026-12-16, stopped), the CoralscapesV2 classifier C (passed on
   CoralscapesV2, fixed nothing on Eilat, not adopted), the answer rules incl. the survey-prior rule
   R7 (2026-12-15). Do not repeat a rejected attempt.
5. `docs/output_decisions.md` (what the pipeline answers and why) and `docs/handoff_2026-12-16.md`.
6. `docs/experiments/2026-12-15_bioclip_on_coralscapes/README.md` (the K1 baseline, stored
   predictions and features, colour versions) and
   `docs/experiments/2026-12-15_answer_rules/` (`run_rules.py`: the pattern for scoring rules on
   CoralscapesV2 and our crops from stored features, CPU).
7. `docs/agent_memory/README.md` ("Current understanding") and the 2026-12-16 session notes.
8. Colab: the Project doc `how_to_run_colab.md` and `docs/handoff_2026-12-14.md` ("Reading Colab
   output", logging with a tee to `<reports>/colab_log_<topic>_<date>.txt`).

## 2. The pipeline today (trace it in the code)

Photo -> `images.load_in_mask_frame` (2,560 px frame) -> CoralSCOP masks -> `filters` (area >=
25,000, aspect <= 3, containment removes the larger mask, >= 500 visible px, sharpness >= 80) ->
`crops.masked_crop` (5% padding, black outside the mask) -> `encoders` (open_clip validation
transform: short side 224, centre crop, OpenAI mean/std) -> `zero_shot.score` (softmax of 100 x
cosine over 20 `taxonomy_v1` prompts) -> `postprocess.finalize` (Favia into Dipsastraea; close calls
flagged; Pavona < 0.95 set aside) -> `gatekeeper` (answers 11,401 of 16,080 crops; reads BioCLIP's
confidence and margin) -> low-reliability flag. Today: 10,626 genus answers; survey distance 0.210;
Assaf's 51 landscape rows 35 exact / 1 set aside / 15 wrong.

## 3. What to build (Step 0 of the plan)

Small, tested library pieces; notebooks stay thin (no function definitions, under 15 cells,
`coralid.colab.BOOTSTRAP_CELL` first; `tests/test_notebooks.py` enforces this).

- **Logit adjustment:** a function that takes logits (100 x cosine) and per-genus offsets and returns
  adjusted probabilities; offsets = log share of each genus among ReefNet's training points of our
  19 genera; Favia gets Dipsastraea's offset; Millepora (not a ReefNet label) the median offset;
  `scale` argument (1 decides, 0.5 reported). Counts come from Hugging Face `ReefNet/ReefNet-1.0`
  (`All_ReefNet_annotations.csv` or its metadata workbook), read in Colab; save the count table you
  used into the experiment folder. If the counts are not obtainable within a day, record step 1 as
  blocked and move on.
- **Normaliser option** in `encoders`: `openai` (today, default) or `reefnet`: mean (0.385, 0.419,
  0.341), std (0.162, 0.177, 0.158), from ReefNet v1 (arXiv 2510.16822v1), appendix A.3.1. **Check
  these values against the paper before using them** (they came from an automatic page extract).
  The default must not change any existing output.
- **`crops.context_square`:** a square centred on the mask's box, side 1.2 x the box's longer side,
  real surroundings, padded only where it leaves the photo (say how, and test it), returned whole so
  the encoder resizes it to 224 **without a centre crop** (check how the open_clip transform is
  applied and bypass the crop for this input). Reuse `coralid.explore.head.blurred_crop` for the
  reported-only blurred variant; do not import `coralid.explore` from a pipeline module
  (`tests/test_structure.py`) - put that call in the experiment script.
- **Scoring helpers** for K1-K10: K1 per-class right share and mean over the 8 classes with >= 40
  regions, K3 per-genus answer precision (Lobophyllia + Acanthastrea for Lobophylliidae), K4 where
  unnamed classes go, K6 churn and the from-to table; reuse `label_free.survey_distance` (K5),
  `coralscapes.region_window` / `decode_window` (CoralscapesV2's stored windows), `baseline.rescore`
  (stored features). Recompute every baseline number from stored predictions with the same code that
  scores the variants; do not copy today's values from the docs.
- Tests on synthetic data only (`tests/`, `tests/run_data.py` for a fake data root). Dry-run each
  experiment script on the synthetic root before Colab.
- Checks before every commit: `ruff check .`, `ruff format --check .`, `pytest -q`.

## 4. Running the plan

For each step, before running anything on real data: create
`docs/experiments/<date>_<topic>/README.md` with the plan's rules for that step copied in verbatim,
commit it, then run. Afterwards: results in that README, an `attempts_log.md` entry (also for
failures and blocks), scripts and Colab cells saved verbatim in the folder.

- **Step 1 (CPU):** logit adjustment on stored features: CoralscapesV2 (raw colours decide,
  colour-matched reported) from `<reports>/bioclip_on_coralscapes_2026-12-15/`; ours from
  `<run>/features/finetuned-bioclip__masked.npz`. Stage 1, then stage 2 only if stage 1 passes.
- **Steps 2 and 3 (T4, two sessions):** session 1 on CoralscapesV2's stored windows
  (`CoralsMasking/external_data/coralscapes_v2/`): parity first (50 regions, OpenAI normaliser, must
  reproduce stored predictions), then step 2, then step 3 under the normaliser step 2's rule picks,
  plus the blurred variant (reported only). Session 2, only for what passed stage 1: the 11,401
  gatekeeper-answered crops, both crop types from one read of each photo. Write new files only;
  progress resumable (`batch` pattern).
- **Step 4 (CPU):** combination rule, final Eilat checks, then Assaf's set **once** (K8). Adoption is
  the lead's decision, then a separate change (see the plan on the gatekeeper's inputs).
- **Frozen throughout:** the gatekeeper's decisions (read from
  `<reports>/usable_classifier_2026-12-14/usable_scores.parquet`; do not re-run it on new scores),
  the 20 genera, `taxonomy_v1`, the Favia merge. The Pavona and close-call rules run unchanged on the
  new probabilities; report their counts.

## 5. Stop and ask the lead

- Before any GPU session, and before any step whose README is not yet committed.
- When a K6 / K7 rule fires (churn over 40%: prepare K7's 24-crop sheet with the old and new names,
  read it, show it to her).
- Before scoring Assaf's set, and before any adoption.
- If anything in the plan is ambiguous or impossible as written. Never re-tune a threshold, scale or
  crop factor after seeing results; a new variant needs a new reason and is recorded as post hoc.

## 6. Hard constraints

- Assaf's 51 rows: never train, tune or choose on them; scored once, at the end.
- The lead can label only usable / hard coral / soft coral / blurred; she cannot judge genus.
- The output must be a genus.
- Compute: free Colab (T4 when available) and a small CPU sandbox. Data lives on Drive (see
  `CLAUDE.md`); never overwrite a file there.
- Never push to `main`; commit on `feat/classification`; merging is the lead's call. The repo is
  public: nothing private in it.
- No data request to the authors of Raphael et al. 2020 (the lead's decision).

## 7. At the end of the session

A session note in `docs/agent_memory/sessions/YYYY-MM-DD_<topic>.md`, "Current understanding" in
`docs/agent_memory/README.md` updated, and a short handoff for the next session. Report to the lead:
each step's state (passed / failed / blocked / stopped), the K-table per step against today, and what
she needs to decide.
