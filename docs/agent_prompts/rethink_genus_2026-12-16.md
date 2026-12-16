# Prompt: rethink genus classification (research, then a proposal)

Paste everything below the line into a new session in the claude.ai Corals Project (or a Claude
Code session with the repo attached).

---

I want you to step back and rethink how we can improve **genus classification** in my Red Sea coral
project. Take your time. This is a research and thinking task, not an implementation task: read the
code itself, the record of what we did, search the literature and the web (web search, alphaXiv,
GitHub, Hugging Face, Papers with Code, Google Scholar / Semantic Scholar), and come back with a
small number of well-argued proposals. Look things up yourself; don't ask me for anything you can
find.

## The project in brief (December 2026)

- **Goal:** name the coral genus of each colony in about 1,700 daylight survey photos from Eilat
  (northern Red Sea) for the Israel Nature and Parks Authority (INPA). Volunteer project through the
  Menasim nonprofit. Assaf Zvuloni (INPA) is the domain expert; I am **not** a coral expert.
- **Code:** public repo `CoralsINPA/RedSeaCoralIdentifier`, package `coralid`, working branch
  `feat/classification` (never push to `main`; branch + PR only, merging is my call). Data lives on
  a shared Google Drive (`CoralsMasking`), reachable with the Drive tools; Colab notebooks run there.
- **Pipeline now:** CoralSCOP (SAM with coral weights) masks -> filters -> 16,080 crops -> BioCLIP
  fine-tuned by ReefNet (`ReefNet/finetuned-bioclip`, ViT-B/16), zero-shot over **20 hard-coral
  genera** with taxonomy prompts -> Favia merged into Dipsastraea -> close calls inside look-alike
  groups flagged "uncertain" (the genus stays the answer) -> Pavona answered only at P >= 0.95 -> a
  "gatekeeper" classifier decides which crops get an answer (70.9%; the rest are not coral or too
  blurred) -> a low-reliability flag on Pavona, Montipora, Echinopora, Leptastrea. 10,626 genus
  answers. **The output must be a genus** (my decision), never a group.
- **How good it is:** Assaf's expert set (51 scorable rows on landscape photos): 35 right, 1 set
  aside, 15 wrong. Genus mix against INPA's survey counts: total variation distance 0.210.
- **The 15 wrong answers** (looked at one by one on 2026-12-14, so they are no longer a blind test
  for rules chosen because of them): 8 are confident mix-ups inside the look-alike groups on mostly
  clear crops (massive: Dipsastraea, Favites, Goniastrea, Leptastrea, Cyphastrea; lobophylliid:
  Acanthastrea, Lobophyllia); 5 are poor crops (photo edge, shadow, mask off the coral); Porites is
  missed twice with near-zero probability.

## Read first, in this order

1. `CLAUDE.md` (layout, Drive map, rules).
2. `docs/handoff_2026-12-16.md` (state, everything tried 14-16 December, links).
3. `docs/output_decisions.md` (what the pipeline answers and the evidence for each step).
4. `docs/algorithm_ideas.md`: "Assets and evidence", "External labelled data", "Genus plan without
   new expert labels", and the 2026-12-06 label-free plan.
5. **`docs/attempts_log.md`: every attempt with its result.** Don't propose something listed there
   unless you have a new reason, and say what the reason is.
6. `docs/experiments/2026-12-14_classification_plan/`, `2026-12-15_coralscapes_classifier/`,
   `2026-12-16_full_res_patches/` (the last three genus attempts) and
   `docs/experiments/2026-12-14_expert_errors/` (the 15 errors).
7. `docs/agent_memory/README.md` ("Current understanding"), the 2026-12-16 session notes,
   `docs/agent_memory/assaf_review_confusion_matrix.md` (where v1 went wrong on Assaf's review) and
   `docs/agent_memory/pipeline_history.md`.
8. The 2026-12-06 literature sweep: `docs/agent_memory/sessions/2026-12-06_literature_sweep_label_free.md`
   (don't redo it; update it where newer work exists).

## Read the code too

Clone the repo (branch `feat/classification`) and read the code, not just the docs: the docs say
what we meant to do, the code says what actually happens to a crop. Trace one crop end to end and
check every step against the docs and against how the models expect their input:

All modules are in `src/coralid/`.

- **Settings:** `config.py` (every setting with its default: paths, SAM, filters, crop, zero-shot
  model and prompt set) and `jobs.py` (how the commands wire them), with
  `configs/iou60_sta55_pts32.yaml`.
- **Photo and mask:** `images.py` (the 2,560 px frame), `masks.py`, `segmentation.py`; CoralSCOP in
  `third_party/CoralSCOP` (`git submodule update --init`); `orientation.py` (portrait photos, which
  the legacy code mis-cut; why only the expert set's landscape rows count) and `portrait_impact.py`.
- **Filters and crop:** `filters.py`, `manifest.py`, `crops.py` (padding, black background).
- **Model input and scoring:** `encoders.py` (the open_clip preprocessing: resize and centre crop),
  `zero_shot.py` (how text and image features become probabilities, the temperature),
  `genera.py` and `configs/genera.yaml` (labels and every prompt set), `baseline.py`, `batch.py`.
- **After scoring:** `postprocess.py`; `gatekeeper.py` and its training script
  `docs/experiments/2026-12-14_usable_classifier/train_usable.py`; its inputs come from
  `focus.py` (blur measures) and `noncoral.py` (DinoVdeau's non-coral call, replaced by the gatekeeper;
  its scoring script `docs/experiments/2026-12-12_noncoral/score_margins.py` made the 31 head scores
  the gatekeeper uses as features); `gate.py` (the rejected distractor-prompt gate).
- **Scoring against the expert set and the survey:** `evaluation.py`, `predictions.py`,
  `reports.py` (genus mix against the survey), `label_free.py` (survey distance).
- **Other models' features** (outside the pipeline, `src/coralid/explore/`): `dino.py` (DINOv2 and
  DinoVdeau encoders, used by the gatekeeper and the CoralscapesV2 classifier), `head.py`
  (DinoVdeau's own 31-class head), `embed.py`, `clustering.py` and `analysis.py` (the October
  clustering: DINO features separate growth forms, not genera; see `docs/clustering_results.md`).
- **Training with labels, if any appear:** `probe.py` and `probe_labels.py` (a linear probe on the
  stored embeddings; never run on enough labels), notebook `notebooks/04_supervised_probe.ipynb`.
- **Blind genus review tools** (built, never used for genus, since I can't judge it):
  `genus_audit.py`, `review_export.py`, `review_scoring.py`, `review_source.py`, `labeling.py`,
  notebook `notebooks/03_expert_review.ipynb`.
- **Recent experiments:** `coralscapes.py`, `coralscapes_hint.py`, `answer_rules.py`, `patches.py`.
- **The notebooks** that run it all: `notebooks/01_segment_and_filter.ipynb`,
  `notebooks/02_zero_shot.ipynb`, and the legacy `notebooks/legacy/weak_classification.ipynb` (the
  zero-shot path) and `notebooks/legacy/CoralMasking.ipynb` (segmentation, DINO features) the
  pipeline was ported from.
- **How ReefNet fine-tuned BioCLIP** (their GitHub code and model card): compare their image
  preprocessing, prompt format and label strings with ours.

Plumbing you can skip: `cli.py`, `__main__.py`, `colab.py`, `_atomic.py`, `funnel.py`, `viz.py`,
`viz_plots.py`, `mask_compare.py`, `parity*.py` (the check against the legacy notebooks), and the
notebooks `parity_check.ipynb`, `05_millepora.ipynb`, `explore/embeddings.ipynb`,
`legacy/Millepora_Analysis.ipynb`.

Write down anything that differs from what the docs say, any bug, and any choice that may hurt genus
naming (for example: the crop format versus what BioCLIP was fine-tuned on, the prompt strings
versus ReefNet's label format, the softmax temperature, colour handling). Say for each whether it
could explain the errors, and how cheaply it could be checked.

## What we learned the hard way

Each lesson with where its evidence and code are. The index of all attempts is
`docs/attempts_log.md`. Read the sources, don't take my summary on trust.

- **Moving a classifier from another dataset to Eilat fails.** A CoralscapesV2 classifier gained +47
  points on CoralscapesV2's own held-out reefs and fixed nothing on Assaf's set (it broke 2 answers
  and inflated Pocillopora). Anything trained elsewhere must be checked on Eilat early.
  - Docs: `docs/experiments/2026-12-15_coralscapes_classifier/README.md` (design, results, the
    decision); `docs/experiments/2026-12-15_bioclip_on_coralscapes/README.md` (BioCLIP alone on
    CoralscapesV2, the colour shift); `docs/experiments/2026-12-14_classification_plan/README.md`
    (the original design and the mix of CoralscapesV2 against the survey).
  - Code: `src/coralid/coralscapes.py`, `src/coralid/coralscapes_hint.py`; cells `gate.py`
    (test reefs), `c_on_ours.py` (on our crops), `assaf_rules.py` (Assaf's set) in the experiment
    folder; notebook `notebooks/explore/coralscapes_hint.ipynb`.
- **Re-ranking BioCLIP's own scores doesn't help:**
  - answer rules, swapping unsure Pavona / Millepora answers for the runner-up (mostly wrong):
    `docs/experiments/2026-12-15_answer_rules/README.md`, `run_rules.py`;
    `src/coralid/answer_rules.py`;
  - a "none of these" logistic regression (signal below the bar):
    `docs/experiments/2026-12-15_none_of_these_signal/README.md`, `check.py`;
  - prompt sets (WoRMS families, ReefNet's label format; no gain):
    `docs/agent_memory/sessions/2026-12-11_label_free_round3.md`; `configs/genera.yaml`
    (`worms_v1`, `reefnet_v1`), `src/coralid/baseline.py` (`rescore`), `src/coralid/label_free.py`;
  - square-padded crops (worse: 26 vs 31 of 45):
    `docs/agent_memory/sessions/2026-12-10_square_pad_result.md`; the removed code is in commit
    `1199539` (`crops.square_pad`);
  - why Pavona is over-predicted (a fallback for featureless or out-of-list crops):
    `docs/experiments/2026-12-15_why_pavona/README.md`, `look.py`.
- **More resolution is not the lever:** colonies are small (median short side 289 px in the
  2,560 px frame), so 512 px windows fit only 10% of answers, and cutting crops from the original
  photos (1.4-1.8x larger) adds real detail to under 4%.
  - Docs: `docs/experiments/2026-12-16_full_res_patches/README.md` (rules, results, why photos are
    shrunk to 2,560 px).
  - Code: `src/coralid/patches.py`; cells `step0_window_check.py`, `step0b_enlarged_share.py`;
    notebook `notebooks/explore/full_res_patches.ipynb`; the shrink itself in
    `src/coralid/images.py` (`frame_for`) and `notebooks/legacy/CoralMasking.ipynb` cell 8.
- **ReefNet's other models** (BEiT, ViT, fine-tuned 8B vision-language models) do no better than our
  BioCLIP on ReefNet's Red Sea test (Al-Wajh) in their own paper.
  - Docs: the 2026-12-16 "Full-resolution windows" row of `docs/attempts_log.md`. Sources: the
    ReefNet paper (arXiv 2510.16822, Table 3) and the Hugging Face organisation `ReefNet` (model
    cards). Not checked: their training code on GitHub (`reefnet-project/reefnet-pytorch-models`,
    the page was rate-limited) and the full list of their 39 labels.
- **What worked: cleaning, not better naming.** The Favia merge, flagging close calls, setting unsure
  Pavona aside, and the gatekeeper (removing non-coral and blurred crops).
  - Docs: `docs/output_decisions.md` (each step with its evidence);
    `docs/agent_memory/sessions/2026-12-07_label_free_round1.md` (merge, groups);
    `docs/experiments/2026-12-13_blind_check/README.md` (the output measured blind);
    `docs/experiments/2026-12-14_usable_classifier/README.md` (the gatekeeper), and the steps that
    led to it: `docs/experiments/2026-12-11_dinovdeau_head/`, `2026-12-11_dinovdeau_label_check/`,
    `2026-12-11_coral_audit/`, `2026-12-12_noncoral/`, `2026-12-11_blur_measures/`,
    `2026-12-13_blur_classifier/`, and `docs/blur_filter.md`.
  - Code: `src/coralid/postprocess.py` (`merge_genera`, `add_group_answer`, `set_aside_unsure`,
    `finalize`), `src/coralid/gatekeeper.py` (`route_gatekeeper`) and its training script
    `docs/experiments/2026-12-14_usable_classifier/train_usable.py`.

## Hard constraints

- **No more expert labels will come.** Assaf's 51 rows are the only genus test on Eilat: never train,
  tune or choose a cut-off on them; score once, after a choice is fixed. It can only show a change of
  about 15+ points clearly.
- I can label only what a non-expert can see: usable / hard coral / soft coral / blurred, in small
  passes. I cannot judge genus.
- Every design (target, sample, rule, cut-off) is fixed in a committed README before training or
  labelling.
- Compute: free Colab (T4 when available, sometimes refused for a day), a small CPU sandbox.
- Decided earlier (by me): no data request to the authors of Raphael et al. 2020. If your research
  says that, or asking another expert or group, is clearly the best route, say so plainly and
  separately; it's my call.

## What I want you to think about

Start by writing down your own hypotheses about **why** BioCLIP names clear massive corals wrong on
our photos, before searching, then test them against the record and the literature. Then consider,
among anything else you find:

- **How we would know a change helped on Eilat without labels.** Treat this as a first-class
  problem, not an afterthought: the evaluation bottleneck may be the real one. What do people use
  (agreement between independent models, label-shift estimates, the survey mix as a check, small
  non-expert checks, external Red Sea test sets)?
- **Whether per-colony genus is even reachable** for the massive complex from photos like ours: what
  do expert agreement studies and benchmarks say about the ceiling?
- **Labelled data closer to Eilat:** datasets released in 2025-2026, Eilat or Gulf of Aqaba sources on
  CoralNet, citizen-science photos with genus identifications (e.g. iNaturalist research-grade Red
  Sea observations), anything with daylight colony-level images.
- **Using our 16,080 unlabelled Eilat crops:** transductive or test-time adaptation, label
  propagation (ZLaP was planned and never tried), self-training, prior correction toward a known
  class mix (and its conflict with using the survey as a check).
- **Newer models:** BioCLIP releases after 2.0, reef or benthic foundation models, general
  vision-language models asked for a genus, ensembles of independent models.
- **Changing the question:** for example estimating genus shares per site instead of a label per
  colony, if INPA's use would allow it (INPA's exact need is still open; note what each option
  would require).

## What I want back

A **document** (a doc in this Project), not a chat answer, in plain words with each technical term
defined once:

1. **Bottom line:** the 2-3 directions you recommend, ranked, and the one to start with.
2. **What the code does to a crop,** step by step, and what you found reading it: differences from
   the docs, bugs, and choices that may hurt genus naming, each with how to check it.
3. **For each direction:** the idea; the evidence (sources, how solid: data size, fair baseline,
   anything on Red Sea or similar imagery); why it should transfer to Eilat, and the cheap early
   check that would tell us it doesn't; what it costs (GPU, CPU, my labelling time); the decision
   rule we would fix before running; the main risk.
4. **Considered and set aside,** with one line each on why.
5. **The evaluation question:** what you think we can honestly claim on Eilat, and how.
6. **Sources table:** title, year, venue, link, code (yes / no), what it answers, relevance (high /
   medium / low).
7. **Coverage:** every source or page you couldn't read (blocked, paywalled, snippet only) and every
   question you couldn't answer well. Try other routes first (arXiv, alphaXiv, the authors' site,
   GitHub README, Semantic Scholar). Never present a partial check as a conclusion.

Rules:
- Research and propose only: no code changes, no GPU runs, no labelling requests in this session.
  A cheap CPU analysis of tables we already have is fine if it settles a question; ask me first.
- Cite a paper only after reading at least its abstract and the relevant result; paraphrase, don't
  paste.
- Be direct and concise; don't pad. If the honest answer is that the current output is near what
  is achievable without new labels, say so and say what would change that.
- At the end, commit a markdown copy of the document under `docs/research/` and a short session
  note under `docs/agent_memory/sessions/` on `feat/classification`, and add an entry to
  `docs/attempts_log.md` if you ran anything. The repo is public: nothing private.
- Then give me a short summary and wait for my decision.
