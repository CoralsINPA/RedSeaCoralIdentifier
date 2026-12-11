# Coral audit: a fresh, random set of crops for both cut-offs (prepared 2026-12-11)

**Why.** The two non-coral and blur signals need cut-offs chosen on data nothing was tuned on:
- The blur flag line (0.055 on `lap_norm_224`) was chosen on Assaf's expert set (`docs/blur_filter.md`, correction), so it is provisional.
- The 92 answers of the DinoVdeau label check were picked at the extremes of DinoVdeau's own score and were used to choose the blur measure, so they cannot set or test a cut-off.
- Only 12 blurred crops were labelled.

**Status.** Built 2026-12-11 (Colab T4; pool 14,462 crops on 1,602 photos; 45 / 30 / 45 drawn), output on Drive `<reports>/coral_audit_2026-12-11/` (`audit.zip`, `items.parquet`). Review page published as a private claude.ai artifact (slug `71b07f9a-6c3e-46ea-8235-a710018256a3`, db collection `audit`); answers in progress. Expert set: not used anywhere here.

## Change: model-drafted answers, checked by the reviewer (2026-12-11)

After 1 of 120 answers, the reviewer chose to have a model draft the answers and check them herself, instead of answering blind.

- **Drafting:** three Claude subagents acting as a Red Sea coral ecologist, 40 crops each, one shared rubric (`draft_rubric.md`). They saw only the two images of each crop (masked, with surroundings): no blur score, DinoVdeau score or predicted genus, and no other file. Each gave `what`, `sharp`, a confidence (`high` / `low`) and a short note. Drafts: `draft_answers.csv` (120 rows).
- **Draft tallies:** what = hard 53, unsure 28, other 23, dead 9, soft 5, clam 2; sharp = soft 54, blurred 54, sharp 12; confidence low 93, high 27.
- **On the page:** the 119 crops the reviewer had not answered were written into the `audit` collection with the draft pre-selected, `src: "claude_draft"`, and the draft kept in `what_draft`, `sharp_draft`, `conf_draft`, `note_draft`; the page note starts with `[draft]` (`[draft, LOW]` for low confidence). The reviewer's own answer (`IMG_6961.JPG#12`) was not touched; the draft for it agreed on both questions.
- **Checked vs not:** the page adds a timestamp `t` on every tap, and drafts have none. The reviewer taps the right answer on every crop (even when the draft is right); a crop without `t` is unchecked and is reported separately.
- **What this costs:** the answers are no longer blind; a checker anchors on the draft. The analysis reports the reviewer's agreement with the drafts (both questions) and how many answers she changed, and both cut-offs are stated as resting on "model-drafted, human-checked" labels. The drafts' sharpness calls look strict (only 12 of 120 `sharp`); the blur rule uses crops answered `sharp`, so the reviewer's sharpness answers matter most.

## Design (fixed before any answer is seen)

- **Pool:** kept crops with a blur score and at least 2,000 interior pixels at 224 px, on photos that hold none of the crops labelled before (the 103 crops of the label check, Assaf's 77 rows). The 150 random photos of the blur work were not recorded in the repo, so a few of their photos may be drawn again (about 9% of unlabelled photos); none of their crops were labelled.
- **Sample:** 120 crops, one per photo, stratified by `lap_norm_224` (seed 20261212): 45 below 0.055, 30 in 0.055-0.09, 45 at 0.09 or more. Each row carries `weight` (stratum pool / drawn) for whole-run rates.
- **Scores kept for the analysis, never shown on the page:** `lap_norm_224`, DinoVdeau's 31 class scores and margin (masked_square crop), the baseline's predicted genus.
- **Review page (blind):** the masked crop and the crop with surroundings; two questions: *What is the masked part?* (hard coral / soft coral / dead coral / giant clam / other / can't tell) and *Sharp enough to name the genus?* (sharp / a bit soft, still usable / too blurred to name); optional note.
- **Rules for the cut-offs (`summarize_audit.py`):**
  - Blur: the loosest `lap_norm_224` line that flags at most 5% (weighted) of crops answered *sharp*. Report how many *too blurred* crops it catches and the share of all crops flagged.
  - DinoVdeau: on crops not *too blurred*, the loosest margin line above which at most 5% (weighted) of hard and soft corals fall. Report how many dead coral / clam / other crops it catches.
  - Only after both lines are fixed: score them once on Assaf's landscape rows (exact / group / unidentifiable / no answer / wrong).
- **Limits:** one non-expert reviewer; 120 crops give rates with intervals of several points; soft corals count as coral here (they are outside the 20 target genera, which is a separate question).

## Files

| File | What |
|---|---|
| `build_audit.py` | Colab cell: pool, sample, DinoVdeau scores, images; writes `<reports>/coral_audit_<date>/audit.zip` and `items.parquet` |
| `audit_page.html` | the blind review page; loads `items.json` and `img/` from beside it (published as a claude.ai artifact with a `db` collection `audit`) |
| `summarize_audit.py` | the analysis and the two cut-offs, by the rules above |
| `draft_rubric.md` | the instructions the drafting subagents followed (images only) |
| `draft_answers.csv` | the 120 model drafts (`uid, what_draft, sharp_draft, conf_draft, note_draft`) |

## How to run

1. Colab, `notebooks/02_zero_shot.ipynb` from GitHub, first cell: `BRANCH = "feat/blur-flag"`, `EXTRAS = "dino,viz"`; run setup and config.
2. New cell: `exec(open(f"{REPO_DIR}/docs/experiments/2026-12-11_coral_audit/build_audit.py").read())`.
3. Unzip `audit.zip` next to `audit_page.html` (images into `img/`) and publish; collect the answers; `python summarize_audit.py items.parquet answers.csv`.
