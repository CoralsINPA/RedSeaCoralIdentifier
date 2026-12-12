# Coral audit: a fresh, random set of crops for both cut-offs (prepared 2026-12-11)

**Why.** The two non-coral and blur signals need cut-offs chosen on data nothing was tuned on:
- The blur flag line (0.055 on `lap_norm_224`) was chosen on Assaf's expert set (`docs/blur_filter.md`, correction), so it is provisional.
- The 92 answers of the DinoVdeau label check were picked at the extremes of DinoVdeau's own score and were used to choose the blur measure, so they cannot set or test a cut-off.
- Only 12 blurred crops were labelled.

**Status.** Built 2026-12-11 (Colab T4; pool 14,462 crops on 1,602 photos; 45 / 30 / 45 drawn), output on Drive `<reports>/coral_audit_2026-12-11/` (`audit.zip`, `items.parquet`). Review page published as a private claude.ai artifact (slug `71b07f9a-6c3e-46ea-8235-a710018256a3`, db collection `audit`); all 120 answered (model-drafted, checked by the reviewer, see below); both lines set and scored once on the expert set (Results).

## Change: model-drafted answers, checked by the reviewer (2026-12-11)

After 1 of 120 answers, the reviewer chose to have a model draft the answers and check them herself, instead of answering blind.

- **Drafting:** three Claude subagents acting as a Red Sea coral ecologist, 40 crops each, one shared rubric (`draft_rubric.md`). They saw only the two images of each crop (masked, with surroundings): no blur score, DinoVdeau score or predicted genus, and no other file. Each gave `what`, `sharp`, a confidence (`high` / `low`) and a short note. Drafts: `draft_answers.csv` (120 rows).
- **Draft tallies:** what = hard 53, unsure 28, other 23, dead 9, soft 5, clam 2; sharp = soft 54, blurred 54, sharp 12; confidence low 93, high 27.
- **On the page:** the 119 crops the reviewer had not answered were written into the `audit` collection with the draft pre-selected, `src: "claude_draft"`, and the draft kept in `what_draft`, `sharp_draft`, `conf_draft`, `note_draft`; the page note starts with `[draft]` (`[draft, LOW]` for low confidence). The reviewer's own answer (`IMG_6961.JPG#12`) was not touched; the draft for it agreed on both questions.
- **Checked vs not:** the page adds a timestamp `t` on every tap, and drafts have none. The reviewer taps the right answer on every crop (even when the draft is right); a crop without `t` is unchecked and is reported separately.
- **What this costs:** the answers are no longer blind; a checker anchors on the draft. The analysis reports the reviewer's agreement with the drafts (both questions) and how many answers she changed, and both cut-offs are stated as resting on "model-drafted, human-checked" labels. The drafts' sharpness calls look strict (only 12 of 120 `sharp`); the blur rule uses crops answered `sharp`, so the reviewer's sharpness answers matter most.

## Results (2026-12-11)

**Answers** (`answers.csv`): the reviewer tapped 16 crops (her own first answer + 15 drafts) and approved the other 104 drafts as they stood. Against the drafts she changed 5 `what` answers (hard to dead, clam to unsure, soft to dead, soft to hard, unsure to hard) and 5 `sharp` answers (3 towards less blurred, 2 towards more). Totals: hard 54, unsure 28, other 23, dead 11, soft 3, clam 1; sharp 11, a bit soft 55, too blurred 54.

**Whole run (weighted by stratum):** hard coral 46%, other 23%, unsure 15%, dead coral 13%, clam 1.7%, soft coral 0.8%; too blurred to name the genus 31.5%. By stratum, too blurred: 26 of 45 below 0.055, 17 of 30 in 0.055-0.09, 11 of 45 at 0.09 or more.

**Blur line, by the rule** (`summarize_audit.py`): `lap_norm_224` AUC 0.685 for too blurred vs the rest. The loosest line flagging at most 5% (weighted) of *sharp* crops is **0.083**. It flags 18.6% of all crops and catches 33% (weighted) of the too-blurred ones. It is not stable: only 11 crops were answered sharp, and the line is set by the 3 of them below 0.09 (0.051, 0.082, 0.083), because the high stratum's weight (253 per crop) dominates the 5% budget. Bootstrap within strata (2,000 draws): 90% interval 0.051-0.242.
- Sensitivity, *not* the rule: with sharp + "a bit soft, still usable" as the crops to keep, the line would be 0.045 (flags 8.7%, catches 17%). The old 0.055 flags 11.9% and catches 22%.

**DinoVdeau line, by the rule:** on crops not too blurred, margin AUC 0.824 for non-coral (dead, clam, other) vs coral (hard, soft). The loosest line with at most 5% (weighted) of corals above it is **0.58**. It catches 22% of non-corals (weighted; dead coral 14%). Bootstrap 90% interval 0.41-0.58.

**Expert set, scored once after both lines were fixed** (`score_expert.py`; the 0.055 row re-checks the recorded result):

| Landscape rows in set (51) | Exact | Unidentifiable | Wrong |
|---|---|---|---|
| merged+groups | 36 | 0 | 15 |
| + blur < 0.055 (provisional) | 34 | 2 | 15 |
| + blur < 0.083 (audit rule) | 32 | 4 | 15 |

The four rows set aside at 0.083 were all right before: IMG_4163#7 (Dipsastraea), IMG_7067#23 and #42 (Millepora), P1300554#9 (Pavona). Over all 77 rows the blur line flags 5 of Assaf's 16 unidentifiable rows (0.055: 4).

DinoVdeau margin > 0.58 on all 77 rows (masked crop): 1 of 54 hard corals (IMG_7067#23, Millepora, which blur also flags, so it would be answered unidentifiable), 9 of 16 unidentifiable, 2 of 5 soft corals.

**Conclusions.**
- The DinoVdeau line 0.58 is usable as a non-coral call: on the expert set it costs no hard coral that blur doesn't already set aside, and it catches over half of Assaf's unidentifiable crops. Adopting it (wiring it into the pipeline, blur overriding it) is the lead's decision.
- The blur line from this audit is not recommended. The rule produced an unstable line that costs 4 correct answers on the expert set for 1 more unidentifiable caught. `lap_norm_224` is too weak a measure (AUC 0.685 on random crops). 0.055 stays provisional, since it was chosen on the expert set. Next: the blur classifier on stored BioCLIP embeddings (handoff step 2), which now has 54 too-blurred answers to train on instead of 12.
- **Limits:** labels are model-drafted and checked by one non-expert reviewer, and 104 of 120 were approved without a tap. The blur rule's use of "sharp" alone as the crops to keep left only 11 of them.

**Projected effect on the full run** (`projection.py`, 2026-12-12; weighted audit sample, bootstrap 90% intervals). "Precision" means the share of genus answers that fall on a living hard coral not too blurred to name.

| Choice | Precision | Crops answered |
|---|---|---|
| today | 41% (31-51) | 100% |
| + DinoVdeau 0.58 | 47% (36-58) | 82% |
| + blur 0.055 | 42% (31-53) | 88% |
| + both | 48% (36-60) | 73% |
| + DinoVdeau + a perfect blur call (ceiling) | 65% (52-78) | 59% |

- The DinoVdeau gain is +5.6 points (1.4-10.2). Neither choice moves exact accuracy on the expert set much, because that set is almost all identifiable hard corals.
- **Pavona:** 14 audit crops were predicted Pavona (6.8% weighted). Only 1.1% of the run is Pavona on a usable hard coral; most of these calls fall on blurred crops (5.1%) or non-corals (4.4%). With DinoVdeau and a perfect blur call, Pavona drops to 1.4% (0.5-2.6), against 0.4% in the survey. The Pavona over-prediction looks mostly like a catch-all for junk crops, so a better blur call is where the genus-mix gain is.
- **Pavona vs blur** (`pavona_vs_blur.py`). In the audit, Pavona was given to 16% (weighted) of crops answered too blurred, 3% of "a bit soft" crops and none of the 11 sharp ones. The 14 Pavona calls were 5 unsure, 4 hard, 3 other and 2 dead. On the full run, Pavona's share falls steadily from 16% in the blurriest tenth (by `lap_norm_224`) to 6% in the sharpest. Pavona calls have a median confidence of 0.21, against 0.42 for other genera. So Pavona works as a fallback for featureless crops. Blur explains much of the over-prediction but not all of it: the sharpest tenth is still at 6%, against 0.4% in the survey.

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
| `answers.csv` | the final answers (`uid, what, sharp, checked` = `tapped` or `approved_as_is`), read from the page's `audit` collection |
| `projection.py` | projected effect of each choice on the full run, from the weighted audit sample |
| `pavona_vs_blur.py` | Pavona share by sharpness (audit) and by blur score (full run), with confidence |
| `score_expert.py` | scores the two lines once on the expert set (Drive files listed in its header) |

## How to run

1. Colab, `notebooks/02_zero_shot.ipynb` from GitHub, first cell: `BRANCH = "feat/blur-flag"`, `EXTRAS = "dino,viz"`; run setup and config.
2. New cell: `exec(open(f"{REPO_DIR}/docs/experiments/2026-12-11_coral_audit/build_audit.py").read())`.
3. Unzip `audit.zip` next to `audit_page.html` (images into `img/`) and publish; collect the answers; `python summarize_audit.py items.parquet answers.csv`.
