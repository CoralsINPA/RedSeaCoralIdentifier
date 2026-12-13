# Blind check of the pipeline's output (designed 2026-12-13)

**Why.** Everything so far rests on the coral audit (120 crops, model-drafted answers the lead approved, not blind) and on Assaf's set (confident, clear crops: it can show that a filter does no harm, not that it helps). The gain of the non-coral call on the full run (genus answers on usable hard coral, 41% to 47%) is a projection. This check measures the output directly, blind, and looks at what the non-coral call removes. It is also the fresh sample on which the blur classifier (`../2026-12-13_blur_classifier/`, trained on the audit only) is tested.

**Decided by the lead (2026-12-13):** 150 answered + 50 not_coral crops; the output checked is merged+groups with the non-coral call (provisionally adopted) and **without** blur routing (the blur decision is open); the second labeller is Claude subagents.

**Status.** Design fixed before any crop was drawn.

## Design (fixed before any crop was drawn)

- **Output checked:** the 20-genus baseline, Favia merged, look-alike groups, then the non-coral call (DinoVdeau margin > 0.58). Stratum **answered** = crops still given a genus or group; stratum **not_coral** = the rest.
- **Pool:** every kept crop on photos that hold none of the crops labelled before (the 103-crop label check, Assaf's 77 rows, the 120-crop coral audit). No size or blur limit: this is the output as it is.
- **Sample:** one crop per photo across both strata, seed 20261213: 150 answered, 50 not_coral. `weight` = the stratum's pool / crops drawn, for whole-run rates.
- **Labels:**
  - **The lead, blind:** the review page (`check_page.html`, db collection `check`) shows the masked crop and the crop with surroundings, nothing from any model, in a shuffled order, and does not say which stratum a crop is from. The same two questions as the audit: *What is the masked part?* (hard / soft / dead / clam / other / can't tell) and *Sharp enough to name the genus?* (sharp / a bit soft, still usable / too blurred to name).
  - **Second labeller:** Claude subagents, from the two images only, with the audit's rubric (`../2026-12-11_coral_audit/draft_rubric.md`), each seeing nothing but its own crops. Their answers are not on the page (no `model.json`) until the lead has answered all 200.
  - **Side-by-side pass (added at the lead's request, before any label):** after the blind pass, the page shows the subagents' answers next to hers, disagreements first; she may change an answer, saved apart (`what2`, `sharp2`), so the blind answers stay as they were.
- **Analysis (`analyse_check.py`), fixed now; the lead's answers are the labels, the subagents' a second opinion:**
  1. **Precision of the output** (main number, on the blind answers; the side-by-side version is reported beside it): the weighted share of answered crops that are a living hard coral not too blurred to name ("usable hard coral", as in `../2026-12-11_coral_audit/projection.py`), with a bootstrap 90% interval; and what the rest is (soft, dead, clam, other, can't tell; too blurred). Also, on the same crops, what blur routing at 0.055 and the blur classifier's flag (if one is chosen) would leave.
  2. **What the non-coral call removes:** in the not_coral stratum, the share that is non-coral (dead, clam, other), coral (hard, soft), can't tell; with whole-run rates (how much of the run is a living hard coral answered not_coral).
  3. **Agreement**, the lead vs the subagents: raw agreement and Cohen's kappa on *what* (six answers, and coral / non-coral / can't tell) and on *sharp* (three answers, and too blurred vs not).
  4. **Blur classifier, honest test** (only if a score was chosen by its own rules, before this sample was labelled): weighted AUC (too blurred or can't tell vs the rest) of the chosen score and of `lap_norm_224`, and at its fixed line the share of the run flagged and of positives caught.
- **Limits:** one non-expert labeller (the lead); the subagents are a model, so agreement is human vs model, not between two experts. 150 answered crops give the precision to about ±8 points.

## Files

| File | What |
|---|---|
| `build_check.py` | Colab cell (CPU): pool, sample, images; writes `<reports>/blind_check_<date>/check.zip` and `items.parquet` |
| `check_page.html` | the blind review page (a copy of the audit page with its own collection `check`); its side-by-side mode appears once `model.json` is beside it and every crop is answered |
| `analyse_check.py` | the analysis above (run locally on the Drive files and the two answer sets) |

## Results

Not labelled yet.
