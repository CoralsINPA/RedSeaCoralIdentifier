# Blind check of the pipeline's output (designed 2026-12-13)

**Why.** Everything so far rests on the coral audit (120 crops, model-drafted answers the lead approved, not blind) and on Assaf's set (confident, clear crops: it can show that a filter does no harm, not that it helps). The gain of the non-coral call on the full run (genus answers on usable hard coral, 41% to 47%) is a projection. This check measures the output directly, blind, and looks at what the non-coral call removes. It is also the fresh sample on which the blur classifier (`../2026-12-13_blur_classifier/`, trained on the audit only) is tested.

**Decided by the lead (2026-12-13):** 150 answered + 50 not_coral crops; the output checked is merged+groups with the non-coral call (provisionally adopted) and **without** blur routing (the blur decision is open); the second labeller is Claude subagents.

**Status.** Done 2026-12-14: the lead labelled all 200 crops blind; results below. The side-by-side pass is optional and has not been done (no answer changed).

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
| `answers_lead.csv`, `answers_model.csv` | the lead's blind answers (copied from the page) and the subagents' (with confidence and a note) |
| `analysis_output.txt` | the script's output (blur part with the frozen M2 score) |

## Results (2026-12-14)

Sample: 227 photos excluded; pool 13,233 crops on 1,482 photos (10,574 answered, 2,659 not_coral); 150 + 50 drawn (weights 70.5 and 53.2). Files on Drive: `<reports>/blind_check_2026-12-13/`; the page db was not declared while the lead labelled (an oversight), so her answers were copied from the page and are `answers_lead.csv`.

1. **Precision of the output: 54.7% (90% 48.0-61.3%)** of answered crops are usable living hard coral (60.0% hard coral, 26.7% dead, 12.0% can't tell, 1.3% other; 15.3% too blurred). Without the non-coral call the same measure over all crops is 49.7%, so the call adds **+5.0 points**, as the audit projected (+5.6, from a lower level: 41% to 47%). Blur routing at 0.055 on top: 56.6%, answering 90.7% of these crops.
2. **What the non-coral call removes:** of the not_coral crops, 46% are non-coral (44% dead, 2% other; 90% 34-58%), **36% living hard coral**, 18% can't tell. So **13% of the run's living hard coral (12% of the usable) is answered not_coral**, against the at-most-5% the audit rule aimed for. The flag is right less than half the time it fires.
3. **Agreement with the subagents:** what: raw 59%, kappa 0.40 (coral / non-coral / can't tell: 78%, 0.62); sharp: raw 64%, kappa 0.42 (too blurred vs not: 82%, 0.49). The largest systematic difference: what the lead calls dead coral the subagents often call other (29 of 62), and they call 31 of her "a bit soft" crops too blurred.
4. **Blur, exploratory** (the frozen M2 score, `../2026-12-13_blur_classifier/freeze_exploratory.py`; no score was chosen by the rules): weighted AUC M2 0.819 vs `lap_norm_224` 0.773 (difference +0.046, bootstrap 90% -0.019 to +0.112; M3 0.830). At its fixed line M2 flags 12.3% of the run and catches 33% of positives while flagging 5% of the rest (the budget held on fresh crops); `lap_norm_224` at 0.055 catches 27% for 5.3%, at its own audit line 20% for 3.9%.

**Reading.** The output is better than the audit suggested (55% usable vs a projected 47%) and the non-coral call does raise it by about 5 points. But it costs more real coral than designed: about one in eight living hard corals is set aside, because on these blind labels a large share of what DinoVdeau calls non-coral is living coral. M2 is again somewhat better than `lap_norm_224` at finding blurred crops, but on 200 fresh crops the gain is again not clear of zero. Labels: one non-expert (the lead), agreement with the model moderate.

**By predicted genus (added after the results, not in the design; small counts):** of the answered crops, usable living hard coral: Stylophora 10 of 11, Platygyra 7 of 8, Hydnophora 5 of 5, Acanthastrea 4 of 5, Dipsastraea 14 of 21, Porites 7 of 12, Acropora 14 of 25, but Pavona 2 of 13, Montipora 1 of 8, Echinopora 2 of 11, Leptastrea 2 of 8. Most Pavona (8 of 13), Montipora (6 of 8) and Leptastrea (4 of 8) answers are dead coral, not blur. The 18 living hard corals the non-coral call set aside are spread over 9 predicted genera (Pavona, Acropora, Dipsastraea 3 each; Montipora, Millepora, Porites 2).
