# DinoVdeau label check: a reviewer looks at the crops (2026-12-11, in progress)

**Question.** Does DinoVdeau's own classifier head (round 4) see what a person sees? In particular, when it and the October DINO clusters disagree about whether a crop is coral, which one is right?

**Who.** Arielle (project lead, not a coral taxonomist), on a review page. "Dead coral" is answered as **not coral**, which is also how the head's margin counts the `Dead_coral` class.

**Status.** In progress: 30 of 88 cards answered on 2026-12-11. Snapshot: `answers_2026-12-11.csv`. Re-run `summarize.py` on a newer snapshot when more answers come in, and update this file.

## What was built

| Step | Code | Output |
|---|---|---|
| Score 365 cluster-sample crops and the 77 expert rows with the head, 3 crop formats | `coralid.explore.head` (`score_crops`, `noncoral_margin`); orchestration in `../2026-12-11_dinovdeau_head/round4_scratch.py` (partial) | Drive `<run>/reports/dinovdeau_head_2026-12-11/sample_scores.parquet`, `<run>/reports/dinovdeau_head_expert_2026-12-11/expert_scores.parquet` |
| Pick 103 crops and cut two images of each (masked on black, as the model saw it; bounding box with 40% context), longest side 240 px | `build_gallery.py` (Colab scratch cell, recovered verbatim) | Drive `<run>/reports/dinovdeau_gallery_2026-12-11/gallery.zip` (206 JPEGs + `items.json`); `items_103.json` here |
| Review page | `review_page.html` (self-contained page; images load from `img/<key>_m.jpg` and `img/<key>_c.jpg`, i.e. the unzipped `gallery.zip`) | A private claude.ai artifact. Answers save to the artifact's database (`reviews/<key>`: coral, labels, note) and to the browser; the "Copy results" button copies a CSV |
| Compare answers with the head and the clusters | `summarize.py` | printed summary (below) |

**Selection (masked_square crop, margin = best non-coral class minus best coral class; positive = leans non-coral):**
- 20 crops from coral clusters with the highest margin ("coral cluster, head says non-coral");
- 20 substrate-cluster (cluster 8) crops with the lowest margin ("substrate cluster, head says coral"; their margins are still mostly above 0, so at margin 0 the head also calls most of them non-coral);
- 12 + 12 where the head and the cluster agree most strongly;
- 8 random giant-clam-cluster (cluster 14) crops (`random_state=0`);
- the 10 expert hard corals with the highest margin;
- all 21 expert soft-coral and unidentifiable rows.

**Changed during the review.** The reviewer pointed out that crops Assaf had already named need no coral / not-coral answer. The 15 named crops (10 hard corals, 5 soft corals) were removed from the page, leaving 88. Four of them had already been answered (all "coral", consistent with Assaf). The 16 "unidentifiable" rows stayed: Assaf could not name a genus, which does not say whether the crop is coral at all.

## Result so far (30 answers: 11 coral, 12 not coral, 7 unsure)

From `python summarize.py answers_2026-12-11.csv`:

- **At margin 0 the head calls almost everything non-coral.** It called non-coral all 12 crops the reviewer called not coral (dead coral, dead coral with algae, giant clams), and also 9 of the 11 she called coral. That includes all 4 Assaf-named corals she answered. Median margin: coral 0.63, not coral 0.79, so the score barely separates them.
- **Head vs clusters** (17 cluster-sample crops with a clear call): each agrees with the reviewer on 14. On the deciding group ("coral cluster, head says non-coral") she said coral on 3 and not coral (dead coral) on 3.
- **Labels fit what she sees:** yes 3, partly 12, no 13, blank 2. "Partly" is mostly dead coral (`Dead_coral`, `Rock`, `Algae_*`). On living corals the top classes are rarely right (`Sand`, `Rock`, `Sea_cucumber`, `Useless`).
- **Assaf-unidentifiable:** 2 coral (both noted as blurred), 2 unsure. The head rejected both corals strongly (margins about 0.91).

**Reading (provisional).** As a coral / not-coral gate at margin 0, the head would throw out most real corals. It may still be useful as a narrower "dead coral or giant clam" flag, or at a much higher cut-off. The crops were chosen to hit disagreements, so none of these counts is a rate over all crops. This complements the expert-set result (AUC 0.84 non-targets vs hard corals): that test had almost no substrate or dead coral in it.

## Next

- Finish the 88 cards, re-run `summarize.py`, update this file and `docs/attempts_log.md`.
- Idea from the reviewer: the same kind of visual check for the October clusters (are cluster 8 and 14 pure, and what do the coral clusters really hold), to see whether the clusters are the more usable non-coral signal.
