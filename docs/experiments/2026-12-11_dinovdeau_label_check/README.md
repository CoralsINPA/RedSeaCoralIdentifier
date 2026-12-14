# DinoVdeau label check: a reviewer looks at the crops (2026-12-11, in progress)

**Question.** Does DinoVdeau's own classifier head (round 4) see what a person sees? In particular, when it and the October DINO clusters disagree about whether a crop is coral, which one is right?

**Who.** Arielle (project lead, not a coral taxonomist), on a review page. "Dead coral" is answered as **not coral**, which is also how the head's margin counts the `Dead_coral` class.

**Status.** Finished 2026-12-11: 92 answers (the 88 cards plus 4 answered before the named expert crops were removed). Final snapshot: `answers_2026-12-11_final.csv` (`answers_2026-12-11.csv` is the 30-answer interim). The reviewer is not a coral expert; dead vs alive and blurred crops are the least certain calls.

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

## Result (92 answers: 32 coral, 45 not coral, 15 unsure)

From `python summarize.py answers_2026-12-11_final.csv` and `python deeper.py answers_2026-12-11_final.csv <manifest.parquet>`:

- **What the non-corals are:** 37 of 45 dead coral (often with algae), 8 giant clams. Dead coral is the main non-coral object among these crops; sand and rubble barely appear.
- **The head's margin ranks well, but margin 0 is the wrong cut-off.** AUC (non-coral vs coral): 0.80 on the cluster sample, 0.87 within the coral clusters, 0.75 over all clear calls without a blur note, 0.68 over all clear calls. At margin 0 it flags 96% of non-corals and 59% of corals; at 0.7, 49% and 25%; at 0.8, 31% and 16%.
- **Its weak spot is blurred living corals.** Assaf's unidentifiable crops: the reviewer called 10 coral, 5 unsure, 1 not; most of the coral ones are noted as blurred and get high margins.
- **The head beats the clusters.** On 62 cluster-sample crops with a clear call the head (at margin 0) agrees with the reviewer on 53, the clusters on 48. The "coral clusters" hold a lot of dead coral: in "coral cluster, head says non-coral" she called 11 of 15 not coral; in "coral cluster, head agrees" 11 of 11 coral. So the October clusters are a poor stand-in for coral / not coral, and the head's within-cluster ranking is the better signal.
- **Labels fit:** yes 24, partly 37, no 27, blank 4. They fit dead coral and well-defined living colonies; blurred corals and clams get `Sand`, `Rock`, `Sea_cucumber`, `Useless`.
- **The pipeline's blur measure does not see the blur she saw.** The 12 crops with a "blurred" note sit at a median 70th percentile of sharpness among all 16,080 kept crops (others: 61st); AUC 0.44, no better than chance. The blur filter has not changed since 2026-10-11 (masked-crop Laplacian variance >= 80, which removes 0.7% of crops; the mask outline reads as sharp). See `docs/algorithm_ideas.md` idea 2.

**Reading.** As a non-coral signal, the head is useful for dead coral and clams if its cut-off is set from labels (not 0), and blurred crops are removed first by a working blur gate. Whether dead coral should be excluded at all is a domain question (does the survey count only living colonies?). The crops were chosen to hit disagreements, so none of these counts is a rate over all crops, and the labels are a non-expert's.

## Next

- Idea from the reviewer: the same kind of visual check for the October clusters (are cluster 8 and 14 pure, and what do the coral clusters really hold), to see whether the clusters are the more usable non-coral signal.
