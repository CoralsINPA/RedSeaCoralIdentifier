# 2026-12-11: DinoVdeau's own head as a non-coral filter (round 4, steps 1-2)

Branch `feat/dinovdeau-head`. Colab (arielle222, T4), scratch cell; scores saved in `reports/dinovdeau_head_2026-12-11/` (`sample_scores.parquet`, `photo_scores.csv`).

**Pass marks fixed before running** (no audit set; stand-ins: substrate = DinoVdeau K-Means cluster 8, giant clams = cluster 14, the other clusters as mostly coral, the 54 expert hard corals): catch at least 80% of cluster 8, flag at most 5% of the other clusters, lose at most 1 expert hard coral. Stop after the sample if it misses clearly.

**Step 1, the head.** `DinoVdeauClassifier` rebuilds the head of SeatizenDOI/DinoVdeau (`create_head`: Linear 2048-1024, ReLU, BatchNorm, Dropout, Linear 1024-512, ReLU, BatchNorm, Dropout, Linear 512-31, on the class token concatenated with the mean patch token) and loads `model.safetensors` strictly; transformers 5 renamed DINOv2's attention weights (`attention.attention.query` to `attention.q_proj`, `attention.output.dense` to `attention.o_proj`, 192 keys), mapped by `match_weight_names`. All 439 backbone tensors equal `facebook/dinov2-large` (max difference 0.0): the October clusters were plain DINOv2-large features. Eight random whole photos: top classes Rock, Algae_limestone, Algae_sodding, No_acropore_massive, No_acropore_sub_massive at 0.92-0.99, plausible.

**Step 2, crop formats** (365 crops, each cut three ways; margin = best non-coral class score minus best coral class score):

| Crop | AUC substrate vs other clusters | AUC clams vs other clusters | Median margin: substrate / clams / other |
|---|---|---|---|
| masked on black (`masked_square`) | 0.645 | 0.704 | 0.42 / 0.54 / 0.25 |
| bounding box | 0.685 | 0.755 | 0.41 / 0.48 / 0.08 |
| masked, blurred surroundings | 0.717 | 0.716 | 0.43 / 0.51 / 0.19 |

Mean class scores (blurred): Dead_coral 0.45 substrate vs 0.25 other clusters, Algae_assembly 0.39 vs 0.18, Algae_limestone 0.31 vs 0.17, Rock 0.27 vs 0.15; Sand and Rubble barely fire (Rubble 0.03). Cluster 8 reads as dead coral and algae-covered rock, and so does a good part of the other clusters.

**First reading (superseded below).** Against the cluster stand-ins it fails clearly: at the cut-off that flags 5% of the other clusters it catches 3-13% of cluster 8 (AUC 0.65-0.72; bootstrap 95% intervals about ±0.06). But the stand-ins are unverified: the head calls many coral-cluster crops dead coral or algae-covered rock, which may be true.

**Step 1b, real labels: the expert set** (`reports/dinovdeau_head_expert_2026-12-11/`). Cut-offs from the sample (5% and 10% of the other clusters flagged), not tuned here:

| Crop | Hard corals flagged (of 54) at 5% / 10% | Soft corals (5) and unidentifiable (16) flagged at 5% / 10% | AUC, soft + unidentifiable vs hard corals | Median margin: hard / soft / unidentifiable |
|---|---|---|---|---|
| masked on black | 1 / 1 | 4 / 6 | 0.84 | -0.04 / 0.42 / 0.64 |
| bounding box | 0 / 1 | 0 / 0 | 0.64 | -0.11 / 0.08 / 0.08 |
| blurred surroundings | 1 / 3 | 4 / 5 | 0.70 | 0.02 / 0.05 / 0.44 |

**Decision.** Not eliminated. On real labels the head keeps confirmed hard corals (1 of 54 flagged, within the bar) and separates the expert set's non-target crops from its hard corals with AUC 0.84 on the masked crop, the same crop format that looked worst against the clusters. So the clusters are a poor yardstick, and the cluster result says little about the head. Limits: 21 non-target rows (wide interval, about ±0.1); "unidentifiable" is not the same as non-coral; the expert set holds confident crops and almost no substrate, so how much substrate the head catches is still unmeasured.

**What would settle it.** A coral / not-coral audit of about 200 crops (no genus expertise needed), stratified by the head's margin and the clusters; Arielle chose not to plan around it for now. Without labels, the remaining route (a classifier on DINO features trained on cluster cores) would be judged against the same clusters it learned from.

**Step 3, a reviewer looks at the crops (in progress).** 103 crops picked to hit disagreements between the head and the clusters (`docs/experiments/2026-12-11_dinovdeau_label_check/`, code recovered from the Colab cells), shown on a private review page: is the masked part a living coral, do the head's top labels fit? The 15 crops Assaf had named were then removed (their coral status is known), leaving 88. After 30 answers (11 coral, 12 not coral, 7 unsure; dead coral counted as not coral): at margin 0 the head calls non-coral all 12 non-corals but also 9 of 11 corals, including the 4 Assaf-named ones; median margin 0.63 for corals, 0.79 for non-corals. Head and clusters each agree with the reviewer on 14 of 17 cluster-sample crops. Labels fit dead coral partly and living corals rarely. Provisional reading: not usable as a coral / not-coral gate at margin 0; maybe as a dead-coral / clam flag. Re-run `summarize.py` when the review is finished.

**Also recorded this session:** `docs/attempts_log.md` (every attempt with status and code pointers) and `docs/experiments/` (one folder per attempt, verbatim scratch cells).

**Next.** Finish the review. Suggested by the reviewer: the same visual check for the October clusters (most clusters other than 8 and 14 were never looked at, see `docs/clustering_results.md`).
