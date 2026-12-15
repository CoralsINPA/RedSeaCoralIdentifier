# 2026-12-15: our BioCLIP on CoralscapesV2's labelled colonies (design FIXED before the run)

**Question:** how good is the naming step we have (BioCLIP zero-shot, 20 genera, as in the pipeline) on Red Sea corals labelled by someone else, with no new labels from us? And where do our excess Pavona and Porites answers come from?

**Not a change to the pipeline.** Nothing is trained or tuned; the result only informs whether to build the CoralscapesV2 classifier (`../2026-12-14_classification_plan/`, option 1) and for which genera. Assaf's set is not used.

## Data and method (fixed)

- **Regions:** all 10,543 living-coral regions cut on 2026-12-14 (`<reports>/coralscapes_v2_crops_2026-12-14/components.parquet`: one connected region of a used class, at least the pipeline's area floor), all three splits (nothing is trained, so no split is needed).
- **Crop and model exactly as the pipeline's baseline:** the run config's `crops` (masked, 5% padding, black background, at least 500 visible pixels; a region below that is skipped and counted) and `zero_shot` (fine-tuned BioCLIP, `taxonomy_v1` prompts, `hard20`, the same logit scale), then `postprocess.finalize` (Favia merged into Dipsastraea; close calls flagged, genus kept). Cut in CoralscapesV2's own frame (1024x2048; the crop is resized to the model's input either way).
- **Two colour versions, both reported:** (a) raw; (b) colour-matched: one per-channel linear shift for all regions, moving CoralscapesV2's pooled mean and spread of each channel to ours (`coralscapes.channel_stats`, `match_colour`). Stats from the masked pixels of 500 random CoralscapesV2 regions and of 500 random crops our pipeline answers (gatekeeper applied), seed 20261215.
- **No gatekeeper on CoralscapesV2 regions:** its scores exist only for our crops. Every region gets a genus.
- **Also saved:** the BioCLIP image features of both versions (for the classifier, if it is built), and the per-region predictions.

## Numbers reported (fixed)

1. **Per genus class** (porites; pavona; galaxea; acropora + table acropora; pocillopora; stylophora; seriatopora; millepora; lobophylliidae with Acanthastrea or Lobophyllia counted right): the share of regions whose answer is in the class's genera, with a 95% Wilson interval, for both colour versions.
2. **Per CoralscapesV2 class** (all 24 used): the three most frequent answers and their shares.
3. **Where our answers come from:** for the regions answered Pavona, Porites, Lobophyllia and Acanthastrea, the share from each CoralscapesV2 class.
4. **Colour sensitivity:** the share of regions whose answer is the same in both versions.
5. Counts: regions scored, skipped (too few visible pixels), flagged `uncertain`.

## Limits (stated before the run)

- Regions are CoralscapesV2's hand-drawn polygons, not CoralSCOP's cuts; frames are GoPro video from 41 other sites; the class mix differs from the survey (Porites 8x, Stylophora 0.13x).
- Recall for the massive genera (Dipsastraea, Favites, Goniastrea, Leptastrea, Cyphastrea, Platygyra, Echinopora, Hydnophora, Montipora) cannot be measured: CoralscapesV2 has no class for them.
- "brain", "massive", "encrusting", "hard coral" and "other coral" mix genera, so an answer there is neither right nor wrong; they show only where answers go.
- Classes with few regions (seriatopora 24, fungiidae 20, meandering 33) give wide intervals.

## Run

`score_coralscapes.py`, Colab T4 (about 25 minutes including the 6.75 GB download), after the bootstrap and config cells of `notebooks/02_zero_shot.ipynb` (`BRANCH = "feat/classification"`). Output: `<reports>/bioclip_on_coralscapes_<date>/`.

## Reusable copy of the regions (decided by the lead, 2026-12-15)

The first download went into a runtime's temporary disk and was lost with it, so this run downloaded the 6.75 GB again. To avoid that from now on, `save_regions.py` (run in the same runtime, after the scoring) stores every region on Drive at `CoralsMasking/external_data/coralscapes_v2/`: the square around the region (15% margin, long side at most 640 px) as a JPEG and its mask as a PNG, with its place in the frame (`coralid.coralscapes.region_window`; read back with `decode_window`). The pipeline's crops (masked, masked square) can be cut again from it. Refuses to overwrite.

**Stored 2026-12-15:** 10,543 regions, all passed the decode / area check; `regions_train.parquet` 490.8 MB, `regions_test.parquet` 76.9 MB, `regions_validation.parquet` 24.7 MB (592.4 MB in all), plus `id2label.json` and `README.txt`; log `<reports>/colab_log_save_regions_2026-12-15.txt`. First two tries failed with nothing written: an ImportError (the kernel held the older `coralid.coralscapes`; fixed by reloading it), then the kernel restarted mid-run, most likely out of memory after the scoring run; it succeeded in a fresh kernel.

## Results (run 2026-12-15, Colab T4, about 55 minutes including the download)

Drive `<reports>/bioclip_on_coralscapes_2026-12-15/` (predictions and BioCLIP features of both versions, the three tables); log `<reports>/colab_log_bioclip_on_coralscapes_2026-12-15.txt`. 10,543 regions scored, none skipped. Colour stats (mean / std per channel, RGB): CoralscapesV2 93.4, 126.2, 107.7 / 50.7, 48.4, 46.5; ours 134.7, 133.9, 110.6 / 55.5, 52.1, 48.2.

**1. Share of regions given a right genus** (raw / colour-matched; n; 95% interval of the raw share):

| CoralscapesV2 class | n | raw | matched | raw 95% |
|---|---|---|---|---|
| pavona | 78 | 0.60 | 0.38 | 0.49-0.70 |
| millepora | 194 | 0.49 | 0.57 | 0.42-0.55 |
| porites | 2871 | 0.39 | 0.30 | 0.37-0.41 |
| seriatopora | 24 | 0.38 | 0.50 | 0.21-0.57 |
| acropora (+ table) | 1474 | 0.37 | 0.41 | 0.35-0.40 |
| lobophylliidae (Acanthastrea or Lobophyllia) | 477 | 0.37 | 0.38 | 0.33-0.42 |
| stylophora | 149 | 0.34 | 0.30 | 0.27-0.42 |
| pocillopora | 1017 | 0.07 | 0.06 | 0.06-0.09 |
| galaxea | 90 | 0.03 | 0.03 | 0.01-0.09 |

**2. Where the answers go (raw):** Porites is called Millepora 29%; Pocillopora goes to Acropora 19%, Echinopora 16%, Stylophora 13%; Galaxea to Echinopora 30%, Pavona 28%. The mixed classes go mostly to Pavona, Millepora and Echinopora: massive 25 / 23 / 15%, encrusting 28 / 22 / 27% (Pavona / Millepora / Echinopora), brain coral to Platygyra 43%. Soft corals get hard-coral genera: xeniidae Pavona 37%, leather coral Stylophora 67%, nephtheidae Millepora 38%.

**3. Where answers come from (raw):** of 1,748 Pavona answers, 47 are CoralscapesV2 Pavona (2.7%); the rest come from massive 22%, xeniidae 13%, encrusting 12%, porites 10%. Of 1,443 Porites answers, 77% are CoralscapesV2 Porites. Lobophyllia answers: 39% lobophylliidae; Acanthastrea: 20%.

**4. Colour:** the answer is the same in both versions for only 54% of regions. The shift did not help overall: Porites and Pavona fell, Millepora, Acropora and Seriatopora rose; Pavona answers fell from 1,748 to 994.

**5.** Flagged `uncertain`: 288 raw, 377 matched.

**6. Added after the results (not in the fixed design), at the lead's question: by BioCLIP's confidence**, as Assaf's set holds confident crops (page 1: the 2 most confident per genus; page 2: random at confidence >= 0.5; median 0.99). `<reports>/bioclip_on_coralscapes_2026-12-15/6_by_confidence_posthoc.csv`, raw colours. "Right" = share of the class's regions at that confidence given its genus; "answers right" = share of that genus's answers at that confidence that are that class.

| class | right, all | right, conf >= 0.5 (kept) | right, conf >= 0.85 (kept) | answers right, all / >= 0.85 |
|---|---|---|---|---|
| acropora | 0.37 | 0.64 (732/1474) | 0.84 (472) | 0.60 / 0.74 |
| porites | 0.39 | 0.51 (1893/2871) | 0.57 (1318) | 0.78 / 0.82 |
| lobophylliidae | 0.37 | 0.45 (214/477) | 0.53 (70) | 0.30 / 0.71 |
| millepora | 0.49 | 0.63 (123/194) | 0.78 (77) | 0.05 / 0.06 |
| pavona | 0.60 | 0.72 (47/78) | 0.86 (29) | 0.03 / 0.08 |
| pocillopora | 0.07 | 0.13 (452/1017) | 0.20 (223) | 0.70 / 0.92 |
| stylophora | 0.34 | 0.22 (55/149) | 0.13 (23) | 0.07 / 0.30 |
| seriatopora | 0.38 | 0.67 (12/24) | 0.60 (5) | 0.02 / 0.10 |
| galaxea | 0.03 | 0.06 (35/90) | 0.17 (6) | 0.11 / 1.0 (1 answer) |

Confident answers are much better for Acropora, Porites, Lobophylliidae and Pocillopora; Millepora and Pavona stay wrong even when confident (6% and 8% of their confident answers are right), and Stylophora gets worse.

**Reading (Claude):** on another Red Sea dataset, our naming step gives the right genus for a third to a half of the colonies of the genera that can be checked, Pocillopora and Galaxea almost never. Pavona and Millepora act as fallbacks: ambiguous massive, encrusting and soft corals go there, which explains our 16x excess of Pavona. Porites answers are mostly right (77%) but most Porites colonies are missed. The answers depend strongly on colour. Limits as stated above (other camera and sites, hand-drawn regions, no gatekeeper; precision depends on CoralscapesV2's class mix).
