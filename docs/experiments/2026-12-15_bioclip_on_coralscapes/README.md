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

## Results

(after the run)
