# The final pipeline (December 2026)

The pipeline the project agreed on: every step below was adopted by the lead after a test whose
rule was fixed before the result was seen ([`output_decisions.md`](output_decisions.md) has the
evidence; [`project_record.md`](project_record.md) has what was tried and dropped). Nothing tried
after 2026-12-15 beat it.

## What it does, in order

| # | Step | Command / notebook | Output |
|---|---|---|---|
| 1 | **Segment** each photo into colony masks with CoralSCOP (SAM with coral weights; points per side 32, pred IoU 0.60, stability 0.55) | `python -m coralid segment` · notebook 01 (GPU) | `json/<photo>.json` |
| 2 | **Filter** the masks: area ≥ 25,000 px, aspect ≤ 3, of two nested masks keep the smaller, sharpness ≥ 80, ≥ 500 visible px | `python -m coralid build-manifest` · notebook 01 | `manifest/manifest.parquet` (16,080 kept) |
| 3 | **Name** each kept crop zero-shot with BioCLIP fine-tuned on ReefNet (masked crop, `taxonomy_v1` prompts, 20 genera); save its embedding | `python -m coralid zero-shot` · notebook 02 (GPU, ~25 min) | `predictions/...__all.parquet`, `features/finetuned-bioclip__masked.npz` |
| 4 | **Gatekeeper scores**: P(usable living hard coral / not usable / blurred) per crop | `docs/experiments/2026-12-14_usable_classifier/train_usable.py` in Colab (see "Limits") | `reports/usable_classifier_2026-12-14/usable_scores.parquet` |
| 5 | **Final answers**: the rules below, in order | `python -m coralid final` · notebook 06 (CPU, 1 min) | `reports/final_<date>/` |

The rules of step 5, in their fixed order (`coralid.final`):

1. Favia's probability is added to Dipsastraea's (one genus in current taxonomy).
2. Close calls: if the top genus is in a look-alike group (massive: Dipsastraea, Favites,
   Goniastrea, Leptastrea, Cyphastrea; lobophylliid: Acanthastrea, Lobophyllia) and leads the
   group's next genus by less than 0.10, `uncertain = True`. The genus stays the answer.
3. Pavona is answered only when BioCLIP gives it at least 0.95; otherwise `unidentifiable`.
4. Answers of Pavona, Montipora, Echinopora and Leptastrea get `low_reliability = True`.
5. The gatekeeper: a crop with P(not usable) above 0.893 answers `not_coral` if "not usable" is
   likelier than "blurred", else `unidentifiable`. It answers 70.9% of crops.

## The output (`reports/final_<date>/`)

| File | Content |
|---|---|
| `final_answers.csv` / `.parquet` | one row per kept crop: `image_name, coral_id, bbox, area, answer` (a genus, `not_coral` or `unidentifiable`), `answer_kind, confidence, uncertain, uncertain_group, low_reliability, gate_status, p_not_usable, top_genus` |
| `genus_mix.csv` | the genus answers' mix against the survey counts |
| `per_photo_counts.csv` | per photo: crops, genus answers, and the count of each answer |
| `summary.json` | the counts, the survey distance, and the provenance (commit, inputs) |
| `README.txt` | the columns explained, for people who did not build it |

Run of 2026-12-20 (`reports/final_2026-12-20/`): 16,080 crops in 1,709 photos; 10,626 genus
answers, 2,574 `not_coral`, 2,880 `unidentifiable`; survey distance 0.210.

## How good it is

- **Which crops it answers:** about 63% of genus answers are usable living hard coral (200 fresh
  crops; the lead saw the decisions on the 52 where the gatekeeper and the earlier filters
  disagreed, so not blind).
- **The genus names:** on Assaf's 51 expert-labelled landscape crops, 35 exact, 1 set aside, 15
  wrong. The 15 wrong ones: 8 confident answers inside the look-alike groups on mostly clear
  crops, 5 poor crops (photo edge, shadow, mask off the coral), 2 Porites missed.
- **The genus mix:** total variation distance 0.210 from the survey's mix. Largest gaps: Platygyra
  under-named (8.8% vs 18.1% of the survey), Porites over-named (9.0% vs 3.9%), Acropora and
  Dipsastraea over-named by 3-4 points.

**Use it for:** where corals are, how many crops are usable, and the mix of the distinctive genera
(Acropora, Pocillopora, Stylophora, Seriatopora, Millepora, Porites, Galaxea).
**Use with care:** per-genus counts of the massive look-alikes and of the four low-reliability
genera; any per-site comparison (no confidence intervals can be claimed with the labels we have).

## Limits

- The gatekeeper's scores come from an experiment script, not a library command: new photos need
  DINOv2-large embeddings and DinoVdeau scores, then that script. Making it a saved model with its
  own command is the first engineering item of [`future_work.md`](future_work.md).
- The photos are 1.4-1.8x larger than the 2,560 px frame the masks are made in; the pipeline
  never uses that extra detail (it would reach too few crops to matter, 2026-12-16).
- There is no site field in the data; per-site results need a photo-to-site table.
