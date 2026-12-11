# 2026-12-11: label-free round 3 (prompt sets, non-coral gate)

**Al-Wajh.** ReefNet removed its Red Sea test set (Al-Wajh) from `ReefNet/ReefNet-1.0` on 2026-11-14, commit dbf7f0fa: "this test dataset is no longer part of ReefNet". It was not taken from the repository history. Using it would need the ReefNet authors' permission.

**Run.** `coralid.label_free.round3_report` in Colab (arielle222, T4, branch `feat/label-free-round1` at 6d65695), from the saved BioCLIP-FT features: `rescore` wrote `predictions/finetuned-bioclip__worms_v1__hard20__all.parquet` and `..._reefnet_v1_...`. Tables in `reports/label_free_round3_2026-12-11/` (and an identical `_2`, from an accidental second run).

**Prompt sets** (expert landscape rows after Favia merge and groups, n = 51; survey distance = total variation distance to the 20-genus survey mix):

| Set | Exact genus | Fixed / broken vs taxonomy_v1 | Survey distance |
|---|---|---|---|
| taxonomy_v1 | 36 | | 0.396 |
| worms_v1 | 36 | 0 / 0 | 0.395 |
| reefnet_v1 | 37 | 1 / 0 (IMG_8930 #0, Dipsastraea) | 0.438 |

The fixed rule picks worms_v1 by 0.001: no real difference. `taxonomy_v1` stays the default. reefnet_v1's one extra expert row is not a reason to switch (it is further from the survey, and choosing on the expert set is what the plan rules out).

**Gate** (15 distractors, threshold 0.5 fixed in advance): "other" for 45.7% of all crops; by DinoVdeau cluster: giant clams (14) 98.5%, substrate (8) 52.2%, other clusters 45.0%. Expert rows: in-set hard corals 11.1% (6 of 54: Porites, Platygyra, Dipsastraea, 2 Montipora, Stylophora), soft corals 80% (4 of 5), unidentifiable 18.8% (3 of 16). Diagnostic at stricter cut-offs, share sent to "other":

| Cut-off | 0.5 | 0.8 | 0.9 | 0.95 | 0.99 |
|---|---|---|---|---|---|
| giant clams | 0.985 | 0.938 | 0.923 | 0.908 | 0.877 |
| other clusters | 0.451 | 0.140 | 0.097 | 0.076 | 0.018 |
| substrate | 0.524 | 0.047 | 0.011 | 0.004 | 0.000 |

Median p_other: substrate 0.51, other clusters 0.45, giant clams 1.00. The text prompts do not tell substrate from coral; they do find giant clams. Rejected as specified; the code stays (`coralid.gate`) for a giant-clam-only test.

**Where the label-free work stands.** Round 1 (Favia merge, look-alike groups): 34 → 36 of 51. Round 2 (square padding): rejected. Round 3: no gain. Remaining ideas that need no labels: a giant-clam-only gate; a substrate filter from the DinoVdeau head's own non-coral classes (Sand, Rubble, Rock; unverified head); ZLaP or BioCLIP 2 were to follow only if round 3 showed headroom, and it did not.
