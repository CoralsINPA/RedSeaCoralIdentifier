# 2026-12-14: the 15 wrong expert answers

**What:** a look at the genus answers of the adopted output (Favia merged, look-alike groups, the gatekeeper) that are wrong on Assaf's 51 in-set landscape rows. Descriptive only: nothing is trained, tuned or chosen here.

**Caveat, stated before looking:** this opens Assaf's set row by row. Any rule later proposed *because of* what these 15 crops show is no longer tested blind by the same 15 rows; a plan built after this look must justify its choices from other evidence (outside data, the blind check, the literature), and its expert score is reported with that caveat.

**Code:** `show_errors.py` (Colab, CPU, after the bootstrap and config cells of notebook 02). Output: Drive `<reports>/expert_errors_<date>/` (`errors.csv`, `sheet.jpg`, `crops.zip`).

## Results (run 2026-12-14, Colab CPU, 32 s)

Reproduces 35 exact / 1 set aside / 15 wrong. Drive: `<reports>/expert_errors_2026-12-14_2/` (the first folder, without `_2`, has wrong runner-ups on the two Leptastrea rows: the `low_reliability` column was read as a genus; fixed in 8a3d304). Log: `<reports>/colab_log_expert_errors_2026-12-14.txt`. Crop quality was judged by Claude from the pictures (not blind, not an expert).

| # | Crop | Expert | Answer (conf.) | Runner-up | Same look-alike group? | Crop |
|---|---|---|---|---|---|---|
| 1 | IMG_8931#63 | Acanthastrea | Lobophyllia 0.83 | Pocillopora 0.09 | yes (lobophylliid) | fair: pale, patchy surface |
| 2 | P1300383#27 | Acanthastrea | Lobophyllia 0.79 | **Acanthastrea** 0.19 | yes (lobophylliid) | fair: dark, shaded |
| 3 | IMG_8930#0 | Dipsastraea | Acanthastrea 0.78 | **Dipsastraea** 0.14 | no (lobophylliid vs massive) | clear |
| 4 | IMG_8953#3 | Dipsastraea | Favites 0.91 | Acanthastrea 0.08 | yes (massive) | fair: thin strip of a colony |
| 5 | P3130467#13 | Dipsastraea | Leptastrea 0.54 | Pavona 0.06 | yes (massive) | clear |
| 6 | P3130467#44 | Dipsastraea | Leptastrea 0.81 | Favites 0.05 | yes (massive) | clear |
| 7 | IMG_7266#8 | Favites | Dipsastraea 0.97 | **Favites** 0.02 | yes (massive) | clear |
| 8 | IMG_8891#17 | Favites | Goniastrea 1.00 | **Favites** 0.00 | yes (massive) | clear |
| 9 | IMG_7223#7 | Goniastrea | Dipsastraea 0.59 | Acanthastrea 0.06 | yes (massive) | clear |
| 10 | IMG_7266#35 | Goniastrea | Hydnophora 0.80 | Leptastrea 0.05 | no | poor: cut by the photo edge |
| 11 | IMG_7067#34 | Echinopora | Porites 0.98 | Leptastrea 0.01 | no | poor: dark, in shadow |
| 12 | P1300673#58 | Montipora | Acropora 0.84 | Hydnophora 0.11 | no | poor: mask mostly off the coral |
| 13 | IMG_8888#10 | Platygyra | Galaxea 0.15 | Dipsastraea 0.13 | no | poor: cut by the photo edge, distant |
| 14 | IMG_7218#32 | Porites | Cyphastrea 0.36 | Lobophyllia 0.13 | no | clear |
| 15 | IMG_7223#21 | Porites | Dipsastraea 0.98 | Leptastrea 0.01 | no | poor: small piece at the photo edge |

What they have in common:
- **8 of 15 would be right as a group answer** (6 massive, 2 lobophylliid), and these are mostly clear crops. The group rule never fired because it only answers a group on close calls (lead under 0.10); these answers are confident (0.54-1.00).
- **The other 7 are mostly poor crops** (5 of 7: photo edge, shadow, mask off the coral); three of all 15 sit close to the gatekeeper's line (P(not usable) 0.82-0.86, line 0.893). The two clear ones are Dipsastraea called Acanthastrea and Porites called Cyphastrea.
- **Porites is missed with near-zero probability** (true genus ranked 17th of 19 on both Porites rows).
- The true genus is the runner-up on 4 of 15, above 0.10 on only 2: re-ranking BioCLIP's own scores would not fix much.
- By true genus: Dipsastraea 4, Favites 2, Goniastrea 2, Acanthastrea 2, Porites 2, Echinopora, Montipora, Platygyra 1 each.

Because these rows were opened one by one, a rule chosen because of them cannot be tested blind on them (see the caveat above).
