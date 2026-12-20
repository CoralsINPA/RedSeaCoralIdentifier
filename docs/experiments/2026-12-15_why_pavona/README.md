# Why does BioCLIP answer Pavona? (2026-12-15, post hoc look)

Question (lead): are the Pavona answers bad masks, blurred images, or something else? A look only:
nothing trained, tuned or chosen; Assaf's set not used. Code `look.py` (Colab, CPU, about 3 min);
output `<reports>/why_pavona_2026-12-15/` (CSV tables, picture sheets A-D); log
`<reports>/colab_log_why_pavona_2026-12-15.txt`.

## Our crops: Pavona answers (814) vs all other genus answers (10,587), medians

| | other answers | Pavona |
|---|---|---|
| BioCLIP confidence | 0.51 | 0.23 |
| margin over the runner-up | 0.34 | 0.08 |
| gatekeeper P(not usable) | 0.19 | 0.70 |
| gatekeeper P(blurred) | 0.11 | 0.33 |
| gatekeeper P(not coral) | 0.05 | 0.16 |
| sharpness (lap_norm_224, higher = sharper) | 0.25 | 0.18 |
| mask share of the photo | 1.4% | 0.9% |
| CoralSCOP predicted IoU / stability | 0.85 / 0.85 | 0.79 / 0.81 |

657 of the 814 have confidence <= 0.5; only 18 are above 0.99. Runner-up: Dipsastraea 299, Leptastrea
117, Echinopora 86, Platygyra 65. Not clustered in photos: 601 photos, at most 5 in one photo.

## CoralscapesV2: classes most often answered Pavona (>= 30 regions)

Real Pavona 60%, Xeniidae (soft coral) 38%, unnamed hard coral 37%, Turbinaria 34%, other coral 33%,
soft coral 31%, thin plate/encrusting 28%, Galaxea 28%, Millepora 27%, massive 25%. Turbinaria,
Goniopora (22%) and the soft corals are not among the 20 genera BioCLIP chooses from. False Pavona
regions are smaller (median 28,900 px vs 38,700 for other answers).

## Picture sheets (Claude's reading of 32 of our crops and 36 CoralscapesV2 regions, random, seed 0)

- A, our confident Pavona (>= 0.9): mostly smooth, featureless surfaces with no visible polyp
  structure (pale or brown blobs); a few meandering colonies; mostly sharp.
- B, our unsure Pavona (< 0.9): a mixed bag: rubble or dead rock, white skeleton, branch tips,
  smooth blobs (possibly sponge or soft coral), a meandering colony, a few blurred.
- C, CoralscapesV2 false Pavona: many clear colonies of other kinds (Porites lobes, brain coral,
  Galaxea, Xeniidae), and hazy, blue-green, distant views where the surface detail is not visible.
- D, CoralscapesV2 real Pavona: leafy or ridged plates.

## Reading (Claude)

Pavona is BioCLIP's fallback answer, not mainly a blur or mask problem. It wins when nothing in the
crop matches any genus well: surfaces with no visible structure, things outside the 20-genus list
(soft coral, sponge, rock, Turbinaria, Goniopora), and distant or hazy views. Blur and weaker masks
add to it (sharpness and mask scores are a little lower), but most Pavona crops are sharp. The
gatekeeper already finds them borderline: median P(not usable) 0.70 against 0.19 for other answers.
