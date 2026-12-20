# 2026-12-16: genus plan side check S1, fragments from the overlap filter (rules FIXED before the run)

**Question:** how many of today's genus answers are "fragments": masks kept although a larger mask
containing them was removed by the containment filter (it removes the **larger** of two nested
masks)? Do their genus answers differ from the rest's? Side check S1 of the approved genus plan
(`../2026-12-16_genus_plan/README.md`); the lead gave the go-ahead on 2026-12-16. CPU, reads only;
Assaf's set is not used.

**Status:** run 2026-12-20 (Colab); **rule not met: recorded, stop.**

## Rule copied from the plan (verbatim)

- **S1. Fragments from the overlap filter** (CPU, under an hour; needs the lead's go-ahead). From the
  mask JSONs and the manifest: the share of answered crops whose mask was kept while a larger mask
  containing it was removed, and their genus mix, confidence and gatekeeper score against the rest.
  Rule: if they are at least 15% of genus answers and their genus mix is at least 0.10 away from the
  rest's (the survey-distance measure), a "keep the larger mask" variant is designed as a later step,
  its rules fixed then. Expectation: about a third of coral masks were partial on 2026-12-14, so a
  noticeable share; whether their names differ is unknown.

## How the code reads it (fixed before the run)

- **Fragment:** a kept crop K that lies inside a mask L removed by the containment filter, L
  larger, with `|K & L| / K.area >= 0.80` (the filter's own test and threshold), computed exactly
  on the RLEs of the mask JSONs (`coralid.filters.fragment_parents`, tested). Every removed parent
  counts, not only the first smaller mask the manifest records (`contained_by_smaller`); the share
  under that narrower manifest definition is reported beside it.
- **Population:** today's genus answers (gatekeeper decisions as stored, Pavona >= 0.95 rule, Favia
  merged): `group_or_genus` naming one of the 19 genera.
- **Share:** fragments among genus answers. **Distance:** total variation distance between the
  genus mix of fragment answers and that of the other answers, over the 19 genera
  (`coralid.plan_metrics.mix_distance`, the survey-distance measure).
- **Rule:** share >= 0.15 **and** distance >= 0.10: a "keep the larger mask" variant is designed
  as a later step, its rules fixed then. Otherwise: recorded, stop.
- **Reported:** fragments among all kept crops and among the gatekeeper's answers; the share set
  aside (fragments vs the rest); median BioCLIP confidence and gatekeeper P(not usable), fragments
  vs the rest; the genus mix of both and each genus's fragment share.

## Run

`s1_fragments.py`, Colab CPU (cell S1 of `notebooks/explore/genus_plan.ipynb`), into a new
`<reports>/fragments_<date>/`; log `<reports>/colab_log_genus_s1_<date>.txt`. Dry run:
`python docs/experiments/2026-12-16_genus_plan/dry_run.py s1` (passes).

## Results (run 2026-12-20)

Drive: `<reports>/fragments_2026-12-20/` (`fragments.csv` with each fragment's parents,
`genus_mix_fragments_vs_rest.csv`, `summary.json`); log `<reports>/colab_log_genus_s1_2026-12-16.txt`.

- Manifest: 44,211 masks, 16,080 kept, 2,748 removed by containment (in 1,258 photos).
- Fragments: 2,670 of the 16,080 kept crops; 2,081 of the gatekeeper's 11,401 answers;
  **1,937 of the 10,626 genus answers = 18.2%** (bar 15%: met). Under the manifest's narrower
  first-causer definition: 17.2%.
- **Genus-mix distance, fragments vs the rest: 0.061** (bar 0.10: not met). Largest
  differences: Dipsastraea +2.6 points, Favites +1.2, Platygyra +0.9 among fragments; Acropora
  -3.8. Every genus has between 13% and 23% fragments (Favites 22.6%, Dipsastraea 20.9%).
- Median BioCLIP confidence 0.47 (fragments) vs 0.53 (rest); median gatekeeper P(not usable)
  0.17 vs 0.19; set aside by the gatekeeper or the Pavona rule: 27% of fragments vs 35% of the
  rest.

**Verdict: the rule is not met (share >= 0.15 but distance < 0.10).** Recorded; no "keep the
larger mask" variant is designed. Reading: fragments are common (about one genus answer in five)
but are named much like whole colonies, slightly more often as the massive genera (Dipsastraea,
Favites, Platygyra) and less as Acropora, with slightly lower confidence. They are not a separate
source of wrong genus mixes at the level the plan set.
