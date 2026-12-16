# 2026-12-16: genus plan side check S1, fragments from the overlap filter (rules FIXED before the run)

**Question:** how many of today's genus answers are "fragments": masks kept although a larger mask
containing them was removed by the containment filter (it removes the **larger** of two nested
masks)? Do their genus answers differ from the rest's? Side check S1 of the approved genus plan
(`../2026-12-16_genus_plan/README.md`); the lead gave the go-ahead on 2026-12-16. CPU, reads only;
Assaf's set is not used.

**Status:** not run.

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

## Results

Not run yet.
