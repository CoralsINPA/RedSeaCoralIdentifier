# Session 2026-12-14 (late) to 2026-12-16: Pavona set aside; CoralscapesV2 classifier not adopted

Branch `feat/classification`. Handoff: `docs/handoff_2026-12-16.md`.

## Done
- CoralscapesV2 downloaded, 10,543 regions cut and stored on Drive; BioCLIP alone scored on them.
- Pavona / Millepora answer rules (swap to runner-up): none passed; swaps mostly wrong.
- Why Pavona: a fallback for featureless or out-of-list crops, not mainly blur or masks.
- "None of these" regression: signal present (AUC 0.91) but below the lead's "strong" bar; dropped.
- **Adopted:** Pavona answered only at P >= 0.95, else unidentifiable (lead, after the numbers).
- CoralscapesV2 classifier (A, B = the lead's DinoVdeau + kNN idea, C = mean): C chosen on validation,
  +47 points on CoralscapesV2's test sites; on our crops it inflated Pocillopora; the Acropora rule
  was dropped after a look (12 of 12 brain corals turned into Acropora); on Assaf's set no rule fixed
  anything and Millepora broke 2 answers. **Not adopted.**

## What I learned about working with the lead
- She is not a coral expert: she said plainly that her blind genus pair choices would not validate
  genus. Plan labelling she can judge (hard / soft / usable / blur), and use Assaf's set for genus.
- She prefers cleaning over keeping rare correct answers (Pavona).
- She asks "why not use both?" and "is it really worse?": compare like with like and say which
  question each number answers. Internal words ("hint", "R2", "candidate C") confused her; use plain
  terms and define them once.
- She wanted to score Assaf's set early; I argued it would spend the only test before the recipe was
  fixed, and she agreed. Fix the decision rule first, then score once.
- When a result rests on another dataset, check transfer to Eilat (survey mix, a look) before asking
  her to label.

## Verified
- DinoVdeau features of the regions reproduce our stored features exactly (cosine 1.0000).
- `gate.py` and `assaf_rules.py` dry-run on made-up data; both refuse a second run.
- 649 tests pass; ruff clean.

## Not done / open
- PR for `feat/classification` (lead's call). Options (2) full-resolution patches and (3) ReefNet.
- The R2 genus-pair sample was drawn but never labelled (dropped by the lead's amendment).
