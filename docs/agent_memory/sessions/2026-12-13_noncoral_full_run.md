# 2026-12-13: non-coral call on the full run; blur classifier proposed

## What was done

- **Resumed the DinoVdeau margin scoring** (`docs/experiments/2026-12-12_noncoral/score_margins.py`) in Colab on a T4 (account arielle222, notebook 02 from GitHub on `feat/blur-flag`, `EXTRAS = "dino"`): parts 022-034, the last 609 photos, in 1,444 s. `margins.parquet` now covers all 16,080 crops.
- **Ran notebook 02's expert and mix cell** (baseline loaded, reports, variants with the non-coral call and blur routing), then a report cell (`docs/experiments/2026-12-12_noncoral/effect_report.py`, verbatim).
- **Proposed the blur classifier** (track 2) with its rules written before any training: `docs/experiments/2026-12-13_blur_classifier/README.md` and `train_blur.py` (not run; awaiting the lead's approval).
- On 2026-12-12 evening the first two Drive prompts timed out unanswered (`mount failed`); the T4 was released to save the free allowance and taken again on 2026-12-13.

## Verified

- Same score as before: all 120 audit crops and all 77 expert crops get exactly the margins recorded earlier (maximum difference 0; 22 audit and 10 expert crops are in the resumed photos). Source: `<reports>/noncoral_effect_2026-12-13/summary.txt`.
- Full run: 3,236 of 16,080 crops (20.1%) above the line 0.58, none unscored (notebook note: "coral 12844, not_coral 3236").
- Expert landscape in-set rows (`<reports>/label_free_variants_2026-12-13/variants.csv`): merged+groups 36 exact / 15 wrong; + non-coral 35 / 1 not_coral / 15 wrong; + non-coral + blur 34 / 2 unidentifiable / 15 wrong. Only IMG_7067#23 (Millepora) changes with the non-coral call (`fixed_and_broken.csv`).
- Genus mix (answered crops; summed absolute gap to the survey): 59.8 to 56.2 points with the call, 57.3 with blur as well; Pavona 12.9% to 11.2% (10.7%); survey 0.4%.

## Conclusions

- The non-coral call behaves as the audit predicted (audit sample 16.1% weighted above the line, run 20.1%) and removes mostly over-predicted catch-all answers (Pavona, Montipora, Leptastrea, Lobophyllia about 30% of their crops; Platygyra, Goniastrea, Acropora about 10%). Recommended for adoption; the lead decides.
- It does not touch the 15 expert errors on clear corals, and Pavona stays at about 27 times the survey: the rest of the over-prediction sits on blurred crops, which is the blur track.

## Open questions

- Adoption of the non-coral call (the lead).
- The blur classifier design (the lead): target, 5% keep budget, the choice bar.

## Next

- If the blur design is approved: run `train_blur.py` (Colab, CPU, a few minutes), record the result; if a score is chosen, a second audit (about 150 fresh random crops) as the honest test before adoption.
- Then track 3 (Coralscapes download and look), `docs/handoff_2026-12-12.md`.
