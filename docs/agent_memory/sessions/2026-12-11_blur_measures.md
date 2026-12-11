# 2026-12-11: blur measures against the crops a reviewer called blurred

Branch `feat/dinovdeau-head`. Run off Colab (Colab was not reachable this time) on photos and mask JSONs copied from Drive; code and printed output in `docs/experiments/2026-12-11_blur_measures/`.

## What was done

Steps 1-7 of the blur plan:
1. `coralid.focus` measures (read inside the eroded mask on the unmasked photo) for 1,534 kept crops of the 107 labelled photos and 1,422 of 150 random photos (seed 20261211), plus crop-to-photo and relative-to-photo ratios.
2. Checked against crop size and predicted genus; set a minimum interior of 2,000 px at 224.
3. Ranked by AUC with bootstrap intervals: the reviewer's 12 blur-noted answers against her other 77; Assaf's 54 hard corals held out.
4. Leave-one-out logistic regression on 2-3 measures: no gain, so one measure.
5. Cut-off set so that at most 2 of the 54 hard corals are flagged.
6. Audit grid of the 40 crops nearest the cut-off (list in `audit_grid_2026-12-11.csv`; the picture is not in the repo).

## Verified

- `lap_norm_224` AUC 0.79 (0.65-0.91), size-adjusted 0.80; `hf_ratio_224` 0.77; pipeline `sharpness` 0.45; DinoVdeau `Blurred` class 0.51-0.62 (`results_local_2026-12-11.txt`).
- Cut 0.055: hard corals 2/54, blurred 3/12, other answers 6/77, random crops 12.2%.
- Tail 0.016: hard 0/54, blurred 0/12, others 1/77, random 1.1%; the 16 lowest crops all look heavily out of focus (viewed).
- Genus: flagged at 0.055, Millepora 24%, Porites 21% vs Acropora 5%, Goniastrea 4%.
- Size alone: AUC 0.68 (area); within size halves the measure still separates (0.79 / 0.86).

## Conclusions

- `lap_norm_224` is the measure; it ranks blur well but cannot filter at a low hard-coral cost. Use it to **flag** (route to "unidentifiable") at 0.055 and hard-drop only the tail below 0.016.
- The 12 "blurred" answers are one non-expert's notes; Assaf's other unidentifiable rows are not blur.

## Open questions

- The full 16,080-crop pass (`compute_focus.py`) has not run; the flag rate for the whole run is an estimate.
- Texture confound (Millepora, Porites): a per-genus or texture-normalised line was not tried (12 positives are too few).

## Step 8 (branch `feat/blur-flag`, off `feat/dinovdeau-head`)

`coralid.focus.blur_status` (ok / blurred / drop / unknown_small / unmeasured) and `route_blurred(predictions, focus)`: drops the tail, answers "unidentifiable" in `group_or_genus` for blurred crops, applied after any non-coral call so a blurred crop is never called "not coral" for its blur. Unit tests on synthetic tables. On the local sample: ok 2,595, blurred 326, drop 29, unknown_small 6 of 2,956. Not yet called from a notebook (needs the full focus table). The old `sharpness >= 80` manifest filter is left as it is.

## Code review (same day)

The flag line 0.055 was chosen as the highest line costing at most 2 of Assaf's 54 hard corals, i.e. on the expert set, against the project rule. The expert comparison (36 to 34 of 51) is therefore by construction. Kept as a provisional value; to be re-chosen from the ~200-crop review or from the reviewer's labels plus a target flag rate. Fixed in code: `grouped_accuracy` reports `unidentifiable` and `no_answer` apart from `wrong`; `postprocess.answered` keeps set-aside crops out of the genus mix in `02_zero_shot`; `focus._uids` normalises keys. 614 tests pass.

## Full run (same day)

All 16,080 crops measured. 10.7% flagged, 1.1% dropped. Expert landscape: 34 exact + 2 unidentifiable + 15 wrong (was 36 + 0 + 15). Genus mix barely moves (gap 59.8 to 61.4 points). 4 of Assaf's 16 unidentifiable rows flagged. Details: `docs/blur_filter.md`.

## Next

- Run `compute_focus.py` in Colab for the full counts.
