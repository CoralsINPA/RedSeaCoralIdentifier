# 2026-12-13/14: blur classifier, blind check of the output

## What was done

- Ran the approved blur classifier (`docs/experiments/2026-12-13_blur_classifier/train_blur.py`, Colab CPU): nothing cleared the pre-registered bar. Before any blind label existed, froze M2's and M3's scores (`freeze_exploratory.py`) as an exploratory test.
- Blind check of the output (`docs/experiments/2026-12-13_blind_check/`): 150 answered + 50 not_coral fresh random crops, one per photo, design fixed before drawing; the lead labelled blind on an artifact page; four Claude subagents labelled the same crops from the images with the audit rubric; the side-by-side pass was added at the lead's request (not done yet).
- Mistake: the page's db capability was not declared while the lead labelled, so answers stayed in her browser; she copied them out (`answers_lead.csv`). Declared afterwards, and the page now uploads local answers.

## Verified

- Output precision 54.7% (48.0-61.3%); without the non-coral call 49.7%; not_coral stratum: 46% non-coral, 36% living hard coral, 18% can't tell; 13% of the run's living hard coral is answered not_coral (`analysis_output.txt`).
- Agreement lead vs subagents: kappa 0.40 (what), 0.42 (sharp).
- Blur: audit OOF AUC M2 0.784 vs `lap_norm_224` 0.688 (+0.095, -0.020 to +0.210); blind check 0.819 vs 0.773 (+0.046, -0.019 to +0.112).

## Conclusions

- The output is better than the audit projected (55% vs 47%), and the non-coral call's gain (+5 points) matches the projection, but its cost in real coral is about 2.5 times the designed 5%: the audit's model-drafted labels called many crops non-coral that the lead, blind, calls living coral or dead coral.
- DINOv2-L carries more blur signal than the Laplacian measure on both samples; neither confirms it alone.

## Open questions

- Adopt the non-coral call as is, drop it, or set a stricter line (needs labels to test)?
- Blur: off, keep 0.055, or pool the 320 labels for one more fit with a fresh test?
