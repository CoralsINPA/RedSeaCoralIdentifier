# 2026-12-12: non-coral call, Pavona and blur, genus plan

- **Non-coral call wired in** (`coralid.noncoral`, notebook 02 hook): DinoVdeau margin > 0.58 answers `not_coral`; blur routing afterwards overrides it. Full-run scoring reached 1,100 of 1,709 photos before Colab's free GPU ran out; the partial run reproduces the audit and expert margins exactly and puts 19.7% of crops above the line.
- **Projected effect** (`projection.py`, weighted audit): genus answers on usable hard coral 41% today, 47% with the non-coral call, 65% ceiling with a perfect blur call.
- **Pavona is a fallback for featureless crops** (`pavona_vs_blur.py`): 16% of too-blurred crops, 0 of 11 sharp; median confidence 0.21 vs 0.42; 16% to 6% from the blurriest to the sharpest tenth of the run. A better blur call is the main lever on the genus mix.
- **Genus without new expert labels:** assets and external data checked (`docs/algorithm_ideas.md`). DinoVdeau embeddings (all crops, on Drive) separate growth forms. Coralscapes (open, Red Sea incl. Israel, daylight) is the main outside source; the Eilat fluorescence set was rejected by the lead (night dives); two Eilat datasets are on request only.
- **Lesson:** list existing assets before proposing a plan; the DinoVdeau embeddings were overlooked once.
- Handoff: `docs/handoff_2026-12-12.md`.
