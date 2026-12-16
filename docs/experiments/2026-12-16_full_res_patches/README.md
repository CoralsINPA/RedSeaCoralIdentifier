# 2026-12-16: full-resolution windows (option 2 of the classification plan)

Notebook: `notebooks/explore/full_res_patches.ipynb`. Geometry: `coralid.patches` (tests in
`tests/test_patches.py`).

## The idea

Today BioCLIP sees one crop per colony: the mask on a black background, its short side shrunk to
224 px and the long side cut to the centre. Instead, cut square **windows** from the photo at full
size (in the mask's frame), each almost all coral, let BioCLIP score each window, and average the
scores over the windows. Same model, same prompts, no training.

Why it may help:
1. **It matches how our BioCLIP was fine-tuned.** ReefNet fine-tuned it on 512x512 px squares cut
   around labelled points (in their paper, 224 and 448 px squares did worse): texture-filled
   squares, no outline, no black background.
2. **The whole colony is seen**, not only its centre.
3. **More detail, for big colonies only.** A 512 px window is shrunk 2.3x; today's crop is shrunk
   by its short side / 224. Only colonies whose short side is above about 490 px (512 with the
   crop's 5% padding) gain detail.

## Decided (the lead, 2026-12-16)

- Scope: **every answered crop**, not only the seven look-alike genera. The windows may change an
  answer to any of the 20 genera (after the Favia merge).

## Step 0: is there room? (design fixed before running; CPU, about 10 min)

`step0_window_check.py`. Descriptive: no model, no expert labels. For each of today's genus answers
(baseline -> merge -> close-call flag -> Pavona >= 0.95 -> gatekeeper):
- **windows:** 512 px squares on a 128 px grid over the mask's bbox widened by 20% of a window per
  side, inside the frame, kept when at least 80% of their pixels are in the mask; then distinct
  windows chosen greedily (best cover first, overlap with a chosen one at most half a window), at
  most 8 (`coralid.patches` constants);
- **detail ratio:** the padded crop's short side / 512 (above 1: a window has more detail than
  today's crop);
- **photo sizes:** each photo's original size (header only) against its mask frame. If the photos
  are larger than the 2560 px frame, windows could be cut from the original instead (decided in
  step 1's design, before any GPU run).

**Rule (fixed now): go on to step 1 if at least 25% of genus answers hold one window or more.**
Otherwise stop and record the result. The table by genus is reported either way.

Outputs: `<reports>/full_res_patches_2026-12-16/` `step0_windows.parquet`, `step0_summary.csv`,
`step0_photo_sizes.csv`; log `colab_log_full_res_patches_2026-12-16.txt`.

Dry run on the synthetic data root of `tests/run_data.py` (fake predictions and gatekeeper
scores): runs end to end.

## Later steps (outline; each design is fixed here before it runs)

1. **Scoring (T4, the lead is asked first).** BioCLIP on every window, probabilities averaged per
   crop; crops with no window keep today's scores. To settle in the design: the window source
   (mask frame or original photo); whether the gatekeeper keeps today's decision (it uses
   BioCLIP's confidence and margin as inputs, so it should, to change only the genus name); how
   the Pavona >= 0.95 rule reads averaged scores (averaging lowers peaks).
2. **Checks, all fixed before scoring:** windows of one colony agree with each other more than
   chance (no labels); the genus mix against the survey (survey distance, now 0.210); optionally
   CoralscapesV2's stored regions, windows vs whole crop on its labelled genera (lower-resolution
   video frames, so a weak check); Assaf's set **once**, at the end: wrong answers must not exceed
   15, reported with fixes and breaks (the 15 wrong rows were looked at on 2026-12-14).

## Results

Step 0: not run yet.
