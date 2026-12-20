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

### Step 0 (run 2026-12-16, Colab CPU, about 13 min for the windows + 12 min for photo sizes)

Log: `<reports>/colab_log_full_res_patches_2026-12-16.txt`; tables in
`<reports>/full_res_patches_2026-12-16/`.

**STOP by the rule: 10.4% of the 10,626 genus answers hold a 512 px window (bar 25%).** The
seven look-alike genera: 12.3% of 3,064.

| Answer | Crops | >= 1 window | >= 2 windows | Median short side (frame px) | More detail than today | >= 1.5x more |
|---|---|---|---|---|---|---|
| all | 10,626 | 10.4% | 4.7% | 289 | 20.1% | 6.5% |
| look-alike (7 genera) | 3,064 | 12.3% | 5.6% | 295 | 22.8% | 8.5% |
| Acropora | 1,862 | 21.9% | 10.7% | 413 | 41.2% | 14.6% |
| Dipsastraea | 1,553 | 21.6% | 10.3% | 383 | 37.2% | 14.4% |
| Favites | 443 | 0.9% | 0.2% | 222 | 1.4% | 0 |
| Goniastrea | 202 | 1.0% | 0 | 272 | 6.9% | 0 |
| Lobophyllia | 122 | 0 | 0 | 208 | 0.8% | 0 |

(All 19 answered genera in `step0_summary.csv`.)

**What it says:**
- Most colonies are small in the mask frame (median short side 289 px), so today's crop is shrunk
  only about 1.4x to 224 px. A 512 px window is larger than most colonies; it gives more detail than
  today's crop for only 20% of answers.
- **Every photo is larger than its mask frame** (1,714 of 1,714): originals have a long side of
  3,648 px (1,031 photos), 4,000 (216) or 4,608 (467), median scale 1.43 to the 2,560 px frame. The
  pipeline works on photos shrunk by 1.4-1.8x before anything else; that detail has never been used.
- **Why the shrink** (traced after the run): `CoralMasking.ipynb` cell 8 shrinks any photo whose long
  side exceeds 2,560 px before CoralSCOP, with the comment "Resize if massive (> 2.5K) to prevent
  OOM"; `coralid` kept it for parity (`images.frame_for`, `sam.max_side`, commit 12caaea). It does not
  change what the model sees: CoralSCOP builds SAM at `image_size = 1024`
  (`third_party/CoralSCOP/segment_anything/build_sam.py`) and its predictor resizes the long side to
  1024 (`predictor.py`, `ResizeLongestSide`). It only bounds memory: masks are returned at the input
  size, hundreds per photo. So crops and windows could be cut from the original photo by scaling the
  mask and bbox up, without segmenting again.

### Step 0b: the same crops, cut from the original photo? (designed after step 0, rule fixed before running)

Idea (the lead's question, after step 0): keep today's crop exactly (whole colony, black
background, same framing BioCLIP already sees), but cut it from the original photo instead of the
shrunk one. It adds real detail only where today's crop is **enlarged** to reach 224 px (its padded
short side under 224 px in the mask frame); bigger crops are shrunk to 224 px either way.

`step0b_enlarged_share.py` (CPU, seconds; reads step 0's tables only). Real-detail gain per crop =
min(padded short side x photo scale, 224) / min(padded short side, 224).

**Rule (fixed now): design the original-photo crop only if at least 20% of genus answers, either
all of them or the seven look-alike genera, gain 1.3x or more real detail.** Otherwise stop.

**Result (run 2026-12-16, Colab CPU, seconds; `<reports>/full_res_patches_2026-12-16/step0b_by_genus.csv`):
STOP by the rule.** 19.4% of genus answers are enlarged today (look-alike genera 20.4%), but only
**3.7%** gain 1.3x or more real detail from the original photo (look-alike **4.2%**; bar 20%).
Median gain among the enlarged crops 1.13x. The enlarged crops sit just under 224 px (the area
filter keeps nothing much smaller), so the original's extra pixels reach the 224 px cap at once.
Exception noted, not acted on: Lobophyllia, 45.9% enlarged, 17.2% gaining 1.3x (122 answers).

**Conclusion for option 2:** the 2,560 px shrink costs BioCLIP little with today's crops, and 512 px
windows fit too few colonies. The remaining route to more detail is zooming in (small windows at
full resolution), which moves away from how BioCLIP was fine-tuned; not designed.

### Not done

Windows (stopped by step 0's rule). Any variant from here (e.g. smaller windows cut from the original
photos) is designed **after** seeing these numbers and is recorded as such.
