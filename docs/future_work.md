# Future work (December 2026)

What to do next, in order of expected value. The reasoning behind the order is in
[`project_record.md`](project_record.md): the zero-shot model is close to its limit on our
photos, so the main lever left is labelled examples from our own reef.

## 1. An expert labelling round: 500 blind labels (recommended first)

**Why:** every attempt to improve genus names without labels failed; a linear probe on the stored
BioCLIP features (`coralid.probe`, notebook 04) can learn Eilat's corals from a few hundred labels,
and the same labels give the first honest per-genus accuracy.

**What is ready (2026-12-20):**
- `python -m coralid export-labels` / notebook 07 draws a blind set from the final answers: about
  20 crops for each massive look-alike (Dipsastraea, Favites, Goniastrea, Leptastrea, Cyphastrea,
  Platygyra), 6 for every other genus, filled to 200 at random; never one of Assaf's test crops;
  each crop's inclusion probability recorded. A set of 200 is on Drive:
  `results_all/iou60_sta55_pts32/labeling/label_set_2026-12-20/` with the zip for labellers.
- **Enlarged to 500 on 2026-12-23** (the lead's request): `--n 500 --extend label_set_2026-12-20`.
  The same 200 crops come first under the same numbers (c001-c200), then 300 new ones, so labels
  made on the first set still count and stopping after 200 still leaves a balanced set. Quotas
  scale with the set: 50 per massive look-alike, 15 for every other genus (Galaxea has only 14).
  On Drive: `labeling/label_set_2026-12-23/` and its `_for_labellers.zip` (56.9 MB, 432 photos).
  Checked after the export: first 200 crops and pictures identical to the first set, 1,000
  pictures, no key in the zip, no overlap with Assaf's test crops.
- The labelling page (`index.html` in the set): two large pictures per crop (with surroundings and
  outline; close view), one tap per genus plus *another genus*, *not living hard coral*, *can't
  tell*; no model answer shown; works offline from the unzipped folder; answers kept in the
  browser and downloaded as one CSV.
- Notebook 07 (b) reads the returned CSVs into probe labels; notebook 04 trains and evaluates.

**What to ask of Assaf's team:**
- One expert labels all 500 (our estimate: 3-5 hours, in sittings of any length; progress is
  kept), or several share them; the first 200 are a complete set by themselves;
  if a second person can, they label the same first 40, which tells how far the labels agree.
- A short call first to show the page and agree on *can't tell* (better than a guess).

**What to decide:** whether the round is about the massive look-alikes (as drawn) or spread over
all genera; whether a second round follows if the probe helps (the probe report says per genus).

**Success test (fix before the labels arrive):** held-out accuracy of the probe against zero-shot
on the same crops, by photo-grouped cross-validation, per genus; adopt only if it beats zero-shot
on the massive look-alikes by a margin fixed in advance, and Assaf's 51 rows do not get worse.

## 2. Ask for the Raphael et al. 2020 Eilat data (recommended)

Raphael, Dubinsky, Iluz, Benichou and Netanyahu, "Deep neural network recognition of shallow
water corals in the Gulf of Eilat (Aqaba)", *Scientific Reports* 10:12959 (2020),
doi:10.1038/s41598-020-69201-w.
- About 5,500 labelled images of 11 genera, all among ours: Stylophora, Lobophyllia, Montipora,
  Platygyra, Acropora, Cyphastrea, Porites, Echinopora, Pavona, Goniastrea, Favia. Taken on line
  transects at 5-20 m at four sites of the Eilat Coral Beach Nature Reserve, June 2017 to June 2018.
- Their data statement: available from the corresponding author (Alina Raphael, Bar-Ilan
  University) on reasonable request.
- Value for us: labelled images **from our own reef**, including three of the massive look-alikes
  (Platygyra, Goniastrea, Cyphastrea) and Favia; enough to train or test the probe without
  waiting for a labelling round, and an outside test of today's pipeline.
- Caveats: their images are frames and stills of whole colonies, not our masked crops (we would
  segment them with our pipeline first); labels at genus level; licence and use terms to agree.
- Next action: a short request from the lead or INPA (who we are, what we would use the data for,
  credit and sharing terms). Decided not to ask on 2026-12-14; recommended now.

## 3. The gatekeeper as a saved model with its own command (engineering, needed for new photos)

Today the gatekeeper's scores come from an experiment script (`final_pipeline.md`, "Limits").
Save the trained model, add a command that computes its inputs (DINOv2-L embeddings, DinoVdeau
scores, blur and mask scores) and scores a run, and test that it reproduces the stored scores.
Without this, a new survey's photos cannot get final answers.

## 4. Ask INPA what output they need

Per photo, per site, per transect? Colony counts or cover? Should dead colonies count (the survey
may count only living ones)? The answers decide how far the massive look-alikes must improve, and
whether a photo-to-site table is needed (there is none in the data).

## 5. Later, if the labels show promise

- A second labelling round where the probe is least sure; or few-shot adapters (e.g. CLAP-style)
  initialised from zero-shot.
- Per-site genus shares with honest intervals (prediction-powered inference with standard errors
  by photo, `ppi_py`), once there are labels to calibrate with.
- Re-test steps 2-3 of the genus plan (ReefNet normalisation, context squares) on the full
  CoralscapesV2 frames (6.75 GB) rather than the compressed copies; low priority given how little
  other input changes gave.

## Not recommended

Further zero-shot tuning (prompts, crop shapes, thresholds, priors, outside-reef classifiers):
seven attempts, none carried over to Eilat ([`project_record.md`](project_record.md)).
