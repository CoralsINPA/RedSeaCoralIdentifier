# Is there a strong "none of these" signal in BioCLIP's features? (2026-12-15)

Lead's condition: a "none of these" step is worth building only if the signal is clear and strong.
This is the one-minute check. Fixed before running; nothing is adopted from it, Assaf's set is not used.

- Data: BioCLIP image features of the CoralscapesV2 living-coral regions (raw colours), saved
  2026-12-15 in `<reports>/bioclip_on_coralscapes_2026-12-15/bioclip_features_raw.npz`.
- Labels: "in the list" = the 9 genus classes mapped to our genera (`coralid.coralscapes`
  GENUS_CLASSES); "none of these" = the soft-coral classes (SOFT_CLASSES), Turbinaria and Goniopora.
  All other classes (massive, brain, hard coral, other coral, ...) are left out: they mix genera in
  and out of our list.
- Model: logistic regression (scikit-learn, standardised features, balanced class weights). C from
  {0.01, 0.1, 1, 10}, chosen on the validation sites by ROC AUC.
- Cut-off: chosen on the validation sites as the "none" probability that keeps 95% of the
  in-the-list regions.
- Score once, on the test sites (never used before): share of in-the-list regions kept, share of
  "none" regions caught, ROC AUC.
- **Strong signal = on the test sites, kept >= 95% and caught >= 80%.** Otherwise the idea is dropped.
- Code `check.py` (Colab, CPU). Output `<reports>/none_of_these_signal_<date>/`; log
  `<reports>/colab_log_none_of_these_2026-12-15.txt`.

## Result (run 2026-12-15, Colab, under a minute)

Regions (in the list / none): train 5,148 / 831, validation 336 / 118, test 890 / 124. "None" classes:
Xeniidae 622, Nephtheidae 119, soft coral 106, leather coral 99, Goniopora 77, Turbinaria 50.
Validation AUC by C: 0.01 0.908, 0.1 0.933, 1 0.923, 10 0.908; chosen C = 0.1, cut-off 0.696.

**Test sites: in-the-list kept 88.9% of 890 (bar 95%), "none" caught 78.2% of 124 (bar 80%), AUC 0.909.
Not a strong signal: the idea is dropped**, as agreed with the lead. Caught on test by class:
Xeniidae 84% of 92, leather coral 77% of 13, Turbinaria 36% of 11 (the other classes have 2-3 regions).
The signal exists (AUC 0.91) but would cost about 1 in 9 good answers, and it was measured on
CoralscapesV2's own photos; on ours it would likely be weaker.
