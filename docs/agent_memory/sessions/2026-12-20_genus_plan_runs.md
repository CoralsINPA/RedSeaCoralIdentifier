# Session 2026-12-16 to 2026-12-20: genus plan run, no candidate

Continues `2026-12-16_genus_plan_implementation.md`. Branch `feat/classification`.

- **Step 1 (logit adjustment), 2026-12-16: failed stage 1.** CoralscapesV2 K1 0.334 -> 0.255;
  Porites, Pavona, Acropora fell 16-26 points; Lobophylliidae rose. ReefNet's file labels
  Millepora (16,991 training points), against the plan's premise.
- **T4 refused** on 2026-12-16 (usage limit); the lead chose to wait, no CPU run, no team account.
- **S1 (fragments), 2026-12-20: rule not met.** 18.2% of genus answers are fragments but their
  genus mix is 0.061 from the rest's (bar 0.10).
- **Steps 2-3, 2026-12-20: stopped for good at parity.** Masked crops re-cut from the stored
  CoralscapesV2 windows kept the stored top genus for 42/50 (bar 45), cosine 0.995. The lead's
  post-hoc rule (fixed before it ran: every flip a near-tie under 0.10 going to the runner-up)
  failed: 3 of 8 flips were not. A JPEG, 640 px copy flips 16% of answers: the model is unstable to
  small input changes; testing larger input changes needs the full frames.
- Bugs met in Colab: the store path read `cfg.paths.data_root` (None in Colab; fixed to
  `cfg.data_root`, commit 058c70c); Drive mount needs the lead's click (the pane blocks Google's
  window) and can time out on the first try; setup needs a restart after each new commit.
- Lead's amendments before any run: newly answered crops count toward the 40% K7 trigger; K3 prints
  genera with no answers; blurred variant last and optional.
- Next: decision D (the lead's).
