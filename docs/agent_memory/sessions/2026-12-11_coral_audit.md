# 2026-12-11: coral audit finished

**Goal.** Set the blur flag line and the DinoVdeau non-coral line without the expert set, by rules fixed in advance (`docs/experiments/2026-12-11_coral_audit/README.md`). Then score both once on Assaf's set.

## What was done

- **Answers.** After 1 blind answer, the lead asked for a model to fill in the audit for her to check.
  - Three Claude subagents drafted all 120 crops. They saw the images only and followed `draft_rubric.md`.
  - The drafts were written into the review page's `audit` collection, with the originals kept in `*_draft` fields.
  - The lead tapped 16 crops and changed 10 answers, then approved the rest as drafted.
  - So the labels are not blind; this is recorded everywhere the lines are used.
- `summarize_audit.py` set both lines.
- `score_expert.py` scored them once on the expert set. It first re-checked the recorded 0.055 result (34 / 2 / 15), which matched.

## Results

- **DinoVdeau margin line: 0.58.**
  - AUC 0.82; bootstrap 90% interval 0.41-0.58.
  - On the expert set it flags 1 of 54 hard corals (IMG_7067#23, also blur-flagged), 9 of 16 unidentifiable rows and 2 of 5 soft corals.
- **Blur line by the rule: 0.083.**
  - Only 11 crops were answered sharp, so the line is set by 3 crops; bootstrap 90% interval 0.051-0.242.
  - Expert landscape rows: 36 to 32 exact + 4 unidentifiable, with all four set aside previously right.
  - Not adopted; 0.055 stays provisional.
- `lap_norm_224` AUC on random crops is 0.685. Weighted, 31.5% of crops are too blurred to name the genus.

## Decisions and open points

- Wiring in the DinoVdeau line is the lead's decision.
- **Blur:** next is a classifier on the BioCLIP embeddings, trained on the 54 too-blurred answers.
- **Lesson:** a cut-off rule that keeps only "sharp" answers needs enough of them. Next time, also fix in advance which answers count as "keep" (sharp + usable), and plan for the stratum weights.
