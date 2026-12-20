# Session 2026-12-20: package for the team meeting (record, final pipeline, labelling round)

The lead asked, for the meeting of 2026-12-23: everything attempted documented in main (an MR),
the final agreed pipeline, and future suggestions (200 labels with an easy labelling tool for
Assaf's team, the Raphael et al. 2020 data, more). Her choices: one runnable path, final output
files on Drive and the notebooks; a working labelling prototype; a short deck and a shareable doc;
recommend requesting the Raphael et al. data.

- New: `coralid.final` + `python -m coralid final` + notebook 06; `coralid.label_set` + the page
  (`coralid/assets/label_page.html`, reads `items.js` so it works from a folder) + `python -m coralid
  export-labels` + notebook 07. Tests for both (synthetic run); notebooks dry-run on a synthetic root.
- Ran in Colab (T4 runtime, CPU work): the final answers reproduce the documented numbers exactly;
  a 200-crop labelling set exported (massive look-alikes 20 each, others 6, Assaf's crops excluded).
- Docs: `project_record.md`, `final_pipeline.md`, `future_work.md`, `handoff_2026-12-20.md`;
  README and CLAUDE.md point to them.
- Raphael et al. 2020 (Sci Rep 10:12959): ~5,500 Eilat images, 11 genera all among ours, four sites
  of the Coral Beach Nature Reserve, 2017-2018; data from the corresponding author on reasonable
  request.
