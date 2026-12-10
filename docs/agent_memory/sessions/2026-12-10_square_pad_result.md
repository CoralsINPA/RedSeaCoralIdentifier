# 2026-12-10: square padding tried and rejected; Colab from another account

**Run.** Notebook 02 cell (a2) on a free T4 under arielle222 (branch `feat/label-free-round1`, commit 1956f63), resuming the CPU run of 2026-12-07. The runtime dropped after 48 parts (1,200 of 1,709 photos, 11,756 of 16,080 crops); the combined file was never written. The parts were compared with the baseline offline (Drive connector, `coralid.postprocess`), on the same photos.

**Result (expert set, landscape rows on the photos done: 45 of 51).**

| Variant | Exact genus | Fixed / broken vs. its baseline |
|---|---|---|
| baseline | 31/45 | |
| square | 26/45 | 0 / 5 |
| baseline merged+groups | 33/45 | |
| square merged+groups | 27/45 | 2 / 6 |

Broken by square: IMG_4163 #7 (Dipsastraea → Platygyra), P1300382 #20 (Favites → Favia), IMG_8881 #0 (Platygyra → Favia), IMG_8814 #46 (Platygyra → Acanthastrea), IMG_4320 #33 (Seriatopora → Acropora). Over all crops done: the top genus changed on 44%; Acropora 13.8% → 21.1%, Pavona 12.7% → 10.6% (after merge and groups); group answers unchanged at 11.4%.

**Decision.** `square_pad` stays `false`. The remaining 30% was not run: the direction is clear on the expert rows and the genus mix moves away from the survey (Acropora inflated). A likely cause: the black margin reads as background to a model fine-tuned on centre-cropped reef images. Not tried: padding with a blurred or mirrored border.

**Colab from another account.** arielle222 had its own January copy of `CoralsMasking` at the default path (photos and JSONs, no manifest). It passed the `results_all/` check; config then stopped on the missing manifest. Fix: a shortcut to the shared folder in My Drive and `DATA_ROOT = "/content/drive/MyDrive/CoralsMasking"`; setup now compares the folder's Drive ID with the shared one (`colab.check_data_root`, commit 61f6d33). Confirmed on a live runtime the same day: `user.drive.id` gives `1LtqWRm2…` for the shortcut (which resolves to `.shortcut-targets-by-id/1LtqWRm2…/CoralsMasking`) and `1LpK2O1l…` for the old copy, so setup accepts the first and refuses the second. arielle222 has no Colab compute units (storage-only Google One plan): free T4 only.

**Next.** Round 3: WoRMS-family prompt set via `rescore` (chosen on Al-Wajh), the non-coral gate, the Al-Wajh check. Notebook 02 still runs the square job in cell (a); remove it.
