# Session 2026-12-16 (afternoon): full-resolution windows, closed

Branch `feat/classification`. Details: `docs/experiments/2026-12-16_full_res_patches/README.md`.

## Done
- Option (c) (reporting for INPA) parked by the lead: improve classification before reaching out.
- ReefNet's published models checked: `beit_global`, `vit_global` (no better than our BioCLIP on
  Al-Wajh in the ReefNet paper) and fine-tuned 8B VLM LoRAs (Qwen3-VL, InternVL3.5, MiniCPM-V;
  59.8% macro recall on Al-Wajh, not directly comparable). ReefNet fine-tuned on 512 px point patches.
- Option 2, full-resolution windows (scope every answer, lead): `coralid.patches` (tests), step 0
  (512 px windows: 10.4% of answers, bar 25%, STOP) and step 0b (same crops from the original photos:
  3.7% gain 1.3x, bar 20%, STOP), run in Colab by the agent through the built-in browser.
- Found: every photo is 1.4-1.8x larger than the 2,560 px mask frame; the shrink is a legacy
  GPU-memory guard (CoralSCOP sees 1,024 px internally), and costs today's crops little.

## Verified
- Both step scripts dry-run on made-up data first; 657 tests pass; ruff clean.
- Rules written in the README and pushed before each run.

## Learned about working with the lead
- She wants better classification before talking to INPA.
- She asks "why" about legacy choices: trace them in the code and history, not from memory.
- Colab: the first Drive mount timed out again; "Restart session and run all" after setup works.

## Next
- The lead wants a fresh agent to rethink genus classification with outside research:
  `docs/agent_prompts/rethink_genus_2026-12-16.md`.
