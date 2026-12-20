# Session 2026-12-16 (evening): genus classification rethought (research only)

Branch `feat/classification`. Prompt: `docs/agent_prompts/rethink_genus_2026-12-16.md`.
The document: `docs/research/2026-12-16_rethink_genus.md` (also in the claude.ai Project as
`claude/rethink_genus_2026-12-16.md`). Nothing was run: no code change, no GPU, no labelling, so
no `attempts_log.md` entry.

## What was done
- Read the record in the prompt's order (handoff, output decisions, algorithm ideas, attempts log,
  the four genus experiment folders, agent memory, the 2026-12-06 sweep) and traced one crop through
  the code (`images`, `crops`, `encoders`, `zero_shot`, `genera.yaml`, `postprocess`, `gatekeeper`,
  `filters`, `label_free`; skimmed `manifest`, `evaluation`, `train_usable.py`).
- Wrote hypotheses before searching (below), then checked them against ReefNet v1/v4/v5,
  CoralscapesV2, OVSeg, logit adjustment, StatA, quantification, expert-agreement papers, the
  Raphael et al. Eilat papers, BenthicSage, BioCLIP 2/2.5, the Hugging Face checkpoint's files,
  and GBIF's copy of iNaturalist research-grade records.

## Hypotheses written before any search
H1 input mismatch (texture squares in training vs whole colony on black); H2 text strings; H3
intrinsic ceiling for the massive complex; H4 training prior from ReefNet's label mix; H5 colour;
H6 over-confidence; H7 label noise in ReefNet.

## Verified (how)
- ReefNet v1 (arXiv 2510.16822v1, read via alphaXiv): BioCLIP fine-tuned on 512 px patches around
  points, strings `Animalia;Cnidaria;Hexacorallia;...`, 100 epochs; v4/v5 fine-tune BioCLIP 2 on
  1024 px crops instead and no longer describe a BioCLIP v1 fine-tune; v5 (2026-12-10) drops Al-Wajh.
- `ReefNet/finetuned-bioclip` (HF API): created 2024-10-10; card, examples and dataset tags copied
  from upstream BioCLIP; weight file hash differs from `imageomics/bioclip`; config ships OpenAI CLIP
  mean/std only. ReefNet's org also has `beit_global`, `vit_global` and (Oct 2026) LoRA adapters for
  Qwen3-VL-8B, InternVL3.5-8B, MiniCPM-V-4.5.
- ReefNet's 39 labels contain no Millepora; head genera Acropora, Montipora, Porites, Pocillopora
  (78.4% of training), then Pavona.
- Survey file (Drive): 83 of 3,742 stony colonies (2.2%) are outside the 20 genera.
- GBIF (iNaturalist research grade, hard corals with photos): Israel 139, Egypt 2,167, mostly
  Pocillopora, Acropora, Goniastrea, Turbinaria.
- Raphael et al. 2020 (Sci. Rep., read via web fetch): ~5,500 Eilat transect images, 11 genera, 80%
  overall; Favia 67%, Goniastrea 69.5%, Pavona 70.5%.
- The legacy notebook compared models and prompts on masked crops only; no other crop format was
  ever scored except square padding.
- DOIs checked on Crossref (none retracted); arXiv IDs checked on the arXiv API.

## Conclusions
1. Ranked directions: (1) use the model as trained: 1b logit adjustment with ReefNet's label counts
   (CPU, start here), 1a context squares and ReefNet's normalisation (T4), both first on CoralscapesV2's
   labelled regions; (2) a yardstick that can see change: CoralscapesV2 go/no-go, a blind
   growth-form "impossible answer" check by the lead, optional disagreement with ReefNet's Qwen3-VL
   LoRA; (3) separately, the lead's call: Eilat expert labels for the massive complex.
2. Assaf's set is a confident-crop sample of the 50 densest photos: a guard, not a yardstick.
3. For Dipsastraea / Favites / Goniastrea / Leptastrea / Cyphastrea the output is probably near the
   label-free ceiling (expert agreement, CoralscapesV2 annotators' growth-form fallback, ReefNet
   in-domain confusions, Raphael's ~70% with local labels).
4. Code findings worth fixing or checking: model provenance (ask ReefNet), Millepora untrained in
   the fine-tune, logit scale 100 vs learned, normalisation unknown, containment keeps fragments,
   `distribution_vs_ground_truth` reads `predicted_genus` (callers must filter first).

## Open
- Which directions the lead wants; whether to email ReefNet about the checkpoint; whether to revisit
  the data request or more expert labels for the massive complex.
- Not read: Raphael & Iluz 2026 full text (permission prompt pending), ZLaP, ATC,
  Agreement-on-the-Line beyond abstracts; Google Scholar / Semantic Scholar not searched.

## Learned about working with the lead
- She wants the reasoning from the record and the literature, with plain-word definitions, and
  every unread source marked as such.

## Later the same day: correction and plan
- The lead pointed out that the texture-patch half of 1a repeated the full-resolution window idea
  stopped earlier that day (colonies too small; smaller squares mean enlarging, away from the
  training input). The doc was corrected: 1a is the context square only. Lesson: when a proposal
  shares its motivation with a closed attempt, say in the proposal itself what is different, or drop it.
- The 2026-12-15 survey-prior rule R7 is close kin to logit adjustment and lowered CoralscapesV2's
  9-class mean (0.338 to 0.304); now cited in 1b, with lower expectations.
- Found: ReefNet v1 appendix A.3.1 gives its normalisation, mean (0.385, 0.419, 0.341), std (0.162,
  0.177, 0.158), for its models "unless otherwise specified"; the BioCLIP paragraph doesn't say. Our
  checkpoint ships OpenAI's. Now a step of its own in the plan.
- Plan with measurements, rules and expectations: `docs/experiments/2026-12-16_genus_plan/README.md`
  (proposed, awaiting the lead).
