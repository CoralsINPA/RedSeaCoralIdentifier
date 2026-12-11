# 2026-12-06: Literature sweep, re-planned for no new expert labels

## What was done
- Two literature sweeps (web, arXiv, GitHub, Hugging Face) on the ten questions of the algorithm plan: reject / open set, labels from clusters, few-shot probes, calibration and label shift, grouped output and taxonomy, resolution, active learning, small-test evaluation, Red Sea data, newer backbones.
- Read `CLAUDE.md`, this folder's `README.md`, `docs/algorithm_ideas.md` and `docs/clustering_results.md` first.
- The user then set the working assumption: **no new expert labels.** The existing expert set stays usable. The recommendations were redone for that setting: the expert set becomes a fixed test that nothing is trained or tuned on.
- Proposed changes to `docs/algorithm_ideas.md` are in its new section "Proposed (2026-12-06): a label-free plan". Nothing there is decided.

## Verified (by reading the source, not a search snippet)
- **ReefNet v4** (arXiv 2510.16822v4, NeurIPS 2026 E&D):
  - Al-Wajh (Red Sea) zero-shot macro recall: BioCLIP 2 43.2%, BioCLIP 32.2%, SigLIP 18.0%.
  - BioCLIP 2 few-shot on Al-Wajh: 1-shot 42.56%, 5-shot 38.68%, 10-shot 60.02%, 20-shot 67.83%. The shots come from ReefNet training sources, not from Al-Wajh.
  - Full fine-tuning on Al-Wajh: DINOv2-L 65.79%, Qwen3-VL-8B LoRA 59.80%, DINOv3-L 59.76%, BioCLIP 2 58.28%, SigLIP 2-L 56.71%.
  - Al-Wajh has 13 genera. 11 are in our `hard20`: Acropora, Echinopora, Favites, Galaxea, Goniastrea, Lobophyllia, Montipora, Pocillopora, Porites, Seriatopora, Stylophora. It has **none** of Dipsastraea, Favia, Platygyra, Pavona, Leptastrea, Cyphastrea, Hydnophora, Acanthastrea or Millepora.
  - ReefNet's Favia class has 3 test samples and 0% recall.
- **ReefNet-1.0 on Hugging Face** includes the Al-Wajh images and point annotations, licence CC BY-NC-SA 4.0 (read through the dataset card).
- **ZLaP** (Stojnić et al., CVPR 2024): label propagation over a kNN graph of unlabeled image embeddings plus one text node per class. It uses only final embeddings, so our saved 512-d BioCLIP-FT features are enough. Defaults k=5, γ=5, α=0.3. Code: github.com/vladan-stojnic/ZLaP (uses cupy and faiss).
- **Quantification in-the-wild** (Beijbom et al., arXiv 1510.04811): on a coral survey where appearance shifted between sites, confusion-matrix correction and EM made class-proportion estimates worse than plain classify-and-count.
- **Beijbom et al. 2015, PLOS ONE**: a local expert re-labeling their own points agreed at Cohen's κ ≈ 0.79 for common coral genera; visiting experts ≈ 0.59. About 1 minute per image for 10 points.
- **ATC** (Garg et al., arXiv 2201.04234, abstract): estimates accuracy on unlabeled data from a confidence threshold learned on labeled source data; the authors prove it cannot work under every shift.

## Conclusions
1. With no new labels, the useful steps are: fix the label space (merge Favia into Dipsastraea, add named non-coral prompts summed into `p_other`), a gate trained on clusters a non-expert can name (substrate, giant clams), ZLaP, and a grouped output for the massive complex.
2. **Two tests:** the existing expert set (51 scorable landscape rows; read as a list of crops fixed and broken, since only about a 17-point overall change is statistically clear; the only local test of the massive complex), and ReefNet's Al-Wajh set, run through our pipeline with masks matched to its point labels (11 genera, but not the massive complex beyond Favites and Goniastrea). Settings are fixed in advance or tuned on Al-Wajh, never on the expert set.
3. Plan steps 0 (expert names clusters) and 2 (probe: 1-7 labels per genus) cannot run as written; step 4 (blind test) shrinks to the existing set. Step 3 (agreement flag) is weak even with labels.
4. Drop per-genus logit bias toward the survey and per-genus thresholds.
5. Per-site genus proportions can only be raw classify-and-count, without confidence intervals. Don't use adjusted counts or EM.
6. The only local accuracy figure is the expert set's, with a wide interval (today 34/51 = 66.7%, 95% 53-78%). No per-genus accuracy can be claimed.

## Open questions
- Was the BioCLIP-FT checkpoint trained on any Al-Wajh images? ReefNet uses Al-Wajh as a held-out test, so probably not. Check before using Al-Wajh to compare methods.
- Do the Eilat National Monitoring Program reports use Favia or Dipsastraea? Not read; only a 2025 paper citing them was.
- Can a non-expert reliably separate bare substrate and clams from coral in our crops? Plausible, not measured.
- How were the 80 reviewed crops chosen? `assaf_review_confusion_matrix.md` calls them a random review sample. If so, the set gives an unbiased (if wide) overall accuracy estimate.
- End goal (idea 1.5): per-colony labels or per-site proportions. Still open; without new labels, proportions come without intervals.

## Not read (coverage gaps)
TCM, COOkeD, the conformal prediction papers, ProbCover, BBSE, Saerens EM, Guo et al., ReefCloud, CoralNet-Toolbox, MERMAID, the CoralscapesV2 class list, ReefNet appendix D.4 (cut off), and the NMP reports themselves. The first sweep's "Favites→Goniastrea, Leptastrea→Gardineroseris" failure list was not found in ReefNet v4 (not disproven).

## Next
1. Write the distractor prompt set and re-score the saved embeddings (code only, seconds). Report Pavona share and where clusters 8 and 14 go.
2. Team views the six unviewed Pavona-led clusters (0, 9, 10, 11, 12, 15) and marks plainly non-coral ones.
3. Implement ZLaP on CPU with scipy sparse matrices, or run the official code on a T4.
4. Download ReefNet-1.0's Al-Wajh set and plan the segmentation and point-matching job.
