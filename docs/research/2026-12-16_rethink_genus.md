# Genus classification, rethought: research and proposals (2026-12-16)

Research and thinking only: no code was changed, nothing was run on a GPU, no one was asked to label.
Written for the project lead; every attempt mentioned is in `docs/attempts_log.md`.

**Corrected later the same day, after the lead's review.** 1a is now the context square only: its
texture-patch half repeated what the 2026-12-16 window check had already ruled out. Finding 8 now
gives ReefNet's published normalisation values. The order of work, the measurements and the rules
are in the plan, `docs/experiments/2026-12-16_genus_plan/README.md`; where its rules differ from
those below, the plan's hold.

**Terms used below (each defined once).**
- *Crop*: the picture of one colony that BioCLIP sees. Today it is a *masked crop*: the colony's
  pixels with everything outside CoralSCOP's mask set to black.
- *Context square*: a square centred on the colony with its real surroundings, no black.
- *Our BioCLIP*: `ReefNet/finetuned-bioclip`, BioCLIP retrained ("fine-tuned") by the ReefNet
  team on coral photos from CoralNet.
- *Training prior*: how often each genus appeared in the data a model was trained on. A model
  trained on skewed data leans towards the frequent labels. *Logit adjustment*: subtracting a fixed
  amount per genus from the model's scores to take that lean out.
- *Right-genus share*: of the colonies of one genus in a labelled set, the share given that genus.
- *Survey distance*: how far our genus mix is from INPA's survey counts (0 = same mix, 1 = no overlap).
- *Yardstick*: a measurement that can tell whether a change helped.

## 1. Bottom line

Three directions, ranked. Start with 1b.

1. **Use our BioCLIP the way it was trained** (no training, no labels). Two mismatches stand out
   between how ReefNet trained it and how we use it, and each can be tested first on CoralscapesV2's
   labelled Red Sea colonies, which are already stored on Drive:
   - **1b (start here, Colab CPU, minutes):** take ReefNet's training prior out of the scores with
     logit adjustment, using ReefNet's own label counts. BioCLIP over-predicts all five labels
     ReefNet trained on most (Pavona before the 0.95 rule). The correction never looks at the
     survey, so the survey stays an independent check.
   - **1a (one T4 session):** show the model a context square instead of the black-masked colony.
     ReefNet trained it on 512 px squares cut around labelled points, surroundings and neighbouring
     corals included, with no mask; square padding (more black) already lost expert rows. Squares of
     coral texture inside the mask are not proposed: the 2026-12-16 window check found colonies too
     small for them. The same session tests one more mismatch: ReefNet's paper normalised inputs with
     its own colour statistics, while our checkpoint ships OpenAI's.
2. **Build a yardstick that can see a change.** Assaf's set measures only confident answers on the
   50 densest photos and can show only differences of about 15 points. Add: CoralscapesV2 as the
   go/no-go for training-free changes; a blind check by the lead of whether each answer's growth form
   is even possible for the genus named (calibrated first on CoralscapesV2's growth-form labels); and,
   optionally, disagreement with an independent ReefNet model.
3. **Separately, the lead's call:** for the massive complex (8 of the 15 expert errors), the
   evidence says no label-free change is likely to fix per-colony genus. New blind expert labels
   on Eilat massive corals, or the Raphael et al. Eilat images, are the only route I found that both
   improves and measures it.

**Honest expectation.** Direction 1 can plausibly reduce fallback answers (Pavona, Montipora, Porites
overload) and errors on genera with distinctive shapes or textures. For Dipsastraea, Favites,
Goniastrea, Leptastrea and Cyphastrea, the current output is probably near what survey photos and
a model trained elsewhere can give without Eilat labels. What would change that: about 150-200 blind
expert labels of Eilat massive corals (a test and a small training set), or the Raphael et al. data.

## 2. Why clear corals are misnamed

Written before any search (kept in the session note), then checked.

| # | Hypothesis | Evidence | Verdict |
|---|---|---|---|
| H1 | **Input mismatch.** Trained on squares around a point, surroundings included; we feed a whole colony on black, shrunk and centre-cropped. | ReefNet's first paper version describes the BioCLIP fine-tune on 512×512 patches cut around point annotations from full-resolution CoralNet images, with 224 and 448 px patches doing worse in preliminary runs, and its example figure notes that such patches often hold several corals ([Battach et al. 2025, v1](https://arxiv.org/abs/2510.16822v1)). Generic CLIP classifies masked regions badly because the blacked-out areas are inputs it never saw ([Liang et al. 2023](https://arxiv.org/abs/2210.04150)). Between close-up texture images and whole-colony images, RGB coral classifiers show a gap of about 22 points ([Sa-ngadsup & Koopipat 2026](https://doi.org/10.11591/ijeecs.v43.i1.pp207-218) (not read in full)). Our own record: square padding (more black) changed the top genus on 44% of crops and lost 5 expert rows; on CoralscapesV2's masked colonies our BioCLIP gives Pocillopora the right genus 7% of the time, a genus ReefNet's in-domain ViT gets right over 95% of the time. | **Supported; only the black side tested.** Square padding (more black) hurt; 512 px windows inside the mask fit too few colonies (2026-12-16). Real surroundings were never scored: Direction 1a. |
| H2 | **Text side.** Our prompt strings differ from the fine-tune's. | They do differ (finding 3 below), but the exact ReefNet format (`reefnet_v1`) gave 37 vs 36 of 51 and a worse mix (2026-12-11). | Not the main cause. |
| H3 | **Intrinsic ceiling** for the massive complex from photos. | CoralscapesV2's annotators state that many taxa cannot be identified to genus from imagery, some only from close-ups of corallites, and fall back to growth form ([Sauder et al. 2026](https://arxiv.org/abs/2609.12826)). Experts re-labelling coral genera on photo-quadrats agree at kappa 0.79 with themselves and 0.59 with each other ([Beijbom et al. 2015](https://doi.org/10.1371/journal.pone.0130312)). Field versus video identification: median 89% across 18 genera but 50% for Platygyra ([Ninio et al. 2003](https://doi.org/10.3354/meps265107)). Even ReefNet's in-domain fine-tuned ViT confuses Acanthastrea with Dipsastraea 12% of the time and Platygyra with Favites 11.7% ([Felemban et al. 2026, v5](https://arxiv.org/abs/2510.16822)). One Favites species turns out to contain forms belonging to both Favites and Dipsastraea ([Kishi et al. 2025](https://doi.org/10.1111/zsc.70033) (not read in full)). | **Supported.** Sets expectations (section 6). |
| H4 | **Training prior.** ReefNet's label mix is skewed; the model leans to its frequent labels. | ReefNet's four head genera (Acropora, Montipora, Porites, Pocillopora) hold 78.4% of training points, and Pavona is the next most frequent label ([Felemban et al. 2026, v5](https://arxiv.org/abs/2510.16822)). On Eilat BioCLIP over-predicts all five against the survey (October baseline: Pavona 15.1% vs 0.4%, Montipora 3.7x; today's answers, shares within the 20 genera: Porites 9.0% vs 3.9%, Acropora 17.5% vs 13.5%, Pocillopora 2.9% vs 2.1%). Not everything fits: Leptastrea (rare in ReefNet) is over-predicted, and the size filter may favour large Porites and Acropora colonies. | **Partly supported.** Direction 1b. |
| H5 | **Colour.** | A global colour shift changed 46% of answers on CoralscapesV2 (2026-12-15) and did not help overall. | Real sensitivity, no clear fix. Folded into 1a's checks. |
| H6 | **Over-confidence.** | 8 of 15 errors are confident (0.54-1.00); the close-call flag never fires on them. ReefNet reports hundreds of BioCLIP 2 errors above 0.90 confidence in-domain ([Felemban et al. 2026, v4](https://arxiv.org/abs/2510.16822v4)). | Supported: confidence cannot separate look-alikes. |
| H7 | **Label noise** in ReefNet's training labels. | Expert agreement on ReefNet's audit was 73% before filtering and 92% after ([Felemban et al. 2026, v4](https://arxiv.org/abs/2510.16822v4)); the fine-tune may have seen the noisier version. | Plausible, untestable here. |

## 3. What the code does to a crop

**One crop, end to end** (code read on `feat/classification`, commit `8bc18c6`):
1. The photo is read with OpenCV (BGR to RGB) and shrunk 1.4-1.8x to the 2,560 px mask frame with
   OpenCV's default bilinear resize (`images._to_frame`).
2. CoralSCOP's masks live in that frame. Filters (`filters.py`, `manifest.py`): area at least 25,000
   px, aspect ratio at most 3, containment (when a smaller mask lies at least 80% inside a larger
   one, the **larger** is removed), at least 500 visible pixels, sharpness at least 80 on the masked crop.
3. The crop (`crops.masked_crop`): the box padded by 5%, everything outside the mask set to black.
4. Model input: open_clip's validation transform for this checkpoint: shortest side resized to 224
   (bicubic), centre crop to 224x224 (the long side is cut), OpenAI CLIP mean and spread
   (`open_clip_config.json` of the checkpoint).
5. Scores (`zero_shot.score`): image and text features normalised; text from the 20 `taxonomy_v1`
   strings (e.g. `Animalia Cnidaria Anthozoa Scleractinia Merulinidae Platygyra`); probabilities =
   softmax(100 x cosine similarity).
6. After scoring (`postprocess.finalize`, `gatekeeper.route_gatekeeper`): Favia added to Dipsastraea;
   close calls in a look-alike group flagged; Pavona below 0.95 set aside; the gatekeeper (a logistic
   regression on DINOv2-L features, DinoVdeau's scores, blur, mask scores **and BioCLIP's confidence
   and margin**) decides which crops are answered; low-reliability flag.

**Findings.**

| # | Finding | Differs from the docs? | Could it explain the errors? | Cheapest check |
|---|---|---|---|---|
| 1 | **Crop format vs training input.** Masked colony on black, centre-cropped (45% of crops lose over a quarter of their long side), versus point-centred squares with their surroundings and no mask. | Partly: square padding (more black) was rejected and 512 px windows inside the mask were stopped (too few fit); real surroundings were never scored. | Yes, the main suspect (H1). | Direction 1a, stage 1 on CoralscapesV2 (T4, under an hour). |
| 2 | **Model provenance is unclear.** The checkpoint was uploaded on 2024-10-10; its model card, example script and dataset tags are copied from upstream BioCLIP (TreeOfLife-10M, MIT); its weights differ from upstream's (different file hash). Only the paper's first version (Oct 2025) describes a BioCLIP fine-tune (512 px patches, 100 epochs); versions 4 and 5 fine-tune BioCLIP 2 instead, on 1024 px crops, and v5 (10 Dec 2026) drops Al-Wajh entirely. | Yes: the handoff states the 512 px training as fact. It holds for paper v1 only, and the link between that paper and this checkpoint is not documented. | Indirectly: reported BioCLIP-FT numbers may not belong to our checkpoint. | Ask the ReefNet authors which run the checkpoint is (one email; the lead's call). |
| 3 | **Prompt strings differ from the fine-tune's.** Ours: space-separated, `Anthozoa`, legacy families (Faviidae). Fine-tune: `Animalia;Cnidaria;Hexacorallia;Scleractinia;Acroporidae;Acropora`. | No (`reefnet_v1` exists). | Little: tested, 37 vs 36 of 51. | Done. |
| 4 | **Corrected 2026-12-16 (step 1 run): Millepora *is* in ReefNet's annotation file** (16,991 training points). This finding first said it was not a ReefNet label, from the paper's description of 38 scleractinian genera plus Fungiidae; the annotation file read in step 1 shows otherwise. Whether the fine-tune was trained on it is not known. | Superseded. | Not as first argued. | None. |
| 5 | **We use 20 of the model's trained labels.** The others include look-alikes of genera we over-predict: Astreopora (confused with Montipora in ReefNet), Plesiastrea (confused with Hydnophora and Cyphastrea), Gardineroseris (confused with Favites and Porites), Pachyseris (Pavona's family). | No. | Little: only 83 of the survey's 3,742 stony colonies (2.2%) are outside the 20. | CPU rescore with all Indo-Pacific trained labels in the fine-tune's own strings; report only. |
| 6 | **Training prior** inherited from ReefNet (H4). | No. | Partly (fallback answers). | Direction 1b (CPU, minutes). |
| 7 | **The logit scale is fixed at 100**, not the model's own learned value (`model.logit_scale.exp()`). The answer does not change, but the Pavona 0.95 cut, the 0.10 close-call margin and two of the gatekeeper's inputs do. | No. | No for genus. | Print the value in Colab (one line). Only matters if a model is swapped. |
| 8 | **Input normalisation may not match.** The checkpoint ships OpenAI CLIP's mean (0.481, 0.458, 0.408) and spread (0.269, 0.261, 0.276). ReefNet's first paper normalised its models with ReefNet's own statistics, mean (0.385, 0.419, 0.341) and spread (0.162, 0.177, 0.158), "unless otherwise specified"; its BioCLIP paragraph does not say which it used ([Battach et al. 2025, v1](https://arxiv.org/abs/2510.16822v1), appendix A.3.1). If the fine-tune used ReefNet's, every input we give is shifted and stretched. | No. | Possibly, and broadly: the model is colour-sensitive (a colour shift changed 46% of answers on CoralscapesV2). | One extra pass in 1a's T4 session (both normalisations on CoralscapesV2's masked crops). |
| 9 | **First resize without anti-aliasing.** Shrinking 1.4-1.8x with bilinear interpolation (`cv2.resize` default) aliases fine texture before the 224 px resize. | No (kept for parity). | Marginal. | Not pursued: the original photos add 1.3x or more detail to only 3.7% of answers (2026-12-16, step 0b). |
| 10 | **Containment keeps fragments.** The larger of two nested masks is removed, so a colony can be replaced by its own fragment; about a third of coral masks are partial (2026-12-14). | No (idea 9 in `algorithm_ideas.md`). | Either way: fragments show more surface and less outline, but lose growth form. | CPU, from the manifest: share of kept crops that won against a larger parent, and their genus mix and confidence. Asks for your go-ahead. |
| 11 | **The gatekeeper reads BioCLIP's confidence and margin.** Any change to BioCLIP's scores moves the gatekeeper too. | Noted for windows (2026-12-16). | No, but a trap. | Keep the gatekeeper's decisions frozen when testing a naming change. |
| 12 | **`distribution_vs_ground_truth` counts `predicted_genus`**, not the final answer. Correct only when callers first drop set-aside rows, as all recent cells do. | No. | No (reported numbers are right). | Make it read `group_or_genus` (small fix, later). |
| 13 | **Assaf's set is a confident-crop sample from the 50 densest photos** (page 1: two most confident per predicted genus; page 2: random at confidence 0.5 or more; median 0.99). | Known since 2026-12-07, but its consequence is underused. | It explains why most changes "fix nothing" there: they act on crops the set barely contains. | Section 6. |

## 4. The directions

### Direction 1: use the model as trained

#### 1b. Remove ReefNet's training prior (start here)

**Idea.** Subtract, for each genus, the log of its share in ReefNet's training data from the score
before the softmax ("post-hoc logit adjustment"). This turns a classifier that leans towards
frequent training labels into one aimed at a balanced mix. No training, no labels, and the survey is
not used, so it stays a check.

**Evidence.** Post-hoc logit adjustment with the plain setting (one full log-prior) lowers the
balanced error of long-tailed classifiers, for example from 38.7% to 34.0% on iNaturalist and from
53.1% to 49.7% on ImageNet-LT ([Menon et al. 2021](https://arxiv.org/abs/2007.07314)). Removing the
label bias of CLIP-type models also helps zero-shot use, by 1.6 points on average over 11 datasets,
though there the prior had to be estimated from labelled data ([Zhu et al. 2023](https://arxiv.org/abs/2310.08106));
we know ReefNet's counts directly. On our side, BioCLIP over-predicts all five most frequent
ReefNet labels on Eilat (H4). Solid on general benchmarks, untested on coral, and the one related
try here did not help: rule R7 (2026-12-15) divided each genus's probability by its mean on our crops
and multiplied it by its survey share, and CoralscapesV2's mean right-genus share over 9 classes fell
from 0.338 to 0.304. 1b differs (ReefNet's counts, a balanced target, logits rather than
probabilities), but four of CoralscapesV2's eight checkable classes are among ReefNet's five most
frequent labels, so those four will likely lose right answers.

**Why it should transfer, and the early check.** The bias comes from the model, not from the photos,
so it should be present on any coral photos. Early check: CoralscapesV2's stored BioCLIP features
(computed 2026-12-15), so no GPU and no new crops.

**Cost.** Colab CPU, about 10 minutes, plus ReefNet's per-genus training counts (from
`All_ReefNet_annotations.csv` or the metadata workbook on Hugging Face `ReefNet/ReefNet-1.0`, read in
Colab). No labelling.

**Decision rule (to commit in a README before running).**
- Offset per genus = log of its share among ReefNet training points of our 19 genera; Favia gets
  Dipsastraea's offset (we merge them, and ReefNet's Favia is the Atlantic genus); Millepora gets the median offset
  (assumed absent from ReefNet; wrong, see finding 4; step 1 kept the rule as fixed). Scale 1 on the pipeline's logits (100 x cosine). Scale 0.5
  is reported beside it, never chosen.
- Stage 1, CoralscapesV2 (all 10,543 regions; raw colours primary, colour-matched reported): pass if
  the mean right-genus share over the classes with at least 40 regions (Porites, Acropora,
  Pocillopora, Lobophylliidae, Millepora, Stylophora, Galaxea, Pavona) rises by at least 5 points
  and no class drops by more than 10. Also reported: where "brain coral" regions go.
- Stage 2, Eilat (gatekeeper decisions frozen): survey distance, answers changed by genus, share of
  answers on the five most frequent ReefNet labels; then Assaf's set once as a guard (wrong answers
  at most 15, fixed and broken listed).

**Main risk.** Contrastive fine-tuning may carry less of the prior than ordinary classifier
training, so a full correction can push answers towards rare labels (Acanthastrea, Seriatopora,
Galaxea). The 10-point guard catches this only for genera CoralscapesV2 names; for the massive
genera only the survey and the stage 2 look can.

#### 1a. Context squares (and ReefNet's normalisation)

**Idea.** Keep the model and the prompts; change only what it sees. One variant against today's
masked crop, fixed in advance: a **context square** centred on the colony's box, side 1.2 times the
box's longer side, real surroundings kept, resized to 224 (nothing cut off). This is the shape of a
point-centred training patch. In the same session, a normalisation check: today's masked crop with
ReefNet's colour statistics instead of OpenAI's (finding 8).

**How it differs from earlier attempts.** Square padding (2026-12-10) added black and was rejected.
The full-resolution windows (2026-12-16) kept only squares at least 80% inside the mask, so no
surroundings, and stopped because colonies are too small. Smaller squares inside the mask would mean
enlarging them, away from the training input, so they are not proposed. No crop with real
surroundings has ever been scored for genus; `run_zero_shot` takes masked crops only.

**Evidence.** ReefNet v1 trained on 512 px squares around labelled points, and its example figure
notes that such patches often hold several corals ([Battach et al. 2025, v1](https://arxiv.org/abs/2510.16822v1)).
Generic CLIP reads blacked-out regions badly ([Liang et al. 2023](https://arxiv.org/abs/2210.04150)).
Two cautions: in the same study, unmasked crops with clutter did worse than masked ones for generic
CLIP; and our own non-coral call separated coral less well on box crops than on masked ones (DinoVdeau
margin AUC 0.64 against 0.84, 2026-12-11). Surroundings can pull the answer towards neighbours.

**Why it should transfer, and the early check.** Like 1b, this changes no learned weight. Early
check: CoralscapesV2's stored windows, which carry the colony and a 15% margin; the context square
(10% per side) fits inside them, but their resolution is lower than ours, so stage 1 is a relative
comparison.

**Cost.** Half a day of code (one crop function with tests, the normaliser switch, an exploration
notebook). T4: about 31,000 image passes on CoralscapesV2 (masked crops under each normaliser, context
squares) and about 23,000 on the 11,401 crops the gatekeeper answers, from one read of the 1,714 photos: two sessions of
under an hour each. No labelling.

**Decision rule.** Stage 1 on CoralscapesV2, stage 2 on Eilat with the gatekeeper frozen, Assaf's set
once at the end, all fixed in the plan (steps 2 and 3).

**Main risk.** Neighbours of another genus inside the square take over the answer, mostly for small
colonies in dense reef. CoralscapesV2 cannot measure the massive genera, so a pass there says nothing
about the 8 massive errors.

#### Optional: the full trained label set

Rescore with all Indo-Pacific labels the fine-tune was trained on, in its own strings; answers
outside the 20 count as "other hard coral". Report how many answers leave the 20 and from which
genera. Low expected value (2.2% of survey colonies are outside the 20), so a sensitivity check only.

### Direction 2: a yardstick that sees change

Today's yardsticks cannot see most changes. Assaf's set is a precision sample of confident answers
and resolves only about 15 points; the survey mix is confounded by the size filter (masks under
25,000 px, 56% of all masks, are dropped), by dead colonies, and by an unknown survey design; and tuning to it
spends it.

**2a. CoralscapesV2 as the go/no-go for training-free changes.** Already used above. It holds 10,543
labelled living-coral regions from 45 Red Sea sites, Israel among them, with the sites anonymised. Its
classes name Porites, Pocillopora, Acropora, Stylophora, Seriatopora, Lobophylliidae, Millepora,
Galaxea, Pavona, Goniopora and Fungiidae, and give growth forms for the rest
([Sauder et al. 2026](https://arxiv.org/abs/2609.12826)).
Cost: none. Limit: no massive genera; GoPro video frames with a blue cast.

**2b. A blind "impossible answer" check by the lead.** She labels what she can see: the growth form
(branching; meandering valleys; rounded mound with separate cups; smooth or fine-pored mound; plate
or encrusting; can't tell), never the genus. A table of the growth forms each of the 19 genera can
take is fixed in the README beforehand from published descriptions. Each answer whose growth form is
impossible for its genus is wrong (as far as her call is right, which the calibration measures), so
this gives a **lower bound on each genus's error rate**. Because the labels describe the crop, not an answer, the same labels score every later
method, before and after.
- Calibration first: 40 CoralscapesV2 regions with known growth form or genus class; go on only if
  at least 80% of her decided answers match.
- Sample: 120 answered crops from photos nobody labelled before, stratified by predicted genus
  (6-8 each), shown with their surroundings, genus hidden. About 30-40 minutes.
- What it cannot see: confusions inside the massive complex, where all genera share growth forms.

**2c. Disagreement with an independent model (optional).** ReefNet released LoRA adapters for
Qwen3-VL-8B and two other multimodal models in October 2026, trained on 1024 px point-centred crops
with the prompt "What is the genus in the center of the image? Answer with one word."
Fine-tuned Qwen3-VL scored 59.8% macro recall on Al-Wajh in ReefNet v4 ([Felemban et al. 2026, v4](https://arxiv.org/abs/2510.16822v4)).
Run 4-bit on a T4 over 400-600 stratified context squares (about an hour) and report agreement
with our BioCLIP per genus. A warning light, not a criterion: both models learned from ReefNet, so
their errors are correlated, and the claim that agreement tracks the weaker model's accuracy rests
on in-distribution data ([Woo et al. 2025](https://scispace.com/papers/classification-accuracy-estimation-without-labels-via-ombiofaav4ot) (not read in full)).

**2d. Assaf's set, reframed.** Use it as a guard (no more wrong answers than today), always as
fixed and broken rows with a paired test, never to choose.

### Direction 3: expert labels (the lead's call)

Saying it plainly, as asked: if per-colony genus for Dipsastraea, Favites, Goniastrea, Leptastrea
and Cyphastrea matters to INPA, the research points to Eilat expert labels as the best route, both
to improve and to measure. Two options:
- **Raphael et al.** (Gulf of Eilat): about 5,500 images from GoPro stills of about 1 m² and video
  frames along 40 m transects at 5-20 m, in 11 classes that are all among our 20 genera (Stylophora,
  Lobophyllia, Montipora, Platygyra, Acropora, Cyphastrea, Porites, Echinopora, Pavona, Goniastrea,
  Favia). Trained on these local labels, their network reached 80% overall, but only 67% for Favia,
  69.5% for Goniastrea and 70.5% for Pavona, against 89.5% for Platygyra and 93.5% for Stylophora
  ([Raphael et al. 2020](https://doi.org/10.1038/s41598-020-69201-w)). Those numbers are themselves
  a ceiling estimate: even with thousands of Eilat labels, Favia and Goniastrea stayed near 70%
  in an 11-way task. Our docs
  list the data as available on request. A 2026 study by the same group adds Acropora, Favia,
  Platygyra and Stylophora along 12 transects, 1,100 test images ([Raphael & Iluz 2026](https://doi.org/10.3390/jmse14100955)
  (not read in full)). Neither covers Favites, Dipsastraea by name, Leptastrea or Acanthastrea.
- **About 150-200 blind labels** of Eilat massive-complex crops from Assaf or a second expert, drawn
  across confidence levels, which would be the first unbiased test of the complex and enough for a
  small probe on the stored features.

## 5. Considered and set aside

- **Transductive methods on our 16,080 crops** (ZLaP label propagation, TransCLIP, StatA): with all
  classes present they gain 1-5 points on average on general benchmarks, and ZLaP and TransCLIP lose
  25-38 points when a batch holds only a few classes ([Zanella et al. 2025](https://arxiv.org/abs/2501.03729));
  any gain is below what our yardsticks can see. Revisit after Directions 1 and 2.
- **Self-training on our own pseudo-labels:** would reinforce confident errors (8 of 15 are confident).
- **Prior correction towards the survey mix:** removes the only independent mix check, and on a coral
  survey with appearance changes between sites such corrections made estimates worse than plain
  counting ([Beijbom et al. 2015b](https://arxiv.org/abs/1510.04811)). Tried once as rule R7
  (2026-12-15): CoralscapesV2's mean right-genus share over 9 classes fell from 0.338 to 0.304.
- **BioCLIP 2 or BioCLIP 2.5 zero-shot as a replacement:** BioCLIP 2 scored 43.2% zero-shot on Al-Wajh
  versus 63-70% reported for the BioCLIP fine-tune ([Felemban et al. 2026, v4](https://arxiv.org/abs/2510.16822v4);
  [Battach et al. 2025, v1](https://arxiv.org/abs/2510.16822v1)); no coral fine-tune of BioCLIP 2.5
  (released February 2026) exists.
- **General multimodal models asked for a genus** (Claude Opus 5, GPT-5.4): 26-32% on Al-Wajh in ReefNet v4.
- **BenthicSage benthic vision-language models** ([Zhang et al. 2026](https://arxiv.org/abs/2612.23650)):
  its coral-genus test is mostly five common genera (Montipora, Porites, Pocillopora, Acropora,
  Siderastrea), none of the massive complex; 0.19-0.35 growth-form accuracy on routine expert points.
- **Any classifier trained on another dataset** (CoralscapesV2 done; ReefNet patches): in ReefNet
  itself, moving to unseen sources costs 13-41 points of macro recall depending on the model, and
  the CoralscapesV2 lesson.
- **iNaturalist Red Sea photos:** 139 research-grade hard-coral observations with photos in Israel and
  2,167 in Egypt (GBIF), mostly Pocillopora, Acropora, Goniastrea and Turbinaria, few Dipsastraea or
  Favites; close-ups with community identifications.
- **Full-resolution windows and smaller texture squares inside the mask:** the windows stopped on
  2026-12-16 (colonies too small); smaller squares mean enlarging, away from the training input, and
  the original photos add detail to only 3.7% of answers.
- **Re-segmentation, more prompt sets:** done; no new reason.
- **Accuracy estimation from confidence or model agreement** (ATC, agreement-on-the-line): both need
  labelled in-distribution data and families of models ([Garg et al. 2022](https://arxiv.org/abs/2201.04234)
  (not read in full); [Baek et al. 2022](https://arxiv.org/abs/2206.13089) (not read in full)).

## 6. The evaluation question

**What can be claimed today.**
- Of the genus answers, about 63% fall on usable living hard coral (62.8% on 200 fresh crops,
  descriptive, not blind; 54.7% blind before the gatekeeper).
- On Assaf's 51 landscape rows, 35 are exact (69%, roughly 55-80%). This is the **precision of
  confident answers on dense photos**, not the accuracy of all answers.
- Not claimable: per-genus accuracy; accuracy over all answers (CoralscapesV2 suggests it falls
  steeply with confidence: right-genus share 3-60% by class overall, higher above 0.85 confidence
  for most classes); any gain under about 15 points on Assaf's set; per-site genus shares with
  intervals.

**What Directions 1 and 2 would let us claim.** A change's effect on eight Red Sea genera measured on
labelled outside colonies; a per-genus lower bound on error on Eilat (the impossible-answer check),
re-scorable for every method; a guard on Assaf's set. Still nothing measured about the massive complex.

**Is per-colony genus reachable for the massive complex?** Probably not reliably from survey photos
without Eilat labels. Experts disagree at genus level on photo-quadrats; field-to-video agreement
for Platygyra was 50%; CoralscapesV2's annotators fall back to growth form; in-domain fine-tuned
models still confuse the compact-corallite genera; a network trained on about 5,500 Eilat transect
images reached only 67-70% for Favia, Goniastrea and Pavona ([Raphael et al. 2020](https://doi.org/10.1038/s41598-020-69201-w));
and these genera are defined by corallite walls that may span only a few pixels in our crops (the
physical scale of our photos is unknown). Distinctive genera (Acropora, Stylophora, Pocillopora, Millepora, Platygyra, Hydnophora) are reachable.

**Changing the question.** Genus shares per site need either a classifier whose errors do not
change between sites or labelled samples per site: on a coral survey, fine-tuning with 25-50 target
labels per site worked well, while statistical corrections without labels made the estimates worse
than plain counting ([Beijbom et al. 2015b](https://arxiv.org/abs/1510.04811)). Without labels, only
plain counting remains. If INPA could accept the massive complex as one share, that share is far
more defensible than its five genera, but it breaks the "output is a genus" rule:
the lead's and INPA's call. What each option needs: per-colony genus, an expert test of about 200
crops; per-site genus shares, expert samples per site; group shares, nothing new.

## 7. Sources

| Title | Year | Venue | Link | Code | What it answers | Relevance |
|---|---|---|---|---|---|---|
| ReefNet (v1: BioCLIP fine-tune, 512 px patches, Al-Wajh) | 2025 | arXiv | [2510.16822v1](https://arxiv.org/abs/2510.16822v1) | data loaders only | How our model was (probably) trained; cross-source drops | high |
| ReefNet (v4/v5: 1024 px crops, BioCLIP 2 fine-tune, per-class confusions, LoRA models) | 2026 | NeurIPS E&D | [2510.16822](https://arxiv.org/abs/2510.16822) | models on HF | Training prior, ceiling, released models | high |
| CoralscapesV2 | 2026 | ECCV-W | [2609.12826](https://arxiv.org/abs/2609.12826) | yes | Labelled Red Sea colonies; annotators' fallback to growth form | high |
| Open-Vocabulary Segmentation with Mask-adapted CLIP | 2023 | CVPR | [2210.04150](https://arxiv.org/abs/2210.04150) | yes | Masked regions are out of distribution for CLIP | high |
| Long-tail learning via logit adjustment | 2021 | ICLR | [2007.07314](https://arxiv.org/abs/2007.07314) | yes | Post-hoc prior removal | high |
| Generalized Logit Adjustment | 2023 | NeurIPS | [2310.08106](https://arxiv.org/abs/2310.08106) | yes | Label bias in CLIP-type models | medium |
| Realistic Test-Time Adaptation of VLMs (StatA) | 2025 | arXiv | [2501.03729](https://arxiv.org/abs/2501.03729) | yes | Size and failure modes of transductive gains | medium |
| Label Propagation for Zero-shot Classification (ZLaP) (not read in full) | 2024 | CVPR | [2404.04072](https://arxiv.org/abs/2404.04072) | yes | The planned ZLaP | low |
| Quantification in-the-wild | 2015 | NIPS-W | [1510.04811](https://arxiv.org/abs/1510.04811) | data | Shares per site under appearance shift | high |
| Towards automated annotation of benthic survey images | 2015 | PLOS ONE | [doi](https://doi.org/10.1371/journal.pone.0130312) | CoralNet | Expert agreement at genus level | high |
| Estimating cover from underwater video: multiple observers | 2003 | MEPS | [doi](https://doi.org/10.3354/meps265107) | no | Genus accuracy field vs video | medium |
| Deep neural network recognition of shallow water corals in the Gulf of Eilat | 2020 | Sci. Rep. | [doi](https://doi.org/10.1038/s41598-020-69201-w) | no | Eilat labelled transect photos; accuracy of a locally trained model per genus | high |
| Coral Species Strategies in the Gulf of Eilat (not read in full) | 2026 | JMSE | [doi](https://doi.org/10.3390/jmse14100955) | no | Eilat genus labels, 4 genera | medium |
| Morphological polymorphisms in Favites (not read in full) | 2025 | Zool. Scripta | [doi](https://doi.org/10.1111/zsc.70033) | no | Taxonomic ceiling | medium |
| Dual-branch coral classification (not read in full) | 2026 | IJEECS | [doi](https://doi.org/10.11591/ijeecs.v43.i1.pp207-218) | no | Texture vs colony gap | medium |
| CATAMI benchmark and BenthicSage | 2026 | arXiv | [2612.23650](https://arxiv.org/abs/2612.23650) | yes | Newest benthic VLMs | low |
| BioCLIP 2 (not read in full) | 2025 | NeurIPS | [2505.23883](https://arxiv.org/abs/2505.23883) | yes | Newer model | low |
| BioCLIP 2.5 Huge (model page) | 2026 | HF | [page](https://imageomics.github.io/bioclip-ecosystem/pages/models.html) | yes | Newest BioCLIP | low |
| ATC (not read in full) | 2022 | ICLR | [2201.04234](https://arxiv.org/abs/2201.04234) | yes | Label-free accuracy estimation | low |
| Agreement-on-the-Line (not read in full) | 2022 | NeurIPS | [2206.13089](https://arxiv.org/abs/2206.13089) | yes | Label-free accuracy estimation | low |
| Accuracy estimation via model agreement (not read in full) | 2025 | preprint | [SciSpace](https://scispace.com/papers/classification-accuracy-estimation-without-labels-via-ombiofaav4ot) | no | Agreement as accuracy | low |
| `ReefNet/finetuned-bioclip` card, config, files | 2024 | HF | [repo](https://huggingface.co/ReefNet/finetuned-bioclip) | - | Provenance, preprocessing | high |
| iNaturalist research-grade via GBIF | 2026 | GBIF | [api](https://api.gbif.org/v1/occurrence/search?orderKey=714&country=EG&datasetKey=50c9509d-22c7-4a22-a47d-8c48425ef4a7) | - | Citizen-science Red Sea labels | low |

## 8. Coverage

- **Read in full or in the relevant sections:** ReefNet v1, v4 and v5 (methods, results, appendix
  pages on training, per-class confusions and cross-model failures; not every supplement table);
  OVSeg; StatA (main tables); Menon et al.; GLA; Quantification in-the-wild; CoralscapesV2 (main
  text); BenthicSage (main text, parts of the supplement). These came as page extracts through
  alphaXiv's PDF reader, so an exact number should be checked against the paper before reuse.
- **Read through an automatic account of the full text, numbers to check:** Beijbom et al. 2015
  (kappa values) and Ninio et al. 2003 (SciSpace); Raphael et al. 2020 (web fetch of the article;
  its data availability statement was not in the fetched text). **Abstract or summary only:**
  Raphael & Iluz 2026 (the MDPI page was held behind a pending permission prompt), Kishi et al.,
  Sa-ngadsup & Koopipat, ZLaP, ATC, Agreement-on-the-Line, Woo et al., BioCLIP 2.
- **Not reachable or not searched:** ReefNet's BioCLIP fine-tuning code (their GitHub repo
  `reefnet-project/reefnet-pytorch-models` holds only timm data loaders; the organisation page was
  rate-limited once and not retried); Google Scholar and Semantic Scholar (no connector; not
  searched); Papers with Code (not searched); the iNaturalist API refused automated access (GBIF's
  copy of iNaturalist research-grade records was used instead).
- **Questions not answered:** whether the Hugging Face checkpoint is the paper's BioCLIP-FT, and with
  which normalisation (the paper gives ReefNet's statistics for its models "unless otherwise
  specified", but not for BioCLIP) and patch size it was trained; ReefNet's exact per-genus training counts; the
  model's own learned logit scale; the physical scale (mm per pixel) of the Eilat photos; whether
  INPA's survey counts living colonies only; which CoralscapesV2 sites are in the Gulf of Aqaba
  (anonymised).
- **Code read:** in full: `images`, `crops`, `encoders`, `zero_shot`, `genera` and `genera.yaml`,
  `postprocess`, `gatekeeper`, `label_free`, `filters`, the relevant parts of `config` and
  `predictions`, the legacy notebook's model and crop cells; skimmed: `manifest`, `evaluation`,
  `train_usable.py`; **not read:** `segmentation`, `masks` (signatures only), `orientation`,
  `portrait_impact`, `focus`, `noncoral`, `gate`, `reports`, `batch`, `baseline` (only `rescore`),
  `jobs`, `coralscapes*`, `answer_rules`, `patches`, `explore/*`, `probe*`, the review tools, and the
  pipeline notebooks 01-04.
