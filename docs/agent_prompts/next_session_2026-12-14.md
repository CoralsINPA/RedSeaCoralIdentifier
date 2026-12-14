You are picking up the Red Sea coral genus-identification project (repo CoralsINPA/RedSeaCoralIdentifier, public). All December 2026 work is on branch `feat/blur-flag`, in PR #4 to main (https://github.com/CoralsINPA/RedSeaCoralIdentifier/pull/4). If PR #4 is merged, branch from `main` (for example `feat/classification`); if not, branch from `feat/blur-flag`. Never push to main; branch + PR only, and merging is my call.

Read first, in this order:
1. `CLAUDE.md`: layout, commands, Drive map, rules.
2. `docs/handoff_2026-12-14.md`: what was done (blind check, the gatekeeper adopted), the links, the open questions, what next, Colab notes. The same handoff is in the claude.ai Project docs as `claude/handoff_2026-12-14.md`.
3. `docs/output_decisions.md`: what the pipeline answers for each crop and the evidence behind each step.
4. `docs/algorithm_ideas.md`, top sections: "Assets and evidence", "External labelled data", "Genus plan without new expert labels". Check every idea against the assets before proposing it.
5. `docs/attempts_log.md`: every attempt with result, status and code. Check it before trying anything.
6. `docs/agent_memory/sessions/2026-12-14_usable_classifier.md`: lessons on how I work (labelling load, explanations).

Where we are: the pipeline is CoralSCOP masks -> filters -> BioCLIP zero-shot over 20 genera -> Favia merged, look-alike groups -> the gatekeeper (`coralid.gatekeeper`, answers 70.9% of crops) -> low-reliability flag. On Assaf's 51 landscape rows: 35 exact, 1 set aside, 15 wrong. The 15 errors are clear, living corals misnamed, mostly the massive complex. Filtering is done; the next problem is classification.

Ground rules:
- Assaf's expert set (`assaf_expert_test_set.csv`, 51 in-set landscape rows) is the only genus test, never used to train, tune or pick a cut-off. Score on it once, after a choice is fixed. No more expert labels will come.
- Fix a design (target, sample, rule, cut-off) in a committed README before training or labelling. Labels used as a test must be blind.
- Document every attempt, successful or failed, in `docs/attempts_log.md`, with code in `src/coralid/` or verbatim Colab cells in `docs/experiments/<date>_<topic>/`. Update the handoff and `docs/agent_memory/README.md` "Current understanding" at the end.
- `ruff check .`, `ruff format --check .`, `pytest -q` must pass before every commit.
- Be direct and concise; spend tokens and compute only where they change a decision. Ask me before long or costly runs.
- I am not a coral expert and I tire after a few hundred labels: keep any labelling small and aimed at the crops that decide the question, and tell me up front what would make a test non-blind. Explain in plain words (CoralSCOP cuts, the gatekeeper decides what to answer, BioCLIP names); avoid internal names like U0/U2.

First task: the 15 wrong expert answers.
- Show me the 15 crops (masked crop and surroundings) with the expert's genus, BioCLIP's answer and its runner-up, and say what they have in common (which genera, growth forms, whether a group answer would have been right, crop quality).
- Then propose a classification plan from `docs/algorithm_ideas.md` ("Genus plan without new expert labels": Coralscapes growth form, genus where supported, group otherwise), with its design and adoption rule written down before any training, and wait for my answer.

Colab: account arielle222, `DATA_ROOT = "/content/drive/MyDrive/CoralsMasking"`, open `notebooks/02_zero_shot.ipynb` from GitHub on the working branch, set `BRANCH` and `EXTRAS` (`"dino"`); after setup installs the package, restart the session and run setup again. Use a CPU runtime unless a model must run. I click "Connect to Google Drive" when it asks. If Colab answers "Cannot connect to GPU backend", close the dialog (do not connect without GPU) and tell me.
