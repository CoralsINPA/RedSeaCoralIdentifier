You are picking up the Red Sea coral genus-identification project (repo CoralsINPA/RedSeaCoralIdentifier, public). The working branch is `feat/classification` (from `feat/blur-flag`, whose PR #4 was merged into main on 2026-12-14). It has no PR yet: ask me before opening one. Never push to main; branch + PR only, and merging is my call.

Read first, in this order:
1. `CLAUDE.md`: layout, commands, Drive map, rules.
2. `docs/handoff_2026-12-16.md`: the pipeline now, what was tried 2026-12-14 to 2026-12-16 (Pavona set aside; the CoralscapesV2 classifier passed on its own test reefs but was not adopted on Eilat), links, open questions, Colab notes. Also in the claude.ai Project docs as `claude/handoff_2026-12-16.md`.
3. `docs/output_decisions.md`: what the pipeline answers and the evidence for each step.
4. `docs/algorithm_ideas.md`, top sections ("Assets and evidence", "External labelled data", "Genus plan without new expert labels").
5. `docs/attempts_log.md`: every attempt with result, status and code. Check it before trying anything.
6. `docs/agent_memory/sessions/2026-12-16_pavona_and_coralscapes_classifier.md`: lessons on how I work.

Ground rules:
- Assaf's expert set (`assaf_expert_test_set.csv`, 51 in-set landscape rows) is the only genus test, never used to train, tune or pick a cut-off. Score on it once, after a choice is fixed. No more expert labels will come.
- Fix a design (target, sample, rule, cut-off) in a committed README before training or labelling. Labels used as a test must be blind. Record any change made after seeing results as such.
- Document every attempt, successful or failed, in `docs/attempts_log.md`, with code in `src/coralid/` or verbatim Colab cells in `docs/experiments/<date>_<topic>/`. Update the handoff and `docs/agent_memory/README.md` "Current understanding" at the end.
- `ruff check .`, `ruff format --check .`, `pytest -q` must pass before every commit.
- Be direct and concise; spend tokens and compute only where they change a decision. Ask me before long or costly runs.
- I am not a coral expert: I cannot validate genus. Labelling I can do: usable / hard coral / soft coral / blurred, small passes. Explain in plain words and define any new term once.
- Anything learned on another dataset must be checked for transfer to Eilat early (genus mix against the survey, a look at changed crops) before asking me to label.

First task: give me a short summary of where we are, then propose the next step among (a) genus from full-resolution patches, (b) ReefNet, (c) accept the current output and work on what INPA needs (genus shares, counts or cover), with what each would cost and how we would know it helped on Eilat. Wait for my answer.

Colab: account arielle222, `DATA_ROOT = "/content/drive/MyDrive/CoralsMasking"`, open `notebooks/02_zero_shot.ipynb` (pipeline) or `notebooks/explore/coralscapes_hint.ipynb` (last experiment) from GitHub on the branch, `BRANCH = "feat/classification"`, `EXTRAS = "clip,viz,dino"`; after setup installs the package, restart the session and run setup again. Use a CPU runtime unless a model must run. I click "Connect to Google Drive" when it asks. If Colab answers "Cannot connect to GPU backend", close the dialog (do not connect without GPU) and tell me.
