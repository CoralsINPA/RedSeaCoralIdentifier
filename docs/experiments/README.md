# Experiments: code, inputs and small outputs of each attempt

One folder per attempt, named `YYYY-MM-DD_<topic>`. Each holds a README (question, what was run, result, decision) and the code that ran, so nobody has to redo an attempt to learn how it went. The index of all attempts, with their status, is `docs/attempts_log.md`.

- Code that became part of the package lives in `src/coralid/` and is only pointed to here.
- One-off Colab cells ("scratch") are copied here verbatim, with a header saying what they need from earlier cells and what they wrote. They are not runnable on their own and are excluded from ruff (`pyproject.toml`). Where a cell could not be recovered, the header says so.
- Small inputs and outputs (a list of crops, a reviewer's answers) are committed. Images, embeddings and large tables stay on Drive under `<run>/reports/`, named in the README.
- The repo is public: no private data, links or credentials.
