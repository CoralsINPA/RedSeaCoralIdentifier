# Recovered verbatim from the Colab scratch cell (2026-12-11, arielle222, T4, branch
# feat/label-free-round1) that made the "stricter cut-offs" table of the distractor gate in
# docs/agent_memory/sessions/2026-12-11_label_free_round3.md. Diagnostic only; the gate itself
# (threshold 0.5, fixed in advance) is coralid.gate and was run by coralid.label_free.round3_report.
# Needs cfg and zs (the zero-shot settings) from the config cell of notebooks/02_zero_shot.ipynb.
# scratch (not saved): how p_other separates the clusters, at a few cut-offs (diagnostic only)
import numpy as np, pandas as pd
from coralid.baseline import baseline_paths
from coralid.encoders import load_encoder
from coralid.gate import distractor_features, p_other
from coralid.genera import load_genera
from coralid.zero_shot import build_text_features, load_embeddings
g = load_genera(); enc = load_encoder(zs.model)
uids, X = load_embeddings(baseline_paths(cfg).features)
p = p_other(X, build_text_features(enc, zs.label_set, zs.prompt_format, "taxonomy_v1"), distractor_features(enc, g.distractors), zs.logit_scale)
cl = pd.read_parquet(cfg.reports_dir / "embeddings_dinovdeau-l__masked_square_2026-10-14" / "crops.parquet").set_index("uid")["cluster"]
grp = cl.reindex(uids).map({8: "substrate", 14: "giant clams"}).fillna("other clusters").to_numpy()
rows = {t: pd.Series(p > t).groupby(grp).mean() for t in [0.5, 0.8, 0.9, 0.95, 0.99]}
print(pd.DataFrame(rows).round(3).to_string())
print(pd.Series(p).groupby(grp).median().round(3).to_string())
