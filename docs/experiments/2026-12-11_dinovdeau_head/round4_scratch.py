# Recovered from the Colab scratch cell of round 4, steps 1-2 (2026-12-11, arielle222, T4,
# branch feat/dinovdeau-head). PARTIAL: the browser kept only the start of the cell. Not
# recovered: the lines after the margin column that saved reports/dinovdeau_head_2026-12-11/
# (sample_scores.parquet, photo_scores.csv) and printed the AUC table, and the separate step-1b
# cell that scored the 77 expert rows (reports/dinovdeau_head_expert_2026-12-11/). Those steps
# used only coralid.explore.head (score_crops, noncoral_margin, separation) on the frames shown
# here; the numbers are in docs/agent_memory/sessions/2026-12-11_dinovdeau_head.md.
# Needs cfg from the bootstrap and config cells of notebooks/02_zero_shot.ipynb.
# scratch (not saved): round 4 steps 1-2, DinoVdeau's own head
import numpy as np, pandas as pd
from huggingface_hub import hf_hub_download
from safetensors.torch import load_file
from coralid.explore.dino import DINO_MODELS, DinoVdeauClassifier
from coralid.explore.head import VARIANTS, noncoral_margin, photo_scores, score_crops, separation
from coralid.manifest import read_manifest
from coralid.reports import new_report_folder
pd.set_option("display.width", 200)

clf = DinoVdeauClassifier()
# (1a) is the backbone plain DINOv2-large (frozen encoder)?
ours = load_file(hf_hub_download(DINO_MODELS["dinovdeau-l"]["source"], "model.safetensors"))
base = load_file(hf_hub_download("facebook/dinov2-large", "model.safetensors"))
same = [k for k in base if "dinov2." + k in ours]
print("backbone tensors compared:", len(same), "of", len(base), "| max abs diff:",
      max(float((ours["dinov2." + k].float() - base[k].float()).abs().max()) for k in same))

# (1b) whole photos, the input it was trained on: top 4 classes of 8 photos
man = read_manifest(cfg.manifest_path)
photos = man["image_name"].drop_duplicates().sample(8, random_state=0).tolist()
ph = photo_scores(cfg, photos, clf)
for name, row in ph.iterrows():
    print(name, "|", ", ".join(f"{k} {v:.2f}" for k, v in row.sort_values(ascending=False).head(4).items()))

# (2) three crop variants on a sample: substrate (cluster 8), giant clams (14), coral clusters
cl = pd.read_parquet(cfg.reports_dir / "embeddings_dinovdeau-l__masked_square_2026-10-14" / "crops.parquet")
sample = pd.concat([
    cl[cl.cluster == 8].sample(150, random_state=0).assign(group="substrate"),
    cl[cl.cluster == 14].assign(group="giant clams"),
    cl[~cl.cluster.isin([8, 14])].sample(150, random_state=0).assign(group="coral clusters"),
])[["uid", "group", "cluster"]]
sc = score_crops(cfg, sample["uid"], clf).merge(sample, on="uid")
sc["margin"] = noncoral_margin(sc[clf.labels])
# ... (rest of the cell not recovered, see the header)
