# Colab cell (CPU), after the bootstrap and config cells of notebooks/02_zero_shot.ipynb
# (BRANCH = "feat/classification"). Needs `cfg`. Design: README.md in this folder (fixed).
# Counts ReefNet's training points per genus of our label set from Hugging Face
# `ReefNet/ReefNet-1.0` (All_ReefNet_annotations.csv, 2.7 GB, read in chunks, two columns).
# Writes <reports>/reefnet_counts_<date>/reefnet_train_counts.csv and prints the table, which
# is copied verbatim into this folder (reefnet_train_counts.csv). Stops, writing nothing, if the
# columns are not as expected or a genus we need has no training point.
import pandas as pd
from huggingface_hub import hf_hub_download

from coralid.genera import load_genera
from coralid.logit_adjust import ABSENT_FROM_REEFNET, count_genera
from coralid.reports import new_report_folder

REPO, FILE = "ReefNet/ReefNet-1.0", "All_ReefNet_annotations.csv"
LABEL, SPLIT, TRAIN = "Sorted_ReefNet_label", "Train_or_Test", "train"
LOCAL = globals().get("REEFNET_CSV")  # the dry run passes a small local file

g = load_genera()
hard20 = g.genera("hard20")
needed = [x for x in hard20 if x not in g.merges and x not in ABSENT_FROM_REEFNET]
path = LOCAL or hf_hub_download(REPO, FILE, repo_type="dataset", local_dir="/content/reefnet")
header = pd.read_csv(path, nrows=5)
print("columns:", list(header.columns))
missing_cols = [c for c in (LABEL, SPLIT) if c not in header.columns]
if missing_cols:
    raise SystemExit(f"STOP: columns {missing_cols} not in {FILE}; nothing written")

counts = {"train": pd.Series(0, index=hard20), "all": pd.Series(0, index=hard20)}
splits, top_labels, n_rows = pd.Series(dtype=int), pd.Series(dtype=int), 0
for chunk in pd.read_csv(path, usecols=[LABEL, SPLIT], chunksize=1_000_000, dtype=str):
    n_rows += len(chunk)
    split = chunk[SPLIT].str.strip().str.lower()
    splits = splits.add(split.value_counts(dropna=False), fill_value=0)
    top_labels = top_labels.add(chunk[LABEL].value_counts(), fill_value=0)
    counts["all"] += count_genera(chunk[LABEL], hard20)
    counts["train"] += count_genera(chunk.loc[split == TRAIN, LABEL], hard20)
print(f"{n_rows:,} rows; splits:", splits.astype(int).to_dict())
print("most frequent labels:", top_labels.sort_values(ascending=False).head(40).astype(int).to_dict())
table = pd.DataFrame({"train": counts["train"], "all_rows": counts["all"]}).astype(int)
table.index.name = "genus"
print(table.to_string())
zero = [x for x in needed if table.loc[x, "train"] <= 0]
if zero:
    raise SystemExit(f"STOP: no training point for {zero}; nothing written (ask the lead)")
folder = new_report_folder(cfg.reports_dir, "reefnet_counts")
table.to_csv(folder / "reefnet_train_counts.csv")
print("written:", folder / "reefnet_train_counts.csv")
