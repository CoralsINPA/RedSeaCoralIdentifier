"""Compare a reviewer's coral / not-coral answers with DinoVdeau's head and the October clusters.

Usage (from this folder):  python summarize.py answers_2026-12-11.csv
Inputs: items_103.json (the 103 crops on the review page, written by build_gallery.py) and an
answers CSV with columns uid, coral (coral / not / unsure), labels (yes / partly / no), note.

Model call: the head leans "not coral" when its non-coral margin is above 0
(margin = best non-coral class score minus best coral class score, masked_square crop).
Cluster call: "coral cluster ..." items count as coral; substrate (cluster 8) and giant clam
(cluster 14) items as not coral. Expert items carry Assaf's label instead of a cluster.
The crops were chosen to hit disagreements, so these counts are not rates for all crops.
"""

import json
import sys
from pathlib import Path

import pandas as pd

HERE = Path(__file__).parent


def load(answers_csv: str) -> pd.DataFrame:
    items = pd.DataFrame(json.loads((HERE / "items_103.json").read_text()))
    ans = pd.read_csv(answers_csv)
    a = ans.merge(items[["uid", "why", "margin", "expert"]], on="uid", how="left")
    a["model"] = (a.margin > 0).map({True: "not", False: "coral"})
    a["cluster"] = a.why.map(
        lambda w: "coral" if w.startswith("coral cluster")
        else ("not" if w.startswith(("substrate", "giant")) else None)
    )
    return a


def summarize(a: pd.DataFrame) -> None:
    print("answers:", len(a), "| reviewer:", a.coral.value_counts().to_dict())
    print("labels fit:", a.labels.value_counts(dropna=False).to_dict())
    known = a[a.expert.notna() & (a.expert != "unidentifiable")]
    print("Assaf-named corals, reviewer's call:", known.coral.value_counts().to_dict())
    d = a[a.coral.isin(["coral", "not"]) & a.cluster.notna()]
    print(f"\ncluster-sample crops with a clear call: {len(d)}")
    print("model agrees:", int((d.model == d.coral).sum()),
          "| clusters agree:", int((d.cluster == d.coral).sum()))
    print(pd.crosstab(d.why, d.coral, margins=True).to_string())
    c = a[a.coral.isin(["coral", "not"])]
    print("\nreviewer's corals the model calls non-coral:",
          int(((c.coral == "coral") & (c.model == "not")).sum()), "of", int((c.coral == "coral").sum()))
    print("reviewer's non-corals the model calls non-coral:",
          int(((c.coral == "not") & (c.model == "not")).sum()), "of", int((c.coral == "not").sum()))
    print("\nmargin by reviewer's call:")
    print(a.groupby("coral").margin.describe()[["count", "min", "50%", "max"]].round(2).to_string())
    u = a[a.expert == "unidentifiable"]
    print("\nAssaf-unidentifiable crops:", u.coral.value_counts().to_dict())


if __name__ == "__main__":
    summarize(load(sys.argv[1] if len(sys.argv) > 1 else str(HERE / "answers_2026-12-11.csv")))
