"""Assaf's expert set with the usable-crop classifier as gatekeeper (rule in README.md, fixed before
scoring). Run locally: python expert_check.py pred.parquet usable_scores.parquet
assaf_expert_test_set.csv manifest.parquet (PYTHONPATH=src). pred.parquet is the 20-genus baseline
(finetuned-bioclip__taxonomy_v1__hard20__all.parquet); crops the classifier does not answer are
marked unidentifiable on the finalized baseline."""

import sys

import pandas as pd

from coralid.evaluation import evaluate, load_expert_set
from coralid.genera import load_genera
from coralid.noncoral import _uids
from coralid.orientation import add_orientation
from coralid.postprocess import finalize, fixed_and_broken, grouped_accuracy


def main(pred_path, usable_path, expert_path, manifest_path):
    g = load_genera()
    expert = add_orientation(load_expert_set(expert_path, "hard20"), pd.read_parquet(manifest_path))
    land = expert[expert["orientation"] == "landscape"]
    fin = finalize(pd.read_parquet(pred_path))
    answer = _uids(fin).map(pd.read_parquet(usable_path).set_index("uid")["answer"]).astype(bool)
    gated = fin.copy()
    gated.loc[~answer.to_numpy(), "group_or_genus"] = "unidentifiable"
    joined = {name: evaluate(p, land, "hard20").joined for name, p in (("merged+groups", fin), ("classifier gate", gated))}
    print(pd.DataFrame({k: grouped_accuracy(j, g.groups) for k, j in joined.items()}).T.to_string())
    print(fixed_and_broken(joined["merged+groups"], joined["classifier gate"], g.groups).to_string())


if __name__ == "__main__":
    main(*sys.argv[1:])
