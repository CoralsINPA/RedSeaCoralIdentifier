"""Summarise the coral audit and set the two cut-offs by the rules fixed in the README.

Usage: python summarize_audit.py items.parquet answers.csv
items.parquet comes from build_audit.py (Drive <reports>/coral_audit_<date>/); answers.csv has
columns uid, what (hard / soft / dead / clam / other / unsure), sharp (sharp / soft / blurred),
note. Rates over the whole run use each crop's stratum `weight`.
"""

import sys

import numpy as np
import pandas as pd

MAX_FLAGGED = 0.05  # each cut-off may flag at most 5% (weighted) of the crops it must keep


def auc(pos, neg):
    pos, neg = np.asarray(pos, float), np.asarray(neg, float)
    if len(pos) == 0 or len(neg) == 0:
        return float("nan")
    return float(((pos[:, None] > neg).sum() + 0.5 * (pos[:, None] == neg).sum()) / (len(pos) * len(neg)))


def wshare(mask, w):
    return float((w * mask).sum() / w.sum()) if w.sum() else float("nan")


def highest_line(values, keep_mask, w, below=True):
    """The loosest line that flags at most MAX_FLAGGED (weighted) of the `keep_mask` rows.

    below=True: values under the line are flagged (blur); the largest such line.
    below=False: values over the line are flagged (non-coral margin); the smallest such line.
    """
    v, k, w = np.asarray(values, float), np.asarray(keep_mask, bool), np.asarray(w, float)
    best = None
    for t in np.unique(v[~np.isnan(v)]):
        flagged = (v < t) if below else (v > t)
        if wshare(flagged[k], w[k]) <= MAX_FLAGGED and (below or best is None):
            best = t
    return best


def main(items_path, answers_path):
    it = pd.read_parquet(items_path)
    a = pd.read_csv(answers_path).merge(it, on="uid", how="left")
    w = a["weight"].to_numpy()
    print("answers:", len(a), "| what:", a.what.value_counts().to_dict(), "| sharp:", a.sharp.value_counts().to_dict())
    print("\nwhole-run shares (weighted):")
    for k in ["hard", "soft", "dead", "clam", "other", "unsure"]:
        print(f"  {k:7} {wshare((a.what == k).to_numpy(), w):.1%}")
    print(f"  too blurred to name {wshare((a.sharp == 'blurred').to_numpy(), w):.1%}")
    print("\nby blur stratum (unweighted):")
    print(pd.crosstab(a.stratum, a.sharp).to_string())

    # blur: lap_norm_224 against "too blurred to name"
    blurred = (a.sharp == "blurred").to_numpy()
    print("\nblur AUC (low lap_norm_224 = blurred):",
          round(auc(-a.lap_norm_224[blurred], -a.lap_norm_224[~blurred]), 3))
    keep = (a.sharp == "sharp").to_numpy()
    line = highest_line(a.lap_norm_224, keep, w, below=True)
    print(f"blur flag line (<= {MAX_FLAGGED:.0%} of sharp crops flagged): {line}")
    if line is not None:
        f = (a.lap_norm_224 < line).to_numpy()
        print(f"  catches {wshare(f[blurred], w[blurred]):.0%} of too-blurred, flags {wshare(f, w):.1%} of all crops")

    # DinoVdeau: margin against non-coral (dead, clam, other), on crops not too blurred
    ok = a.sharp != "blurred"
    coral = (ok & a.what.isin(["hard", "soft"])).to_numpy()
    non = (ok & a.what.isin(["dead", "clam", "other"])).to_numpy()
    print("\nDinoVdeau margin AUC (non-coral vs coral, not blurred):",
          round(auc(a.dinovdeau_margin[non], a.dinovdeau_margin[coral]), 3))
    line = highest_line(a.dinovdeau_margin, coral, w, below=False)
    print(f"non-coral line (<= {MAX_FLAGGED:.0%} of corals above it): {line}")
    if line is not None:
        f = (a.dinovdeau_margin > line).to_numpy()
        print(f"  catches {wshare(f[non], w[non]):.0%} of non-corals (dead {wshare(f[non & (a.what == 'dead').to_numpy()], w[non & (a.what == 'dead').to_numpy()]):.0%})")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
