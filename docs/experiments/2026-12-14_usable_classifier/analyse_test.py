"""Rule 3 of README.md, fixed before the test was labelled.

Usage: python analyse_test.py items.parquet answers_lead.csv [answers_model.csv]
items.parquet comes from build_test.py; answers have columns uid, what, sharp and, on the test page, fit (yes / partly / no). The lead's blind
answers are the labels; the model's are a second opinion (agreement only). The sample is uniform,
so every crop has the same weight. Bootstrap: 2,000 resamples of crops, seed 20261214.
"""

import sys

import numpy as np
import pandas as pd

SEED, N_BOOT, BAR = 20261214, 2000, 0.05


def precision(usable, answers):
    return float(usable[answers].mean()) if answers.any() else float("nan")


def main(items_path, lead_path, model_path=None):
    lead = pd.read_csv(lead_path)
    a = pd.read_parquet(items_path).merge(lead[["uid", "what", "sharp"] + (["fit"] if "fit" in lead else [])], on="uid")
    usable = ((a["what"] == "hard") & (a["sharp"] != "blurred")).to_numpy()
    pipe, clf = a["pipeline_answers"].to_numpy(bool), a["clf_answers"].to_numpy(bool)
    print(f"labelled {len(a)}; usable living hard coral {usable.mean():.1%} of the sample")
    rng = np.random.default_rng(SEED)
    boot = []
    for _ in range(N_BOOT):
        i = rng.integers(0, len(a), len(a))
        boot.append(precision(usable[i], clf[i]) - precision(usable[i], pipe[i]))
    lo, hi = np.nanpercentile(boot, [5, 95])
    for name, ans in (("adopted pipeline", pipe), ("classifier", clf)):
        print(f"{name:17}: answers {ans.mean():.1%}; usable among its answers {precision(usable, ans):.1%};"
              f" sets aside {(~ans & usable).sum() / usable.sum():.1%} of usable crops")
    gain = precision(usable, clf) - precision(usable, pipe)
    print(f"difference {gain:+.1%} (90% {lo:+.1%} to {hi:+.1%}) -> rule 3: "
          f"{'ADOPT' if gain >= BAR and lo > 0 else 'do not adopt'}")
    print("classifier's reasons for set-aside crops vs the lead's answer:")
    print(pd.crosstab(a.loc[~clf, "reason"], a.loc[~clf, "what"] + "/" + a.loc[~clf, "sharp"]))
    if "fit" in a:  # reported only; not part of rule 3
        print("mask covers one object:", a["fit"].value_counts(normalize=True).round(3).to_dict())
        for name, ans in (("adopted pipeline", pipe), ("classifier", clf)):
            print(f"  {name}: usable among answers by fit",
                  {f: round(precision(usable[(a['fit'] == f).to_numpy()], ans[(a['fit'] == f).to_numpy()]), 3)
                   for f in ("yes", "partly", "no")})
    if model_path:
        m = a.merge(pd.read_csv(model_path)[["uid", "what", "sharp"]], on="uid", suffixes=("", "_m"))
        mu = ((m["what_m"] == "hard") & (m["sharp_m"] != "blurred")).to_numpy()
        lu = ((m["what"] == "hard") & (m["sharp"] != "blurred")).to_numpy()
        print(f"agreement on usable vs not with the subagents: {(mu == lu).mean():.0%} of {len(m)}")


if __name__ == "__main__":
    main(*sys.argv[1:])
