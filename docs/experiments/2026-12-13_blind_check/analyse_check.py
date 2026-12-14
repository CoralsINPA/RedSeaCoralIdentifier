"""The blind check's analysis, as fixed in README.md before any crop was labelled.

Usage: python analyse_check.py items.parquet answers_lead.csv answers_model.csv
       [blur_scores.parquet BLUR_LINE]
items.parquet comes from build_check.py; answers_*.csv have columns uid, what (hard / soft / dead /
clam / other / unsure), sharp (sharp / soft / blurred). The lead's answers are the labels; the
model's (Claude subagents) are a second opinion for agreement only. blur_scores.parquet and its
line come from ../2026-12-13_blur_classifier/train_blur.py, if a score was chosen there.
Rates over the whole run use each crop's stratum `weight`; intervals are bootstrap 90% within
strata (2,000 draws, seed 20261213).
"""

import sys

import numpy as np
import pandas as pd

SEED, N_BOOT = 20261213, 2000
CORAL, NON = {"hard", "soft"}, {"dead", "clam", "other"}


def wshare(mask, w):
    return float((w * mask).sum() / w.sum()) if w.sum() else float("nan")


def wauc(y, s, w):
    p, n = y == 1, y == 0
    gt = (s[p][:, None] > s[n][None, :]) + 0.5 * (s[p][:, None] == s[n][None, :])
    return float((w[p][:, None] * w[n][None, :] * gt).sum() / (w[p].sum() * w[n].sum()))


def kappa(a, b):
    """Cohen's kappa of two label lists (unweighted)."""
    a, b = np.asarray(a, object), np.asarray(b, object)
    cats = sorted(set(a) | set(b))
    po = float((a == b).mean())
    pe = sum(float((a == c).mean()) * float((b == c).mean()) for c in cats)
    return (po - pe) / (1 - pe) if pe < 1 else float("nan")


def boot(frame, stat):
    rng = np.random.default_rng(SEED)
    groups = [g.index.to_numpy() for _, g in frame.groupby("stratum")]
    vals = [stat(frame.loc[np.concatenate([rng.choice(g, len(g)) for g in groups])]) for _ in range(N_BOOT)]
    return np.nanpercentile(vals, [5, 95])


def main(items_path, lead_path, model_path, blur_path=None, blur_line=None):
    it = pd.read_parquet(items_path)
    lead = pd.read_csv(lead_path)
    for q in ("what", "sharp"):  # the side-by-side pass: a changed answer, else the blind one
        lead[q + "_final"] = lead.get(q + "2", pd.Series(dtype=object)).fillna(lead[q]) if q + "2" in lead else lead[q]
    lead = lead[["uid", "what", "sharp", "what_final", "sharp_final"]]
    model = pd.read_csv(model_path)[["uid", "what", "sharp"]]
    a = it.merge(lead, on="uid").merge(model, on="uid", how="left", suffixes=("", "_model"))
    a["usable"] = (a["what"] == "hard") & (a["sharp"] != "blurred")
    print(f"labelled {len(a)} of {len(it)}:", a["stratum"].value_counts().to_dict())

    # 1. precision of the output (answered stratum)
    ans = a[a["stratum"] == "answered"].reset_index(drop=True)
    w = ans["weight"].to_numpy(float)

    def prec(f):
        return wshare(f["usable"].to_numpy(), f["weight"].to_numpy(float))

    lo, hi = boot(ans, prec)
    print(f"\n1. Output precision (usable hard coral among answered crops): {prec(ans):.1%} ({lo:.1%}-{hi:.1%})")
    print("   what is it:", {k: f"{wshare((ans['what'] == k).to_numpy(), w):.1%}" for k in ["hard", "soft", "dead", "clam", "other", "unsure"]})
    print("   too blurred:", f"{wshare((ans['sharp'] == 'blurred').to_numpy(), w):.1%}")
    fin = ans.assign(usable=(ans["what_final"] == "hard") & (ans["sharp_final"] != "blurred"))
    lo, hi = boot(fin, prec)
    changed = int(((a["what_final"] != a["what"]) | (a["sharp_final"] != a["sharp"])).sum())
    print(f"   after the side-by-side pass ({changed} crops changed): {prec(fin):.1%} ({lo:.1%}-{hi:.1%})")
    keep055 = ans[~(ans["lap_norm_224"] < 0.055)]
    print(f"   if blur routing 0.055 also applied: precision {prec(keep055):.1%}, answering "
          f"{wshare((~(ans['lap_norm_224'] < 0.055)).to_numpy(), w):.1%} of these crops")
    if blur_path:
        bs = pd.read_parquet(blur_path).set_index("uid")
        a["blur_score"] = a["uid"].map(bs["blur_score"])
        ans["blur_score"] = ans["uid"].map(bs["blur_score"])
        kept = ans[~(ans["blur_score"] > float(blur_line))]
        print(f"   if the blur classifier's flag also applied: precision {prec(kept):.1%}, answering "
              f"{wshare((~(ans['blur_score'] > float(blur_line))).to_numpy(), w):.1%} of these crops")

    # 2. what the non-coral call removes
    nc = a[a["stratum"] == "not_coral"].reset_index(drop=True)
    wn = nc["weight"].to_numpy(float)
    print("\n2. not_coral stratum:", {k: f"{wshare((nc['what'] == k).to_numpy(), wn):.0%}" for k in ["hard", "soft", "dead", "clam", "other", "unsure"]})
    lo, hi = boot(nc, lambda f: wshare(f["what"].isin(NON).to_numpy(), f["weight"].to_numpy(float)))
    print(f"   non-coral (dead, clam, other): {wshare(nc['what'].isin(NON).to_numpy(), wn):.0%} ({lo:.0%}-{hi:.0%})")
    wa = a["weight"].to_numpy(float)
    lost = ((a["stratum"] == "not_coral") & (a["what"] == "hard")).to_numpy()
    print(f"   living hard coral answered not_coral: {wshare(lost, wa):.1%} of the run "
          f"({wshare((lost & (a['sharp'] != 'blurred').to_numpy()), wa):.1%} usable)")

    # 3. agreement, lead vs model
    m = a.dropna(subset=["what_model"])
    grp = {**{k: "coral" for k in CORAL}, **{k: "non-coral" for k in NON}, "unsure": "unsure"}
    print(f"\n3. Agreement with the subagents on {len(m)} crops:")
    for q, coarse in (("what", lambda s: s.map(grp)), ("sharp", lambda s: s.eq("blurred"))):
        print(f"   {q}: raw {(m[q] == m[q + '_model']).mean():.0%}, kappa {kappa(m[q], m[q + '_model']):.2f}"
              f" | coarse raw {(coarse(m[q]) == coarse(m[q + '_model'])).mean():.0%}, kappa "
              f"{kappa(coarse(m[q]), coarse(m[q + '_model'])):.2f}")

    # 4. the blur classifier's honest test
    if blur_path:
        y = ((a["sharp"] == "blurred") | (a["what"] == "unsure")).astype(int).to_numpy()
        lap = -np.log(a["lap_norm_224"].to_numpy(float))
        s = a["blur_score"].to_numpy(float)
        print(f"\n4. Blur test (positives {y.sum()} of {len(y)}): weighted AUC classifier "
              f"{wauc(y, s, wa):.3f} | lap_norm_224 {wauc(y, lap, wa):.3f}")
        f = s > float(blur_line)
        print(f"   at the fixed line: flags {wshare(f, wa):.1%} of the run, catches "
              f"{wshare(f[y == 1], wa[y == 1]):.0%} of positives, flags {wshare(f[y == 0], wa[y == 0]):.0%} of the rest")


if __name__ == "__main__":
    main(*sys.argv[1:])
