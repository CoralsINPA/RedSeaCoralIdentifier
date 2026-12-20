# Colab cell, after the lead's soft check. The soft-coral rule is kept on Eilat only if at least 75%
# of her decided answers (not "can't tell") are not "hard coral" (fixed 2026-12-16, before she labelled).
import pandas as pd

folder = cfg.reports_dir / "coralscapes_classifier_2026-12-15"
a = pd.read_csv(folder / "soft_check_answers.csv").drop_duplicates("id", keep="last")
print(a["choice"].value_counts().to_string())
dec = a[a["choice"] != "cant_tell"]
share = float((dec["choice"] != "hard").mean()) if len(dec) else float("nan")
print(f"decided {len(dec)} of {len(a)}; not hard coral {share:.0%} (bar 75%) -> {'PASS' if share >= 0.75 else 'FAIL'}")
