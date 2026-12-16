# Colab cell: the lead's short check of the soft-coral rule (replaces the genus pair choices, which a
# non-expert cannot judge). For the crops of the R2 sample whose answer the soft-coral rule changes to
# not_coral, one question: what is inside the red outline? Nothing from any model is shown. Each
# click is saved at once to soft_check_answers.csv on Drive; run the cell again to continue.
import datetime as dt

import pandas as pd
from google.colab import output
from IPython.display import HTML, clear_output, display

folder = cfg.reports_dir / "coralscapes_classifier_2026-12-15"
data = pd.read_pickle(folder / "r2_items.pkl")
key = pd.read_csv(folder / "r2_key.csv")
ids = set(key.loc[(key["kind"] == "crop") & (key["hint_or_truth"] == "not_coral"), "id"])
items = [it for it in data["items"] if it["id"] in ids]
path = folder / "soft_check_answers.csv"
CHOICES = [("hard", "Hard coral"), ("soft", "Soft coral"), ("other", "Something else (rock, sponge, algae...)"),
           ("cant_tell", "Can't tell")]


def _done():
    return set(pd.read_csv(path)["id"]) if path.exists() else set()


def _img(b64):
    return f'<img src="data:image/jpeg;base64,{b64}" style="width:300px;margin:2px;border-radius:4px">'


def _show():
    clear_output(wait=True)
    done = _done()
    todo = [it for it in items if it["id"] not in done]
    if not todo:
        display(HTML(f"<h3>All {len(items)} done. Thank you!</h3>"))
        return
    it = todo[0]
    btns = "".join(
        f'<button style="font-size:16px;padding:8px 14px;margin:4px" '
        f'onclick="google.colab.kernel.invokeFunction(\'soft.answer\', [{it["id"]}, \'{v}\'], {{}})">{t}</button>'
        for v, t in CHOICES)
    display(HTML(f'<div style="font-family:sans-serif"><p>{len(done) + 1} of {len(items)} &nbsp;·&nbsp; '
                 f'What is inside the red outline?</p>{_img(it["crop"])}{_img(it["context"])}<br>{btns}</div>'))


def _answer(item_id, choice):
    pd.DataFrame([{"id": int(item_id), "choice": choice, "time": dt.datetime.now().isoformat(timespec="seconds")}]).to_csv(
        path, mode="a", header=not path.exists(), index=False)
    _show()


output.register_callback("soft.answer", _answer)
_show()
