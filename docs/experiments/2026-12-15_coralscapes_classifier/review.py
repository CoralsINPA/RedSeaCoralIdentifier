# Colab cell: the lead's blind pair choices (R2). Shows one pair at a time: the crop (masked, and with
# its surroundings) and two candidate genera with reference pictures. Nothing says which model
# proposed which. Every click is saved at once to r2_answers.csv on Drive; run the cell again to go on.
import datetime as dt

import pandas as pd
from google.colab import output
from IPython.display import HTML, clear_output, display

folder = cfg.reports_dir / "coralscapes_classifier_2026-12-15"
data = pd.read_pickle(folder / "r2_items.pkl")
items, refs, nc_text = data["items"], data["refs"], data["not_coral_text"]
answers_path = folder / "r2_answers.csv"


def _done():
    return set(pd.read_csv(answers_path)["id"]) if answers_path.exists() else set()


def _label(name):
    return nc_text if name == "not_coral" else name


def _img(b64, w):
    return f'<img src="data:image/jpeg;base64,{b64}" style="width:{w}px;margin:2px;border-radius:4px">'


def _show():
    clear_output(wait=True)
    done = _done()
    todo = [it for it in items if it["id"] not in done]
    if not todo:
        display(HTML(f"<h3>All {len(items)} done. Thank you!</h3>"))
        return
    it = todo[0]
    opts = ""
    for k, name in enumerate(it["options"], 1):
        pics = "".join(_img(b, 110) for b in refs.get(name, []))
        opts += (f'<div style="border:1px solid #ccc;border-radius:8px;padding:8px;margin:6px 0">'
                 f'<b>Option {k}: {_label(name)}</b><br>{pics}<br>'
                 f'<button style="font-size:16px;padding:6px 16px" onclick="google.colab.kernel.invokeFunction(\'r2.answer\', [{it["id"]}, \'option{k}\'], {{}})">'
                 f'Option {k}: {_label(name)}</button></div>')
    btn = ('<button style="font-size:15px;padding:6px 14px;margin-right:8px" '
           'onclick="google.colab.kernel.invokeFunction(\'r2.answer\', [{i}, \'{v}\'], {{}})">{t}</button>')
    display(HTML(
        f'<div style="font-family:sans-serif"><p>{len(done) + 1} of {len(items)} '
        f'&nbsp;·&nbsp; Which genus is the coral inside the red outline?</p>'
        f'{_img(it["crop"], 300)}{_img(it["context"], 300)}{opts}'
        + btn.format(i=it["id"], v="neither", t="Neither of these")
        + btn.format(i=it["id"], v="cant_tell", t="Can't tell") + "</div>"))


def _answer(item_id, choice):
    row = pd.DataFrame([{"id": int(item_id), "choice": choice, "time": dt.datetime.now().isoformat(timespec="seconds")}])
    row.to_csv(answers_path, mode="a", header=not answers_path.exists(), index=False)
    _show()


output.register_callback("r2.answer", _answer)
_show()
