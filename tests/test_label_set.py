import json
import zipfile

import numpy as np
import pandas as pd
import pytest

from coralid.label_set import (
    MASSIVE,
    crop_pictures,
    draw_label_set,
    export_label_set,
    page_template,
    probe_labels,
    quotas,
    read_labels,
    zip_without_key,
)
from coralid.masks import encode_mask
from tests.helpers import rect_mask

GENERA = ["Acropora", "Dipsastraea", "Favites", "Porites", "Pavona"]


def _final(counts, set_aside=10):
    rows = []
    for genus, n in counts.items():
        rows += [genus] * n
    rows += ["not_coral"] * set_aside
    return pd.DataFrame(
        {
            "image_name": [f"IMG_{i // 5}.JPG" for i in range(len(rows))],
            "coral_id": range(len(rows)),
            "answer": rows,
            "answer_kind": ["not_coral" if r == "not_coral" else "genus" for r in rows],
            "confidence": 0.5,
            "uncertain": False,
            "low_reliability": [r == "Pavona" for r in rows],
        }
    )


def test_quotas_favour_the_massive_lookalikes_and_shrink_to_n():
    q = quotas(GENERA, n=200)
    assert q["Dipsastraea"] == 20 and q["Porites"] == 6 and set(MASSIVE) >= {"Dipsastraea"}
    small = quotas(GENERA, n=20)
    assert sum(small.values()) <= 20 and min(small.values()) >= 1


def test_quotas_grow_with_the_set():
    q = quotas(GENERA, n=500)
    assert q["Dipsastraea"] == 50 and q["Porites"] == 15


def test_extending_a_set_keeps_its_crops_and_numbers_and_tops_up_each_stratum():
    counts = {"Dipsastraea": 300, "Favites": 25, "Porites": 200, "Acropora": 100, "Pavona": 100}
    final = _final(counts)
    exclude = {f"{final.loc[i, 'image_name']}#{i}" for i in range(5)}
    first = draw_label_set(final, n=60, seed=1, exclude_keys=exclude)
    more = draw_label_set(final, n=500, seed=1, exclude_keys=exclude, previous=first)
    assert len(more) == 500 and more["key"].is_unique and not set(more["key"]) & exclude
    assert more["item"].tolist() == [f"c{i:03d}" for i in range(1, 501)]
    assert more["key"].tolist()[:60] == first["key"].tolist()
    assert more["answer"].tolist()[:60] == first["answer"].tolist()
    by = more.groupby("stratum").size()
    assert by["Dipsastraea"] == 50 and by["Favites"] == 25  # all that there are
    assert by["Porites"] == 15 and by["Pavona"] == 15
    p = more.groupby("stratum")["inclusion_probability"].agg(["min", "max"])
    assert (p["min"] == p["max"]).all()  # one probability per stratum, old and new crops alike
    assert p.loc["Dipsastraea", "min"] == pytest.approx(50 / 295)
    again = draw_label_set(final, n=500, seed=1, exclude_keys=exclude, previous=first)
    assert again["key"].tolist() == more["key"].tolist()


def test_extending_refuses_a_set_it_cannot_keep():
    final = _final({"Dipsastraea": 50, "Porites": 40})
    first = draw_label_set(final, n=20, seed=1)
    with pytest.raises(ValueError, match="already has 20"):
        draw_label_set(final, n=20, seed=1, previous=first)
    with pytest.raises(ValueError, match="no genus answer"):
        gone = {first["key"].iloc[0]}
        draw_label_set(final, n=40, seed=1, exclude_keys=gone, previous=first)


def test_draw_is_stratified_excludes_test_crops_and_records_probabilities():
    final = _final({"Dipsastraea": 50, "Favites": 8, "Porites": 40, "Acropora": 30})
    exclude = {f"{final.loc[i, 'image_name']}#{i}" for i in range(5)}  # five Dipsastraea crops
    items = draw_label_set(final, n=60, seed=1, exclude_keys=exclude)
    assert len(items) == 60 and items["key"].is_unique
    assert not set(items["key"]) & exclude
    assert (items["answer"] != "not_coral").all()
    by = items.groupby("stratum").size()
    assert by["Dipsastraea"] == 20 and by["Favites"] == 8  # all of a small genus
    assert by["Porites"] == 6 and by["fill"] == 60 - 20 - 8 - 6 - 6
    dips = items[items["stratum"] == "Dipsastraea"]["inclusion_probability"].iloc[0]
    assert dips == pytest.approx(20 / 45)
    assert items["item"].tolist() == [f"c{i:03d}" for i in range(1, 61)]
    again = draw_label_set(final, n=60, seed=1, exclude_keys=exclude)
    assert again["key"].tolist() == items["key"].tolist()  # reproducible


def test_crop_pictures_are_two_jpegs():
    img = np.random.default_rng(0).integers(0, 255, (300, 400, 3), dtype=np.uint8)
    rle = encode_mask(rect_mask((300, 400), 100, 160, 120, 220))
    wide, close = crop_pictures(img, [120, 100, 100, 60], rle)
    assert wide[:2] == b"\xff\xd8" and close[:2] == b"\xff\xd8"


def test_export_is_blind_complete_and_never_overwrites(tmp_path):
    final = _final({"Dipsastraea": 6, "Porites": 6})
    items = draw_label_set(final, n=8, seed=2)
    pics = {i: (b"\xff\xd8w", b"\xff\xd8c") for i in items["item"]}
    folder = export_label_set(items, pics, tmp_path / "set", GENERA, title="Test set")
    names = sorted(p.name for p in folder.iterdir())
    assert names == ["img", "index.html", "items.js", "items.json", "key.csv"]
    assert len(list((folder / "img").iterdir())) == 16
    payload = json.loads((folder / "items.json").read_text())
    assert payload["genera"] == sorted(GENERA) and len(payload["items"]) == 8
    text = (folder / "items.js").read_text() + (folder / "items.json").read_text()
    for genus in ("Dipsastraea", "Porites"):  # genus names appear only as choices, never per item
        assert all(genus not in json.dumps(it) for it in payload["items"])
    assert "answer" not in text and "confidence" not in text
    key = pd.read_csv(folder / "key.csv")
    assert {"answer", "inclusion_probability"} <= set(key.columns)
    with pytest.raises(FileExistsError):
        export_label_set(items, pics, folder, GENERA)
    archive = zip_without_key(folder, tmp_path / "for_labellers.zip")
    with zipfile.ZipFile(archive) as z:
        listed = z.namelist()
    assert not any(n.endswith("key.csv") for n in listed) and any(
        n.endswith("index.html") for n in listed
    )
    with pytest.raises(ValueError, match="no pictures"):
        export_label_set(items, {}, tmp_path / "other", GENERA)


def test_page_reads_items_js_and_exports_the_columns_read_labels_needs():
    page = page_template()
    assert '<script src="items.js"></script>' in page
    for col in ("item", "key", "label", "note", "labeller"):
        assert f'"{col}"' in page
    assert "localStorage" in page and "try" in page


def test_read_labels_and_probe_labels(tmp_path):
    csv = tmp_path / "labels.csv"
    pd.DataFrame(
        {
            "item": ["c001", "c002", "c003", "c004", "c005"],
            "key": ["A.JPG#1", "A.JPG#2", "B.JPG#7", "B.JPG#8", "A.JPG#1"],
            "label": ["dipsastraea", "cant_tell", "Porites", "not_hard_coral", "Favites"],
            "note": ["", "", "", "dead", ""],
            "labeller": ["Assaf"] * 5,
        }
    ).to_csv(csv, index=False)
    lab = read_labels(csv, GENERA)
    assert lab["genus"].tolist()[:4] == ["Dipsastraea", None, "Porites", None]
    assert lab.loc[1, "coral_id"] == 2 and lab.loc[2, "image_name"] == "B.JPG"
    probe = probe_labels(lab)
    assert probe.to_dict("records") == [
        {"image_name": "A.JPG", "coral_id": 1, "genus": "Dipsastraea"},
        {"image_name": "B.JPG", "coral_id": 7, "genus": "Porites"},
    ]
    with pytest.raises(ValueError, match="label"):
        read_labels(pd.DataFrame({"key": ["A#1"]}), GENERA)


def test_export_labels_job_on_a_synthetic_run(tmp_path):
    from coralid.baseline import run_baseline
    from coralid.gatekeeper import USABLE_TABLE
    from coralid.jobs import export_labels, final_answers
    from tests.fake_encoder import FakeEncoder
    from tests.run_data import make_run

    cfg = make_run(tmp_path)
    base = run_baseline(cfg, encoder=FakeEncoder(dim=8))
    with pytest.raises(FileNotFoundError, match="final"):
        export_labels(cfg)
    path = cfg.reports_dir / USABLE_TABLE
    path.parent.mkdir(parents=True)
    pd.DataFrame(
        {"uid": base.uids, "p_not_usable": 0.1, "p_non_usable": 0.05, "p_blurred": 0.05}
    ).to_parquet(path)
    final_answers(cfg)
    folder, archive = export_labels(cfg, n=4, date="2026-12-20")
    assert folder.name == "label_set_2026-12-20" and archive.exists()
    assert len(json.loads((folder / "items.json").read_text())["items"]) == 4
    assert len(list((folder / "img").iterdir())) == 8
    before = (folder / "key.csv").read_bytes()
    bigger, _ = export_labels(cfg, n=6, date="2026-12-23", extend=folder.name)
    old = pd.read_csv(folder / "key.csv")
    new = pd.read_csv(bigger / "key.csv")
    assert len(new) == 6 and new["key"].tolist()[:4] == old["key"].tolist()
    assert (bigger / "img/c001_w.jpg").read_bytes() == (folder / "img/c001_w.jpg").read_bytes()
    assert json.loads((bigger / "source.json").read_text())["extends"] == "label_set_2026-12-20"
    assert (folder / "key.csv").read_bytes() == before  # the earlier set is only read
