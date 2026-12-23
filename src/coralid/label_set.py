"""The expert labelling round: draw a blind set of crops, export it with the labelling page, and
read the answers back as probe labels (proposed for 2027; `docs/future_work.md`).

Every attempt to improve genus names without new labels failed (`docs/project_record.md`); the
next route is a few hundred blind expert labels from our own reef, used by the linear probe on the
stored BioCLIP features (`coralid.probe`). This module prepares that round:

- `draw_label_set`: a stratified random draw of genus answers from a final table
  (`coralid.final`), heavier on the massive look-alike genera, never touching Assaf's test
  crops (they stay the untouched test set). Each crop's inclusion probability is recorded, so
  later estimates can be weighted. A set can extend an earlier one (`previous`): the earlier
  crops keep their item numbers and come first, so labels already made stay valid.
- `export_label_set`: for each crop two JPEGs (the colony with its surroundings and its outline;
  a close view of its box), `items.json` and `items.js` with keys and file names only (no model
  answer: the labelling is blind), the labelling page `index.html` (it reads `items.js`, so it
  works opened straight from a folder or a zip), and a private `key.csv` with the
  pipeline's answers and the weights (not to be shared with the labellers).
- `read_labels`: the CSV the page exports, normalised: one row per crop with `genus` (a genus of
  the label set, else None), `label` (the raw choice) and `labeller`; `probe_labels` keeps the
  rows that name a genus, in the table `python -m coralid train-probe --labels` reads.
"""

from __future__ import annotations

import json
import shutil
from collections.abc import Iterable, Mapping, Sequence
from importlib import resources
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pandas as pd

from coralid.crops import bbox_crop
from coralid.masks import decode_segmentation

MASSIVE = ("Dipsastraea", "Favites", "Goniastrea", "Leptastrea", "Cyphastrea", "Platygyra")
MASSIVE_QUOTA = 20  # per massive look-alike genus
OTHER_QUOTA = 6  # per other genus
N_DEFAULT = 200
SEED = 20261220
NOT_HARD_CORAL, CANT_TELL, OTHER_GENUS = "not_hard_coral", "cant_tell", "other_genus"
EXTRA_LABELS = (OTHER_GENUS, NOT_HARD_CORAL, CANT_TELL)
PAGE = "label_page.html"
IMAGE_SIDE = 720  # longest side of each exported picture


def quotas(
    genera: Sequence[str],
    n: int = N_DEFAULT,
    massive: Sequence[str] = MASSIVE,
    massive_quota: int = MASSIVE_QUOTA,
    other_quota: int = OTHER_QUOTA,
) -> dict[str, int]:
    """Crops to draw per answered genus: `massive_quota` for the massive look-alikes,
    `other_quota` for the rest. The quotas are those of a set of `N_DEFAULT`; a larger set scales
    them up in proportion (500 crops: 50 and 15), and they are scaled down if the total exceeds
    `n`."""
    grow = max(1.0, n / N_DEFAULT)
    q = {g: round((massive_quota if g in massive else other_quota) * grow) for g in genera}
    total = sum(q.values())
    if total > n:
        q = {g: max(1, int(v * n / total)) for g, v in q.items()}
    return q


def draw_label_set(
    final: pd.DataFrame,
    n: int = N_DEFAULT,
    seed: int = SEED,
    exclude_keys: Iterable[str] = (),
    quota: Mapping[str, int] | None = None,
    previous: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """A stratified random draw of genus answers from a final table (`coralid.final`).

    Strata are the answered genera (`quota`, default `quotas(...)`); a genus with fewer crops
    than its quota gives all of them, and what is left of `n` is drawn at random from the
    remaining genus answers ("fill" stratum). `exclude_keys` (`image_name#coral_id`, e.g.
    Assaf's test crops) are never drawn. Returns one row per crop, shuffled, with `key`,
    `stratum` and `inclusion_probability`.

    `previous` (the `key.csv` of an earlier set: `item`, `key`, `stratum`) is extended to `n`:
    its crops come first, in their order and under their item numbers, and only what is missing
    from each stratum is drawn, at random from the crops not drawn before. Both draws are random
    within a stratum, so the inclusion probabilities are those of the whole set.
    """
    rows = final[final["answer_kind"] == "genus"].copy()
    rows["key"] = rows["image_name"].astype(str) + "#" + rows["coral_id"].astype(int).astype(str)
    rows = rows[~rows["key"].isin(set(exclude_keys))]
    q = dict(quota) if quota is not None else quotas(sorted(rows["answer"].unique()), n)
    if previous is None:
        rng, old = np.random.default_rng(seed), pd.DataFrame(columns=["item", "key", "stratum"])
    else:
        rng, old = np.random.default_rng([seed, len(previous)]), _check_previous(previous, rows, n)
    before = old["stratum"].value_counts()
    fresh = rows[~rows["key"].isin(set(old["key"]))]
    picked, probability = [], {}
    for genus, k in sorted(q.items()):
        pool, had = fresh[fresh["answer"] == genus], int(before.get(genus, 0))
        take = pool.iloc[rng.permutation(len(pool))[: min(max(k - had, 0), len(pool))]]
        picked.append(take.assign(stratum=genus))
        probability[genus] = (had + len(take)) / max(int((rows["answer"] == genus).sum()), 1)
    drawn = pd.concat(picked) if picked else rows.iloc[:0].assign(stratum=None)
    rest = fresh[~fresh["key"].isin(set(drawn["key"]))]
    extra = max(0, n - len(old) - len(drawn))
    if extra and len(rest):
        take = rest.iloc[rng.permutation(len(rest))[: min(extra, len(rest))]]
        drawn = pd.concat([drawn, take.assign(stratum="fill")])
    had = int(before.get("fill", 0))
    filled = had + int((drawn["stratum"] == "fill").sum())
    probability["fill"] = filled / max(had + len(rest), 1)
    drawn = drawn.iloc[rng.permutation(len(drawn))]
    if len(old):
        kept = rows.set_index("key", drop=False).loc[old["key"]]
        drawn = pd.concat([kept.assign(stratum=old["stratum"].to_numpy()), drawn])
    drawn = drawn.reset_index(drop=True)
    drawn["inclusion_probability"] = drawn["stratum"].map(probability).astype(float)
    drawn.insert(0, "item", [f"c{i + 1:03d}" for i in range(len(drawn))])
    return drawn


def _check_previous(previous: pd.DataFrame, rows: pd.DataFrame, n: int) -> pd.DataFrame:
    """The earlier set in item order, or an error if this table cannot extend it."""
    old = previous.sort_values("item").reset_index(drop=True)
    if old["item"].tolist() != [f"c{i + 1:03d}" for i in range(len(old))]:
        raise ValueError("the earlier set's items are not numbered c001, c002, ...")
    if len(old) >= n:
        raise ValueError(f"the earlier set already has {len(old)} crops; ask for more than that")
    lost = sorted(set(old["key"]) - set(rows["key"]))
    if lost:
        raise ValueError(
            f"{len(lost)} crop(s) of the earlier set have no genus answer here, e.g. {lost[:3]}"
        )
    return old


def _jpeg(image: np.ndarray, side: int = IMAGE_SIDE) -> bytes:
    h, w = image.shape[:2]
    f = min(1.0, side / max(h, w))
    if f < 1.0:
        image = cv2.resize(
            image, (max(1, int(w * f)), max(1, int(h * f))), interpolation=cv2.INTER_AREA
        )
    ok, buf = cv2.imencode(
        ".jpg", cv2.cvtColor(image, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 86]
    )
    if not ok:
        raise ValueError("JPEG encoding failed")
    return buf.tobytes()


def crop_pictures(
    image: np.ndarray, bbox: Sequence[float], segmentation: Any, context: float = 0.6
) -> tuple[bytes, bytes]:
    """Two JPEGs for one crop: the colony with `context` x its box of surroundings on each side
    and its mask outlined, and a close view of its box (no outline, nothing hidden)."""
    mask = decode_segmentation(segmentation, image.shape[0], image.shape[1]).astype(np.uint8)
    outlined = image.copy()
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(outlined, contours, -1, (255, 210, 0), max(2, image.shape[1] // 400))
    wide = bbox_crop(outlined, bbox, context)
    close = bbox_crop(image, bbox, 0.05)
    return _jpeg(wide), _jpeg(close)


def page_template() -> str:
    """The labelling page (one self-contained HTML file; it reads `items.json` beside it)."""
    return resources.files("coralid.assets").joinpath(PAGE).read_text(encoding="utf-8")


def export_label_set(
    items: pd.DataFrame,
    pictures: Mapping[str, tuple[bytes, bytes]],
    folder: str | Path,
    genera: Sequence[str],
    title: str = "Coral genus labelling",
) -> Path:
    """Write the labelling set into `folder` (new or empty): `index.html`, `items.json`,
    `img/<item>_w.jpg` and `img/<item>_c.jpg`, and the private `key.csv`.

    `pictures`: item -> (wide JPEG, close JPEG) from `crop_pictures`. `items.json` holds only the
    item ids, the coral keys and the label choices: no model answer reaches the page.
    """
    folder = Path(folder)
    if folder.exists() and any(folder.iterdir()):
        raise FileExistsError(f"{folder} is not empty; a labelling set is never overwritten")
    (folder / "img").mkdir(parents=True, exist_ok=True)
    missing = [i for i in items["item"] if i not in pictures]
    if missing:
        raise ValueError(f"no pictures for {len(missing)} item(s), e.g. {missing[:3]}")
    for item in items["item"]:
        wide, close = pictures[item]
        (folder / "img" / f"{item}_w.jpg").write_bytes(wide)
        (folder / "img" / f"{item}_c.jpg").write_bytes(close)
    payload = {
        "title": title,
        "genera": sorted(genera),
        "extra": {
            OTHER_GENUS: "Another hard-coral genus (name it in the note)",
            NOT_HARD_CORAL: "Not living hard coral (dead, soft coral, other)",
            CANT_TELL: "Can't tell from these pictures",
        },
        "items": [{"item": r["item"], "key": r["key"]} for _, r in items.iterrows()],
    }
    (folder / "items.json").write_text(json.dumps(payload, indent=1), encoding="utf-8")
    script = "window.LABEL_SET = " + json.dumps(payload) + ";\n"  # works from a plain folder
    (folder / "items.js").write_text(script, encoding="utf-8")
    (folder / "index.html").write_text(page_template(), encoding="utf-8")
    key_cols = [
        c
        for c in (
            "item",
            "key",
            "answer",
            "confidence",
            "uncertain",
            "low_reliability",
            "stratum",
            "inclusion_probability",
        )
        if c in items.columns
    ]
    items[key_cols].to_csv(folder / "key.csv", index=False)
    return folder


def zip_without_key(folder: str | Path, out: str | Path) -> Path:
    """A zip of the labelling set for the labellers: everything except the private `key.csv`."""
    folder, out = Path(folder), Path(out)
    tmp = out.with_suffix("")
    if tmp.exists():
        raise FileExistsError(tmp)
    shutil.copytree(folder, tmp, ignore=shutil.ignore_patterns("key.csv"))
    try:
        return Path(shutil.make_archive(str(tmp), "zip", tmp.parent, tmp.name))
    finally:
        shutil.rmtree(tmp)


def read_labels(path_or_frame: str | Path | pd.DataFrame, genera: Sequence[str]) -> pd.DataFrame:
    """The page's exported CSV, normalised: `key, image_name, coral_id, label, genus, note,
    labeller`. `genus` is the canonical genus when the label names one of `genera` (any case),
    else None (not hard coral, can't tell, another genus, or blank)."""
    df = path_or_frame if isinstance(path_or_frame, pd.DataFrame) else pd.read_csv(path_or_frame)
    for col in ("key", "label"):
        if col not in df.columns:
            raise ValueError(f"the labels file has no '{col}' column")
    canon = {g.lower(): g for g in genera}
    out = pd.DataFrame({"key": df["key"].astype(str)})
    out["image_name"] = out["key"].str.rsplit("#", n=1).str[0]
    out["coral_id"] = out["key"].str.rsplit("#", n=1).str[1].astype(int)
    out["label"] = df["label"].fillna("").astype(str).str.strip()
    out["genus"] = out["label"].str.lower().map(canon)
    out["genus"] = out["genus"].astype(object).where(out["genus"].notna(), None)
    out["note"] = df["note"].fillna("").astype(str) if "note" in df.columns else ""
    out["labeller"] = df["labeller"].fillna("").astype(str) if "labeller" in df.columns else ""
    return out


def probe_labels(labels: pd.DataFrame) -> pd.DataFrame:
    """The rows of `read_labels` that name a genus, as `image_name, coral_id, genus` for
    `python -m coralid train-probe --labels`. A crop labelled twice keeps its first label."""
    rows = labels[labels["genus"].notna()].drop_duplicates("key")
    return rows[["image_name", "coral_id", "genus"]].reset_index(drop=True)
