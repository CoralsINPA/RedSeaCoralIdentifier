import numpy as np
import pandas as pd
import pytest

from coralid.near_duplicates import (
    dhash,
    embedding_pairs,
    hamming,
    hash_pairs,
    leaks,
    photo_groups,
    similarity_profile,
    summarize,
)
from coralid.probe import ProbeData, cross_validate_probe, regroup

GENERA = ["Acropora", "Porites", "Pocillopora"]


def transect(n_pairs=20, per_photo=3, dim=32, seed=0):
    """Photos in overlapping pairs IMG_<2i> / IMG_<2i+1>: each colony is seen in both photos."""
    rng = np.random.RandomState(seed)
    uids, rows, genus = [], [], []
    for i in range(n_pairs):
        for c in range(per_photo):
            colony = rng.randn(dim)
            label = GENERA[rng.randint(len(GENERA))]
            for photo in (2 * i, 2 * i + 1):
                uids.append(f"IMG_{photo:04d}.JPG#{c}")
                rows.append(colony + 0.02 * rng.randn(dim))
                genus.append(label)
    return uids, np.array(rows, dtype=np.float32), np.array(genus, dtype=object)


def test_embedding_pairs_find_the_same_colony_in_two_photos_and_nothing_else():
    uids, X, _ = transect(n_pairs=5)
    pairs = embedding_pairs(uids, X, threshold=0.95, block=7)  # blocks smaller than the data
    assert len(pairs) == 15  # one pair per colony
    assert (pairs["score"] >= 0.95).all()
    assert all(a != b for a, b in zip(pairs["image_a"], pairs["image_b"], strict=True))
    assert set(pairs["uid_a"].str.rpartition("#")[2]) == set(pairs["uid_b"].str.rpartition("#")[2])
    assert list(pairs["score"]) == sorted(pairs["score"], reverse=True)


def test_pairs_inside_one_photo_are_left_out_unless_asked_for():
    v = np.array([1.0, 0.0, 0.0])
    uids = ["A.JPG#0", "A.JPG#1", "B.JPG#0"]
    X = np.array([v, v, [0.0, 1.0, 0.0]])
    assert embedding_pairs(uids, X, 0.99).empty
    within = embedding_pairs(uids, X, 0.99, cross_photo=False)
    assert within[["uid_a", "uid_b"]].values.tolist() == [["A.JPG#0", "A.JPG#1"]]
    with pytest.raises(ValueError, match="uids for"):
        embedding_pairs(uids[:2], X)


def test_photo_groups_join_photos_linked_by_a_pair_transitively():
    pairs = pd.DataFrame(
        {
            "uid_a": ["B#0", "C#0"],
            "uid_b": ["A#0", "D#0"],
            "image_a": ["B", "C"],
            "image_b": ["A", "B"],
            "score": [0.99, 0.98],
        }
    )
    groups = photo_groups(["A", "B", "C", "D", "E"], pairs)
    assert groups.to_dict() == {"A": "A", "B": "A", "C": "A", "D": "D", "E": "E"}


def test_similarity_profile_counts_pairs_per_threshold():
    uids, X, _ = transect(n_pairs=4)
    profile = similarity_profile(uids, X, thresholds=(0.9, 0.999999))
    first = profile.iloc[0]
    assert (first["pairs"], first["photo_groups"], first["largest_group_photos"]) == (12, 4, 2)
    assert profile.iloc[1]["pairs"] < 12


def test_dhash_is_close_for_the_same_picture_and_far_for_another():
    rng = np.random.RandomState(1)
    img = (rng.rand(64, 80, 3) * 255).astype(np.uint8)
    brighter = np.clip(img.astype(int) + 12, 0, 255).astype(np.uint8)
    other = (rng.rand(64, 80, 3) * 255).astype(np.uint8)
    assert hamming(dhash(img), dhash(brighter)) <= 4
    assert hamming(dhash(img), dhash(other)) > 16
    pairs = hash_pairs(
        ["A.JPG#0", "B.JPG#0", "C.JPG#0"], [dhash(img), dhash(brighter), dhash(other)], 6
    )
    assert pairs[["uid_a", "uid_b"]].values.tolist() == [["A.JPG#0", "B.JPG#0"]]


def test_grouping_by_photo_leaks_twins_and_grouping_by_photo_group_does_not():
    uids, X, y = transect(n_pairs=20)
    images = np.array([u.rpartition("#")[0] for u in uids], dtype=object)
    data = ProbeData(uids, X, y, images)
    pairs = embedding_pairs(uids, X, 0.95)

    by_photo = cross_validate_probe(data, near_duplicates=pairs)
    assert by_photo.leaks["pairs_across_folds"] > 0  # twins split between train and test
    assert by_photo.leaks["held_out_crops_with_twin_in_training"] > 0
    assert by_photo.leaks["accuracy_without_them"]["total"] < len(uids)

    grouped = regroup(data, photo_groups(sorted(set(images)), pairs))
    by_group = cross_validate_probe(grouped, near_duplicates=pairs)
    assert by_group.leaks["pairs_across_folds"] == 0
    assert by_group.leaks["accuracy_without_them"]["total"] == len(uids)
    # the report still keys rows by the real photo, not by the group
    assert set(by_group.held_out["image_name"]) == set(images)
    assert by_group.n_images == len(set(images))


def test_leaks_and_summary_count_only_labeled_crops_in_other_folds():
    pairs = pd.DataFrame(
        {
            "uid_a": ["IMG_0001.JPG#0", "IMG_0001.JPG#1"],
            "uid_b": ["IMG_0002.JPG#0", "IMG_0009.JPG#4"],
            "image_a": ["IMG_0001.JPG", "IMG_0001.JPG"],
            "image_b": ["IMG_0002.JPG", "IMG_0009.JPG"],
            "score": [0.99, 0.97],
        }
    )
    fold_of = {"IMG_0001.JPG#0": 0, "IMG_0002.JPG#0": 1, "IMG_0001.JPG#1": 0}
    assert leaks(fold_of, pairs)["uid_a"].tolist() == ["IMG_0001.JPG#0"]
    summary = summarize(pairs, n_crops=10, n_photos=5)
    assert summary["pairs"] == 2 and summary["crops_involved"] == 4
    assert summary["pairs_between_neighbouring_photos (number gap <= 2)"] == 1
    assert summary["pairs_with_larger_gap"] == 1
