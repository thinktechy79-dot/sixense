"""Fast offline protocol tests, not model performance tests."""

from pathlib import Path

import pandas as pd
import pytest

from .ser import LABELS
from .ser.data import assign_splits, parse


def test_filename_mapping():
    assert parse("ravdess", Path("03-01-05-01-01-01-12.wav")) == ("ravdess_12", "angry")
    assert parse("ravdess", Path("03-01-02-01-01-01-12.wav")) is None
    assert parse("cremad", Path("1001_DFA_FEA_XX.wav")) == ("cremad_1001", "fearful")
    assert parse("tess", Path("OAF_back_fear.wav")) == ("tess_oaf", "fearful")
    assert parse("tess", Path("YAF_back_ps.wav")) is None


def test_disjoint_deterministic_splits():
    rows = [
        dict(corpus=c, speaker=f"{c}_{i}", label=l)
        for c, n in [("ravdess", 24), ("cremad", 91), ("tess", 2)]
        for i in range(n)
        for l in LABELS
    ]
    df = pd.DataFrame(rows)
    a = assign_splits(df)
    b = assign_splits(df)
    assert a.equals(b)
    assert a.groupby("speaker").split.nunique().max() == 1
    assert set(a[a.corpus == "tess"].split) == {"train"}
    assert set(a[a.corpus != "tess"].split) == {"train", "val", "test"}
    for split in ["train", "val", "test"]:
        assert set(a[a.split == split].label) == set(LABELS)


def test_reject_incomplete_corpus():
    df = pd.DataFrame([dict(corpus="ravdess", speaker="one", label=l) for l in LABELS])
    with pytest.raises(ValueError):
        assign_splits(df)
