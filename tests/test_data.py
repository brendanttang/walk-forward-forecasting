import zipfile
import numpy as np
import pandas as pd
import pytest
from walk_forward_forecasting.data import load_data, make_folds

HEAD = "line one\nline two\nline three\n\n,Mkt-RF,SMB,HML,RF\n"
FOOT = "\nCopyright 2026 Eugene F. Fama and Kenneth R. French\n"
ROWS = "19991231,    0.50,   0.10,   0.10,    0.02\n20000103,   -0.71,   0.10,   0.10,    0.02\n20000104,   -4.06,   0.10,   0.10,    0.02\n"

def write_zip(path, rows):
    with zipfile.ZipFile(path, "w") as z:
        z.writestr("ff.csv", HEAD + rows + FOOT)
    return path

def test_load(tmp_path):
    df = load_data(write_zip(tmp_path / "ff.zip", ROWS))
    assert list(df.columns) == ["date", "mkt", "rf"]
    assert df["mkt"].tolist() == [-0.71, -4.06]
    assert df["date"].iloc[0] == pd.Timestamp("2000-01-03")
    assert list(df.index) == [0, 1]

def test_load_end(tmp_path):
    df = load_data(write_zip(tmp_path / "ff.zip", ROWS), end="2000-01-03")
    assert len(df) == 1

def test_load_bad_rows(tmp_path):
    for bad in ["20000105,  -99.99,   0.10,   0.10,    0.02\n", "20000104,    0.10,   0.10,   0.10,    0.02\n", "20000105,,   0.10,   0.10,    0.02\n"]:
        with pytest.raises(ValueError):
            load_data(write_zip(tmp_path / "ff.zip", ROWS + bad))

def test_load_empty(tmp_path):
    with pytest.raises(ValueError):
        load_data(write_zip(tmp_path / "ff.zip", ROWS), start="2010-01-01")

def test_folds_sizes():
    folds = make_folds(6748)
    assert len(folds) == 16
    for tr, te in folds:
        assert len(te) == 252
        assert tr[0] == 0
        assert tr[-1] + 1 == te[0]
    assert len(folds[0][0]) == 6748 - 16 * 252

def test_folds_cover_test_once():
    folds = make_folds(6748)
    te = np.concatenate([f[1] for f in folds])
    assert np.array_equal(te, np.arange(6748 - 16 * 252, 6748))
