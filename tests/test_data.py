import pandas as pd
import pytest

from netsense.config import ATTACK_LABELS, CATEGORICAL_FEATURES, NUMERIC_FEATURES
from netsense.data import generate_synthetic, load_csv


def test_synthetic_has_all_columns_and_labels():
    df = generate_synthetic(n_normal=500, seed=1)
    for col in NUMERIC_FEATURES + CATEGORICAL_FEATURES + ["label"]:
        assert col in df.columns
    assert set(ATTACK_LABELS) | {"normal"} == set(df["label"].unique())
    assert not df[NUMERIC_FEATURES].isna().any().any()


def test_synthetic_is_reproducible():
    a = generate_synthetic(n_normal=200, seed=7)
    b = generate_synthetic(n_normal=200, seed=7)
    pd.testing.assert_frame_equal(a, b)


def test_load_csv_rejects_missing_columns(tmp_path):
    path = tmp_path / "bad.csv"
    pd.DataFrame({"duration_s": [1], "packets": [2], "src_bytes": [1],
                  "dst_bytes": [1]}).to_csv(path, index=False)
    with pytest.raises(ValueError, match="missing columns"):
        load_csv(path)
