import numpy as np
import pytest
from sklearn.metrics import f1_score
from sklearn.model_selection import train_test_split

from netsense.data import generate_synthetic
from netsense.gpu_monitor import alerts, parse_nvidia_smi
from netsense.models import build_classifier, build_isolation_forest


@pytest.fixture(scope="module")
def split():
    df = generate_synthetic(n_normal=2000, seed=3)
    X, y = df.drop(columns=["label"]), df["label"]
    return train_test_split(X, y, test_size=0.3, stratify=y, random_state=3)


def test_classifier_beats_threshold(split):
    X_tr, X_te, y_tr, y_te = split
    clf = build_classifier().fit(X_tr, y_tr)
    assert f1_score(y_te, clf.predict(X_te), average="macro") > 0.85


def test_isolation_forest_flags_attacks_more_than_normal(split):
    # IsolationForest is the weak baseline here (see README results); we only
    # require that it flags attacks far more often than normal traffic.
    X_tr, X_te, y_tr, y_te = split
    iso = build_isolation_forest().fit(X_tr[y_tr == "normal"])
    attack_rate = (iso.predict(X_te[y_te != "normal"]) == -1).mean()
    normal_rate = (iso.predict(X_te[y_te == "normal"]) == -1).mean()
    assert attack_rate > 5 * normal_rate


def test_autoencoder_separates_attacks(split):
    pytest.importorskip("torch")
    from netsense.autoencoder import AutoEncoderDetector
    from netsense.features import build_preprocessor

    X_tr, X_te, y_tr, y_te = split
    normal = X_tr[y_tr == "normal"]
    prep = build_preprocessor().fit(normal)
    ae = AutoEncoderDetector(prep.transform(normal).shape[1], epochs=15)
    ae.fit(prep.transform(normal[:1000]), prep.transform(normal[1000:]))
    scores = ae.score(prep.transform(X_te))
    is_attack = (y_te != "normal").to_numpy()
    assert np.median(scores[is_attack]) > 3 * np.median(scores[~is_attack])


def test_parse_nvidia_smi_and_alerts():
    sample = ("0, NVIDIA A100-SXM4-40GB, 97, 39000, 40960, 88\n"
              "1, NVIDIA A100-SXM4-40GB, 3, 500, 40960, 41")
    gpus = parse_nvidia_smi(sample)
    assert gpus[0]["mem_pct"] == pytest.approx(95.2, 0.1)
    msgs = alerts(gpus, {"cpu_pct": 10, "ram_pct": 20, "disk_pct": 30})
    assert any("GPU0 temperature" in m for m in msgs)
    assert not any("GPU1" in m for m in msgs)
