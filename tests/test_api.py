import pytest
from fastapi.testclient import TestClient

from netsense import api, config
from netsense.train import main as train_main


@pytest.fixture(scope="module")
def client(tmp_path_factory):
    art = tmp_path_factory.mktemp("artifacts")
    mp = pytest.MonkeyPatch()
    mp.setattr(config, "ARTIFACT_DIR", art)
    mp.setattr("netsense.train.ARTIFACT_DIR", art)
    mp.setattr(api, "ARTIFACT_DIR", art)
    train_main(["--n-normal", "1500", "--no-dl"])
    api.load_models.cache_clear()
    yield TestClient(api.app)
    mp.undo()


NORMAL = {"duration_s": 1.5, "src_bytes": 1800, "dst_bytes": 9500, "packets": 24,
          "unique_dst_ports": 1, "syn_ratio": 0.05, "failed_logins": 0, "protocol": "tcp"}
SCAN = {"duration_s": 0.01, "src_bytes": 60, "dst_bytes": 0, "packets": 1,
        "unique_dst_ports": 600, "syn_ratio": 1.0, "failed_logins": 0, "protocol": "tcp"}


def test_health(client):
    assert client.get("/health").json()["status"] == "ok"


def test_predict(client):
    r = client.post("/predict", json={"flows": [NORMAL, SCAN]})
    assert r.status_code == 200
    res = r.json()["results"]
    assert res[0]["label"] == "normal"
    assert res[1]["label"] == "port_scan" and res[1]["is_attack"]


def test_predict_validation(client):
    bad = dict(NORMAL, syn_ratio=5)
    assert client.post("/predict", json={"flows": [bad]}).status_code == 422


def test_api_key(client, monkeypatch):
    monkeypatch.setenv("NETSENSE_API_KEY", "secret")
    assert client.post("/predict", json={"flows": [NORMAL]}).status_code == 401
    ok = client.post("/predict", json={"flows": [NORMAL]}, headers={"X-API-Key": "secret"})
    assert ok.status_code == 200


def test_helpdesk(client):
    r = client.post("/helpdesk", json={"question": "How do I get access to the GPU server?"})
    assert r.status_code == 200
    assert "gpu_server.md" in r.json()["sources"]
