# NetSense AI

**Machine-learning anomaly detection for lab and campus networks, plus GPU-server monitoring and a docs helpdesk (RAG).**

NetSense AI looks at network flow records (who talked to whom, how many bytes and packets, how fast) and flags port scans, DDoS floods, data exfiltration and SSH brute-force attempts. It ships as a REST API in Docker, with tests and CI.

I built it to combine my network-engineering background with applied ML. It covers the jobs a lab network team does every day: watching traffic, keeping GPU servers healthy, and answering repeat questions from interns and workshop participants.

```
            flow logs (firewall / NetFlow / Zeek)
                          │
                          ▼
   ┌───────────────────────────────────────────┐
   │  Preprocessing  log1p → scale → one-hot   │
   └───────────────────────────────────────────┘
          │                 │                 │
          ▼                 ▼                 ▼
   RandomForest      IsolationForest     Autoencoder (PyTorch)
   (attack type)     (unsupervised)      (deep, unsupervised)
          └────────────┬────┴─────────────────┘
                       ▼
               FastAPI  /predict  ──►  Docker  ──►  CI (GitHub Actions)
                       │
           /lab/status (nvidia-smi)     /helpdesk (TF-IDF RAG over lab docs)
```

## Results

Synthetic test set (2,160 flows, 7.4% attacks, 30% of attacks made "stealthy" to overlap with normal traffic):

| Model | Type | Precision | Recall | F1 (attack vs normal) |
|---|---|---|---|---|
| RandomForest | supervised | 0.98 | 0.96 | **0.97** (macro F1 over 5 classes: 0.98) |
| Autoencoder (PyTorch) | unsupervised, deep | 0.88 | 0.88 | 0.88 |
| IsolationForest | unsupervised | 0.53 | 0.31 | 0.39 |

**What the numbers mean**
- The supervised model wins, but only because it gets labelled attacks. On a real network, labels are rare and new attack types turn up all the time.
- The **autoencoder learns only from normal traffic** and still catches 88% of attacks. That makes it the model most worth deploying for unknown threats.
- IsolationForest is a weak baseline here. Its random splits spend effort on noisy dimensions that don't matter. I kept it in so the comparison is honest.
- These numbers come from synthetic data. The next step is to validate on a public dataset such as CIC-IDS2017 or UNSW-NB15 (see the roadmap).

## Quick start

```bash
git clone https://github.com/28harsha-coder/netsense-ai.git
cd netsense-ai
python -m venv .venv && source .venv/bin/activate     # Windows: .venv\Scripts\activate
pip install -r requirements.txt
pip install torch --index-url https://download.pytorch.org/whl/cpu   # optional, for the autoencoder

export PYTHONPATH=src            # Windows PowerShell: $env:PYTHONPATH="src"
python -m netsense.train         # trains all models, writes artifacts/metrics.json
pytest                           # 12 tests
uvicorn netsense.api:app --reload
```

Open http://localhost:8000/docs for the interactive API.

Or with Docker:

```bash
docker compose up --build
```

## API

| Method | Path | Purpose |
|---|---|---|
| GET | `/health` | liveness check |
| POST | `/predict` | classify up to 1,000 flows per call |
| GET | `/lab/status` | GPU utilisation, memory and temperature, plus host CPU, RAM and disk, with alerts |
| POST | `/helpdesk` | ask the lab knowledge base a question |

```bash
curl -X POST localhost:8000/predict -H "Content-Type: application/json" -d '{
  "flows": [{"duration_s": 0.01, "src_bytes": 60, "dst_bytes": 0, "packets": 1,
             "unique_dst_ports": 600, "syn_ratio": 1.0, "protocol": "tcp"}]}'
# → {"results":[{"label":"port_scan","confidence":0.99,"is_attack":true,"anomaly_flag":true}]}
```

Set `NETSENSE_API_KEY` to require an `X-API-Key` header on `/predict` and `/lab/status`.

## Project layout

```
src/netsense/
  config.py        feature lists, paths, env overrides
  data.py          synthetic flow generator + CSV loader + feature engineering
  features.py      sklearn ColumnTransformer (same steps at train and serve time)
  models.py        RandomForest + IsolationForest pipelines
  autoencoder.py   PyTorch autoencoder, uses CUDA automatically if available
  train.py         CLI: train, evaluate, save artifacts + metrics.json
  api.py           FastAPI service with input validation and API-key auth
  gpu_monitor.py   nvidia-smi parser + threshold alerts
  helpdesk.py      retrieval-augmented helpdesk over docs/lab_kb
tests/             pytest: data, models, API, monitor
.github/workflows  lint → test (Python 3.11/3.12) → docker build + smoke test
```

## Using real data

Export flows to CSV with these columns: `duration_s, src_bytes, dst_bytes, packets, unique_dst_ports, syn_ratio, failed_logins, protocol, label`. Then run:

```bash
python -m netsense.train --csv my_flows.csv
```

## Roadmap

- [ ] Evaluate on CIC-IDS2017 / UNSW-NB15 and map their columns to this schema
- [ ] Stream live flows from the firewall (syslog/NetFlow collector → Kafka)
- [ ] Sentence-transformer embeddings + FAISS for the helpdesk
- [ ] Prometheus exporter + Grafana dashboard for GPU metrics
- [ ] Model drift monitoring and scheduled retraining

## License

MIT
