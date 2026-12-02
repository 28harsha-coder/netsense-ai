"""Training entry point.

    python -m netsense.train                 # synthetic data, all models
    python -m netsense.train --csv flows.csv # your own flow export
    python -m netsense.train --no-dl         # skip the PyTorch model

Outputs (in ./artifacts):
    classifier.joblib    RandomForest pipeline (attack type)
    isoforest.joblib     IsolationForest pipeline (unsupervised anomaly flag)
    autoencoder.pt       PyTorch weights + threshold   (unless --no-dl)
    ae_preprocessor.joblib
    metrics.json         evaluation results for every model
"""

from __future__ import annotations

import argparse
import json
import time

import joblib
import numpy as np
from sklearn.metrics import classification_report, f1_score, precision_score, recall_score
from sklearn.model_selection import train_test_split

from .config import ARTIFACT_DIR, LABEL, NORMAL_LABEL, RANDOM_SEED
from .data import generate_synthetic, load_csv
from .features import build_preprocessor
from .models import build_classifier, build_isolation_forest


def binary(y) -> np.ndarray:
    """normal -> 0, any attack -> 1"""
    return (np.asarray(y) != NORMAL_LABEL).astype(int)


def binary_metrics(y_true, y_pred) -> dict:
    return {
        "precision": round(float(precision_score(y_true, y_pred, zero_division=0)), 4),
        "recall": round(float(recall_score(y_true, y_pred, zero_division=0)), 4),
        "f1": round(float(f1_score(y_true, y_pred, zero_division=0)), 4),
    }


def main(argv=None) -> dict:
    p = argparse.ArgumentParser(description="Train NetSense models")
    p.add_argument("--csv", help="Path to a flow CSV (default: synthetic data)")
    p.add_argument("--n-normal", type=int, default=8000)
    p.add_argument("--epochs", type=int, default=30)
    p.add_argument("--no-dl", action="store_true", help="Skip PyTorch autoencoder")
    args = p.parse_args(argv)

    df = load_csv(args.csv) if args.csv else generate_synthetic(n_normal=args.n_normal)
    X, y = df.drop(columns=[LABEL]), df[LABEL]
    # stratify keeps the same attack ratio in train and test
    X_tr, X_te, y_tr, y_te = train_test_split(
        X, y, test_size=0.25, stratify=y, random_state=RANDOM_SEED)

    ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)
    metrics: dict = {"rows": len(df), "class_counts": y.value_counts().to_dict()}

    # 1) Supervised classifier
    t0 = time.time()
    clf = build_classifier().fit(X_tr, y_tr)
    pred = clf.predict(X_te)
    metrics["random_forest"] = {
        "report": classification_report(y_te, pred, output_dict=True, zero_division=0),
        "binary": binary_metrics(binary(y_te), binary(pred)),
        "train_seconds": round(time.time() - t0, 2),
    }
    joblib.dump(clf, ARTIFACT_DIR / "classifier.joblib")
    print("RandomForest\n", classification_report(y_te, pred, zero_division=0))

    # 2) Unsupervised IsolationForest - trained on NORMAL traffic only
    normal_tr = X_tr[y_tr == NORMAL_LABEL]
    iso = build_isolation_forest().fit(normal_tr)
    iso_pred = (iso.predict(X_te) == -1).astype(int)  # sklearn: -1 = outlier
    metrics["isolation_forest"] = binary_metrics(binary(y_te), iso_pred)
    joblib.dump(iso, ARTIFACT_DIR / "isoforest.joblib")
    print("IsolationForest:", metrics["isolation_forest"])

    # 3) Deep learning autoencoder (optional)
    if not args.no_dl:
        try:
            import torch

            from .autoencoder import AutoEncoderDetector
        except ImportError:
            print("PyTorch not installed - skipping autoencoder "
                  "(pip install -r requirements-dl.txt)")
        else:
            prep = build_preprocessor().fit(normal_tr)
            n_tr, n_val = train_test_split(normal_tr, test_size=0.2, random_state=RANDOM_SEED)
            ae = AutoEncoderDetector(n_features=prep.transform(n_tr).shape[1], epochs=args.epochs)
            ae.fit(prep.transform(n_tr), prep.transform(n_val))
            ae_pred = ae.predict(prep.transform(X_te))
            metrics["autoencoder"] = {
                **binary_metrics(binary(y_te), ae_pred),
                "threshold": ae.threshold,
                "device": ae.device,
                "final_loss": round(ae.history[-1], 5),
            }
            torch.save({"state_dict": ae.model.state_dict(),
                        "n_features": ae.model.encoder[0].in_features,
                        "threshold": ae.threshold}, ARTIFACT_DIR / "autoencoder.pt")
            joblib.dump(prep, ARTIFACT_DIR / "ae_preprocessor.joblib")
            print("AutoEncoder:", metrics["autoencoder"])

    (ARTIFACT_DIR / "metrics.json").write_text(json.dumps(metrics, indent=2, default=str))
    print(f"Saved artifacts to {ARTIFACT_DIR}")
    return metrics


if __name__ == "__main__":
    main()
