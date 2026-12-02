"""Deep-learning anomaly detector: a small PyTorch autoencoder.

Idea: train a neural network to compress and then reconstruct *normal* traffic.
It gets good at normal flows only, so attack flows reconstruct badly. The
reconstruction error (MSE) becomes the anomaly score, and the threshold is the
99th percentile of errors on normal validation data.

Runs on CPU, or automatically on a CUDA GPU if one is available.
"""

from __future__ import annotations

import numpy as np
import torch
from torch import nn


class AutoEncoder(nn.Module):
    def __init__(self, n_features: int, bottleneck: int = 4):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Linear(n_features, 32), nn.ReLU(),
            nn.Linear(32, 16), nn.ReLU(),
            nn.Linear(16, bottleneck),
        )
        self.decoder = nn.Sequential(
            nn.Linear(bottleneck, 16), nn.ReLU(),
            nn.Linear(16, 32), nn.ReLU(),
            nn.Linear(32, n_features),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.decoder(self.encoder(x))


class AutoEncoderDetector:
    """Train / score wrapper. Expects already-preprocessed numeric arrays."""

    def __init__(self, n_features: int, epochs: int = 30, lr: float = 1e-3,
                 batch_size: int = 256, seed: int = 42):
        torch.manual_seed(seed)
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.model = AutoEncoder(n_features).to(self.device)
        self.epochs, self.lr, self.batch_size = epochs, lr, batch_size
        self.threshold: float | None = None
        self.history: list[float] = []

    def fit(self, x_normal: np.ndarray, x_val_normal: np.ndarray) -> "AutoEncoderDetector":
        data = torch.tensor(x_normal, dtype=torch.float32)
        loader = torch.utils.data.DataLoader(data, batch_size=self.batch_size, shuffle=True)
        opt = torch.optim.Adam(self.model.parameters(), lr=self.lr)
        loss_fn = nn.MSELoss()

        self.model.train()
        for _ in range(self.epochs):
            total = 0.0
            for batch in loader:
                batch = batch.to(self.device)
                opt.zero_grad()
                loss = loss_fn(self.model(batch), batch)
                loss.backward()
                opt.step()
                total += loss.item() * len(batch)
            self.history.append(total / len(data))

        self.threshold = float(np.percentile(self.score(x_val_normal), 99))
        return self

    @torch.no_grad()
    def score(self, x: np.ndarray) -> np.ndarray:
        """Per-row reconstruction error. Higher = more anomalous."""
        self.model.eval()
        t = torch.tensor(x, dtype=torch.float32, device=self.device)
        recon = self.model(t)
        return ((recon - t) ** 2).mean(dim=1).cpu().numpy()

    def predict(self, x: np.ndarray) -> np.ndarray:
        """1 = anomaly, 0 = normal."""
        if self.threshold is None:
            raise RuntimeError("Call fit() first")
        return (self.score(x) > self.threshold).astype(int)
