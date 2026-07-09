"""
Conditional VAE Scenario Engine
===============================
The Generative AI core of Phase 4.

A Conditional Variational Autoencoder (CVAE) is trained on historical
Digital Twin windows: given the network state at time t (the condition),
it learns the distribution of the *next H time steps* across the core
network features. Sampling the latent space then produces physically
realistic, correlated future trajectories ("what-if" scenarios) around
the TimeMixer point forecast from Phase 3.

Why a CVAE instead of independent noise:
  - The encoder compresses real 12-step futures into a latent Gaussian,
    so decoded samples inherit the true cross-feature correlations
    (demand <-> queue <-> delay <-> CPU) and temporal smoothness.
  - Conditioning on the current state makes the generated variance
    state-dependent: calm periods produce tight scenarios, volatile
    periods produce wide ones.
"""

import numpy as np
import torch
import torch.nn as nn
from typing import Dict, List, Tuple

from sklearn.preprocessing import StandardScaler


class ConditionalVAE(nn.Module):
    """Encoder/decoder pair over temporal (horizon x features) windows."""

    def __init__(self, features: int, cond_dim: int, latent_dim: int = 16, hidden: int = 64):
        super().__init__()
        # Use GRU for temporal encoding
        self.encoder_gru = nn.GRU(input_size=features, hidden_size=hidden, batch_first=True)
        self.encoder_mu = nn.Linear(hidden + cond_dim, latent_dim)
        self.encoder_logvar = nn.Linear(hidden + cond_dim, latent_dim)

        self.decoder_gru = nn.GRU(input_size=latent_dim + cond_dim, hidden_size=hidden, batch_first=True)
        self.decoder_out = nn.Linear(hidden, features)

    def encode(self, x: torch.Tensor, c: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        out, h_n = self.encoder_gru(x)
        h = h_n.squeeze(0)  # (batch, hidden)
        h_cond = torch.cat([h, c], dim=1)
        return self.encoder_mu(h_cond), self.encoder_logvar(h_cond)

    def reparameterize(self, mu: torch.Tensor, logvar: torch.Tensor) -> torch.Tensor:
        std = torch.exp(0.5 * logvar)
        return mu + std * torch.randn_like(std)

    def decode(self, z: torch.Tensor, c: torch.Tensor, horizon: int) -> torch.Tensor:
        zc = torch.cat([z, c], dim=1)
        zc_seq = zc.unsqueeze(1).repeat(1, horizon, 1)
        out, _ = self.decoder_gru(zc_seq)
        return self.decoder_out(out)

    def forward(self, x: torch.Tensor, c: torch.Tensor, horizon: int):
        mu, logvar = self.encode(x, c)
        z = self.reparameterize(mu, logvar)
        return self.decode(z, c, horizon), mu, logvar


class VAEScenarioEngine:
    """Trains the CVAE on twin history and samples future scenario trajectories."""

    def __init__(
        self,
        feature_names: List[str],
        horizon: int = 12,
        latent_dim: int = 16,
        hidden: int = 128,
        beta: float = 0.5,
        seed: int = 42,
    ):
        self.feature_names = feature_names
        self.horizon = horizon
        self.latent_dim = latent_dim
        self.beta = beta
        self.seed = seed

        self.scaler = StandardScaler()
        self.model = ConditionalVAE(
            features=len(feature_names),
            cond_dim=len(feature_names),
            latent_dim=latent_dim,
            hidden=hidden,
        )
        self.history: Dict[str, List[float]] = {
            "recon_loss": [], "kl_loss": [], "total_loss": [], "val_loss": [],
        }

    # ── Training ─────────────────────────────────────────────────────────

    def _build_windows(self, values: np.ndarray) -> Tuple[torch.Tensor, torch.Tensor]:
        """Condition = state at t, target = states t+1..t+H (scaled)."""
        H, F = self.horizon, len(self.feature_names)
        conds, targets = [], []
        for i in range(len(values) - H):
            conds.append(values[i])
            targets.append(values[i + 1: i + 1 + H])
        return (
            torch.tensor(np.array(targets), dtype=torch.float32),
            torch.tensor(np.array(conds), dtype=torch.float32),
        )

    def fit(self, df, epochs: int = 60, batch_size: int = 128, lr: float = 1e-3,
            val_ratio: float = 0.1, kl_anneal_epochs: int = 15) -> Dict[str, List[float]]:
        """Train on the historical twin series. Returns per-epoch loss history."""
        torch.manual_seed(self.seed)
        np.random.seed(self.seed)

        values = self.scaler.fit_transform(df[self.feature_names].values.astype(np.float64))
        X, C = self._build_windows(values)

        n_val = max(1, int(len(X) * val_ratio))
        X_train, C_train = X[:-n_val], C[:-n_val]
        X_val, C_val = X[-n_val:], C[-n_val:]

        dataset = torch.utils.data.TensorDataset(X_train, C_train)
        loader = torch.utils.data.DataLoader(dataset, batch_size=batch_size, shuffle=True)
        optimizer = torch.optim.Adam(self.model.parameters(), lr=lr)

        print(f"  Training Conditional VAE: {len(X_train)} windows, "
              f"{len(self.feature_names)} features x {self.horizon} steps, latent={self.latent_dim}")

        for epoch in range(epochs):
            # Linear KL warm-up prevents posterior collapse early in training.
            beta_t = min(self.beta, self.beta * (epoch / kl_anneal_epochs))

            self.model.train()
            ep_recon, ep_kl, ep_total = 0.0, 0.0, 0.0
            for batch_x, batch_c in loader:
                optimizer.zero_grad()
                recon, mu, logvar = self.model(batch_x, batch_c, horizon=self.horizon)
                recon_loss = nn.functional.mse_loss(recon, batch_x)
                kl_loss = -0.5 * torch.mean(1 + logvar - mu.pow(2) - logvar.exp())
                loss = recon_loss + beta_t * kl_loss
                loss.backward()
                optimizer.step()

                n = batch_x.size(0)
                ep_recon += recon_loss.item() * n
                ep_kl += kl_loss.item() * n
                ep_total += loss.item() * n

            n_train = len(X_train)
            self.history["recon_loss"].append(ep_recon / n_train)
            self.history["kl_loss"].append(ep_kl / n_train)
            self.history["total_loss"].append(ep_total / n_train)

            self.model.eval()
            with torch.no_grad():
                recon, mu, logvar = self.model(X_val, C_val, horizon=self.horizon)
                val_recon = nn.functional.mse_loss(recon, X_val)
                val_kl = -0.5 * torch.mean(1 + logvar - mu.pow(2) - logvar.exp())
                self.history["val_loss"].append((val_recon + beta_t * val_kl).item())

            if (epoch + 1) % 10 == 0 or epoch == 0:
                print(f"    Epoch {epoch+1:3d}/{epochs} | Recon: {self.history['recon_loss'][-1]:.4f} "
                      f"| KL: {self.history['kl_loss'][-1]:.4f} | Val: {self.history['val_loss'][-1]:.4f}")

        return self.history

    # ── Generation ───────────────────────────────────────────────────────

    def generate(self, current_state: Dict[str, float], num_samples: int = 300,
                 temperature: float = 1.0) -> Tuple[np.ndarray, np.ndarray]:
        """
        Sample `num_samples` future trajectories conditioned on the current state.

        Returns:
            Tuple of (trajectories, latent_z).
            trajectories: Array of shape (num_samples, horizon, num_features).
            latent_z: Array of shape (num_samples, latent_dim).
        """
        H, F = self.horizon, len(self.feature_names)

        cond_raw = np.array([[current_state[f] for f in self.feature_names]])
        cond_scaled = self.scaler.transform(cond_raw)
        cond = torch.tensor(cond_scaled, dtype=torch.float32).repeat(num_samples, 1)

        self.model.eval()
        with torch.no_grad():
            z = torch.randn(num_samples, self.latent_dim) * temperature
            decoded = self.model.decode(z, cond, horizon=H).numpy()  # (N, H, F) scaled

        trajectories = decoded.reshape(num_samples * H, F)
        trajectories = self.scaler.inverse_transform(trajectories).reshape(num_samples, H, F)

        for i, name in enumerate(self.feature_names):
            if "cpu" in name or "bandwidth" in name or "success" in name:
                trajectories[:, :, i] = np.clip(trajectories[:, :, i], 0.0, 1.0)
            else:
                trajectories[:, :, i] = np.maximum(trajectories[:, :, i], 0.0)

        return trajectories, z.numpy()

    def to_sample_dicts(self, trajectories: np.ndarray) -> List[Dict]:
        """Convert (N, H, F) trajectories into the sample-dict format used by ScenarioBuilder."""
        samples = []
        for traj in trajectories:
            samples.append({name: traj[:, i].tolist() for i, name in enumerate(self.feature_names)})
        return samples
