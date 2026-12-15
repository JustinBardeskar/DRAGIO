"""Custom PyTorch `DragonflyTransformer` (64-bar Causal Transformer + CSTMD1 Attention) + LightGBM Meta-Head.

Biomimetic neural architecture:
1. Compound-Eye Input Projection + Sinusoidal Positional Encoding (64 closed M1 bars x 16 TSDN channels)
2. 2-Layer Pre-LN Causal Multi-Head Transformer Encoder (4 heads, d_model=48, strict causal mask)
3. Next-Bar Predictive-Coding Head (Internal Forward Model -> Spotlight Surprise score)
4. CSTMD1 Sparse Target-Query Attention Pooling (attends across 64 bars, suppresses chop clutter)
5. Strict 16-Neuron TSDN Bottleneck -> 3-class Interception Head + Fast-Abort Tau Regressor
   stacked with a LightGBM Meta-Scorer on the 16 TSDN latent activations + 16 raw features.
"""

from __future__ import annotations

import json
import math
import pickle
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import lightgbm as lgb
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from ml_dragonfly.features import FEATURES_VERSION, TSDN_FEATURE_NAMES

WINDOW_LEN = 64
N_FEATURES = len(TSDN_FEATURE_NAMES)  # 32
TSDN_DIM = 16


class FeatureVersionMismatchError(ValueError):
    """Raised when a saved checkpoint's features_version does not match current FEATURES_VERSION."""


class SinusoidalPositionalEncoding(nn.Module):
    """Fixed sinusoidal positional encoding for temporal ordering over M1 bars."""

    def __init__(self, d_model: int, max_len: int = 256) -> None:
        super().__init__()
        pe = torch.zeros(max_len, d_model, dtype=torch.float32)
        position = torch.arange(0, max_len, dtype=torch.float32).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2, dtype=torch.float32) * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        self.register_buffer("pe", pe.unsqueeze(0))  # (1, max_len, d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.pe[:, : x.size(1), :]


class DragonflyTransformer(nn.Module):
    """Compact CPU-fast Causal Temporal Transformer with CSTMD1 Attention & 16-TSDN Bottleneck."""

    def __init__(
        self,
        n_features: int = N_FEATURES,
        d_model: int = 48,
        nhead: int = 4,
        num_layers: int = 2,
        dim_feedforward: int = 96,
        dropout: float = 0.15,
        tsdn_dim: int = TSDN_DIM,
    ) -> None:
        super().__init__()
        self.n_features = n_features
        self.d_model = d_model
        self.tsdn_dim = tsdn_dim

        # 1. Compound-Eye local motion encoder + linear projection to d_model
        self.input_conv = nn.Conv1d(n_features, d_model, kernel_size=3, padding=0)
        self.input_norm = nn.LayerNorm(d_model)
        self.pos_enc = SinusoidalPositionalEncoding(d_model, max_len=256)

        # 2. Causal Multi-Head Transformer Encoder (strictly prevents looking ahead)
        enc_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.transformer = nn.TransformerEncoder(enc_layer, num_layers=num_layers, enable_nested_tensor=False)
        self.final_norm = nn.LayerNorm(d_model)

        # 3. Internal Forward Model: predicts bar t+1 features from causal bar t state
        self.predictive_head = nn.Linear(d_model, n_features)

        # 4. CSTMD1 Selective Attention Pooling (learnable target query + surprise inhibition)
        self.cstmd1_query = nn.Parameter(torch.randn(1, 1, d_model) * 0.05)
        self.cstmd1_key_proj = nn.Linear(d_model, d_model)
        self.cstmd1_gate = nn.Sequential(
            nn.Linear(d_model * 2 + 1, d_model),
            nn.SiLU(),
            nn.Linear(d_model, d_model),
            nn.Sigmoid(),
        )
        self.cstmd1_scalar = nn.Sequential(
            nn.Linear(d_model * 2 + 1, 1),
            nn.Sigmoid(),
        )

        # 5. Strict 16-Neuron TSDN Bottleneck
        self.tsdn_bottleneck = nn.Sequential(
            nn.Linear(d_model, tsdn_dim),
            nn.LayerNorm(tsdn_dim),
            nn.SiLU(),
        )

        # 6. Interception Decision Head (PERCH=0, STRIKE_BUY=1, STRIKE_SELL=2) + Fast-Abort Tau
        self.interception_head = nn.Linear(tsdn_dim, 3)
        self.fast_abort_head = nn.Linear(tsdn_dim, 1)

    @staticmethod
    def _causal_mask(seq_len: int, device: torch.device) -> torch.Tensor:
        # True entries are masked out (cannot attend to future positions j > i)
        return torch.triu(torch.ones(seq_len, seq_len, dtype=torch.bool, device=device), diagonal=1)

    def forward(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        """Forward pass on causal window `x` of shape `(B, T, 16)`."""
        b, t, _ = x.shape
        # Strictly causal left-padding for kernel_size=3 conv (no right padding -> zero leakage!)
        x_t = F.pad(x.transpose(1, 2), (2, 0))  # (B, 16, T+2)
        embedded = self.input_norm(F.gelu(self.input_conv(x_t)).transpose(1, 2))  # (B, T, D)
        embedded = self.pos_enc(embedded)

        causal_mask = self._causal_mask(t, x.device)
        h_seq = self.final_norm(self.transformer(embedded, mask=causal_mask))  # (B, T, D)

        # Internal forward model predictive coding (bar t predicts bar t+1)
        pred_next = self.predictive_head(h_seq[:, :-1, :])  # (B, T-1, 16)
        latest_surprise = torch.norm(x[:, -1, :] - pred_next[:, -1, :], dim=-1, keepdim=True) / (
            self.n_features**0.5
        )

        # CSTMD1 Sparse Target-Query Attention Pooling over all T causal bars
        keys = self.cstmd1_key_proj(h_seq)  # (B, T, D)
        query = self.cstmd1_query.expand(b, -1, -1)  # (B, 1, D)
        # Sharpened temperature (0.5) encourages winner-take-all focus on key structural bars
        attn_logits = torch.bmm(query, keys.transpose(1, 2)).squeeze(1) / (math.sqrt(self.d_model) * 0.5)
        attn_weights = F.softmax(attn_logits, dim=-1)  # (B, T)
        attended_ctx = torch.bmm(attn_weights.unsqueeze(1), h_seq).squeeze(1)  # (B, D)

        h_last = h_seq[:, -1, :]
        gate_in = torch.cat([h_last, attended_ctx, latest_surprise], dim=-1)  # (B, 2D+1)
        channel_gate = self.cstmd1_gate(gate_in)
        cstmd1_score = self.cstmd1_scalar(gate_in).squeeze(-1)

        fused = (0.5 * h_last + 0.5 * attended_ctx) * channel_gate
        tsdn_vec = self.tsdn_bottleneck(fused)  # (B, 16)

        logits = self.interception_head(tsdn_vec)  # (B, 3)
        expected_bars = 12.0 + 42.0 * torch.sigmoid(self.fast_abort_head(tsdn_vec).squeeze(-1))

        return {
            "logits": logits,
            "expected_bars": expected_bars,
            "pred_next": pred_next,
            "tsdn_latent": tsdn_vec,
            "surprise": latest_surprise.squeeze(-1),
            "cstmd1_gate": cstmd1_score,
            "attn_weights": attn_weights,
        }


# Backwards-compatible alias
DragonflyNet = DragonflyTransformer


@dataclass
class DragonflyPrediction:
    probs: tuple[float, float, float]  # (p_perch, p_buy, p_sell)
    expected_abort_bars: float
    spotlight_surprise: float
    cstmd1_gate: float
    tsdn_latent: list[float]
    attn_weights: list[float] = field(default_factory=list)


def build_sliding_windows(feat_matrix: np.ndarray, window_len: int = WINDOW_LEN) -> tuple[np.ndarray, np.ndarray]:
    """Create causal sliding windows `(N_valid, window_len, n_features)` and their end-bar indices.

    Note: Prefer `_gather_window_batch` on large datasets (>50k bars) to avoid multi-GB allocations.
    """
    n = len(feat_matrix)
    if n < window_len:
        return np.empty((0, window_len, feat_matrix.shape[1]), dtype=np.float32), np.empty(0, dtype=np.int64)
    from numpy.lib.stride_tricks import sliding_window_view

    views = sliding_window_view(feat_matrix, window_shape=window_len, axis=0)
    windows = np.ascontiguousarray(np.transpose(views, (0, 2, 1)), dtype=np.float32)
    indices = np.arange(window_len - 1, n, dtype=np.int64)
    return windows, indices


def _gather_window_batch(
    norm_feat: np.ndarray,
    end_indices: np.ndarray,
    window_len: int = WINDOW_LEN,
) -> np.ndarray:
    """Gather `(B, window_len, n_features)` causal windows on the fly without materializing the full 3D tensor."""
    offsets = np.arange(-(window_len - 1), 1, dtype=np.int64)
    idx_2d = end_indices[:, None] + offsets[None, :]
    return np.ascontiguousarray(norm_feat[idx_2d], dtype=np.float32)


class DragonflyEnsemble:
    """Combines PyTorch `DragonflyTransformer` + Dual Binary LightGBM Specialists (BUY Sniper + SELL Sniper)."""

    def __init__(
        self,
        *,
        window_len: int = WINDOW_LEN,
        strike_threshold: float = 0.50,
        buy_threshold: float | None = None,
        sell_threshold: float | None = None,
        nn_weight: float = 0.15,
        use_transformer: bool = True,
    ) -> None:
        self.window_len = window_len
        self.strike_threshold = strike_threshold
        self.buy_threshold = float(buy_threshold if buy_threshold is not None else strike_threshold)
        self.sell_threshold = float(sell_threshold if sell_threshold is not None else strike_threshold)
        self.use_transformer = bool(use_transformer)
        self.nn_weight = float(nn_weight) if self.use_transformer else 0.0
        self.features_version = FEATURES_VERSION
        self.mean = np.zeros(N_FEATURES, dtype=np.float32)
        self.std = np.ones(N_FEATURES, dtype=np.float32)
        self.net = DragonflyTransformer(n_features=N_FEATURES)
        self.lgb_buy_model: lgb.Booster | None = None
        self.lgb_sell_model: lgb.Booster | None = None
        self.metadata: dict[str, Any] = {}

    def normalize(self, x: np.ndarray) -> np.ndarray:
        return np.clip((x - self.mean) / self.std, -6.0, 6.0).astype(np.float32)

    def fit(
        self,
        train_feat: np.ndarray,
        train_labels: np.ndarray,
        train_times: np.ndarray,
        *,
        sample_weights: np.ndarray | None = None,
        meta_mask: np.ndarray | None = None,
        valid_mask: np.ndarray | None = None,
        buy_labels: np.ndarray | None = None,
        sell_labels: np.ndarray | None = None,
        epochs: int = 12,
        batch_size: int = 128,
        lr: float = 2e-3,
        seed: int = 42,
        stack_purge_bars: int = 48,
        nn_train_fraction: float = 0.55,
    ) -> dict[str, Any]:
        """Train DragonflyTransformer + LightGBM Specialists using a leak-free time-ordered split & batched windows.

        To eliminate in-sample stacking leakage:
          1. Standardizer (`mean`, `std`) and PyTorch `DragonflyTransformer` train ONLY on the earlier chunk.
          2. A chronological purge gap of `>= 48` bars separates the Transformer chunk from the LightGBM chunk.
          3. LightGBM trains ONLY on the later chunk using Transformer representations computed on rows
             the Transformer NEVER saw during training.
          4. 64-bar windows are gathered on the fly per minibatch (never materialized all at once).
        """
        torch.manual_seed(seed)
        np.random.seed(seed)

        n_rows = len(train_feat)
        if n_rows < self.window_len + 32:
            raise ValueError(f"Not enough training rows ({n_rows}); need at least {self.window_len + 32}.")

        all_end_idx = np.arange(self.window_len - 1, n_rows, dtype=np.int64)
        n_total = len(all_end_idx)
        eff_stack_purge = max(48, int(stack_purge_bars))

        # Apply valid_mask (calendar-masked bars get weight 0 and are EXCLUDED from training, never PERCH)
        eff_weights = (
            sample_weights.astype(np.float32).copy()
            if sample_weights is not None
            else np.ones(n_rows, dtype=np.float32)
        )
        if valid_mask is not None:
            eff_weights = np.where(valid_mask.astype(bool), eff_weights, np.float32(0.0))

        # Fair LightGBM-only baseline mode (`use_transformer=False`): trains LightGBM on 100% of training window!
        if not self.use_transformer:
            self.mean = np.mean(train_feat, axis=0).astype(np.float32)
            self.std = np.maximum(np.std(train_feat, axis=0), 1e-4).astype(np.float32)
            norm_feat = self.normalize(train_feat)
            lgb_end_idx = all_end_idx
            meta_x = norm_feat[lgb_end_idx].astype(np.float32)
            y_lgb = train_labels[lgb_end_idx]
            w_lgb = eff_weights[lgb_end_idx]
            last_loss = 0.0
            train_surprise_mean = 0.0
            train_surprise_std = 0.0
            nn_end_idx = np.empty(0, dtype=np.int64)
            stacking_leak_free = True
        else:
            if n_total >= eff_stack_purge + 96:
                nn_count = max(64, int((n_total - eff_stack_purge) * float(nn_train_fraction)))
                nn_count = min(nn_count, n_total - eff_stack_purge - 32)
                nn_end_idx = all_end_idx[:nn_count]
                lgb_end_idx = all_end_idx[nn_count + eff_stack_purge :]
                stacking_leak_free = True
                scaler_end = int(nn_end_idx[-1]) + 1
            else:
                # Tiny synthetic fixture fallback (< 144 windows)
                nn_end_idx = all_end_idx
                lgb_end_idx = all_end_idx
                stacking_leak_free = False
                scaler_end = n_rows

            self.mean = np.mean(train_feat[:scaler_end], axis=0).astype(np.float32)
            self.std = np.maximum(np.std(train_feat[:scaler_end], axis=0), 1e-4).astype(np.float32)
            norm_feat = self.normalize(train_feat)

            # Exclude weight-0 (calendar-masked) rows from Transformer supervised loss
            nn_valid = eff_weights[nn_end_idx] > 0.0
            nn_train_idx = nn_end_idx[nn_valid] if int(np.sum(nn_valid)) >= 16 else nn_end_idx
            y_nn = train_labels[nn_train_idx].astype(np.int64)
            t_nn = train_times[nn_train_idx].astype(np.float32)
            w_nn = eff_weights[nn_train_idx]

            counts = np.bincount(y_nn, minlength=3).astype(np.float32)
            class_w = np.clip(np.where(counts > 0, len(y_nn) / (3.0 * np.maximum(counts, 1.0)), 1.0), 0.5, 3.0)
            class_w_tensor = torch.tensor(class_w, dtype=torch.float32)

            self.net = DragonflyTransformer(n_features=N_FEATURES)
            optimizer = torch.optim.AdamW(self.net.parameters(), lr=lr, weight_decay=1e-3)
            self.net.train()

            n_nn = len(nn_train_idx)
            rng = np.random.default_rng(seed)
            last_loss = 0.0
            for _ in range(epochs):
                perm = rng.permutation(n_nn)
                epoch_loss = 0.0
                batches = 0
                for start in range(0, n_nn, batch_size):
                    b_sel = perm[start : start + batch_size]
                    b_end = nn_train_idx[b_sel]
                    xb = torch.from_numpy(_gather_window_batch(norm_feat, b_end, self.window_len))
                    yb = torch.from_numpy(y_nn[b_sel])
                    tb = torch.from_numpy(t_nn[b_sel])
                    wb = torch.from_numpy(w_nn[b_sel])

                    out = self.net(xb)
                    ce_loss = (F.cross_entropy(out["logits"], yb, weight=class_w_tensor, reduction="none") * wb).mean()
                    pred_loss = F.mse_loss(out["pred_next"], xb[:, 1:, :])
                    abort_loss = F.smooth_l1_loss(out["expected_bars"], tb)

                    loss = ce_loss + 0.35 * pred_loss + 0.15 * abort_loss
                    optimizer.zero_grad()
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(self.net.parameters(), 1.0)
                    optimizer.step()
                    epoch_loss += float(loss.item())
                    batches += 1
                last_loss = epoch_loss / max(1, batches)

            # Generate Transformer representations strictly on the UNSEEN later chunk (`lgb_end_idx`)
            nn_out_lgb = self._forward_batched_indices(norm_feat, lgb_end_idx, batch_size=256)
            train_surprise_mean = float(np.mean(nn_out_lgb["surprise"]))
            train_surprise_std = float(np.std(nn_out_lgb["surprise"]))

            meta_x = np.column_stack(
                [
                    nn_out_lgb["tsdn_latent"],
                    norm_feat[lgb_end_idx],
                    nn_out_lgb["surprise"][:, None],
                    nn_out_lgb["cstmd1_gate"][:, None],
                ]
            ).astype(np.float32)

            y_lgb = train_labels[lgb_end_idx]
            w_lgb = eff_weights[lgb_end_idx]

        # Stage-2 Dual Binary LightGBM Specialists (independent BUY / SELL labels, excluding masked weight-0 bars)
        def _fit_binary_specialist(target_class: int) -> lgb.Booster | None:
            if target_class == 1 and buy_labels is not None:
                side_y = (buy_labels[lgb_end_idx] > 0).astype(np.int32)
            elif target_class == 2 and sell_labels is not None:
                side_y = (sell_labels[lgb_end_idx] > 0).astype(np.int32)
            else:
                side_y = (y_lgb == target_class).astype(np.int32)

            valid_sel = w_lgb > 0.0
            if meta_mask is not None:
                m_end = meta_mask[lgb_end_idx]
                sel = valid_sel & ((m_end == -1) | (m_end == target_class))
                if int(np.sum(sel)) >= 25 and len(np.unique(side_y[sel])) == 2:
                    bx, by, bw = meta_x[sel], side_y[sel], w_lgb[sel]
                else:
                    bx, by, bw = meta_x[valid_sel], side_y[valid_sel], w_lgb[valid_sel]
            else:
                bx, by, bw = meta_x[valid_sel], side_y[valid_sel], w_lgb[valid_sel]
            if len(by) < 10 or len(np.unique(by)) < 2:
                return None

            params = {
                "objective": "binary",
                "metric": "binary_logloss",
                "learning_rate": 0.03,
                "num_leaves": 23,
                "max_depth": 5,
                "min_data_in_leaf": max(15, len(by) // 60),
                "feature_fraction": 0.75,
                "bagging_fraction": 0.75,
                "bagging_freq": 1,
                "lambda_l1": 1.0,
                "lambda_l2": 8.0,
                "scale_pos_weight": 1.0,
                "verbosity": -1,
                "seed": seed + target_class,
            }
            # Chronological internal early-stopping holdout with strict >= 48-bar purge gap (never shrunk!)
            if len(by) >= 600:
                split = int(len(by) * 0.82)
                es_start = split + eff_stack_purge
                if (
                    es_start < len(by) - 40
                    and len(np.unique(by[:split])) == 2
                    and len(np.unique(by[es_start:])) == 2
                ):
                    dtrain = lgb.Dataset(bx[:split], label=by[:split], weight=bw[:split], free_raw_data=False)
                    dval = lgb.Dataset(bx[es_start:], label=by[es_start:], weight=bw[es_start:], reference=dtrain, free_raw_data=False)
                    return lgb.train(
                        params,
                        dtrain,
                        num_boost_round=220,
                        valid_sets=[dval],
                        callbacks=[lgb.early_stopping(stopping_rounds=25, verbose=False)],
                    )

            ds = lgb.Dataset(bx, label=by, weight=bw, free_raw_data=False)
            return lgb.train(params, ds, num_boost_round=100)

        self.lgb_buy_model = _fit_binary_specialist(1)
        self.lgb_sell_model = _fit_binary_specialist(2)

        param_count = sum(p.numel() for p in self.net.parameters()) if self.use_transformer else 0
        actual_gap = int(lgb_end_idx[0] - nn_end_idx[-1]) if (self.use_transformer and stacking_leak_free) else 0
        return {
            "architecture": (
                f"DragonflyTransformer v5 ({N_FEATURES}-feat M5+M15+H1+M1 -> 16-TSDN + Open-Gate Dual BUY/SELL Specialists)"
                if self.use_transformer
                else f"LightGBM-Only Dual BUY/SELL Specialists ({N_FEATURES}-feat full training window)"
            ),
            "features_version": FEATURES_VERSION,
            "use_transformer": self.use_transformer,
            "param_count": int(param_count),
            "window_len": self.window_len,
            "final_nn_loss": round(last_loss, 4),
            "train_windows": int(n_total),
            "nn_train_windows": int(len(nn_end_idx)),
            "lgb_train_windows": int(len(lgb_end_idx)),
            "nn_train_bars_range": [int(nn_end_idx[0]), int(nn_end_idx[-1])] if len(nn_end_idx) > 0 else [],
            "lgb_train_bars_range": [int(lgb_end_idx[0]), int(lgb_end_idx[-1])],
            "stacking_purge_bars": actual_gap,
            "stacking_leak_free": stacking_leak_free,
            "train_surprise_mean": round(train_surprise_mean, 4),
            "train_surprise_std": round(train_surprise_std, 4),
            "buy_specialist_active": self.lgb_buy_model is not None,
            "sell_specialist_active": self.lgb_sell_model is not None,
        }

    def _forward_batched_indices(
        self,
        norm_feat: np.ndarray,
        end_indices: np.ndarray,
        batch_size: int = 256,
    ) -> dict[str, np.ndarray]:
        """Run Transformer forward pass in mini-batches gathering 64-bar windows on the fly."""
        self.net.eval()
        probs_list, bars_list, tsdn_list, surp_list, gate_list, attn_list = [], [], [], [], [], []
        with torch.no_grad():
            for start in range(0, len(end_indices), batch_size):
                b_end = end_indices[start : start + batch_size]
                xb = torch.from_numpy(_gather_window_batch(norm_feat, b_end, self.window_len))
                out = self.net(xb)
                probs_list.append(F.softmax(out["logits"], dim=-1).numpy())
                bars_list.append(out["expected_bars"].numpy())
                tsdn_list.append(out["tsdn_latent"].numpy())
                surp_list.append(out["surprise"].numpy())
                gate_list.append(out["cstmd1_gate"].numpy())
                attn_list.append(out["attn_weights"].numpy())
        return {
            "probs": np.concatenate(probs_list, axis=0),
            "expected_bars": np.concatenate(bars_list, axis=0),
            "tsdn_latent": np.concatenate(tsdn_list, axis=0),
            "surprise": np.concatenate(surp_list, axis=0),
            "cstmd1_gate": np.concatenate(gate_list, axis=0),
            "attn_weights": np.concatenate(attn_list, axis=0),
        }

    def _forward_batched(self, windows: np.ndarray, batch_size: int = 256) -> dict[str, np.ndarray]:
        self.net.eval()
        probs_list, bars_list, tsdn_list, surp_list, gate_list, attn_list = [], [], [], [], [], []
        with torch.no_grad():
            for start in range(0, len(windows), batch_size):
                xb = torch.from_numpy(windows[start : start + batch_size])
                out = self.net(xb)
                probs_list.append(F.softmax(out["logits"], dim=-1).numpy())
                bars_list.append(out["expected_bars"].numpy())
                tsdn_list.append(out["tsdn_latent"].numpy())
                surp_list.append(out["surprise"].numpy())
                gate_list.append(out["cstmd1_gate"].numpy())
                attn_list.append(out["attn_weights"].numpy())
        return {
            "probs": np.concatenate(probs_list, axis=0),
            "expected_bars": np.concatenate(bars_list, axis=0),
            "tsdn_latent": np.concatenate(tsdn_list, axis=0),
            "surprise": np.concatenate(surp_list, axis=0),
            "cstmd1_gate": np.concatenate(gate_list, axis=0),
            "attn_weights": np.concatenate(attn_list, axis=0),
        }

    def predict_batch(self, feat_matrix: np.ndarray) -> dict[str, np.ndarray]:
        n = len(feat_matrix)
        full_probs = np.zeros((n, 3), dtype=np.float32)
        full_probs[:, 0] = 1.0
        full_bars = np.full(n, 6.0, dtype=np.float32)
        full_surp = np.zeros(n, dtype=np.float32)
        full_gate = np.zeros(n, dtype=np.float32)
        full_tsdn = np.zeros((n, TSDN_DIM), dtype=np.float32)
        full_attn = np.zeros((n, self.window_len), dtype=np.float32)

        if n < self.window_len:
            return {
                "probs": full_probs,
                "expected_bars": full_bars,
                "surprise": full_surp,
                "cstmd1_gate": full_gate,
                "tsdn_latent": full_tsdn,
                "attn_weights": full_attn,
            }

        norm_feat = self.normalize(feat_matrix)
        end_idx = np.arange(self.window_len - 1, n, dtype=np.int64)
        if not self.use_transformer:
            meta_x = norm_feat[end_idx].astype(np.float32)
            p_buy = (
                np.asarray(self.lgb_buy_model.predict(meta_x), dtype=np.float32)
                if self.lgb_buy_model is not None
                else np.zeros(len(end_idx), dtype=np.float32)
            )
            p_sell = (
                np.asarray(self.lgb_sell_model.predict(meta_x), dtype=np.float32)
                if self.lgb_sell_model is not None
                else np.zeros(len(end_idx), dtype=np.float32)
            )
            p_buy = np.clip(p_buy, 0.0, 0.99)
            p_sell = np.clip(p_sell, 0.0, 0.99)
            tot_dir = p_buy + p_sell
            over = tot_dir > 1.0
            p_buy = np.where(over, p_buy / np.maximum(tot_dir, 1e-6), p_buy)
            p_sell = np.where(over, p_sell / np.maximum(tot_dir, 1e-6), p_sell)
            p_perch = np.clip(1.0 - p_buy - p_sell, 0.0, 1.0)
            full_probs[end_idx] = np.column_stack([p_perch, p_buy, p_sell]).astype(np.float32)
            full_bars[end_idx] = 45.0
            return {
                "probs": full_probs,
                "expected_bars": full_bars,
                "surprise": full_surp,
                "cstmd1_gate": full_gate,
                "tsdn_latent": full_tsdn,
                "attn_weights": full_attn,
            }

        nn_out = self._forward_batched_indices(norm_feat, end_idx, batch_size=256)
        probs = nn_out["probs"].copy()
        if self.lgb_buy_model is not None or self.lgb_sell_model is not None:
            meta_x = np.column_stack(
                [
                    nn_out["tsdn_latent"],
                    norm_feat[end_idx],
                    nn_out["surprise"][:, None],
                    nn_out["cstmd1_gate"][:, None],
                ]
            ).astype(np.float32)
            p_buy = (
                self.nn_weight * probs[:, 1]
                + (1.0 - self.nn_weight) * np.asarray(self.lgb_buy_model.predict(meta_x), dtype=np.float32)
                if self.lgb_buy_model is not None
                else probs[:, 1]
            )
            p_sell = (
                self.nn_weight * probs[:, 2]
                + (1.0 - self.nn_weight) * np.asarray(self.lgb_sell_model.predict(meta_x), dtype=np.float32)
                if self.lgb_sell_model is not None
                else probs[:, 2]
            )
            p_buy = np.clip(p_buy, 0.0, 0.99)
            p_sell = np.clip(p_sell, 0.0, 0.99)
            # Keep clean probability triple (normalized when buy+sell > 1)
            tot_dir = p_buy + p_sell
            over = tot_dir > 1.0
            p_buy = np.where(over, p_buy / np.maximum(tot_dir, 1e-6), p_buy)
            p_sell = np.where(over, p_sell / np.maximum(tot_dir, 1e-6), p_sell)
            p_perch = np.clip(1.0 - p_buy - p_sell, 0.0, 1.0)
            probs = np.column_stack([p_perch, p_buy, p_sell]).astype(np.float32)

        full_probs[end_idx] = probs
        full_bars[end_idx] = nn_out["expected_bars"]
        full_surp[end_idx] = nn_out["surprise"]
        full_gate[end_idx] = nn_out["cstmd1_gate"]
        full_tsdn[end_idx] = nn_out["tsdn_latent"]
        full_attn[end_idx] = nn_out["attn_weights"]

        return {
            "probs": full_probs,
            "expected_bars": full_bars,
            "surprise": full_surp,
            "cstmd1_gate": full_gate,
            "tsdn_latent": full_tsdn,
            "attn_weights": full_attn,
        }

    def predict_latest(self, feat_matrix: np.ndarray) -> DragonflyPrediction:
        if len(feat_matrix) < self.window_len:
            return DragonflyPrediction((1.0, 0.0, 0.0), 6.0, 0.0, 0.0, [0.0] * TSDN_DIM, [])
        tail = feat_matrix[-self.window_len :]
        out = self.predict_batch(tail)
        p = out["probs"][-1]
        return DragonflyPrediction(
            probs=(float(p[0]), float(p[1]), float(p[2])),
            expected_abort_bars=float(out["expected_bars"][-1]),
            spotlight_surprise=float(out["surprise"][-1]),
            cstmd1_gate=float(out["cstmd1_gate"][-1]),
            tsdn_latent=[round(float(v), 5) for v in out["tsdn_latent"][-1]],
            attn_weights=[round(float(v), 4) for v in out["attn_weights"][-1]],
        )

    def save(self, model_dir: str | Path, symbol: str, metadata: dict[str, Any] | None = None) -> Path:
        out_dir = Path(model_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        sym = symbol.upper()
        ckpt_path = out_dir / f"{sym}_M1_dragonfly.pt"
        lgb_path = out_dir / f"{sym}_M1_lgb.pkl"
        meta_path = out_dir / f"{sym}_M1_meta.json"

        torch.save(
            {
                "arch": "transformer_v5",
                "features_version": FEATURES_VERSION,
                "use_transformer": self.use_transformer,
                "n_features": int(self.net.n_features),
                "state_dict": self.net.state_dict(),
                "mean": self.mean,
                "std": self.std,
                "window_len": self.window_len,
                "strike_threshold": self.strike_threshold,
                "buy_threshold": self.buy_threshold,
                "sell_threshold": self.sell_threshold,
                "nn_weight": self.nn_weight,
            },
            ckpt_path,
        )
        if self.lgb_buy_model is not None or self.lgb_sell_model is not None:
            with lgb_path.open("wb") as fh:
                pickle.dump({"buy": self.lgb_buy_model, "sell": self.lgb_sell_model}, fh)
        elif lgb_path.exists():
            lgb_path.unlink()

        merged_meta = {
            **self.metadata,
            **(metadata or {}),
            "symbol": sym,
            "features_version": FEATURES_VERSION,
            "use_transformer": self.use_transformer,
            "strike_threshold": self.strike_threshold,
            "buy_threshold": self.buy_threshold,
            "sell_threshold": self.sell_threshold,
        }
        self.metadata = merged_meta
        meta_path.write_text(json.dumps(merged_meta, indent=2, default=str), encoding="utf-8")
        return ckpt_path

    @classmethod
    def load(cls, model_dir: str | Path, symbol: str) -> "DragonflyEnsemble":
        base = Path(model_dir)
        sym = symbol.upper()
        ckpt_path = base / f"{sym}_M1_dragonfly.pt"
        lgb_path = base / f"{sym}_M1_lgb.pkl"
        meta_path = base / f"{sym}_M1_meta.json"

        if not ckpt_path.exists():
            raise FileNotFoundError(f"No trained DragonflyTransformer checkpoint found at {ckpt_path}")

        data = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        if data.get("arch") != "transformer_v5" or int(data.get("n_features", 0)) != N_FEATURES:
            raise FileNotFoundError(
                f"Legacy Dragonfly checkpoint found at {ckpt_path}; please retrain DragonflyTransformer v5 ({N_FEATURES} features)."
            )
        ckpt_ver = data.get("features_version")
        if ckpt_ver != FEATURES_VERSION:
            raise FeatureVersionMismatchError(
                f"Refused to load {sym} checkpoint at {ckpt_path}: features_version={ckpt_ver!r} "
                f"does not match current FEATURES_VERSION={FEATURES_VERSION!r}. Retrain from scratch."
            )
        meta_loaded: dict[str, Any] = {}
        if meta_path.exists():
            meta_loaded = json.loads(meta_path.read_text(encoding="utf-8"))
            meta_ver = meta_loaded.get("features_version")
            if meta_ver != FEATURES_VERSION:
                raise FeatureVersionMismatchError(
                    f"Refused to load {sym} meta at {meta_path}: features_version={meta_ver!r} "
                    f"does not match current FEATURES_VERSION={FEATURES_VERSION!r}. Retrain from scratch."
                )

        base_thr = float(data.get("strike_threshold", 0.50))
        use_tf = bool(data.get("use_transformer", True))
        inst = cls(
            window_len=int(data.get("window_len", WINDOW_LEN)),
            strike_threshold=base_thr,
            buy_threshold=float(data.get("buy_threshold", base_thr)),
            sell_threshold=float(data.get("sell_threshold", base_thr)),
            nn_weight=float(data.get("nn_weight", 0.15)),
            use_transformer=use_tf,
        )
        inst.mean = np.asarray(data["mean"], dtype=np.float32)
        inst.std = np.asarray(data["std"], dtype=np.float32)
        inst.net.load_state_dict(data["state_dict"])
        inst.net.eval()

        if lgb_path.exists():
            with lgb_path.open("rb") as fh:
                loaded_lgb = pickle.load(fh)
                if isinstance(loaded_lgb, dict):
                    inst.lgb_buy_model = loaded_lgb.get("buy")
                    inst.lgb_sell_model = loaded_lgb.get("sell")
        if meta_loaded:
            inst.metadata = meta_loaded
        return inst
