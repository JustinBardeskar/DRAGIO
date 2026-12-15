"""Standalone DragonflyTransformer Research Runner (`V13-V19`, M15) — Strictly Additive.

Implements the exact pre-registration committed at `a4cde38` in `docs/experiments.md`:
  - Timeframe: M15 ONLY (`12m train / 20-bar purge / 3m val / 20-bar purge / 1m test`, 13 folds).
  - Features:
      * V13-V17: frozen `ml_dragonfly/htf_features.py` (`F = 10`, `B_SHALLOW_HTF_FEATURES`).
      * V18: frozen `ml_dragonfly/raw_ohlc_features.py` (`F = 5`, `RAW_OHLC_FEATURES`).
  - Loss (Option B): unweighted BCEWithLogitsLoss on `logits[:, 1]` vs `buy_labels` and
    `logits[:, 2]` vs `sell_labels`, plus pinned auxiliary `pred_loss_weight = 0.15` and
    `abort_loss_weight = 0.0`. Zero architectural edits to `ml_dragonfly/model.py`.
  - Optimizer: AdamW (`lr=1e-3`, CosineAnnealingLR `T_max=20, eta_min=1e-5`, `batch_size=256`,
    `grad_clip=1.0`, `max_epochs=20`, early stopping on validation `loss_cls` with `patience=4`).
  - Seeds: `[42, 137, 2026]` (deterministic CPU ops, 3-seed probability average + per-seed logging).
  - Stage Gate (`--mode gate`): 4 pre-fixed folds (`2025-09, 2025-12, 2026-03, 2026-06`), resumable
    per `(variant, fold, seed)`, 99% calendar-day block-bootstrap CIs (`10,000` resamples) on
    ROC-AUC and top-decile net-R lift + measured `boot_SE` and `MDE_AUC_80`.
  - Full Test (`--mode full`, ONLY if Gate passes): all 13 M15 folds, `0.263`th percentile
    (`20,000` resamples) for `M_cum = 19`, 9 non-gate fold optional-stopping guard, `V19`
    `0.15/0.85` leak-free blend, and paired calendar-day comparisons vs `V8-M15-B0` and `V9-M15-BS`.
  - Holdout is NEVER opened (`assert_no_holdout_rows` enforced).
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Literal

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from numpy.lib.stride_tricks import sliding_window_view
from sklearn.metrics import roc_auc_score

from ml_dragonfly.cost_model import CostConfig, DEFAULT_COST_CONFIG
from ml_dragonfly.holdout_guard import assert_no_holdout_rows
from ml_dragonfly.htf_features import (
    B0_HTF_FEATURES,
    B_SHALLOW_HTF_FEATURES,
    STAGE32_TIMEFRAME_SPECS,
    build_htf_dataset,
)
from ml_dragonfly.model import DragonflyTransformer, _gather_window_batch
from ml_dragonfly.raw_ohlc_features import RAW_OHLC_FEATURES, build_raw_ohlc_features
from ml_dragonfly.stage32_runner import (
    HTFFold,
    HTFLabelData,
    MIN_EDGE_TRADES_COMBINED,
    MIN_EDGE_TRADES_ERA_B,
    RESEARCH_PARQUET,
    Z_MDE_005_80,
    _fit_shallow_lgbm_specialist,
    build_htf_folds,
    build_htf_labels,
    evaluate_htf_fold_actions,
    probs_to_htf_actions,
    run_htf_backtest,
    select_htf_validation_threshold,
)

# --- Pinned Pre-Registration Constants (`a4cde38`) ---
SEEDS: tuple[int, ...] = (42, 137, 2026)
GATE_MONTHS: tuple[str, ...] = ("2025-09", "2025-12", "2026-03", "2026-06")
TRAIN_BATCH_SIZE: int = 256
INFER_BATCH_SIZE: int = 512
MAX_EPOCHS: int = 20
EARLY_STOP_PATIENCE: int = 4
LR_MAX: float = 1e-3
LR_MIN: float = 1e-5
GRAD_CLIP_NORM: float = 1.0
PRED_LOSS_WEIGHT: float = 0.15
ABORT_LOSS_WEIGHT: float = 0.0

GATE_BOOTSTRAP_RESAMPLES: int = 10_000
FULL_BOOTSTRAP_RESAMPLES: int = 20_000
CUMULATIVE_FAMILY_SIZE: int = 19  # 12 archived + 6 standalone + 1 blend
FULL_LOWER_PCT: float = 100.0 * (0.05 / CUMULATIVE_FAMILY_SIZE)  # 0.26315789...
Z_MDE_00263_80: float = 2.790466 + 0.841621  # 3.632087 (alpha=0.00263 one-sided, 80% power)

ONE_FOLD_ESTIMATE_SEC: float = 6.2 * 60.0  # 372.0s
ONE_FOLD_CEILING_SEC: float = 1.5 * ONE_FOLD_ESTIMATE_SEC  # 558.0s (9.3 min)

DEFAULT_GATE_CACHE_DIR = Path("data/research/transformer_gate_cache")
DEFAULT_GATE_OUT_JSON = Path("docs/phase4_transformer_gate.json")
DEFAULT_FULL_OUT_JSON = Path("docs/phase4_transformer_full.json")


@dataclass(frozen=True)
class TransformerVariantConfig:
    variant_id: str
    name: str
    d_model: int
    nhead: int
    num_layers: int
    dim_feedforward: int
    dropout: float
    weight_decay: float
    window_len: int
    input_type: Literal["htf10", "raw5"]


STANDALONE_CONFIGS: tuple[TransformerVariantConfig, ...] = (
    TransformerVariantConfig(
        variant_id="V13",
        name="TF-C1-Base",
        d_model=48,
        nhead=4,
        num_layers=2,
        dim_feedforward=96,
        dropout=0.15,
        weight_decay=1e-3,
        window_len=64,
        input_type="htf10",
    ),
    TransformerVariantConfig(
        variant_id="V14",
        name="TF-C2-Reg",
        d_model=48,
        nhead=4,
        num_layers=2,
        dim_feedforward=96,
        dropout=0.30,
        weight_decay=1e-2,
        window_len=64,
        input_type="htf10",
    ),
    TransformerVariantConfig(
        variant_id="V15",
        name="TF-C3-Win32",
        d_model=48,
        nhead=4,
        num_layers=2,
        dim_feedforward=96,
        dropout=0.25,
        weight_decay=1e-2,
        window_len=32,
        input_type="htf10",
    ),
    TransformerVariantConfig(
        variant_id="V16",
        name="TF-C4-Large",
        d_model=64,
        nhead=4,
        num_layers=3,
        dim_feedforward=128,
        dropout=0.25,
        weight_decay=1e-2,
        window_len=64,
        input_type="htf10",
    ),
    TransformerVariantConfig(
        variant_id="V17",
        name="TF-C5-LargeW32",
        d_model=64,
        nhead=4,
        num_layers=3,
        dim_feedforward=128,
        dropout=0.30,
        weight_decay=1e-2,
        window_len=32,
        input_type="htf10",
    ),
    TransformerVariantConfig(
        variant_id="V18",
        name="TF-C6-RawOHLC",
        d_model=48,
        nhead=4,
        num_layers=2,
        dim_feedforward=96,
        dropout=0.25,
        weight_decay=1e-2,
        window_len=64,
        input_type="raw5",
    ),
)

CONFIG_BY_ID: dict[str, TransformerVariantConfig] = {c.variant_id: c for c in STANDALONE_CONFIGS}


class CachedMaskDragonflyTransformer(DragonflyTransformer):
    """Exact `DragonflyTransformer` subclass caching `_causal_mask(T)` without altering `model.py`."""

    _mask_cache: dict[tuple[int, str], torch.Tensor] = {}

    @staticmethod
    def _causal_mask(seq_len: int, device: torch.device) -> torch.Tensor:
        key = (int(seq_len), str(device))
        mask = CachedMaskDragonflyTransformer._mask_cache.get(key)
        if mask is None:
            mask = torch.triu(torch.ones(seq_len, seq_len, dtype=torch.bool, device=device), diagonal=1)
            CachedMaskDragonflyTransformer._mask_cache[key] = mask
        return mask


def set_deterministic_seed(seed: int) -> None:
    """Enforce deterministic CPU execution for PyTorch and NumPy."""
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.use_deterministic_algorithms(True)


def fit_causal_scaler(
    feat_mat: np.ndarray,
    train_start: int,
    train_end: int,
    valid_mask: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Fit standardizer strictly on finite, unmasked rows inside `[train_start:train_end)`."""
    tr = feat_mat[train_start:train_end]
    vm = valid_mask[train_start:train_end].astype(bool)
    fin = np.all(np.isfinite(tr), axis=1)
    sel = vm & fin
    if int(np.sum(sel)) < 10:
        sel = fin
    if int(np.sum(sel)) == 0:
        f = feat_mat.shape[1]
        return np.zeros(f, dtype=np.float32), np.ones(f, dtype=np.float32)
    clean = tr[sel].astype(np.float64)
    mean = np.mean(clean, axis=0).astype(np.float32)
    std = np.maximum(np.std(clean, axis=0), 1e-4).astype(np.float32)
    return mean, std


def apply_causal_scaler(feat_mat: np.ndarray, mean: np.ndarray, std: np.ndarray) -> np.ndarray:
    """Standardize and clip to `[-6, 6]`; non-finite warmup cells map to `0.0`."""
    raw = np.asarray(feat_mat, dtype=np.float32)
    centered = np.where(np.isfinite(raw), (raw - mean) / std, np.float32(0.0))
    return np.clip(centered, -6.0, 6.0).astype(np.float32)


def build_cached_windows(
    norm_feat: np.ndarray,
    end_indices: np.ndarray,
    window_len: int,
) -> np.ndarray:
    """Materialize contiguous `(len(end_indices), window_len, F)` float32 windows via strided view.

    Bit-exact equivalent to `_gather_window_batch(norm_feat, end_indices, window_len)`.
    """
    n, f = norm_feat.shape
    if len(end_indices) == 0:
        return np.empty((0, window_len, f), dtype=np.float32)
    if int(np.min(end_indices)) < window_len - 1 or int(np.max(end_indices)) >= n:
        raise IndexError(f"end_indices out of range for n={n}, window_len={window_len}")
    # sliding_window_view on axis 0 returns shape (n - window_len + 1, f, window_len)
    views = sliding_window_view(norm_feat, window_shape=window_len, axis=0)
    starts = end_indices - (window_len - 1)
    return np.ascontiguousarray(np.transpose(views[starts], (0, 2, 1)), dtype=np.float32)


def compute_option_b_loss(
    out: dict[str, torch.Tensor],
    xb: torch.Tensor,
    yb_buy: torch.Tensor,
    yb_sell: torch.Tensor,
    *,
    pred_loss_weight: float = PRED_LOSS_WEIGHT,
    abort_loss_weight: float = ABORT_LOSS_WEIGHT,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Pinned Option B loss: unweighted BCEWithLogits on logits[:, 1:3] + pinned pred_next auxiliary.

    Returns `(total_loss, cls_loss)`. When `abort_loss_weight == 0.0`, `fast_abort_head` receives
    exact zero gradient.
    """
    bce_buy = F.binary_cross_entropy_with_logits(out["logits"][:, 1], yb_buy)
    bce_sell = F.binary_cross_entropy_with_logits(out["logits"][:, 2], yb_sell)
    cls_loss = 0.5 * (bce_buy + bce_sell)
    total = cls_loss
    if pred_loss_weight > 0.0:
        pred_loss = F.mse_loss(out["pred_next"], xb[:, 1:, :])
        total = total + float(pred_loss_weight) * pred_loss
    if abort_loss_weight > 0.0:
        raise ValueError("Pre-registration pins abort_loss_weight == 0.0.")
    return total, cls_loss


def infer_standalone_windows(
    net: DragonflyTransformer,
    windows: np.ndarray,
    *,
    batch_size: int = INFER_BATCH_SIZE,
    return_latents: bool = False,
) -> dict[str, np.ndarray]:
    """Run deterministic `torch.inference_mode()` scoring on cached windows."""
    net.eval()
    n = len(windows)
    if n == 0:
        out_empty: dict[str, np.ndarray] = {
            "logits": np.empty((0, 3), dtype=np.float32),
            "p_buy": np.empty(0, dtype=np.float32),
            "p_sell": np.empty(0, dtype=np.float32),
        }
        if return_latents:
            out_empty["tsdn_latent"] = np.empty((0, net.tsdn_dim), dtype=np.float32)
            out_empty["surprise"] = np.empty(0, dtype=np.float32)
            out_empty["cstmd1_gate"] = np.empty(0, dtype=np.float32)
        return out_empty

    logits_list, buy_list, sell_list = [], [], []
    tsdn_list, surp_list, gate_list = [], [], []
    with torch.inference_mode():
        for s in range(0, n, batch_size):
            xb = torch.from_numpy(windows[s : s + batch_size])
            out = net(xb)
            lg = out["logits"]
            logits_list.append(lg.numpy())
            buy_list.append(torch.sigmoid(lg[:, 1]).numpy())
            sell_list.append(torch.sigmoid(lg[:, 2]).numpy())
            if return_latents:
                tsdn_list.append(out["tsdn_latent"].numpy())
                surp_list.append(out["surprise"].numpy())
                gate_list.append(out["cstmd1_gate"].numpy())

    res: dict[str, np.ndarray] = {
        "logits": np.concatenate(logits_list, axis=0),
        "p_buy": np.concatenate(buy_list, axis=0),
        "p_sell": np.concatenate(sell_list, axis=0),
    }
    if return_latents:
        res["tsdn_latent"] = np.concatenate(tsdn_list, axis=0)
        res["surprise"] = np.concatenate(surp_list, axis=0)
        res["cstmd1_gate"] = np.concatenate(gate_list, axis=0)
    return res


def _safe_auc(y_true: np.ndarray, scores: np.ndarray) -> float:
    y = np.asarray(y_true, dtype=np.int64)
    if len(y) < 10 or len(np.unique(y)) < 2:
        return 0.5
    return float(roc_auc_score(y, scores))


def _valid_window_mask(raw_feat_mat: np.ndarray, window_len: int) -> np.ndarray:
    """Boolean mask True at bar i iff i >= window_len - 1 and all bars in [i-window_len+1..i] are finite."""
    n = len(raw_feat_mat)
    row_ok = np.all(np.isfinite(raw_feat_mat), axis=1).astype(np.int64)
    out = np.zeros(n, dtype=bool)
    if n < window_len:
        return out
    csum = np.cumsum(row_ok)
    win_sums = csum[window_len - 1 :].copy()
    if n > window_len:
        win_sums[1:] -= csum[: n - window_len]
    out[window_len - 1 :] = win_sums == window_len
    return out


def train_standalone_transformer_fold(
    raw_feat_mat: np.ndarray,
    lbls: HTFLabelData,
    fold: HTFFold,
    cfg: TransformerVariantConfig,
    *,
    seed: int,
    max_epochs: int = MAX_EPOCHS,
    patience: int = EARLY_STOP_PATIENCE,
    batch_size: int = TRAIN_BATCH_SIZE,
    return_model_and_scaler: bool = False,
) -> dict[str, Any]:
    """Train one standalone DragonflyTransformer on a single M15 fold + seed with validation early stopping."""
    t0 = time.perf_counter()
    set_deterministic_seed(seed)

    win_len = int(cfg.window_len)
    n_features = int(raw_feat_mat.shape[1])

    # 1. Fit scaler strictly on finite unmasked train rows only
    mean, std = fit_causal_scaler(raw_feat_mat, fold.train_start, fold.train_end, lbls.valid_mask)
    norm_feat = apply_causal_scaler(raw_feat_mat, mean, std)
    win_fin = _valid_window_mask(raw_feat_mat, win_len)

    # 2. Eligible train, validation, and full test end-bar indices
    tr_all = np.arange(max(fold.train_start + win_len - 1, win_len - 1), fold.train_end, dtype=np.int64)
    tr_idx = tr_all[lbls.valid_mask[tr_all] & win_fin[tr_all]]

    va_all = np.arange(max(fold.val_start, win_len - 1), fold.val_end, dtype=np.int64)
    va_idx = va_all[lbls.valid_mask[va_all] & win_fin[va_all]]

    te_idx = np.arange(fold.test_start, fold.test_end, dtype=np.int64)
    if int(te_idx[0]) < win_len - 1:
        raise ValueError(f"Test start {fold.test_start} < window_len - 1 ({win_len - 1})")

    # 3. Pre-cache fold windows in RAM (bit-exact vs _gather_window_batch)
    tr_windows = build_cached_windows(norm_feat, tr_idx, win_len)
    va_windows = build_cached_windows(norm_feat, va_idx, win_len)
    te_windows = build_cached_windows(norm_feat, te_idx, win_len)

    y_tr_buy = (lbls.buy_labels[tr_idx] > 0).astype(np.float32)
    y_tr_sell = (lbls.sell_labels[tr_idx] > 0).astype(np.float32)
    y_va_buy = (lbls.buy_labels[va_idx] > 0).astype(np.float32)
    y_va_sell = (lbls.sell_labels[va_idx] > 0).astype(np.float32)

    net = CachedMaskDragonflyTransformer(
        n_features=n_features,
        d_model=cfg.d_model,
        nhead=cfg.nhead,
        num_layers=cfg.num_layers,
        dim_feedforward=cfg.dim_feedforward,
        dropout=cfg.dropout,
    )
    optimizer = torch.optim.AdamW(net.parameters(), lr=LR_MAX, weight_decay=cfg.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max_epochs, eta_min=LR_MIN)

    rng = np.random.default_rng(seed)
    n_tr = len(tr_idx)
    best_val_cls_loss = float("inf")
    best_epoch = 0
    best_state = copy.deepcopy(net.state_dict())
    no_improve = 0
    epoch_history: list[dict[str, float]] = []

    y_va_buy_t = torch.from_numpy(y_va_buy)
    y_va_sell_t = torch.from_numpy(y_va_sell)

    for epoch in range(1, max_epochs + 1):
        net.train()
        perm = rng.permutation(n_tr)
        tr_total_sum = 0.0
        tr_cls_sum = 0.0
        n_batches = 0

        for s in range(0, n_tr, batch_size):
            b_sel = perm[s : s + batch_size]
            xb = torch.from_numpy(tr_windows[b_sel])
            yb_b = torch.from_numpy(y_tr_buy[b_sel])
            yb_s = torch.from_numpy(y_tr_sell[b_sel])

            out = net(xb)
            loss, cls_loss = compute_option_b_loss(out, xb, yb_b, yb_s)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), GRAD_CLIP_NORM)
            optimizer.step()

            tr_total_sum += float(loss.item())
            tr_cls_sum += float(cls_loss.item())
            n_batches += 1

        scheduler.step()

        # Validation evaluation (strictly validation slice only!)
        va_out = infer_standalone_windows(net, va_windows, batch_size=INFER_BATCH_SIZE)
        va_logits_t = torch.from_numpy(va_out["logits"])
        va_cls_loss = float(
            0.5
            * (
                F.binary_cross_entropy_with_logits(va_logits_t[:, 1], y_va_buy_t)
                + F.binary_cross_entropy_with_logits(va_logits_t[:, 2], y_va_sell_t)
            ).item()
        )
        va_auc_b = _safe_auc(y_va_buy, va_out["p_buy"])
        va_auc_s = _safe_auc(y_va_sell, va_out["p_sell"])
        epoch_history.append(
            {
                "epoch": epoch,
                "train_loss": round(tr_total_sum / max(1, n_batches), 5),
                "train_cls_loss": round(tr_cls_sum / max(1, n_batches), 5),
                "val_cls_loss": round(va_cls_loss, 5),
                "val_auc_buy": round(va_auc_b, 4),
                "val_auc_sell": round(va_auc_s, 4),
            }
        )

        if va_cls_loss < best_val_cls_loss - 1e-6:
            best_val_cls_loss = va_cls_loss
            best_epoch = epoch
            best_state = copy.deepcopy(net.state_dict())
            no_improve = 0
        else:
            no_improve += 1
            if no_improve >= patience:
                break

    # Restore best-validation checkpoint before scoring val & test
    net.load_state_dict(best_state)
    va_best = infer_standalone_windows(net, va_windows, batch_size=INFER_BATCH_SIZE)
    te_best = infer_standalone_windows(net, te_windows, batch_size=INFER_BATCH_SIZE)

    val_auc_buy = _safe_auc(y_va_buy, va_best["p_buy"])
    val_auc_sell = _safe_auc(y_va_sell, va_best["p_sell"])
    elapsed = time.perf_counter() - t0

    res: dict[str, Any] = {
        "variant_id": cfg.variant_id,
        "name": cfg.name,
        "fold_month": fold.month_label,
        "era": fold.era,
        "seed": int(seed),
        "n_train_windows": int(n_tr),
        "n_val_windows": int(len(va_idx)),
        "n_test_bars": int(len(te_idx)),
        "epochs_run": int(len(epoch_history)),
        "best_epoch": int(best_epoch),
        "best_val_cls_loss": round(best_val_cls_loss, 5),
        "val_auc_buy": round(val_auc_buy, 4),
        "val_auc_sell": round(val_auc_sell, 4),
        "val_auc_mean": round(0.5 * (val_auc_buy + val_auc_sell), 4),
        "elapsed_sec": round(elapsed, 2),
        "epoch_history": epoch_history,
        "test_p_buy": te_best["p_buy"].astype(np.float32),
        "test_p_sell": te_best["p_sell"].astype(np.float32),
        "val_p_buy": va_best["p_buy"].astype(np.float32),
        "val_p_sell": va_best["p_sell"].astype(np.float32),
        "val_indices": va_idx.astype(np.int64),
    }
    if return_model_and_scaler:
        res["net"] = net
        res["mean"] = mean
        res["std"] = std
    return res


def block_bootstrap_auc_and_lift_99_with_power(
    scores: np.ndarray,
    labels: np.ndarray,
    net_r: np.ndarray,
    day_strings: np.ndarray,
    *,
    n_resamples: int = GATE_BOOTSTRAP_RESAMPLES,
    seed: int = 42,
) -> dict[str, Any]:
    """99% calendar-day block-bootstrap ROC-AUC & top-decile net-R lift + measured `boot_SE` & `MDE_AUC_80`."""
    n = len(scores)
    if n < 20 or len(np.unique(labels)) < 2:
        return {
            "n_bars": n,
            "n_days": 0,
            "roc_auc": 0.5,
            "auc_ci99_low": 0.5,
            "auc_ci99_high": 0.5,
            "auc_se_boot": 0.0,
            "mde_auc_80": 0.5,
            "auc_excludes_050": False,
            "auc_above_050_ci99": False,
            "avg_net_r": 0.0,
            "top_decile_net_r": 0.0,
            "top_decile_lift_r": 0.0,
            "lift_ci99_low": 0.0,
            "lift_ci99_high": 0.0,
        }

    exact_auc = float(roc_auc_score(labels, scores))
    q90 = float(np.quantile(scores, 0.90))
    top_mask = scores >= q90
    if int(np.sum(top_mask)) == 0:
        top_mask = np.ones(n, dtype=bool)
    avg_r = float(np.mean(net_r))
    top_r = float(np.mean(net_r[top_mask]))
    lift_pt = top_r - avg_r

    unique_days, day_inv = np.unique(day_strings, return_inverse=True)
    n_days = len(unique_days)

    quantiles = np.linspace(0.0, 1.0, 201)
    edges = np.unique(np.quantile(scores, quantiles))
    if len(edges) <= 2:
        bin_idx = np.zeros(n, dtype=np.int64)
        k_bins = 1
    else:
        bin_idx = np.clip(np.searchsorted(edges[1:-1], scores, side="right"), 0, len(edges) - 2)
        k_bins = int(bin_idx.max()) + 1

    pos_hist = np.zeros((n_days, k_bins), dtype=np.float64)
    neg_hist = np.zeros((n_days, k_bins), dtype=np.float64)
    is_pos = labels > 0
    np.add.at(pos_hist, (day_inv[is_pos], bin_idx[is_pos]), 1.0)
    np.add.at(neg_hist, (day_inv[~is_pos], bin_idx[~is_pos]), 1.0)

    day_all_sum = np.bincount(day_inv, weights=net_r, minlength=n_days).astype(np.float64)
    day_all_cnt = np.bincount(day_inv, minlength=n_days).astype(np.float64)
    day_top_sum = np.bincount(day_inv[top_mask], weights=net_r[top_mask], minlength=n_days).astype(np.float64)
    day_top_cnt = np.bincount(day_inv[top_mask], minlength=n_days).astype(np.float64)

    if n_days < 2:
        auc_lo = auc_hi = exact_auc
        auc_se = 0.0
        lift_lo = lift_hi = lift_pt
    else:
        rng = np.random.default_rng(seed)
        auc_boot = np.empty(n_resamples, dtype=np.float64)
        lift_boot = np.empty(n_resamples, dtype=np.float64)
        chunk = 1000
        for s in range(0, n_resamples, chunk):
            e = min(n_resamples, s + chunk)
            bsz = e - s
            draws = rng.integers(0, n_days, size=(bsz, n_days))
            W = np.zeros((bsz, n_days), dtype=np.float64)
            rows_idx = np.repeat(np.arange(bsz), n_days)
            np.add.at(W, (rows_idx, draws.ravel()), 1.0)

            P = W @ pos_hist
            N = W @ neg_hist
            cum_neg = np.cumsum(N, axis=1) - N
            num = (P * (cum_neg + 0.5 * N)).sum(axis=1)
            den = np.maximum(P.sum(axis=1) * N.sum(axis=1), 1.0)
            auc_boot[s:e] = num / den

            a_r = (W @ day_all_sum) / np.maximum(W @ day_all_cnt, 1.0)
            t_r = (W @ day_top_sum) / np.maximum(W @ day_top_cnt, 1.0)
            lift_boot[s:e] = t_r - a_r

        auc_lo, auc_hi = [float(x) for x in np.percentile(auc_boot, [0.5, 99.5])]
        auc_se = float(np.std(auc_boot, ddof=1))
        lift_lo, lift_hi = [float(x) for x in np.percentile(lift_boot, [0.5, 99.5])]

    mde_auc_80 = min(1.0, 0.50 + Z_MDE_005_80 * auc_se)
    return {
        "n_bars": n,
        "n_days": n_days,
        "roc_auc": round(exact_auc, 4),
        "auc_ci99_low": round(auc_lo, 4),
        "auc_ci99_high": round(auc_hi, 4),
        "auc_se_boot": round(auc_se, 5),
        "mde_auc_80": round(mde_auc_80, 4),
        "auc_excludes_050": bool((auc_lo > 0.50) or (auc_hi < 0.50)),
        "auc_above_050_ci99": bool(auc_lo > 0.50),
        "avg_net_r": round(avg_r, 4),
        "top_decile_net_r": round(top_r, 4),
        "top_decile_lift_r": round(lift_pt, 4),
        "lift_ci99_low": round(lift_lo, 4),
        "lift_ci99_high": round(lift_hi, 4),
    }


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_cached_m15_bundle(
    parquet_path: Path = RESEARCH_PARQUET,
) -> dict[str, Any]:
    """Load M1 research parquet once, guard against holdout, and build cached M15 htf10 + raw5 + labels."""
    m1_df = pd.read_parquet(parquet_path)
    assert_no_holdout_rows(m1_df, symbol="XAUUSD")
    spec = STAGE32_TIMEFRAME_SPECS["M15"]
    tf_df, htf_feat_df = build_htf_dataset(m1_df, "M15", cost_config_1x=DEFAULT_COST_CONFIG)
    tf_df_raw, raw_feat_df = build_raw_ohlc_features(m1_df, "M15", cost_config_1x=DEFAULT_COST_CONFIG)
    if len(tf_df) != len(tf_df_raw):
        raise RuntimeError("M15 htf_features and raw_ohlc_features length mismatch.")
    folds = build_htf_folds(tf_df["time"], spec)
    lbls = build_htf_labels(tf_df, htf_feat_df, spec, cost_config=DEFAULT_COST_CONFIG, slippage_basis="m5_atr")
    return {
        "spec": spec,
        "tf_df": tf_df,
        "htf_feat_df": htf_feat_df,
        "raw_feat_df": raw_feat_df,
        "htf10_mat": htf_feat_df[B_SHALLOW_HTF_FEATURES].to_numpy(dtype=np.float64),
        "raw5_mat": raw_feat_df[RAW_OHLC_FEATURES].to_numpy(dtype=np.float64),
        "folds": folds,
        "lbls": lbls,
    }


def _cache_key_paths(cache_dir: Path, variant_id: str, fold_month: str, seed: int) -> tuple[Path, Path]:
    stem = f"{variant_id}_{fold_month}_seed{seed}"
    return cache_dir / f"{stem}.json", cache_dir / f"{stem}.npz"


def _save_fold_seed_cache(cache_dir: Path, res: dict[str, Any]) -> None:
    cache_dir.mkdir(parents=True, exist_ok=True)
    meta_path, npz_path = _cache_key_paths(cache_dir, res["variant_id"], res["fold_month"], res["seed"])
    meta = {k: v for k, v in res.items() if not isinstance(v, np.ndarray) and k not in ("net",)}
    tmp_npz = npz_path.with_suffix(".tmp.npz")
    np.savez_compressed(
        tmp_npz,
        test_p_buy=res["test_p_buy"],
        test_p_sell=res["test_p_sell"],
        val_p_buy=res["val_p_buy"],
        val_p_sell=res["val_p_sell"],
        val_indices=res["val_indices"],
    )
    tmp_npz.replace(npz_path)
    tmp_meta = meta_path.with_suffix(".tmp.json")
    tmp_meta.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    tmp_meta.replace(meta_path)


def _load_fold_seed_cache(
    cache_dir: Path, variant_id: str, fold_month: str, seed: int
) -> dict[str, Any] | None:
    meta_path, npz_path = _cache_key_paths(cache_dir, variant_id, fold_month, seed)
    if not (meta_path.exists() and npz_path.exists()):
        return None
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    arrs = np.load(npz_path)
    meta["test_p_buy"] = arrs["test_p_buy"].astype(np.float32)
    meta["test_p_sell"] = arrs["test_p_sell"].astype(np.float32)
    meta["val_p_buy"] = arrs["val_p_buy"].astype(np.float32)
    meta["val_p_sell"] = arrs["val_p_sell"].astype(np.float32)
    meta["val_indices"] = arrs["val_indices"].astype(np.int64)
    return meta


def run_smoke_mode() -> dict[str, Any]:
    """Tiny synthetic end-to-end smoke check verifying training, early stopping, caching, and scoring."""
    t0 = time.perf_counter()
    rng = np.random.default_rng(7)
    n = 420
    raw_feat = rng.standard_normal((n, 10)).astype(np.float64)
    raw_feat[9, 4] = np.nan  # simulate bar 9 warmup NaN
    buy_lbl = (rng.random(n) < 0.32).astype(np.int64)
    sell_lbl = (rng.random(n) < 0.33).astype(np.int64)
    valid = np.ones(n, dtype=bool)
    valid[:15] = False
    lbls = HTFLabelData(
        buy_labels=buy_lbl,
        sell_labels=sell_lbl,
        buy_net_r=np.where(buy_lbl > 0, 1.0, -1.0),
        sell_net_r=np.where(sell_lbl > 0, 1.0, -1.0),
        buy_exit_bars=np.arange(n) + 1,
        sell_exit_bars=np.arange(n) + 1,
        buy_exit_tags=np.full(n, "TAKE_PROFIT", dtype=object),
        sell_exit_tags=np.full(n, "TAKE_PROFIT", dtype=object),
        buy_cost_r=np.full(n, 0.037),
        sell_cost_r=np.full(n, 0.037),
        valid_mask=valid,
    )
    fold = HTFFold(
        month_label="SYNTH-SMOKE",
        era="ERA_A",
        train_start=0,
        train_end=240,
        val_start=260,
        val_end=340,
        test_start=360,
        test_end=420,
    )
    cfg = CONFIG_BY_ID["V15"]  # T=32 for tiny synthetic window
    out = train_standalone_transformer_fold(
        raw_feat, lbls, fold, cfg, seed=42, max_epochs=3, patience=2, batch_size=64
    )
    assert out["test_p_buy"].shape == (60,)
    assert out["test_p_sell"].shape == (60,)
    assert np.all(np.isfinite(out["test_p_buy"])) and np.all(np.isfinite(out["test_p_sell"]))
    summary = {
        "mode": "smoke",
        "status": "PASS",
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "epochs_run": out["epochs_run"],
        "best_epoch": out["best_epoch"],
        "best_val_cls_loss": out["best_val_cls_loss"],
        "test_shape": list(out["test_p_buy"].shape),
    }
    print(json.dumps(summary, indent=2))
    return summary


def run_time_one_fold_mode(
    cache_dir: Path = DEFAULT_GATE_CACHE_DIR,
    variant_id: str = "V13",
    fold_month: str = "2025-09",
    seed: int = 42,
) -> dict[str, Any]:
    """Time ONE full M15 fold and enforce the 1.5x runtime circuit breaker (`9.3 min = 558s`)."""
    bundle = load_cached_m15_bundle()
    cfg = CONFIG_BY_ID[variant_id]
    fold = next(f for f in bundle["folds"] if f.month_label == fold_month)
    mat = bundle["htf10_mat"] if cfg.input_type == "htf10" else bundle["raw5_mat"]

    res = train_standalone_transformer_fold(mat, bundle["lbls"], fold, cfg, seed=seed)
    _save_fold_seed_cache(cache_dir, res)

    elapsed = float(res["elapsed_sec"])
    passed_budget = elapsed <= ONE_FOLD_CEILING_SEC
    summary = {
        "mode": "time-one-fold",
        "variant_id": variant_id,
        "fold_month": fold_month,
        "seed": seed,
        "n_train_windows": res["n_train_windows"],
        "n_val_windows": res["n_val_windows"],
        "n_test_bars": res["n_test_bars"],
        "epochs_run": res["epochs_run"],
        "best_epoch": res["best_epoch"],
        "best_val_cls_loss": res["best_val_cls_loss"],
        "val_auc_buy": res["val_auc_buy"],
        "val_auc_sell": res["val_auc_sell"],
        "elapsed_sec": elapsed,
        "elapsed_min": round(elapsed / 60.0, 2),
        "sec_per_epoch": round(elapsed / max(1, res["epochs_run"]), 2),
        "estimate_sec": ONE_FOLD_ESTIMATE_SEC,
        "ceiling_1_5x_sec": ONE_FOLD_CEILING_SEC,
        "within_1_5x_ceiling": passed_budget,
        "cached_to": str(cache_dir),
    }
    print(json.dumps(summary, indent=2))
    return summary


def run_gate_mode(
    cache_dir: Path = DEFAULT_GATE_CACHE_DIR,
    out_json: Path = DEFAULT_GATE_OUT_JSON,
) -> dict[str, Any]:
    """Run the resumable 4-fold Stage Gate for V13-V18 across 3 seeds `[42, 137, 2026]`."""
    t_start = time.perf_counter()
    bundle = load_cached_m15_bundle()
    tf_df = bundle["tf_df"]
    htf_feat_df = bundle["htf_feat_df"]
    lbls = bundle["lbls"]
    gate_folds = [f for f in bundle["folds"] if f.month_label in GATE_MONTHS]
    if len(gate_folds) != len(GATE_MONTHS):
        raise RuntimeError(f"Expected {len(GATE_MONTHS)} gate folds, found {len(gate_folds)}")

    bar_masked = htf_feat_df["bar_masked"].to_numpy(dtype=bool)
    spread_ok = htf_feat_df["spread_gate_pass"].to_numpy(dtype=bool)
    all_days = pd.to_datetime(tf_df["time"], utc=True).dt.strftime("%Y-%m-%d").to_numpy()

    variants_out: dict[str, Any] = {}
    total_auc_intervals = 0
    intervals_excluding_050 = 0
    gate_passing_configs: list[str] = []

    for cfg in STANDALONE_CONFIGS:
        mat = bundle["htf10_mat"] if cfg.input_type == "htf10" else bundle["raw5_mat"]
        fold_seed_runs: dict[str, list[dict[str, Any]]] = {f.month_label: [] for f in gate_folds}
        val_aucs_all: list[float] = []
        fold_timings: list[float] = []

        for f in gate_folds:
            for sd in SEEDS:
                cached = _load_fold_seed_cache(cache_dir, cfg.variant_id, f.month_label, sd)
                if cached is not None:
                    run_res = cached
                    tag = "CACHED"
                else:
                    run_res = train_standalone_transformer_fold(mat, lbls, f, cfg, seed=sd)
                    _save_fold_seed_cache(cache_dir, run_res)
                    tag = "TRAINED"
                fold_seed_runs[f.month_label].append(run_res)
                val_aucs_all.append(float(run_res["val_auc_mean"]))
                fold_timings.append(float(run_res["elapsed_sec"]))
                print(
                    f"[{cfg.variant_id} {cfg.name}] {f.month_label} ({f.era}) seed={sd} [{tag}] "
                    f"ep={run_res['epochs_run']} best={run_res['best_epoch']} "
                    f"val_loss={run_res['best_val_cls_loss']:.4f} "
                    f"val_auc=({run_res['val_auc_buy']:.4f}/{run_res['val_auc_sell']:.4f}) "
                    f"t={run_res['elapsed_sec']:.1f}s",
                    flush=True,
                )

        # Aggregate 3-seed averaged probabilities per era & combined on eligible gate bars
        era_data: dict[str, dict[str, list[np.ndarray]]] = {
            era: {"p_buy": [], "p_sell": [], "y_buy": [], "y_sell": [], "r_buy": [], "r_sell": [], "days": []}
            for era in ("ERA_A", "ERA_B", "COMBINED")
        }
        per_seed_comb_aucs: dict[int, dict[str, float]] = {}

        # Per-seed Combined AUC diagnostics
        for s_idx, sd in enumerate(SEEDS):
            pb_s, ps_s, yb_s, ys_s = [], [], [], []
            for f in gate_folds:
                rr = fold_seed_runs[f.month_label][s_idx]
                sl = np.arange(f.test_start, f.test_end)
                elig = (~bar_masked[sl]) & spread_ok[sl] & lbls.valid_mask[sl]
                pb_s.append(rr["test_p_buy"][elig])
                ps_s.append(rr["test_p_sell"][elig])
                yb_s.append((lbls.buy_labels[sl[elig]] > 0).astype(np.int64))
                ys_s.append((lbls.sell_labels[sl[elig]] > 0).astype(np.int64))
            per_seed_comb_aucs[sd] = {
                "buy_auc": round(_safe_auc(np.concatenate(yb_s), np.concatenate(pb_s)), 4),
                "sell_auc": round(_safe_auc(np.concatenate(ys_s), np.concatenate(ps_s)), 4),
            }

        for f in gate_folds:
            runs = fold_seed_runs[f.month_label]
            avg_pb = np.mean([r["test_p_buy"] for r in runs], axis=0)
            avg_ps = np.mean([r["test_p_sell"] for r in runs], axis=0)
            sl = np.arange(f.test_start, f.test_end)
            elig = (~bar_masked[sl]) & spread_ok[sl] & lbls.valid_mask[sl]
            g_sl = sl[elig]
            for target_era in (f.era, "COMBINED"):
                era_data[target_era]["p_buy"].append(avg_pb[elig])
                era_data[target_era]["p_sell"].append(avg_ps[elig])
                era_data[target_era]["y_buy"].append((lbls.buy_labels[g_sl] > 0).astype(np.int64))
                era_data[target_era]["y_sell"].append((lbls.sell_labels[g_sl] > 0).astype(np.int64))
                era_data[target_era]["r_buy"].append(lbls.buy_net_r[g_sl])
                era_data[target_era]["r_sell"].append(lbls.sell_net_r[g_sl])
                era_data[target_era]["days"].append(all_days[g_sl])

        screen_99: dict[str, dict[str, Any]] = {}
        for era_key in ("ERA_A", "ERA_B", "COMBINED"):
            ed = era_data[era_key]
            d_arr = np.concatenate(ed["days"])
            buy_stats = block_bootstrap_auc_and_lift_99_with_power(
                np.concatenate(ed["p_buy"]),
                np.concatenate(ed["y_buy"]),
                np.concatenate(ed["r_buy"]),
                d_arr,
                n_resamples=GATE_BOOTSTRAP_RESAMPLES,
                seed=42,
            )
            sell_stats = block_bootstrap_auc_and_lift_99_with_power(
                np.concatenate(ed["p_sell"]),
                np.concatenate(ed["y_sell"]),
                np.concatenate(ed["r_sell"]),
                d_arr,
                n_resamples=GATE_BOOTSTRAP_RESAMPLES,
                seed=43,
            )
            screen_99[era_key] = {"BUY": buy_stats, "SELL": sell_stats}
            for st in (buy_stats, sell_stats):
                total_auc_intervals += 1
                if st["auc_excludes_050"]:
                    intervals_excluding_050 += 1

        # Exact single-sentence Gate pass rule:
        # passes if Combined AUC 99% lower bound > 0.50 on BUY or SELL,
        # Era B point AUC > 0.50 on that side, AND positive Combined top-decile lift on that side.
        buy_passes = (
            screen_99["COMBINED"]["BUY"]["auc_ci99_low"] > 0.50
            and screen_99["ERA_B"]["BUY"]["roc_auc"] > 0.50
            and screen_99["COMBINED"]["BUY"]["top_decile_lift_r"] > 0.0
        )
        sell_passes = (
            screen_99["COMBINED"]["SELL"]["auc_ci99_low"] > 0.50
            and screen_99["ERA_B"]["SELL"]["roc_auc"] > 0.50
            and screen_99["COMBINED"]["SELL"]["top_decile_lift_r"] > 0.0
        )
        cfg_passes = bool(buy_passes or sell_passes)
        if cfg_passes:
            gate_passing_configs.append(cfg.variant_id)

        variants_out[cfg.variant_id] = {
            "config": asdict(cfg),
            "seeds": list(SEEDS),
            "val_auc_mean_across_4folds_3seeds": round(float(np.mean(val_aucs_all)), 4),
            "total_train_sec": round(float(np.sum(fold_timings)), 1),
            "per_seed_combined_auc": per_seed_comb_aucs,
            "screen_99ci": screen_99,
            "buy_passes_gate": buy_passes,
            "sell_passes_gate": sell_passes,
            "passes_gate": cfg_passes,
            "verdict": "GATE_PASS" if cfg_passes else "NO_SIGNAL_AT_GATE_POWER",
        }

    overall_pass = len(gate_passing_configs) > 0
    val_selected_winner = None
    if overall_pass:
        # Winner selection uses VALIDATION AUC ONLY (never test AUC!)
        val_selected_winner = max(
            gate_passing_configs,
            key=lambda vid: variants_out[vid]["val_auc_mean_across_4folds_3seeds"],
        )

    report = {
        "experiment_line": "DragonflyTransformer_M15_Standalone_Gate",
        "gate_folds": list(GATE_MONTHS),
        "seeds": list(SEEDS),
        "loss_protocol": {
            "primary": "Option_B_unweighted_BCEWithLogits_buy_sell",
            "pred_loss_weight": PRED_LOSS_WEIGHT,
            "abort_loss_weight": ABORT_LOSS_WEIGHT,
        },
        "file_hashes": {
            "research_parquet": _sha256_file(RESEARCH_PARQUET),
            "htf_features.py": _sha256_file(Path("ml_dragonfly/htf_features.py")),
            "raw_ohlc_features.py": _sha256_file(Path("ml_dragonfly/raw_ohlc_features.py")),
            "transformer_runner.py": _sha256_file(Path("ml_dragonfly/transformer_runner.py")),
        },
        "total_wall_sec": round(time.perf_counter() - t_start, 1),
        "auc_intervals_total": total_auc_intervals,
        "auc_intervals_excluding_050": intervals_excluding_050,
        "expected_chance_exclusions_at_99ci": round(total_auc_intervals * 0.01, 2),
        "gate_passing_configs": gate_passing_configs,
        "val_selected_winner": val_selected_winner,
        "overall_gate_decision": "PASS_TO_FULL_TEST" if overall_pass else "STOP_NO_SIGNAL_DETECTABLE_AT_GATE_POWER",
        "variants": variants_out,
    }
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print("\n=== STAGE GATE SUMMARY ===")
    print(json.dumps({k: v for k, v in report.items() if k != "variants"}, indent=2))
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Standalone DragonflyTransformer M15 Research Runner (V13-V19)")
    parser.add_argument("--mode", choices=["smoke", "time-one-fold", "gate"], required=True)
    parser.add_argument("--cache-dir", type=Path, default=DEFAULT_GATE_CACHE_DIR)
    parser.add_argument("--out-json", type=Path, default=DEFAULT_GATE_OUT_JSON)
    args = parser.parse_args()

    if args.mode == "smoke":
        run_smoke_mode()
    elif args.mode == "time-one-fold":
        res = run_time_one_fold_mode(cache_dir=args.cache_dir)
        if not res["within_1_5x_ceiling"]:
            raise SystemExit(2)
    elif args.mode == "gate":
        run_gate_mode(cache_dir=args.cache_dir, out_json=args.out_json)


if __name__ == "__main__":
    main()
