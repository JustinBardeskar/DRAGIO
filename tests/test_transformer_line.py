"""Tests for the Standalone DragonflyTransformer Research Line (V13-V19, M15).

Covers every required pre-run gate test:
  1. Exact causal truncation invariance for ALL THREE input builders
     (`compute_tsdn_features`, `build_htf_dataset`, `build_raw_ohlc_features`)
     AND `DragonflyTransformer` / `CachedMaskDragonflyTransformer` forward pass.
  2. Speedup parity tests at stated tolerances:
     - `build_cached_windows` vs `_gather_window_batch` (exact `0.0`).
     - `CachedMaskDragonflyTransformer` vs `DragonflyTransformer` (exact `0.0`).
     - `torch.inference_mode()` `batch_size=512` vs `torch.no_grad()` `batch_size=128` (`<= 1e-6`).
  3. Seed determinism test (identical seed -> bit-exact validation loss and test probs).
  4. Option B loss & `abort_loss_weight == 0.0` gradient check + finite unmasked train-only scaler.
  5. Pre-registration constants & config budget invariants.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import torch

from ml_dragonfly.features import TSDN_FEATURE_NAMES, compute_tsdn_features
from ml_dragonfly.htf_features import B_SHALLOW_HTF_FEATURES, build_htf_dataset
from ml_dragonfly.model import DragonflyTransformer, _gather_window_batch
from ml_dragonfly.raw_ohlc_features import RAW_OHLC_FEATURES, build_raw_ohlc_features
from ml_dragonfly.stage32_runner import HTFFold, HTFLabelData
from ml_dragonfly.transformer_runner import (
    ABORT_LOSS_WEIGHT,
    CONFIG_BY_ID,
    CUMULATIVE_FAMILY_SIZE,
    GATE_MONTHS,
    PRED_LOSS_WEIGHT,
    SEEDS,
    STANDALONE_CONFIGS,
    CachedMaskDragonflyTransformer,
    apply_causal_scaler,
    build_cached_windows,
    compute_option_b_loss,
    fit_causal_scaler,
    infer_standalone_windows,
    set_deterministic_seed,
    train_standalone_transformer_fold,
)


def _make_synthetic_m1(n_bars: int = 1800, seed: int = 123) -> pd.DataFrame:
    """Create realistic synthetic M1 Bid/Ask candles starting Monday 2025-06-02 00:00 UTC."""
    rng = np.random.default_rng(seed)
    times = pd.date_range("2025-06-02T00:00:00Z", periods=n_bars, freq="1min")
    steps = rng.normal(0.0, 0.45, size=n_bars)
    close = 3300.0 + np.cumsum(steps)
    open_ = np.concatenate(([close[0]], close[:-1]))
    high = np.maximum(open_, close) + np.abs(rng.normal(0.25, 0.15, size=n_bars))
    low = np.minimum(open_, close) - np.abs(rng.normal(0.25, 0.15, size=n_bars))
    spread = rng.uniform(0.20, 0.30, size=n_bars)
    vol = rng.integers(30, 500, size=n_bars).astype(np.float64)
    return pd.DataFrame(
        {
            "time": times,
            "open": open_,
            "high": high,
            "low": low,
            "close": close,
            "ask_open": open_ + spread,
            "ask_high": high + spread,
            "ask_low": low + spread,
            "ask_close": close + spread,
            "volume": vol,
        }
    )


def test_truncation_invariance_all_three_builders_and_forward_pass() -> None:
    """Deleting all M1 data strictly after `t + bar_min` must NOT change features or Transformer outputs at `t`."""
    m1_full = _make_synthetic_m1(n_bars=1800, seed=77)

    # 1) M1 32-feature builder (`compute_tsdn_features`)
    f_m1_full = compute_tsdn_features(m1_full)
    m1_cut = 1400  # keep M1 bars [0..1400] (bar 1400 closes at t_1400 + 1min)
    f_m1_trunc = compute_tsdn_features(m1_full.iloc[: m1_cut + 1].copy())
    a_full = f_m1_full[TSDN_FEATURE_NAMES].iloc[m1_cut].to_numpy(dtype=np.float64)
    a_trunc = f_m1_trunc[TSDN_FEATURE_NAMES].iloc[m1_cut].to_numpy(dtype=np.float64)
    np.testing.assert_allclose(a_trunc, a_full, rtol=0.0, atol=1e-12)

    # 2) M15 10-feature builder (`build_htf_dataset`) & 3) M15 5-channel raw builder (`build_raw_ohlc_features`)
    tf_full, htf_full = build_htf_dataset(m1_full, "M15")
    _, raw_full = build_raw_ohlc_features(m1_full, "M15")

    bar_idx = 90  # M15 bar index (> 64 window bars)
    bar_close_time = tf_full["close_time"].iloc[bar_idx]
    m1_trunc = m1_full[m1_full["time"] < bar_close_time].copy().reset_index(drop=True)

    tf_tr, htf_tr = build_htf_dataset(m1_trunc, "M15")
    _, raw_tr = build_raw_ohlc_features(m1_trunc, "M15")

    assert tf_tr["time"].iloc[bar_idx] == tf_full["time"].iloc[bar_idx]
    np.testing.assert_allclose(
        htf_tr[B_SHALLOW_HTF_FEATURES].iloc[: bar_idx + 1].to_numpy(dtype=np.float64),
        htf_full[B_SHALLOW_HTF_FEATURES].iloc[: bar_idx + 1].to_numpy(dtype=np.float64),
        rtol=0.0,
        atol=1e-12,
    )
    np.testing.assert_allclose(
        raw_tr[RAW_OHLC_FEATURES].iloc[: bar_idx + 1].to_numpy(dtype=np.float64),
        raw_full[RAW_OHLC_FEATURES].iloc[: bar_idx + 1].to_numpy(dtype=np.float64),
        rtol=0.0,
        atol=1e-12,
    )

    # 4) Forward pass truncation invariance on BOTH htf10 and raw5 windows
    for cols, df_full_c, df_tr_c in [
        (B_SHALLOW_HTF_FEATURES, htf_full, htf_tr),
        (RAW_OHLC_FEATURES, raw_full, raw_tr),
    ]:
        set_deterministic_seed(42)
        net = CachedMaskDragonflyTransformer(n_features=len(cols), d_model=48, nhead=4, num_layers=2, dim_feedforward=96)
        net.eval()
        m_full = np.nan_to_num(df_full_c[cols].to_numpy(dtype=np.float32), nan=0.0)
        m_tr = np.nan_to_num(df_tr_c[cols].to_numpy(dtype=np.float32), nan=0.0)
        w_full = build_cached_windows(m_full, np.array([bar_idx], dtype=np.int64), window_len=64)
        w_tr = build_cached_windows(m_tr, np.array([bar_idx], dtype=np.int64), window_len=64)
        with torch.inference_mode():
            o_full = net(torch.from_numpy(w_full))
            o_tr = net(torch.from_numpy(w_tr))
        np.testing.assert_allclose(o_tr["logits"].numpy(), o_full["logits"].numpy(), rtol=0.0, atol=0.0)
        np.testing.assert_allclose(o_tr["tsdn_latent"].numpy(), o_full["tsdn_latent"].numpy(), rtol=0.0, atol=0.0)


def test_speedup_parity_windows_mask_and_inference_mode() -> None:
    """Verify all three speedups match baseline within stated tolerances (0.0, 0.0, <= 1e-6)."""
    rng = np.random.default_rng(19)
    norm_feat = rng.standard_normal((800, 10)).astype(np.float32)
    end_idx = np.arange(63, 575, dtype=np.int64)  # 512 windows

    # 1) Cached strided windows vs `_gather_window_batch` -> exact 0.0 diff
    w_ref = _gather_window_batch(norm_feat, end_idx, window_len=64)
    w_cached = build_cached_windows(norm_feat, end_idx, window_len=64)
    assert float(np.max(np.abs(w_cached - w_ref))) == 0.0

    # 2) Cached mask vs base DragonflyTransformer -> exact 0.0 diff
    set_deterministic_seed(99)
    base_net = DragonflyTransformer(n_features=10, d_model=48, nhead=4, num_layers=2, dim_feedforward=96)
    fast_net = CachedMaskDragonflyTransformer(n_features=10, d_model=48, nhead=4, num_layers=2, dim_feedforward=96)
    fast_net.load_state_dict(base_net.state_dict())
    base_net.eval()
    fast_net.eval()

    x_small = torch.from_numpy(w_ref[:32])
    with torch.no_grad():
        o_base = base_net(x_small)
        o_fast = fast_net(x_small)
    assert float(torch.max(torch.abs(o_base["logits"] - o_fast["logits"])).item()) == 0.0

    # 3) `torch.inference_mode()` batch_size=512 vs `torch.no_grad()` batch_size=128 -> <= 1e-6
    ref_logits_list = []
    with torch.no_grad():
        for s in range(0, len(w_ref), 128):
            ref_logits_list.append(base_net(torch.from_numpy(w_ref[s : s + 128]))["logits"].numpy())
    ref_logits = np.concatenate(ref_logits_list, axis=0)
    ref_pb = 1.0 / (1.0 + np.exp(-ref_logits[:, 1]))
    ref_ps = 1.0 / (1.0 + np.exp(-ref_logits[:, 2]))

    fast_out = infer_standalone_windows(fast_net, w_cached, batch_size=512)
    assert float(np.max(np.abs(fast_out["logits"] - ref_logits))) <= 1e-6
    assert float(np.max(np.abs(fast_out["p_buy"] - ref_pb))) <= 1e-6
    assert float(np.max(np.abs(fast_out["p_sell"] - ref_ps))) <= 1e-6


def test_seed_determinism_identical_runs() -> None:
    """Two standalone runs with the same seed produce identical validation loss and test probabilities."""
    rng = np.random.default_rng(5)
    n = 360
    raw_feat = rng.standard_normal((n, 10)).astype(np.float64)
    buy_lbl = (rng.random(n) < 0.35).astype(np.int64)
    sell_lbl = (rng.random(n) < 0.35).astype(np.int64)
    valid = np.ones(n, dtype=bool)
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
    fold = HTFFold("SYNTH-DET", "ERA_A", 0, 200, 220, 290, 310, 360)
    cfg = CONFIG_BY_ID["V15"]

    r1 = train_standalone_transformer_fold(raw_feat, lbls, fold, cfg, seed=137, max_epochs=3, patience=2, batch_size=64)
    r2 = train_standalone_transformer_fold(raw_feat, lbls, fold, cfg, seed=137, max_epochs=3, patience=2, batch_size=64)

    assert r1["best_val_cls_loss"] == r2["best_val_cls_loss"]
    assert r1["best_epoch"] == r2["best_epoch"]
    np.testing.assert_allclose(r1["test_p_buy"], r2["test_p_buy"], rtol=0.0, atol=0.0)
    np.testing.assert_allclose(r1["test_p_sell"], r2["test_p_sell"], rtol=0.0, atol=0.0)


def test_option_b_loss_zero_abort_grad_and_causal_scaler() -> None:
    """Option B BCE loss leaves fast_abort_head and PERCH logit untouched; scaler uses unmasked finite train only."""
    set_deterministic_seed(42)
    net = CachedMaskDragonflyTransformer(n_features=5, d_model=48, nhead=4, num_layers=2, dim_feedforward=96)
    xb = torch.randn(16, 32, 5)
    yb_b = torch.randint(0, 2, (16,)).float()
    yb_s = torch.randint(0, 2, (16,)).float()

    out = net(xb)
    loss, _ = compute_option_b_loss(out, xb, yb_b, yb_s)
    loss.backward()

    # fast_abort_head receives ZERO gradient (None)
    assert net.fast_abort_head.weight.grad is None
    assert net.fast_abort_head.bias.grad is None
    # PERCH logit row (index 0) receives exact 0.0 gradient; BUY/SELL rows (1, 2) receive non-zero gradient
    assert float(net.interception_head.weight.grad[0].abs().sum().item()) == 0.0
    assert float(net.interception_head.weight.grad[1].abs().sum().item()) > 0.0
    assert float(net.interception_head.weight.grad[2].abs().sum().item()) > 0.0
    assert float(net.predictive_head.weight.grad.abs().sum().item()) > 0.0

    # Causal scaler ignores masked rows, NaN warmup rows, and future rows beyond train_end
    mat = np.ones((100, 5), dtype=np.float64)
    mat[9, 2] = np.nan  # warmup NaN
    mat[50:60, :] = 9999.0  # masked train rows
    mat[70:, :] = -9999.0  # val/test rows (must NEVER leak!)
    valid = np.ones(100, dtype=bool)
    valid[50:60] = False

    mean, std = fit_causal_scaler(mat, 0, 70, valid)
    np.testing.assert_allclose(mean, np.ones(5, dtype=np.float32), atol=1e-5)
    normed = apply_causal_scaler(mat, mean, std)
    assert np.all(np.isfinite(normed))
    assert float(normed[9, 2]) == 0.0


def test_preregistration_constants() -> None:
    """Verify pinned budget, seeds, gate folds, and auxiliary weights match commit a4cde38."""
    assert len(STANDALONE_CONFIGS) == 6
    assert [c.variant_id for c in STANDALONE_CONFIGS] == ["V13", "V14", "V15", "V16", "V17", "V18"]
    assert CUMULATIVE_FAMILY_SIZE == 19
    assert SEEDS == (42, 137, 2026)
    assert GATE_MONTHS == ("2025-09", "2025-12", "2026-03", "2026-06")
    assert PRED_LOSS_WEIGHT == 0.15
    assert ABORT_LOSS_WEIGHT == 0.0
    assert CONFIG_BY_ID["V18"].input_type == "raw5"
    for vid in ("V13", "V14", "V15", "V16", "V17"):
        assert CONFIG_BY_ID[vid].input_type == "htf10"
