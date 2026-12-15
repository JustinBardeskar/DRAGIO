"""Online Experience Replay Specialist Fine-Tuner (`ml_dragonfly/online_learner.py`).

Adapts the trained LightGBM BUY & SELL Specialists directly from real live Demo wins & losses
in ~3-5 seconds (without retraining the slow PyTorch Transformer from scratch):
  - Live TP_HIT experiences are injected with 4.0x positive weight so winning patterns get reinforced.
  - Live SL_HIT experiences are injected with 4.0x negative weight (label=0 PERCH) so losing traps get suppressed.
  - Enforces a Validation Expectancy Safety Gate so online reinforcement can NEVER degrade the model.
"""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import lightgbm as lgb
import numpy as np

from ml_dragonfly.backtester import run_real_price_backtest
from ml_dragonfly.data_collector import load_candles_parquet
from ml_dragonfly.features import TSDN_FEATURE_NAMES, compute_meta_candidates, compute_tsdn_features
from ml_dragonfly.labeling import LABEL_PERCH, LABEL_STRIKE_BUY, LABEL_STRIKE_SELL, build_triple_barrier_labels
from ml_dragonfly.memory import ExperienceMemory
from ml_dragonfly.model import DragonflyEnsemble
from ml_dragonfly.trainer import _predict_slice_with_context, _probs_to_actions


def build_live_replay_meta_row(
    ensemble: DragonflyEnsemble,
    exp: dict[str, Any],
    *,
    default_surprise: float,
    default_gate: float,
) -> np.ndarray:
    """Build the 50-dim LightGBM meta-feature row [16-TSDN, 32-raw_norm, nn_surprise, cstmd1_gate].

    Never substitutes raw_norm[6] (Kalman spotlight surprise) into the Transformer surprise slot.
    """
    tsdn_v = np.asarray(exp["tsdn_vector"], dtype=np.float32)
    raw_norm = ensemble.normalize(np.asarray(exp["raw_features"], dtype=np.float32)[None, :])[0]

    raw_surp = exp.get("nn_surprise")
    try:
        surp = float(raw_surp) if raw_surp is not None and np.isfinite(float(raw_surp)) else float(default_surprise)
    except (TypeError, ValueError):
        surp = float(default_surprise)

    raw_gate = exp.get("cstmd1_gate")
    try:
        gate = float(raw_gate) if raw_gate is not None and np.isfinite(float(raw_gate)) else float(default_gate)
    except (TypeError, ValueError):
        gate = float(default_gate)

    return np.concatenate([tsdn_v, raw_norm, np.array([surp, gate], dtype=np.float32)])


def online_reinforce_specialists(
    *,
    symbol: str,
    memory: ExperienceMemory,
    model_dir: str | Path = "data/models",
    live_weight: float = 4.0,
    min_live_samples: int = 1,
    seed: int = 42,
) -> dict[str, Any]:
    """Fine-tune BUY/SELL LightGBM Specialists using cached historical M1 data + live TP/SL experiences."""
    sym = symbol.upper()
    ensemble = DragonflyEnsemble.load(model_dir, sym)
    df = load_candles_parquet(sym, "M1")
    if df.empty or len(df) < 300:
        return {"status": "SKIPPED", "reason": f"Insufficient cached M1 candles for {sym} ({len(df)})."}

    experiences = memory.list_experiences(instrument=sym, limit=250)
    usable = [
        e for e in experiences
        if isinstance(e.get("tsdn_vector"), list)
        and len(e["tsdn_vector"]) == 16
        and isinstance(e.get("raw_features"), list)
        and len(e["raw_features"]) == len(TSDN_FEATURE_NAMES)
        and str(e.get("outcome", "")).upper() in ("TP_HIT", "SL_HIT", "CF_TP_HIT", "CF_SL_HIT")
    ]
    if len(usable) < min_live_samples:
        return {
            "status": "SKIPPED",
            "reason": f"Need at least {min_live_samples} live/graded v5 experiences for {sym} (have {len(usable)}).",
            "live_samples_used": len(usable),
        }

    feat_df = compute_tsdn_features(df)
    meta_cands = compute_meta_candidates(feat_df, symbol=sym)
    horizon_bars = 48 if len(df) >= 1000 else 16
    labels, _ = build_triple_barrier_labels(
        df, feat_df, tp_atr_mult=2.4, sl_atr_mult=1.30, max_horizon_bars=horizon_bars, meta_candidates=meta_cands
    )
    feat_mat = feat_df[TSDN_FEATURE_NAMES].to_numpy(dtype=np.float32)

    n = len(df)
    purge = max(48, horizon_bars, 55 if n >= 5000 else 48)
    train_end = int(n * 0.70)
    val_start = train_end + purge
    val_end = int(n * 0.85)
    if val_end <= val_start:
        return {"status": "SKIPPED", "reason": f"Dataset too small ({n}) after >=48-bar purge gap."}

    # Evaluate BEFORE reinforcement on real Bid/Ask Validation (with causal context bars)
    val_pred_before = _predict_slice_with_context(ensemble, feat_mat, val_start, val_end)
    val_candles = df.iloc[val_start:val_end].reset_index(drop=True)
    val_feats = feat_df.iloc[val_start:val_end].reset_index(drop=True)
    val_cands = meta_cands[val_start:val_end]
    val_before = run_real_price_backtest(
        val_candles,
        val_feats,
        _probs_to_actions(
            val_pred_before["probs"],
            val_feats,
            ensemble.strike_threshold,
            val_cands,
            buy_threshold=ensemble.buy_threshold,
            sell_threshold=ensemble.sell_threshold,
        ),
        val_pred_before["expected_bars"],
    )

    # Compute frozen Transformer TSDN representations in batches on training split (no full 3D materialization)
    norm_train = ensemble.normalize(feat_mat[:train_end])
    end_idx = np.arange(ensemble.window_len - 1, len(norm_train), dtype=np.int64)
    nn_out = ensemble._forward_batched_indices(norm_train, end_idx, batch_size=256)
    base_meta_x = np.column_stack(
        [nn_out["tsdn_latent"], norm_train[end_idx], nn_out["surprise"][:, None], nn_out["cstmd1_gate"][:, None]]
    ).astype(np.float32)
    base_y = labels[end_idx]
    base_w = np.ones(len(end_idx), dtype=np.float32)
    base_mask = meta_cands[end_idx]
    default_nn_surprise = float(np.mean(nn_out["surprise"]))
    default_nn_gate = float(np.mean(nn_out["cstmd1_gate"]))

    # Build live Experience Replay rows (TP_HIT -> positive target; SL_HIT -> PERCH=0 negative target!)
    live_x_rows: list[np.ndarray] = []
    live_y_buy: list[int] = []
    live_y_sell: list[int] = []
    live_w_rows: list[float] = []
    tp_count = 0
    sl_count = 0

    for exp in usable:
        row_x = build_live_replay_meta_row(
            ensemble,
            exp,
            default_surprise=default_nn_surprise,
            default_gate=default_nn_gate,
        )
        side = str(exp.get("side", "BUY")).upper()
        outcome = str(exp.get("outcome", "")).upper()
        is_live = not outcome.startswith("CF_")
        w_eff = live_weight if is_live else max(1.5, live_weight * 0.45)

        if "TP" in outcome or float(exp.get("pnl_r", 0.0)) > 0.25:
            tp_count += 1
            live_y_buy.append(1 if side == "BUY" else 0)
            live_y_sell.append(1 if side == "SELL" else 0)
        else:
            sl_count += 1
            live_y_buy.append(0)
            live_y_sell.append(0)
        live_x_rows.append(row_x)
        live_w_rows.append(w_eff)

    lx = np.vstack(live_x_rows).astype(np.float32)
    lw = np.asarray(live_w_rows, dtype=np.float32)
    ly_b = np.asarray(live_y_buy, dtype=np.int32)
    ly_s = np.asarray(live_y_sell, dtype=np.int32)

    def _refit(target_class: int, live_targets: np.ndarray) -> lgb.Booster | None:
        sel = (base_mask == -1) | (base_mask == target_class)
        if int(np.sum(sel)) < 25:
            sel = np.ones(len(base_y), dtype=bool)
        bx = np.vstack([base_meta_x[sel], lx])
        by = np.concatenate([(base_y[sel] == target_class).astype(np.int32), live_targets])
        bw = np.concatenate([base_w[sel], lw])
        if len(np.unique(by)) < 2:
            return None
        ds = lgb.Dataset(bx, label=by, weight=bw, free_raw_data=False)
        return lgb.train(
            {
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
            },
            ds,
            num_boost_round=160,
        )

    old_buy, old_sell = ensemble.lgb_buy_model, ensemble.lgb_sell_model
    new_buy = _refit(LABEL_STRIKE_BUY, ly_b)
    new_sell = _refit(LABEL_STRIKE_SELL, ly_s)
    if new_buy is not None:
        ensemble.lgb_buy_model = new_buy
    if new_sell is not None:
        ensemble.lgb_sell_model = new_sell

    val_pred_after = _predict_slice_with_context(ensemble, feat_mat, val_start, val_end)
    val_after = run_real_price_backtest(
        val_candles,
        val_feats,
        _probs_to_actions(
            val_pred_after["probs"],
            val_feats,
            ensemble.strike_threshold,
            val_cands,
            buy_threshold=ensemble.buy_threshold,
            sell_threshold=ensemble.sell_threshold,
        ),
        val_pred_after["expected_bars"],
    )

    # Safety Gate: accept update ONLY if validation expectancy does not degrade
    accepted = val_after.expectancy_r >= val_before.expectancy_r
    if accepted:
        meta = dict(ensemble.metadata or {})
        meta["last_online_reinforced_at"] = datetime.now(timezone.utc).isoformat()
        meta["online_live_samples"] = len(usable)
        meta["online_tp_samples"] = tp_count
        meta["online_sl_samples"] = sl_count
        ensemble.save(model_dir, sym, metadata=meta)
    else:
        ensemble.lgb_buy_model, ensemble.lgb_sell_model = old_buy, old_sell

    return {
        "status": "REINFORCED" if accepted else "REJECTED_BY_VAL_GATE",
        "symbol": sym,
        "accepted": accepted,
        "live_samples_used": len(usable),
        "tp_samples": tp_count,
        "sl_samples": sl_count,
        "val_before": val_before.to_dict(),
        "val_after": val_after.to_dict(),
    }
