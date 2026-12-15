"""Tests for the Dragonfly Biomimetic ML pipeline, Experience Memory, WS M1 Builder, and Logical Brain."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from fastapi.testclient import TestClient

from ai_agent.agents.strategy_doctor import diagnose_strategy
from ai_agent.workflow import AdvisoryService
from backend.main import create_app
from ml_dragonfly.features import TSDN_FEATURE_NAMES, compute_tsdn_features, run_kalman_kinematics
from ml_dragonfly.labeling import build_triple_barrier_labels
from ml_dragonfly.memory import ExperienceMemory
from ml_dragonfly.model import DragonflyEnsemble, DragonflyTransformer
from ml_dragonfly.strategy import DragonflyStrategy
from ml_dragonfly.trainer import train_and_evaluate_walk_forward
from trading_engine.brokers.ws_bar_builder import LiveM1BarBuilder
from trading_engine.config import Settings
from trading_engine.models import AdviceAction, Candle, InstrumentSpec, Tick
from trading_engine.storage import SQLiteStore


def _synthetic_m1_df(n: int = 420) -> pd.DataFrame:
    rng = np.random.default_rng(7)
    t0 = datetime(2026, 12, 10, 0, 0, tzinfo=timezone.utc)
    # Create smooth trending waves + noise so both BUY and SELL triple barriers trigger
    t_axis = np.arange(n, dtype=np.float64)
    wave = 47800.0 + 180.0 * np.sin(t_axis / 18.0) + np.cumsum(rng.normal(0, 8.0, n))
    rows = []
    for i in range(n):
        o = wave[i - 1] if i > 0 else wave[i]
        c = wave[i]
        hi = max(o, c) + abs(float(rng.normal(10.0, 4.0)))
        lo = min(o, c) - abs(float(rng.normal(10.0, 4.0)))
        spread = 4.0
        rows.append(
            {
                "time": t0 + timedelta(minutes=i),
                "open": o,
                "high": hi,
                "low": lo,
                "close": c,
                "ask_open": o + spread,
                "ask_high": hi + spread,
                "ask_low": lo + spread,
                "ask_close": c + spread,
                "volume": float(rng.integers(50, 350)),
            }
        )
    return pd.DataFrame(rows)


def test_kalman_and_16_tsdn_features() -> None:
    df = _synthetic_m1_df(120)
    pos, vel, acc, surp = run_kalman_kinematics(df["close"].to_numpy())
    assert len(pos) == 120 and len(vel) == 120 and len(acc) == 120 and len(surp) == 120

    feats = compute_tsdn_features(df)
    assert len(TSDN_FEATURE_NAMES) == 32
    assert "m5_atr_14" in feats.columns
    for col in TSDN_FEATURE_NAMES:
        assert col in feats.columns
        assert not feats[col].isna().any()


def test_triple_barrier_labels_and_walk_forward_training(tmp_path: Path) -> None:
    df = _synthetic_m1_df(520)
    feats = compute_tsdn_features(df)
    labels, times = build_triple_barrier_labels(df, feats, tp_atr_mult=1.3, sl_atr_mult=1.0, max_horizon_bars=8)
    assert len(labels) == 520
    assert set(np.unique(labels)).issubset({0, 1, 2})

    report = train_and_evaluate_walk_forward(
        df, symbol="BTCUSD", model_dir=tmp_path / "models", epochs=4, force_promote=True
    )
    assert report["promoted"] is True
    assert report["checkpoint_path"] is not None

    loaded = DragonflyEnsemble.load(tmp_path / "models", "BTCUSD")
    pred = loaded.predict_latest(feats[TSDN_FEATURE_NAMES].to_numpy(dtype=np.float32))
    assert len(pred.tsdn_latent) == 16
    assert abs(sum(pred.probs) - 1.0) < 1e-3


def test_experience_memory_tp_boost_sl_penalty_and_counterfactuals(tmp_path: Path) -> None:
    mem = ExperienceMemory(tmp_path / "mem.db")
    base_vec = [0.8, 0.4, -0.2, 0.5] + [0.1] * 12

    # Record 5 TP_HIT experiences -> confidence should BOOST
    for _ in range(5):
        mem.record_experience(
            instrument="BTCUSD",
            regime="TRENDING_INTERCEPTION",
            side="BUY",
            outcome="TP_HIT",
            pnl_r=1.6,
            entry_price=47800.0,
            exit_price=47920.0,
            tsdn_vector=base_vec,
        )
    boost = mem.compute_confidence_adjustment(
        instrument="BTCUSD", regime="TRENDING_INTERCEPTION", side="BUY", tsdn_vector=base_vec
    )
    assert boost["delta"] > 0.0
    assert boost["delta"] <= 0.10
    assert boost["matched_count"] == 5

    # Separate regime bucket with SL_HITs -> confidence should PENALIZE
    for _ in range(5):
        mem.record_experience(
            instrument="BTCUSD",
            regime="TIGHT_SCALP",
            side="BUY",
            outcome="SL_HIT",
            pnl_r=-1.0,
            entry_price=47800.0,
            exit_price=47720.0,
            tsdn_vector=base_vec,
        )
    penalty = mem.compute_confidence_adjustment(
        instrument="BTCUSD", regime="TIGHT_SCALP", side="BUY", tsdn_vector=base_vec
    )
    assert penalty["delta"] < 0.0
    assert penalty["delta"] >= -0.15

    # Counterfactual evaluation against real future M1 candles
    df = _synthetic_m1_df(25)
    t0 = pd.to_datetime(df.iloc[0]["time"], utc=True).to_pydatetime()
    mem.record_counterfactual(
        candle_time=t0,
        instrument="BTCUSD",
        regime="TIGHT_SCALP",
        side="BUY",
        entry_price=float(df.iloc[0]["ask_close"]),
        tp_price=float(df.iloc[0]["ask_close"]) + 20.0,
        sl_price=float(df.iloc[0]["ask_close"]) - 20.0,
        abort_bars=6,
        skip_reason="perched_test",
        tsdn_vector=base_vec,
    )
    graded = mem.evaluate_pending_counterfactuals("BTCUSD", df)
    assert graded == 1
    assert mem.get_summary_stats("BTCUSD")["counterfactuals_evaluated"] == 1


def test_websocket_m1_bar_builder_emits_closed_bar_on_minute_rollover() -> None:
    builder = LiveM1BarBuilder()
    t0 = datetime(2026, 12, 13, 10, 0, 5, tzinfo=timezone.utc)
    assert builder.ingest_tick(Tick(instrument="BTCUSD", bid=47800.0, ask=47805.0, timestamp=t0)) is None
    assert (
        builder.ingest_tick(
            Tick(instrument="BTCUSD", bid=47820.0, ask=47825.0, timestamp=t0 + timedelta(seconds=30))
        )
        is None
    )
    closed = builder.ingest_tick(
        Tick(instrument="BTCUSD", bid=47815.0, ask=47820.0, timestamp=datetime(2026, 12, 13, 10, 1, 1, tzinfo=timezone.utc))
    )
    assert closed is not None
    assert closed.timeframe == "M1"
    assert closed.is_closed is True
    assert closed.open == 47800.0
    assert closed.high == 47820.0
    assert closed.ask_close == 47825.0


def test_langgraph_logical_brain_and_dragonfly_api_routes(tmp_path: Path) -> None:
    db_path = tmp_path / "df_api.db"
    store = SQLiteStore(db_path)
    mem = ExperienceMemory(db_path)
    advisor = AdvisoryService(store, advice_expiry_minutes=15, provider="stub")

    # Logical Brain rejects when spread_to_atr is too high
    adv_rej = advisor.run_once(
        instrument="BTCUSD",
        timeframe="M1",
        dragonfly_candidate={
            "direction": "BUY",
            "regime": {"name": "TIGHT_SCALP"},
            "spotlight_surprise": 0.5,
            "tsdn_features": {"htf_m5_m15_alignment": 1.0, "spread_to_atr": 0.80, "ha_wick_conviction": 0.9},
        },
    )
    assert adv_rej.action == AdviceAction.BLOCK

    # Logical Brain approves clean aligned setup
    adv_ok = advisor.run_once(
        instrument="BTCUSD",
        timeframe="M1",
        dragonfly_candidate={
            "direction": "BUY",
            "regime": {"name": "TRENDING_INTERCEPTION"},
            "spotlight_surprise": 0.4,
            "tsdn_features": {"htf_m5_m15_alignment": 1.0, "spread_to_atr": 0.12, "ha_wick_conviction": 0.85},
            "experience_adjustment": {"delta": 0.05, "matched_count": 4},
        },
    )
    assert adv_ok.action == AdviceAction.ALLOW

    # API status & feedback routes
    app = create_app(
        settings=Settings(sqlite_db_path=str(db_path), exn_api_key="", exn_private_key="", exn_account_id="", exn_discovery_base_url=""),
        store=store,
        advisory_service=advisor,
    )
    client = TestClient(app)
    assert client.get("/dragonfly/status?symbol=BTCUSD").status_code == 200
    r_fb = client.post(
        "/dragonfly/feedback",
        json={
            "symbol": "BTCUSD",
            "regime": "TIGHT_SCALP",
            "side": "BUY",
            "outcome": "TP_HIT",
            "pnl_r": 1.5,
            "entry_price": 47800.0,
            "exit_price": 47900.0,
            "tsdn_vector": [0.2] * 16,
        },
    )
    assert r_fb.status_code == 200
    assert r_fb.json()["stats"]["live_tp_hits"] == 1

    # 24/7 Live Prediction Loop ON / OFF + Kill Switch protection
    r_on = client.post("/dragonfly/live-loop", json={"enabled": True, "symbol": "BTCUSD"})
    assert r_on.status_code == 200
    assert r_on.json()["enabled"] is True
    assert r_on.json()["symbol"] == "BTCUSD"

    r_off = client.post("/dragonfly/live-loop", json={"enabled": False, "symbol": "BTCUSD"})
    assert r_off.status_code == 200
    assert r_off.json()["enabled"] is False

    # Kill switch blocks turning 24/7 live predictions ON
    client.post("/kill-switch", json={"active": True, "reason": "Test block"})
    assert client.post("/dragonfly/live-loop", json={"enabled": True, "symbol": "BTCUSD"}).status_code == 409

    # Strategy Doctor API endpoints
    r_diag = client.post("/dragonfly/diagnose", json={"symbol": "BTCUSD"})
    assert r_diag.status_code == 200
    assert r_diag.json()["health_status"] in ("HEALTHY", "CAUTION", "DEGRADED")
    assert client.get("/dragonfly/diagnosis?symbol=BTCUSD").json()["latest"] is not None


def test_dragonfly_transformer_strict_causal_mask_and_attention() -> None:
    import torch

    torch.manual_seed(0)
    net = DragonflyTransformer()
    net.eval()
    x1 = torch.randn(2, 64, len(TSDN_FEATURE_NAMES))
    x2 = x1.clone()
    # Perturb ONLY future bars 40..63
    x2[:, 40:, :] += 5.0

    with torch.no_grad():
        out1 = net(x1)
        out2 = net(x2)

    # Causal guarantee: predictions up to bar 39 must be IDENTICAL despite huge future perturbation
    diff = (out1["pred_next"][:, :39, :] - out2["pred_next"][:, :39, :]).abs().max().item()
    assert diff < 1e-5
    # CSTMD1 attention weights sum cleanly to 1.0 over 64 bars
    assert out1["attn_weights"].shape == (2, 64)
    assert torch.allclose(out1["attn_weights"].sum(dim=-1), torch.ones(2), atol=1e-4)


def test_strategy_doctor_detects_spread_counter_trend_chop_and_drift() -> None:
    # Build 6 losing trades exhibiting spread decay + counter-HTF + low efficiency
    bad_raw = [0.0] * len(TSDN_FEATURE_NAMES)
    idx = {name: i for i, name in enumerate(TSDN_FEATURE_NAMES)}
    bad_raw[idx["spread_to_atr"]] = 0.50
    bad_raw[idx["trajectory_efficiency"]] = 0.18
    bad_raw[idx["htf_m5_m15_alignment"]] = -1.0  # fighting bearish HTF on BUY

    losers = [
        {
            "side": "BUY",
            "outcome": "SL_HIT",
            "pnl_r": -1.0,
            "entry_price": 47800.0,
            "exit_price": 47750.0,
            "raw_features": bad_raw,
        }
        for _ in range(6)
    ]
    drifted_preds = [{"spotlight_surprise": 1.6} for _ in range(10)]
    meta = {"train_stats": {"train_surprise_mean": 0.5}}

    report = diagnose_strategy(
        symbol="BTCUSD",
        experiences=losers,
        recent_predictions=drifted_preds,
        model_metadata=meta,
    )
    codes = {c["code"] for c in report["root_causes"]}
    assert report["health_status"] == "DEGRADED"
    assert "SPREAD_DECAY" in codes
    assert "COUNTER_TREND_FIGHTING" in codes
    assert "CHOP_WHIPSAW" in codes
    assert "CONCEPT_DRIFT" in codes
    assert report["safe_adjustments"]["trigger_walk_forward_retrain"] is True
    assert report["safe_adjustments"]["recommended_risk_multiplier"] == 0.0
