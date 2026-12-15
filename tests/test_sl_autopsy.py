"""Tests for Automated Stop-Loss Post-Mortem (`sl_autopsy`) & permanent mistake prevention."""

from __future__ import annotations

from pathlib import Path

from ml_dragonfly.sl_autopsy import evaluate_sl_prevention_guards, run_sl_autopsy
from trading_engine.storage import SQLiteStore


def test_sl_autopsy_detects_counter_h1_and_blocks_repeat(tmp_path: Path) -> None:
    store = SQLiteStore(tmp_path / "sl_test.db")
    vec = [0.25] * 16

    lesson = run_sl_autopsy(
        store,
        instrument="BTCUSD",
        regime="TIGHT_SCALP",
        side="BUY",
        entry_price=48000.0,
        sl_price=47950.0,
        pnl_r=-1.0,
        tsdn_features={"spread_to_atr": 0.15, "trajectory_efficiency": 0.60, "htf_m5_m15_alignment": -0.75, "ha_wick_conviction": 0.4},
        tsdn_vector=vec,
        h1_bias="strong_bearish",
        use_gemini=False,
    )
    assert lesson["id"] >= 1
    assert lesson["root_cause_code"] == "COUNTER_H1_TREND"
    assert lesson["prevention_rule"]["require_htf_alignment"] is True

    saved = store.list_sl_lessons("BTCUSD")
    assert len(saved) == 1

    # Trying a counter-HTF BUY again with a DIFFERENT vector must STILL be blocked by the saved rule!
    guard = evaluate_sl_prevention_guards(
        lessons=saved,
        regime="TIGHT_SCALP",
        side="BUY",
        tsdn_features={"spread_to_atr": 0.12, "trajectory_efficiency": 0.70, "htf_m5_m15_alignment": -0.50},
        tsdn_vector=[-0.5, 0.5] * 8,
        confidence=0.80,
        base_threshold=0.55,
        spotlight_surprise=0.5,
    )
    assert guard["blocked"] is True
    assert guard["root_cause"] == "COUNTER_H1_TREND"
    assert guard["matched_lesson_id"] == lesson["id"]


def test_sl_autopsy_detects_stop_hunt_and_widens_sl_buffer(tmp_path: Path) -> None:
    store = SQLiteStore(tmp_path / "sl_hunt.db")
    lesson = run_sl_autopsy(
        store,
        instrument="XAUUSD",
        regime="TRENDING_INTERCEPTION",
        side="BUY",
        entry_price=3700.0,
        sl_price=3696.0,
        tsdn_features={"spread_to_atr": 0.10, "trajectory_efficiency": 0.75, "htf_m5_m15_alignment": 0.8, "ha_wick_conviction": 0.7},
        tsdn_vector=[0.1, 0.2] * 8,
        h1_bias="bullish",
        post_sl_candles=[
            {"open": 3696.0, "high": 3702.0, "low": 3695.5, "close": 3701.0},
            {"open": 3701.0, "high": 3706.0, "low": 3700.5, "close": 3705.0},
        ],
        use_gemini=False,
    )
    assert lesson["root_cause_code"] == "PREMATURE_STOP_HUNT"
    assert lesson["prevention_rule"]["sl_atr_bump"] == 0.20

    # A fresh non-matching setup passes with the learned +0.20x ATR SL buffer
    saved = store.list_sl_lessons("XAUUSD")
    guard = evaluate_sl_prevention_guards(
        lessons=saved,
        regime="TRENDING_INTERCEPTION",
        side="BUY",
        tsdn_features={"spread_to_atr": 0.10, "trajectory_efficiency": 0.75, "htf_m5_m15_alignment": 0.8},
        tsdn_vector=[0.9, -0.4] * 8,
        confidence=0.78,
        base_threshold=0.55,
        spotlight_surprise=0.4,
    )
    assert guard["blocked"] is False
    assert guard["sl_atr_bump"] == 0.20


def test_sl_autopsy_blocks_identical_pattern_fingerprint(tmp_path: Path) -> None:
    store = SQLiteStore(tmp_path / "sl_vec.db")
    vec = [0.1, -0.3, 0.7, 0.2, -0.5, 0.4, 0.8, -0.1] * 2
    lesson = run_sl_autopsy(
        store,
        instrument="BTCUSD",
        regime="TIGHT_SCALP",
        side="SELL",
        entry_price=48000.0,
        sl_price=48050.0,
        tsdn_features={"spread_to_atr": 0.10, "trajectory_efficiency": 0.70, "htf_m5_m15_alignment": -0.5, "ha_wick_conviction": -0.6},
        tsdn_vector=vec,
        h1_bias="bearish",
        use_gemini=False,
    )
    assert lesson["root_cause_code"] == "PATTERN_TRAP"

    saved = store.list_sl_lessons("BTCUSD")
    guard = evaluate_sl_prevention_guards(
        lessons=saved,
        regime="TIGHT_SCALP",
        side="SELL",
        tsdn_features={"spread_to_atr": 0.10, "trajectory_efficiency": 0.70, "htf_m5_m15_alignment": -0.5},
        tsdn_vector=vec,
        confidence=0.90,
        base_threshold=0.55,
        spotlight_surprise=0.4,
    )
    assert guard["blocked"] is True
    store.increment_sl_lesson_prevented(lesson["id"])
    assert store.list_sl_lessons("BTCUSD")[0]["times_prevented"] == 1
