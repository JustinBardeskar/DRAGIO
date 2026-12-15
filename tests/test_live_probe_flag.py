"""Tests for allow_live_probe_entries flag (default False = research mode, shadow-only probes)."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone

import numpy as np

from ml_dragonfly.model import DragonflyPrediction
from ml_dragonfly.strategy import DragonflyStrategy
from trading_engine.config import Settings
from trading_engine.models import Candle, InstrumentSpec, SignalDirection


class _StubEnsemble:
    def __init__(self, probs: tuple[float, float, float], *, buy_thr: float = 0.56, sell_thr: float = 0.56) -> None:
        self._probs = probs
        self.strike_threshold = min(buy_thr, sell_thr)
        self.buy_threshold = buy_thr
        self.sell_threshold = sell_thr
        self.metadata: dict = {"train_stats": {"architecture": "StubEnsemble"}}

    def predict_latest(self, _feat_mat: np.ndarray) -> DragonflyPrediction:
        return DragonflyPrediction(
            probs=self._probs,
            expected_abort_bars=30.0,
            spotlight_surprise=0.4,
            cstmd1_gate=0.8,
            tsdn_latent=[0.1] * 16,
            attn_weights=[1.0 / 64.0] * 64,
        )


def _make_trending_candles(n: int = 120, direction: str = "UP") -> list[Candle]:
    """Generate clean directional M1 candles with tight spread so M5+H1 momentum aligns cleanly."""
    t0 = datetime(2026, 12, 14, 13, 0, tzinfo=timezone.utc)  # London/NY overlap
    step = 0.45 if direction == "UP" else -0.45
    price = 3700.0
    out: list[Candle] = []
    for i in range(n):
        o = price
        c = price + step
        if direction == "UP":
            h = c + 0.08
            lo = o - 0.02
        else:
            h = o + 0.02
            lo = c - 0.08
        sp = 0.12
        out.append(
            Candle(
                instrument="XAUUSD",
                timeframe="M1",
                open_time=t0 + timedelta(minutes=i),
                open=round(o, 3),
                high=round(h, 3),
                low=round(lo, 3),
                close=round(c, 3),
                ask_open=round(o + sp, 3),
                ask_high=round(h + sp, 3),
                ask_low=round(lo + sp, 3),
                ask_close=round(c + sp, 3),
                volume=100.0,
                is_closed=True,
            )
        )
        price = c
    return out


def _gold_spec() -> InstrumentSpec:
    return InstrumentSpec(
        instrument="XAUUSD",
        contract_size=100.0,
        volume_min=0.01,
        volume_max=100.0,
        volume_step=0.01,
        point_digits=3,
    )


def test_allow_live_probe_entries_defaults_to_research_mode() -> None:
    s = Settings(
        exn_api_key="",
        exn_private_key="",
        exn_account_id="",
        exn_discovery_base_url="",
        gemini_api_key="",
        advisory_provider="stub",
    )
    assert s.allow_live_probe_entries is False
    strat = DragonflyStrategy()
    assert strat.allow_live_probe_entries is False


def test_learning_probe_034_shadow_only_by_default_and_live_when_enabled() -> None:
    candles = _make_trending_candles(n=120, direction="UP")
    spec = _gold_spec()
    # P(BUY)=0.40 >= 0.34 probe floor, < 0.56 Sniper threshold
    stub = _StubEnsemble(probs=(0.55, 0.40, 0.05), buy_thr=0.56, sell_thr=0.56)

    # Default research mode (allow_live_probe_entries=False): NO_TRADE / SHADOW_PROBE
    strat_research = DragonflyStrategy(record_counterfactuals=False)
    strat_research._models["XAUUSD"] = stub
    rep_off = strat_research.evaluate_detailed(candles, spec)
    assert rep_off.signal.direction == SignalDirection.NO_TRADE
    assert rep_off.entry_tier == "SHADOW_PROBE"
    assert rep_off.active_strategy_blueprint["allow_live_probe_entries"] is False

    # Explicitly enabled (allow_live_probe_entries=True): BUY / LEARNING_PROBE
    strat_live = DragonflyStrategy(record_counterfactuals=False, allow_live_probe_entries=True)
    strat_live._models["XAUUSD"] = stub
    rep_on = strat_live.evaluate_detailed(candles, spec)
    assert rep_on.signal.direction == SignalDirection.BUY
    assert rep_on.entry_tier == "LEARNING_PROBE"
    assert rep_on.active_strategy_blueprint["allow_live_probe_entries"] is True


def test_momentum_probe_020_shadow_only_by_default_and_live_when_enabled() -> None:
    candles = _make_trending_candles(n=120, direction="DOWN")
    spec = _gold_spec()
    # P(SELL)=0.24 (< 0.34 floor, >= 0.20 momentum probe floor, strong M5+H1 downtrend)
    stub = _StubEnsemble(probs=(0.70, 0.06, 0.24), buy_thr=0.56, sell_thr=0.56)

    # Default research mode: NO_TRADE / SHADOW_PROBE
    strat_research = DragonflyStrategy(record_counterfactuals=False)
    strat_research._models["XAUUSD"] = stub
    rep_off = strat_research.evaluate_detailed(candles, spec)
    assert rep_off.signal.direction == SignalDirection.NO_TRADE
    assert rep_off.entry_tier == "SHADOW_PROBE"

    # Explicitly enabled: SELL / LEARNING_PROBE
    strat_live = DragonflyStrategy(record_counterfactuals=False, allow_live_probe_entries=True)
    strat_live._models["XAUUSD"] = stub
    rep_on = strat_live.evaluate_detailed(candles, spec)
    assert rep_on.signal.direction == SignalDirection.SELL
    assert rep_on.entry_tier == "LEARNING_PROBE"


def test_sniper_strike_still_fires_in_research_mode() -> None:
    candles = _make_trending_candles(n=120, direction="UP")
    spec = _gold_spec()
    # P(BUY)=0.68 >= 0.56 Sniper threshold
    stub = _StubEnsemble(probs=(0.27, 0.68, 0.05), buy_thr=0.56, sell_thr=0.56)

    strat_research = DragonflyStrategy(record_counterfactuals=False, allow_live_probe_entries=False)
    strat_research._models["XAUUSD"] = stub
    rep = strat_research.evaluate_detailed(candles, spec)
    assert rep.signal.direction == SignalDirection.BUY
    assert rep.entry_tier == "SNIPER_STRIKE"
