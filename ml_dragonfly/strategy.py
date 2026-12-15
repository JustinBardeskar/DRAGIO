"""Live DragonflyStrategy — connects DragonflyNet + CSTMD1 + Experience Memory to M1 candles."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from ml_dragonfly.data_collector import candles_to_dataframe
from ml_dragonfly.features import (
    TSDN_FEATURE_NAMES,
    DynamicRegimeParams,
    classify_dynamic_regime,
    classify_setup_archetype,
    compute_tsdn_features,
)
from ml_dragonfly.memory import ExperienceMemory
from ml_dragonfly.model import WINDOW_LEN, DragonflyEnsemble, FeatureVersionMismatchError
from ml_dragonfly.pattern_mastery import PatternMasteryEngine
from ml_dragonfly.sl_autopsy import evaluate_sl_prevention_guards
from trading_engine.models import (
    Candle,
    HeikinAshiCandle,
    InstrumentSpec,
    SignalDirection,
    TradeSignal,
    utc_now,
)
from trading_engine.storage import SQLiteStore
from trading_engine.strategy import Strategy


@dataclass
class DragonflySignalReport:
    """Full observable telemetry produced by DragonflyNet on the latest closed M1 candle."""

    signal: TradeSignal
    instrument: str
    timeframe: str
    model_loaded: bool
    regime: DynamicRegimeParams
    raw_probs: dict[str, float]
    adjusted_probs: dict[str, float]
    experience_adjustment: dict[str, Any]
    spotlight_surprise: float
    cstmd1_gate: float
    expected_abort_bars: int
    tsdn_features: dict[str, float]
    tsdn_latent: list[float]
    atr_14: float
    spread: float
    attn_weights: list[float] | None = None
    architecture: str = "DragonflyTransformer"
    counterfactuals_evaluated: int = 0
    sl_guard: dict[str, Any] | None = None
    active_strategy_blueprint: dict[str, Any] | None = None
    pattern_mastery: dict[str, Any] | None = None
    trading_mode: str = "ADAPTIVE_SNIPER"
    entry_tier: str = "PERCH"  # PERCH | LEARNING_PROBE | SNIPER_STRIKE

    def to_dict(self) -> dict[str, Any]:
        return {
            "signal": self.signal.model_dump(mode="json"),
            "instrument": self.instrument,
            "timeframe": self.timeframe,
            "model_loaded": self.model_loaded,
            "architecture": self.architecture,
            "trading_mode": self.trading_mode,
            "entry_tier": self.entry_tier,
            "regime": {
                "name": self.regime.regime,
                "tp_atr_mult": self.regime.tp_atr_mult,
                "sl_atr_mult": self.regime.sl_atr_mult,
                "fast_abort_bars": self.regime.fast_abort_bars,
                "min_strike_prob": self.regime.min_strike_prob,
                "cstmd1_gate_open": self.regime.cstmd1_gate_open,
                "reason": self.regime.reason,
            },
            "raw_probs": self.raw_probs,
            "adjusted_probs": self.adjusted_probs,
            "experience_adjustment": self.experience_adjustment,
            "spotlight_surprise": round(self.spotlight_surprise, 4),
            "cstmd1_gate": round(self.cstmd1_gate, 4),
            "expected_abort_bars": self.expected_abort_bars,
            "tsdn_features": {k: round(float(v), 4) for k, v in self.tsdn_features.items()},
            "tsdn_latent": self.tsdn_latent,
            "attn_weights": self.attn_weights or [],
            "atr_14": round(self.atr_14, 5),
            "spread": round(self.spread, 5),
            "counterfactuals_evaluated": self.counterfactuals_evaluated,
            "sl_guard": self.sl_guard or {},
            "active_strategy_blueprint": self.active_strategy_blueprint or {},
            "pattern_mastery": self.pattern_mastery or {},
        }


class DragonflyStrategy(Strategy):
    """Biomimetic M1 strategy powered by DragonflyNet + Experience Memory + Dynamic Regimes."""

    name = "dragonfly_m1_biomimetic"
    allowed_timeframes: tuple[str, ...] = ("M1",)

    def __init__(
        self,
        *,
        model_dir: str | Path = "data/models",
        memory: ExperienceMemory | None = None,
        store: SQLiteStore | None = None,
        pattern_mastery: PatternMasteryEngine | None = None,
        record_counterfactuals: bool = True,
        allow_live_probe_entries: bool = False,
    ) -> None:
        self.model_dir = Path(model_dir)
        self.memory = memory
        self.store = store
        self.pattern_mastery = pattern_mastery or (PatternMasteryEngine(store) if store is not None else None)
        self.record_counterfactuals = record_counterfactuals
        self.allow_live_probe_entries = bool(allow_live_probe_entries)
        self._models: dict[str, DragonflyEnsemble] = {}
        self.last_report: DragonflySignalReport | None = None

    def get_model(self, symbol: str) -> DragonflyEnsemble | None:
        sym = symbol.upper()
        if sym in self._models:
            return self._models[sym]
        try:
            loaded = DragonflyEnsemble.load(self.model_dir, sym)
            self._models[sym] = loaded
            return loaded
        except (FileNotFoundError, FeatureVersionMismatchError):
            return None

    def reload_model(self, symbol: str) -> DragonflyEnsemble | None:
        sym = symbol.upper()
        self._models.pop(sym, None)
        return self.get_model(sym)

    def evaluate_detailed(
        self,
        closed_candles: list[Candle],
        spec: InstrumentSpec,
    ) -> DragonflySignalReport:
        """Run full Dragonfly inference, update counterfactuals, and return signal + telemetry."""
        tf_guard = self.ensure_allowed_timeframe(closed_candles, spec)
        sym = closed_candles[-1].instrument.upper() if closed_candles else spec.instrument.upper()
        candle_time = closed_candles[-1].open_time if closed_candles else utc_now()

        if tf_guard is not None or len(closed_candles) < WINDOW_LEN:
            reason = (
                tf_guard.reason
                if tf_guard is not None
                else f"Warming up M1 window ({len(closed_candles)}/{WINDOW_LEN} closed bars)."
            )
            sig = TradeSignal(
                signal_id=f"{sym}:M1:{candle_time.isoformat()}:NO_TRADE",
                instrument=sym,
                timeframe="M1",
                direction=SignalDirection.NO_TRADE,
                candle_time=candle_time,
                reason=reason,
            )
            report = DragonflySignalReport(
                signal=sig,
                instrument=sym,
                timeframe="M1",
                model_loaded=self.get_model(sym) is not None,
                regime=DynamicRegimeParams("CHOP_PERCH", 1.5, 1.0, 6, 0.99, False, reason),
                raw_probs={"PERCH": 1.0, "STRIKE_BUY": 0.0, "STRIKE_SELL": 0.0},
                adjusted_probs={"PERCH": 1.0, "STRIKE_BUY": 0.0, "STRIKE_SELL": 0.0},
                experience_adjustment={"delta": 0.0, "matched_count": 0, "reason": "Warmup"},
                spotlight_surprise=0.0,
                cstmd1_gate=0.0,
                expected_abort_bars=6,
                tsdn_features={},
                tsdn_latent=[0.0] * 16,
                atr_14=0.0,
                spread=0.0,
            )
            self.last_report = report
            return report

        df = candles_to_dataframe(closed_candles)
        feat_df = compute_tsdn_features(df)
        latest_row = feat_df.iloc[-1]
        latest_bar = df.iloc[-1]
        regime = classify_dynamic_regime(latest_row)

        cf_eval_count = 0
        if self.memory is not None:
            on_shadow = (
                (lambda **kw: self.pattern_mastery.record_trade_outcome(is_shadow=True, **kw))
                if self.pattern_mastery is not None
                else None
            )
            cf_eval_count = self.memory.evaluate_pending_counterfactuals(sym, df, on_graded=on_shadow)

        raw_tsdn_dict = {name: float(latest_row[name]) for name in TSDN_FEATURE_NAMES}
        raw_tsdn_vec = [raw_tsdn_dict[name] for name in TSDN_FEATURE_NAMES]
        # v5: use M5 ATR for SL/TP/trailing scale (eliminates M1 wick stop-hunts & spread drag)
        atr_14 = max(float(latest_row.get("m5_atr_14", latest_row["atr_14"])), 1e-6)
        spread = float(latest_row["spread"])

        model = self.get_model(sym)
        if model is None:
            sig = TradeSignal(
                signal_id=f"{sym}:M1:{candle_time.isoformat()}:NO_TRADE",
                instrument=sym,
                timeframe="M1",
                direction=SignalDirection.NO_TRADE,
                candle_time=candle_time,
                reason=f"No trained DragonflyNet checkpoint for {sym} yet. Run walk-forward training first.",
            )
            report = DragonflySignalReport(
                signal=sig,
                instrument=sym,
                timeframe="M1",
                model_loaded=False,
                regime=regime,
                raw_probs={"PERCH": 1.0, "STRIKE_BUY": 0.0, "STRIKE_SELL": 0.0},
                adjusted_probs={"PERCH": 1.0, "STRIKE_BUY": 0.0, "STRIKE_SELL": 0.0},
                experience_adjustment={"delta": 0.0, "matched_count": 0, "reason": "Untrained"},
                spotlight_surprise=float(latest_row["spotlight_surprise"]),
                cstmd1_gate=0.0,
                expected_abort_bars=regime.fast_abort_bars,
                tsdn_features=raw_tsdn_dict,
                tsdn_latent=[0.0] * 16,
                atr_14=atr_14,
                spread=spread,
                counterfactuals_evaluated=cf_eval_count,
            )
            self.last_report = report
            return report

        feat_mat = feat_df[TSDN_FEATURE_NAMES].to_numpy(dtype=np.float32)
        pred = model.predict_latest(feat_mat)
        p_perch, p_buy, p_sell = pred.probs

        # Determine leading direction to query Experience Memory
        lead_side = "BUY" if p_buy >= p_sell else "SELL"
        mem_adj = (
            self.memory.compute_confidence_adjustment(
                instrument=sym,
                regime=regime.regime,
                side=lead_side,
                tsdn_vector=pred.tsdn_latent,
            )
            if self.memory is not None
            else {"delta": 0.0, "matched_count": 0, "avg_similarity": 0.0, "tp_rate": 0.0, "reason": "Memory disabled"}
        )

        trading_mode = "ADAPTIVE_SNIPER"
        meta_cand, setup_archetype = classify_setup_archetype(latest_row, symbol=sym)

        # Evaluate Live Pattern Mastery Score (0-100): boosts proven winners, auto-mutes < 25 & enforces SL cooldown
        mastery_eval = (
            self.pattern_mastery.evaluate_pattern(
                instrument=sym,
                archetype=setup_archetype,
                regime=regime.regime,
                side=lead_side,
            )
            if self.pattern_mastery is not None
            else None
        )
        mastery_delta = float(mastery_eval.confidence_delta) if mastery_eval is not None else 0.0

        delta = float(mem_adj["delta"])
        total_delta = float(np.clip(delta + mastery_delta, -0.22, 0.22))
        adj_buy = float(np.clip(p_buy + (total_delta if lead_side == "BUY" else 0.0), 0.0, 0.99))
        adj_sell = float(np.clip(p_sell + (total_delta if lead_side == "SELL" else 0.0), 0.0, 0.99))
        adj_perch = max(0.0, 1.0 - max(adj_buy, adj_sell))

        # Unified Adaptive Sniper Thresholds:
        # 1. Full SNIPER_STRIKE: beats walk-forward calibrated thresholds (e.g. BUY >= 0.52 / SELL >= 0.56) -> full Mastery risk (0.50% -> 2.00%)
        # 2. Small LEARNING_PROBE: promising M5/H1 aligned setup (>= 0.34, margin >= 0.06, Mastery >= 40) -> capped micro-probe (<= 0.50% risk)
        # 3. Silent Shadow Practice: medium setups (0.22 - 0.33) -> $0 risk counterfactual grading to learn & rehabilitate muted patterns!
        buy_thr = max(float(getattr(model, "buy_threshold", model.strike_threshold)), 0.30)
        sell_thr = max(float(getattr(model, "sell_threshold", model.strike_threshold)), 0.30)
        dir_margin = 0.04
        eff_threshold = buy_thr if lead_side == "BUY" else sell_thr
        abort_bars = int(np.clip(round(0.35 * pred.expected_abort_bars + 0.65 * regime.fast_abort_bars), 18, 60))

        # Active SL Post-Mortem Guard (never repeat saved SL mistakes!)
        active_lessons = (
            self.store.list_sl_lessons(instrument=sym, active_only=True, limit=40)
            if self.store is not None
            else []
        )
        lead_prob = adj_buy if lead_side == "BUY" else adj_sell
        sl_guard = evaluate_sl_prevention_guards(
            lessons=active_lessons,
            regime=regime.regime,
            side=lead_side,
            tsdn_features=raw_tsdn_dict,
            tsdn_vector=pred.tsdn_latent,
            confidence=lead_prob,
            base_threshold=eff_threshold,
            spotlight_surprise=pred.spotlight_surprise,
        )
        eff_sl_mult = min(2.0, round(regime.sl_atr_mult + float(sl_guard.get("sl_atr_bump", 0.0)), 2))
        eff_buy_thr = min(0.85, round(buy_thr + float(sl_guard.get("threshold_bump", 0.0)), 2))
        eff_sell_thr = min(0.85, round(sell_thr + float(sl_guard.get("threshold_bump", 0.0)), 2))
        eff_threshold_final = eff_buy_thr if lead_side == "BUY" else eff_sell_thr

        # Small Learning Probe qualifier (strictly aligned with M5+H1 momentum, Mastery >= 40, clean spread)
        probe_buy = False
        probe_sell = False
        if (
            meta_cand != 0
            and regime.cstmd1_gate_open
            and (mastery_eval is None or (mastery_eval.allowed and mastery_eval.score >= 40.0))
        ):
            m5_stack = float(raw_tsdn_dict.get("m5_ema_stack", 0.0))
            m5_wick = float(raw_tsdn_dict.get("m5_ha_wick_conviction", 0.0))
            h1_tr = float(raw_tsdn_dict.get("h1_ema_trend", 0.0))
            sp_m5 = spread / atr_14
            probe_floor = min(0.34 + float(sl_guard.get("threshold_bump", 0.0)), eff_threshold_final)
            if sp_m5 <= 0.16:
                if (
                    adj_buy >= probe_floor
                    and adj_buy >= adj_sell + 0.06
                    and m5_stack >= 0.15
                    and h1_tr >= -0.10
                ) or (m5_stack >= 0.35 and m5_wick >= 0.70 and h1_tr >= 0.25 and adj_buy >= 0.20 and adj_buy > adj_sell):
                    probe_buy = True
                elif (
                    adj_sell >= probe_floor
                    and adj_sell >= adj_buy + 0.06
                    and m5_stack <= -0.15
                    and h1_tr <= 0.10
                ) or (m5_stack <= -0.35 and m5_wick <= -0.70 and h1_tr <= -0.25 and adj_sell >= 0.20 and adj_sell > adj_buy):
                    probe_sell = True

        bid_px = float(latest_bar["close"])
        ask_px = float(latest_bar["ask_close"])
        digits = spec.point_digits

        direction = SignalDirection.NO_TRADE
        entry_tier = "PERCH"
        entry_px: float | None = None
        sl_px: float | None = None
        tp_px: float | None = None
        reason = regime.reason

        sniper_buy = meta_cand in (-1, 1) and adj_buy >= eff_buy_thr and adj_buy >= adj_sell + dir_margin
        sniper_sell = meta_cand in (-1, 2) and adj_sell >= eff_sell_thr and adj_sell >= adj_buy + dir_margin
        live_probe_buy = probe_buy and self.allow_live_probe_entries
        live_probe_sell = probe_sell and self.allow_live_probe_entries

        if meta_cand == 0 and not regime.cstmd1_gate_open:
            reason = regime.reason
        elif meta_cand == 0:
            reason = (
                f"PERCH (Adaptive Sniper): waiting for clean M5+M1 physics "
                f"(regime={regime.regime}, BUY={adj_buy:.2f}/{eff_buy_thr:.2f}, SELL={adj_sell:.2f}/{eff_sell_thr:.2f})."
            )
        elif mastery_eval is not None and not mastery_eval.allowed:
            reason = f"PERCH (Adaptive Sniper): {mastery_eval.reason}"
        elif sniper_buy or live_probe_buy:
            if sl_guard["blocked"]:
                reason = sl_guard["reason"]
                if self.store is not None and sl_guard.get("matched_lesson_id"):
                    self.store.increment_sl_lesson_prevented(int(sl_guard["matched_lesson_id"]))
            else:
                direction = SignalDirection.BUY
                entry_tier = "SNIPER_STRIKE" if sniper_buy else "LEARNING_PROBE"
                entry_px = round(ask_px, digits)
                sl_px = round(entry_px - eff_sl_mult * atr_14, digits)
                tp_px = round(entry_px + regime.tp_atr_mult * atr_14, digits)
                m_txt = f", Mastery={mastery_eval.score:.0f}/100 ({mastery_eval.tier})" if mastery_eval else ""
                reason = (
                    f"Adaptive Sniper [{entry_tier}] BUY [{setup_archetype}]: P={adj_buy:.2f} vs {eff_buy_thr:.2f} "
                    f"(raw={p_buy:.2f}, mem={total_delta:+.3f}{m_txt}, M5_ATR={atr_14:.2f}, TP={regime.tp_atr_mult}x / SL={eff_sl_mult}x, abort={abort_bars}m)."
                )
        elif sniper_sell or live_probe_sell:
            if sl_guard["blocked"]:
                reason = sl_guard["reason"]
                if self.store is not None and sl_guard.get("matched_lesson_id"):
                    self.store.increment_sl_lesson_prevented(int(sl_guard["matched_lesson_id"]))
            else:
                direction = SignalDirection.SELL
                entry_tier = "SNIPER_STRIKE" if sniper_sell else "LEARNING_PROBE"
                entry_px = round(bid_px, digits)
                sl_px = round(entry_px + eff_sl_mult * atr_14, digits)
                tp_px = round(entry_px - regime.tp_atr_mult * atr_14, digits)
                m_txt = f", Mastery={mastery_eval.score:.0f}/100 ({mastery_eval.tier})" if mastery_eval else ""
                reason = (
                    f"Adaptive Sniper [{entry_tier}] SELL [{setup_archetype}]: P={adj_sell:.2f} vs {eff_sell_thr:.2f} "
                    f"(raw={p_sell:.2f}, mem={total_delta:+.3f}{m_txt}, M5_ATR={atr_14:.2f}, TP={regime.tp_atr_mult}x / SL={eff_sl_mult}x, abort={abort_bars}m)."
                )
        elif (probe_buy or probe_sell) and not self.allow_live_probe_entries:
            probe_side = "BUY" if probe_buy else "SELL"
            probe_p = adj_buy if probe_buy else adj_sell
            entry_tier = "SHADOW_PROBE"
            reason = (
                f"SHADOW_PROBE (research mode: allow_live_probe_entries=False): {probe_side} probe [{setup_archetype}] "
                f"P={probe_p:.2f} below Sniper threshold {eff_threshold_final:.2f} — no live order."
            )
        else:
            best_p = max(adj_buy, adj_sell)
            reason = (
                f"PERCH [Adaptive Sniper · {setup_archetype}]: confidence {best_p:.2f} below {lead_side} Sniper threshold "
                f"{eff_threshold_final:.2f} (regime={regime.regime}, mem={total_delta:+.3f})."
            )

        # Continuous live shadow-learning: even while perched (below threshold or off-session),
        # shadow-test every directional candidate >= 0.22 (max once per 5m) and grade against real future M1 bars!
        best_p_shadow = max(adj_buy, adj_sell)
        if (
            direction == SignalDirection.NO_TRADE
            and self.record_counterfactuals
            and self.memory is not None
            and best_p_shadow >= 0.22
            and abs(adj_buy - adj_sell) >= 0.03
            and regime.cstmd1_gate_open
            and (candle_time.minute % 5 == 0)
        ):
            cf_entry = round(ask_px if lead_side == "BUY" else bid_px, digits)
            cf_sl = round(
                cf_entry - eff_sl_mult * atr_14
                if lead_side == "BUY"
                else cf_entry + eff_sl_mult * atr_14,
                digits,
            )
            cf_tp = round(
                cf_entry + regime.tp_atr_mult * atr_14
                if lead_side == "BUY"
                else cf_entry - regime.tp_atr_mult * atr_14,
                digits,
            )
            self.memory.record_counterfactual(
                candle_time=candle_time,
                instrument=sym,
                regime=regime.regime,
                side=lead_side,
                entry_price=cf_entry,
                tp_price=cf_tp,
                sl_price=cf_sl,
                abort_bars=abort_bars,
                skip_reason=f"shadow_{setup_archetype.lower()}_{best_p_shadow:.2f}",
                tsdn_vector=pred.tsdn_latent,
                raw_features=raw_tsdn_vec,
            )

        strategy_blueprint = {
            "strategy_name": f"Adaptive Sniper · {regime.regime.replace('_', ' ').title()} · {setup_archetype.replace('_', ' ').title()} ({sym} M1)",
            "trading_mode": trading_mode,
            "entry_tier": entry_tier,
            "allow_live_probe_entries": self.allow_live_probe_entries,
            "regime": regime.regime,
            "setup_archetype": setup_archetype,
            "cstmd1_gate_open": regime.cstmd1_gate_open or meta_cand != 0,
            "lead_direction": lead_side,
            "lead_confidence": round(lead_prob, 3),
            "strike_threshold": eff_threshold_final,
            "buy_threshold": eff_buy_thr,
            "sell_threshold": eff_sell_thr,
            "tp_atr_mult": regime.tp_atr_mult,
            "sl_atr_mult": eff_sl_mult,
            "fast_abort_bars": abort_bars,
            "atr_14": round(atr_14, digits),
            "spread_to_atr": round(float(raw_tsdn_dict.get("spread_to_atr", 0.0)), 3),
            "efficiency": round(float(raw_tsdn_dict.get("trajectory_efficiency", 0.0)), 3),
            "active_sl_lessons": len(active_lessons),
            "sl_guard_blocked": bool(sl_guard["blocked"]),
            "pattern_mastery": mastery_eval.to_dict() if mastery_eval is not None else {},
            "selection_reason": regime.reason,
        }

        sig = TradeSignal(
            signal_id=f"{sym}:M1:{candle_time.isoformat()}:{direction.value}",
            instrument=sym,
            timeframe="M1",
            direction=direction,
            candle_time=candle_time,
            entry_price=entry_px,
            stop_loss=sl_px,
            take_profit=tp_px,
            reason=reason,
        )
        report = DragonflySignalReport(
            signal=sig,
            instrument=sym,
            timeframe="M1",
            model_loaded=True,
            regime=regime,
            raw_probs={"PERCH": round(p_perch, 4), "STRIKE_BUY": round(p_buy, 4), "STRIKE_SELL": round(p_sell, 4)},
            adjusted_probs={
                "PERCH": round(adj_perch, 4),
                "STRIKE_BUY": round(adj_buy, 4),
                "STRIKE_SELL": round(adj_sell, 4),
            },
            experience_adjustment=mem_adj,
            spotlight_surprise=pred.spotlight_surprise,
            cstmd1_gate=pred.cstmd1_gate,
            expected_abort_bars=abort_bars,
            tsdn_features=raw_tsdn_dict,
            tsdn_latent=pred.tsdn_latent,
            attn_weights=pred.attn_weights,
            architecture=str((model.metadata.get("train_stats") or {}).get("architecture", "DragonflyTransformer")),
            atr_14=atr_14,
            spread=spread,
            counterfactuals_evaluated=cf_eval_count,
            sl_guard=sl_guard,
            active_strategy_blueprint=strategy_blueprint,
            pattern_mastery=mastery_eval.to_dict() if mastery_eval is not None else {},
            trading_mode=trading_mode,
            entry_tier=entry_tier,
        )
        self.last_report = report
        return report

    def evaluate(
        self,
        closed_candles: list[Candle],
        ha_candles: list[HeikinAshiCandle],
        spec: InstrumentSpec,
    ) -> TradeSignal:
        return self.evaluate_detailed(closed_candles, spec).signal
