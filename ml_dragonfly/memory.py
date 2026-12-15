"""Closed-Loop Experience Memory & Counterfactual Learning Store (SQLite WAL).

Fast Loop (instant after every closed trade):
- Stores the exact 16-neuron TSDN entry vector + regime bucket + real outcome (TP_HIT / SL_HIT / FAST_ABORT).
- On new candidates, computes cosine similarity against stored vectors in the SAME regime bucket:
  * Similar TP hits boost confidence (bounded up to +0.10).
  * Similar SL hits suppress confidence (bounded down to -0.15).

Counterfactual Loop (learning from skipped/perched trades):
- Logs skipped/rejected signals and evaluates them against future real Exness Bid/Ask candles
  to multiply learning feedback with zero demo/live risk.
"""

from __future__ import annotations

import json
import sqlite3
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator

import numpy as np
import pandas as pd


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


class ExperienceMemory:
    """SQLite-backed regime-scoped Experience Replay & Counterfactual Tracker."""

    def __init__(self, db_path: str | Path) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_tables()

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        conn = sqlite3.connect(str(self.db_path), timeout=30.0)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL;")
        conn.execute("PRAGMA busy_timeout=5000;")
        try:
            yield conn
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()

    def _init_tables(self) -> None:
        with self._connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS dragonfly_experiences (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    created_at TEXT NOT NULL,
                    instrument TEXT NOT NULL,
                    regime TEXT NOT NULL,
                    side TEXT NOT NULL,
                    outcome TEXT NOT NULL,
                    pnl_r REAL NOT NULL,
                    realized_pnl REAL NOT NULL DEFAULT 0.0,
                    entry_price REAL NOT NULL,
                    exit_price REAL NOT NULL,
                    source TEXT NOT NULL DEFAULT 'live_trade',
                    weight REAL NOT NULL DEFAULT 1.0,
                    tsdn_vector_json TEXT NOT NULL,
                    raw_features_json TEXT NOT NULL DEFAULT '[]',
                    notes TEXT NOT NULL DEFAULT ''
                );
                CREATE INDEX IF NOT EXISTS idx_exp_lookup
                    ON dragonfly_experiences (instrument, regime, side, created_at DESC);

                CREATE TABLE IF NOT EXISTS dragonfly_counterfactuals (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    created_at TEXT NOT NULL,
                    candle_time TEXT NOT NULL,
                    instrument TEXT NOT NULL,
                    regime TEXT NOT NULL,
                    side TEXT NOT NULL,
                    entry_price REAL NOT NULL,
                    tp_price REAL NOT NULL,
                    sl_price REAL NOT NULL,
                    abort_bars INTEGER NOT NULL,
                    skip_reason TEXT NOT NULL,
                    tsdn_vector_json TEXT NOT NULL,
                    raw_features_json TEXT NOT NULL DEFAULT '[]',
                    status TEXT NOT NULL DEFAULT 'PENDING',
                    evaluated_outcome TEXT,
                    evaluated_pnl_r REAL
                );
                CREATE INDEX IF NOT EXISTS idx_cf_status
                    ON dragonfly_counterfactuals (instrument, status, created_at DESC);
                """
            )

    # --- Fast Loop: Executed Trade Experiences ---

    def record_experience(
        self,
        *,
        instrument: str,
        regime: str,
        side: str,
        outcome: str,
        pnl_r: float,
        entry_price: float,
        exit_price: float,
        tsdn_vector: list[float],
        raw_features: list[float] | None = None,
        realized_pnl: float = 0.0,
        source: str = "live_trade",
        weight: float = 1.0,
        notes: str = "",
    ) -> int:
        with self._connect() as conn:
            cur = conn.execute(
                """
                INSERT INTO dragonfly_experiences (
                    created_at, instrument, regime, side, outcome, pnl_r, realized_pnl,
                    entry_price, exit_price, source, weight, tsdn_vector_json, raw_features_json, notes
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    _now_iso(),
                    instrument.upper(),
                    regime,
                    side.upper(),
                    outcome.upper(),
                    float(pnl_r),
                    float(realized_pnl),
                    float(entry_price),
                    float(exit_price),
                    source,
                    float(weight),
                    json.dumps([float(v) for v in tsdn_vector]),
                    json.dumps([float(v) for v in (raw_features or [])]),
                    notes,
                ),
            )
            return int(cur.lastrowid)

    def compute_confidence_adjustment(
        self,
        *,
        instrument: str,
        regime: str,
        side: str,
        tsdn_vector: list[float],
        min_similarity: float = 0.55,
        top_k: int = 12,
        max_boost: float = 0.10,
        max_penalty: float = 0.15,
    ) -> dict[str, Any]:
        """Compute bounded confidence boost/penalty from cosine-similar past trades in this regime."""
        query = np.asarray(tsdn_vector, dtype=np.float64)
        q_norm = float(np.linalg.norm(query))
        if q_norm < 1e-8:
            return {
                "delta": 0.0,
                "matched_count": 0,
                "avg_similarity": 0.0,
                "tp_rate": 0.0,
                "reason": "Empty TSDN vector; neutral confidence.",
            }

        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT outcome, pnl_r, weight, tsdn_vector_json
                FROM dragonfly_experiences
                WHERE instrument = ? AND regime = ? AND side = ?
                ORDER BY created_at DESC, id DESC
                LIMIT 200
                """,
                (instrument.upper(), regime, side.upper()),
            ).fetchall()

        matches: list[tuple[float, float, float, str]] = []
        for r in rows:
            vec = np.asarray(json.loads(r["tsdn_vector_json"]), dtype=np.float64)
            if len(vec) != len(query):
                continue
            v_norm = float(np.linalg.norm(vec))
            if v_norm < 1e-8:
                continue
            sim = float(np.dot(query, vec) / (q_norm * v_norm))
            if sim >= min_similarity:
                matches.append((sim, float(r["pnl_r"]), float(r["weight"]), str(r["outcome"])))

        if not matches:
            return {
                "delta": 0.0,
                "matched_count": 0,
                "avg_similarity": 0.0,
                "tp_rate": 0.0,
                "reason": f"No similar past {side.upper()} patterns in {regime} memory yet.",
            }

        matches.sort(key=lambda item: item[0], reverse=True)
        top = matches[:top_k]

        total_w = 0.0
        weighted_score = 0.0
        tp_count = 0
        for sim, pnl_r, w, outcome in top:
            eff_w = sim * w
            total_w += eff_w
            # Positive R (especially TP_HIT) reinforces; negative R (SL_HIT) suppresses
            clipped_r = float(np.clip(pnl_r, -1.5, 2.0))
            weighted_score += eff_w * clipped_r
            if outcome in ("TP_HIT", "CF_TP_HIT") or pnl_r > 0:
                tp_count += 1

        avg_r = weighted_score / max(total_w, 1e-8)
        avg_sim = float(np.mean([m[0] for m in top]))
        tp_rate = tp_count / len(top)

        # Confidence grows smoothly with sample count (ramps up over first 5 similar experiences)
        maturity = min(1.0, len(top) / 5.0)
        raw_delta = avg_r * 0.08 * maturity
        delta = float(np.clip(raw_delta, -max_penalty, max_boost))

        direction_txt = "boosted" if delta > 0 else ("penalized" if delta < 0 else "unchanged")
        return {
            "delta": round(delta, 4),
            "matched_count": len(top),
            "avg_similarity": round(avg_sim, 3),
            "tp_rate": round(tp_rate * 100.0, 1),
            "reason": (
                f"Experience memory {direction_txt} confidence by {delta:+.3f} "
                f"({len(top)} similar {regime} setups, TP rate {tp_rate*100:.0f}%, avg R={avg_r:+.2f})."
            ),
        }

    # --- Counterfactual (Skipped Trade) Learning ---

    def record_counterfactual(
        self,
        *,
        candle_time: datetime,
        instrument: str,
        regime: str,
        side: str,
        entry_price: float,
        tp_price: float,
        sl_price: float,
        abort_bars: int,
        skip_reason: str,
        tsdn_vector: list[float],
        raw_features: list[float] | None = None,
    ) -> int:
        with self._connect() as conn:
            cur = conn.execute(
                """
                INSERT INTO dragonfly_counterfactuals (
                    created_at, candle_time, instrument, regime, side,
                    entry_price, tp_price, sl_price, abort_bars, skip_reason,
                    tsdn_vector_json, raw_features_json, status
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 'PENDING')
                """,
                (
                    _now_iso(),
                    candle_time.astimezone(timezone.utc).isoformat(),
                    instrument.upper(),
                    regime,
                    side.upper(),
                    float(entry_price),
                    float(tp_price),
                    float(sl_price),
                    int(abort_bars),
                    skip_reason,
                    json.dumps([float(v) for v in tsdn_vector]),
                    json.dumps([float(v) for v in (raw_features or [])]),
                ),
            )
            return int(cur.lastrowid)

    def evaluate_pending_counterfactuals(
        self,
        instrument: str,
        candles_df: pd.DataFrame,
        *,
        on_graded: Any | None = None,
    ) -> int:
        """Grade pending skipped trades using subsequent real Bid/Ask M1 candles."""
        if candles_df.empty:
            return 0
        work = candles_df.copy()
        work["time"] = pd.to_datetime(work["time"], utc=True)

        with self._connect() as conn:
            pending = conn.execute(
                """
                SELECT * FROM dragonfly_counterfactuals
                WHERE instrument = ? AND status = 'PENDING'
                ORDER BY candle_time ASC
                LIMIT 100
                """,
                (instrument.upper(),),
            ).fetchall()

        evaluated = 0
        for row in pending:
            c_time = pd.to_datetime(row["candle_time"], utc=True)
            future = work[work["time"] > c_time].head(int(row["abort_bars"]))
            if len(future) < int(row["abort_bars"]):
                # Wait until enough future M1 bars have closed, unless TP/SL already hit
                if future.empty:
                    continue

            side = str(row["side"]).upper()
            entry = float(row["entry_price"])
            tp = float(row["tp_price"])
            sl = float(row["sl_price"])
            risk = max(abs(entry - sl), 1e-6)

            outcome: str | None = None
            pnl_r = 0.0
            exit_px = entry

            for _, bar in future.iterrows():
                if side == "BUY":
                    if float(bar["low"]) <= sl:
                        outcome, pnl_r, exit_px = "CF_SL_HIT", -1.0, sl
                        break
                    if float(bar["high"]) >= tp:
                        outcome, pnl_r, exit_px = "CF_TP_HIT", abs(tp - entry) / risk, tp
                        break
                else:
                    ask_hi = float(bar.get("ask_high", bar["high"]))
                    ask_lo = float(bar.get("ask_low", bar["low"]))
                    if ask_hi >= sl:
                        outcome, pnl_r, exit_px = "CF_SL_HIT", -1.0, sl
                        break
                    if ask_lo <= tp:
                        outcome, pnl_r, exit_px = "CF_TP_HIT", abs(entry - tp) / risk, tp
                        break

            if outcome is None:
                if len(future) < int(row["abort_bars"]):
                    continue
                last_bar = future.iloc[-1]
                exit_px = float(last_bar["close"]) if side == "BUY" else float(last_bar.get("ask_close", last_bar["close"]))
                pnl_r = ((exit_px - entry) if side == "BUY" else (entry - exit_px)) / risk
                outcome = "CF_FAST_ABORT"

            with self._connect() as conn:
                conn.execute(
                    """
                    UPDATE dragonfly_counterfactuals
                    SET status = 'EVALUATED', evaluated_outcome = ?, evaluated_pnl_r = ?
                    WHERE id = ?
                    """,
                    (outcome, float(pnl_r), int(row["id"])),
                )

            # Feed counterfactual into ExperienceMemory at lower weight (0.35x vs live trade 1.0x)
            self.record_experience(
                instrument=str(row["instrument"]),
                regime=str(row["regime"]),
                side=side,
                outcome=outcome,
                pnl_r=pnl_r,
                entry_price=entry,
                exit_price=exit_px,
                tsdn_vector=json.loads(row["tsdn_vector_json"]),
                raw_features=json.loads(row["raw_features_json"]),
                source="counterfactual",
                weight=0.35,
                notes=f"Counterfactual ({row['skip_reason']})",
            )
            if callable(on_graded):
                try:
                    # Extract archetype from skip_reason like 'shadow_m5_momentum_0.31'
                    skip_r = str(row["skip_reason"] or "")
                    arch_guess = "M5_MOMENTUM"
                    for candidate_arch in ("M5_TREND_PULLBACK", "M5_BREAKOUT", "LIQUIDITY_SWEEP", "M5_MOMENTUM"):
                        if candidate_arch.lower() in skip_r.lower():
                            arch_guess = candidate_arch
                            break
                    on_graded(
                        instrument=str(row["instrument"]),
                        archetype=arch_guess,
                        regime=str(row["regime"]),
                        side=side,
                        outcome=outcome,
                        pnl_r=pnl_r,
                    )
                except Exception:
                    pass
            evaluated += 1

        return evaluated

    def list_experiences(self, instrument: str | None = None, limit: int = 50) -> list[dict[str, Any]]:
        with self._connect() as conn:
            if instrument:
                rows = conn.execute(
                    "SELECT * FROM dragonfly_experiences WHERE instrument = ? ORDER BY created_at DESC, id DESC LIMIT ?",
                    (instrument.upper(), limit),
                ).fetchall()
            else:
                rows = conn.execute(
                    "SELECT * FROM dragonfly_experiences ORDER BY created_at DESC, id DESC LIMIT ?",
                    (limit,),
                ).fetchall()
        return [
            {
                "id": r["id"],
                "created_at": r["created_at"],
                "instrument": r["instrument"],
                "regime": r["regime"],
                "side": r["side"],
                "outcome": r["outcome"],
                "pnl_r": round(float(r["pnl_r"]), 3),
                "realized_pnl": round(float(r["realized_pnl"]), 2),
                "entry_price": r["entry_price"],
                "exit_price": r["exit_price"],
                "source": r["source"],
                "weight": r["weight"],
                "notes": r["notes"],
                "tsdn_vector": json.loads(r["tsdn_vector_json"] or "[]"),
                "raw_features": json.loads(r["raw_features_json"] or "[]"),
            }
            for r in rows
        ]

    def get_summary_stats(self, instrument: str | None = None) -> dict[str, Any]:
        items = self.list_experiences(instrument=instrument, limit=500)
        live = [x for x in items if x["source"] == "live_trade"]
        cf = [x for x in items if x["source"] == "counterfactual"]
        live_tp = sum(1 for x in live if x["outcome"] == "TP_HIT")
        live_sl = sum(1 for x in live if x["outcome"] == "SL_HIT")
        cf_tp = sum(1 for x in cf if x["outcome"] == "CF_TP_HIT")
        with self._connect() as conn:
            if instrument:
                pend = conn.execute(
                    "SELECT COUNT(*) AS c FROM dragonfly_counterfactuals WHERE instrument = ? AND status = 'PENDING'",
                    (instrument.upper(),),
                ).fetchone()["c"]
            else:
                pend = conn.execute(
                    "SELECT COUNT(*) AS c FROM dragonfly_counterfactuals WHERE status = 'PENDING'"
                ).fetchone()["c"]
        return {
            "live_experiences": len(live),
            "live_tp_hits": live_tp,
            "live_sl_hits": live_sl,
            "live_win_rate_pct": round((live_tp / len(live)) * 100.0, 1) if live else 0.0,
            "counterfactuals_evaluated": len(cf),
            "counterfactuals_pending": int(pend),
            "counterfactual_tp_hits": cf_tp,
        }

    def list_counterfactuals(self, instrument: str | None = None, limit: int = 15) -> list[dict[str, Any]]:
        """List pending & recently graded shadow strategy counterfactual tests."""
        with self._connect() as conn:
            if instrument:
                rows = conn.execute(
                    """
                    SELECT * FROM dragonfly_counterfactuals
                    WHERE instrument = ?
                    ORDER BY id DESC
                    LIMIT ?
                    """,
                    (instrument.upper(), limit),
                ).fetchall()
            else:
                rows = conn.execute(
                    "SELECT * FROM dragonfly_counterfactuals ORDER BY id DESC LIMIT ?",
                    (limit,),
                ).fetchall()
        return [
            {
                "id": r["id"],
                "created_at": r["created_at"],
                "candle_time": r["candle_time"],
                "instrument": r["instrument"],
                "regime": r["regime"],
                "side": r["side"],
                "entry_price": r["entry_price"],
                "tp_price": r["tp_price"],
                "sl_price": r["sl_price"],
                "abort_bars": int(r["abort_bars"]),
                "skip_reason": r["skip_reason"],
                "status": r["status"],
                "outcome": r["evaluated_outcome"],
                "pnl_r": round(float(r["evaluated_pnl_r"]), 3) if r["evaluated_pnl_r"] is not None else None,
            }
            for r in rows
        ]
