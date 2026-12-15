"""Durable SQLite (WAL mode) state store shared safely across engine, LangGraph, and FastAPI."""

from __future__ import annotations

import json
import sqlite3
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterator

from trading_engine.models import (
    AdviceAction,
    AdviceRecord,
    DecisionRecord,
    EngineStatus,
    Position,
    PositionStatus,
    SignalDirection,
    TradeRecord,
    utc_now,
)


def _to_iso(dt: datetime) -> str:
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc).isoformat()


def _from_iso(value: str) -> datetime:
    dt = datetime.fromisoformat(value)
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)


class SQLiteStore:
    """Thread- and multi-process-safe SQLite store using WAL mode."""

    def __init__(self, db_path: str | Path) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_schema()

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        conn = sqlite3.connect(str(self.db_path), timeout=30.0)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL;")
        conn.execute("PRAGMA foreign_keys=ON;")
        conn.execute("PRAGMA busy_timeout=5000;")
        try:
            yield conn
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()

    def _init_schema(self) -> None:
        with self._connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS control_state (
                    key TEXT PRIMARY KEY,
                    value TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS advice (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    created_at TEXT NOT NULL,
                    expires_at TEXT NOT NULL,
                    instrument TEXT NOT NULL,
                    action TEXT NOT NULL,
                    size_multiplier REAL NOT NULL,
                    market_bias TEXT NOT NULL,
                    news_risk TEXT NOT NULL,
                    trade_review TEXT NOT NULL,
                    h1_bias TEXT NOT NULL DEFAULT 'neutral',
                    recommended_risk_pct REAL,
                    summary TEXT NOT NULL,
                    provider TEXT NOT NULL,
                    thread_id TEXT NOT NULL DEFAULT ''
                );
                CREATE INDEX IF NOT EXISTS idx_advice_instrument_created
                    ON advice (instrument, created_at DESC);

                CREATE TABLE IF NOT EXISTS positions (
                    id TEXT PRIMARY KEY,
                    signal_id TEXT NOT NULL UNIQUE,
                    instrument TEXT NOT NULL,
                    direction TEXT NOT NULL,
                    lots REAL NOT NULL,
                    entry_price REAL NOT NULL,
                    stop_loss REAL NOT NULL,
                    take_profit REAL,
                    opened_at TEXT NOT NULL,
                    status TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS trades (
                    id TEXT PRIMARY KEY,
                    position_id TEXT NOT NULL,
                    signal_id TEXT NOT NULL,
                    instrument TEXT NOT NULL,
                    direction TEXT NOT NULL,
                    lots REAL NOT NULL,
                    entry_price REAL NOT NULL,
                    exit_price REAL NOT NULL,
                    stop_loss REAL NOT NULL,
                    take_profit REAL,
                    realized_pnl REAL NOT NULL,
                    exit_reason TEXT NOT NULL,
                    opened_at TEXT NOT NULL,
                    closed_at TEXT NOT NULL
                );
                CREATE INDEX IF NOT EXISTS idx_trades_closed_at ON trades (closed_at DESC);

                CREATE TABLE IF NOT EXISTS processed_signals (
                    signal_id TEXT PRIMARY KEY,
                    instrument TEXT NOT NULL,
                    processed_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS decisions (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    created_at TEXT NOT NULL,
                    stage TEXT NOT NULL,
                    signal_id TEXT,
                    instrument TEXT NOT NULL,
                    outcome TEXT NOT NULL,
                    reason TEXT NOT NULL,
                    metadata_json TEXT NOT NULL
                );
                CREATE INDEX IF NOT EXISTS idx_decisions_created ON decisions (created_at DESC);

                CREATE TABLE IF NOT EXISTS dragonfly_predictions (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    created_at TEXT NOT NULL,
                    candle_time TEXT NOT NULL,
                    instrument TEXT NOT NULL,
                    direction TEXT NOT NULL,
                    regime TEXT NOT NULL,
                    p_buy REAL NOT NULL,
                    p_sell REAL NOT NULL,
                    mem_delta REAL NOT NULL,
                    spotlight_surprise REAL NOT NULL,
                    cstmd1_gate REAL NOT NULL,
                    abort_bars INTEGER NOT NULL,
                    brain_action TEXT NOT NULL,
                    entry_price REAL,
                    stop_loss REAL,
                    take_profit REAL,
                    reason TEXT NOT NULL,
                    payload_json TEXT NOT NULL
                );
                CREATE INDEX IF NOT EXISTS idx_df_pred_inst_time
                    ON dragonfly_predictions (instrument, created_at DESC);

                CREATE TABLE IF NOT EXISTS strategy_diagnoses (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    created_at TEXT NOT NULL,
                    instrument TEXT NOT NULL,
                    health_status TEXT NOT NULL,
                    summary TEXT NOT NULL,
                    report_json TEXT NOT NULL
                );
                CREATE INDEX IF NOT EXISTS idx_diag_inst_time
                    ON strategy_diagnoses (instrument, created_at DESC);

                CREATE TABLE IF NOT EXISTS sl_lessons (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    created_at TEXT NOT NULL,
                    instrument TEXT NOT NULL,
                    regime TEXT NOT NULL,
                    side TEXT NOT NULL,
                    entry_price REAL NOT NULL,
                    sl_price REAL NOT NULL,
                    pnl_r REAL NOT NULL,
                    root_cause_code TEXT NOT NULL,
                    why_sl_hit TEXT NOT NULL,
                    solution_applied TEXT NOT NULL,
                    prevention_rule_json TEXT NOT NULL,
                    tsdn_vector_json TEXT NOT NULL,
                    times_prevented INTEGER NOT NULL DEFAULT 0,
                    active INTEGER NOT NULL DEFAULT 1
                );
                CREATE INDEX IF NOT EXISTS idx_sl_lessons_inst_active
                    ON sl_lessons (instrument, active, created_at DESC);

                CREATE TABLE IF NOT EXISTS live_activity_log (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    created_at TEXT NOT NULL,
                    instrument TEXT NOT NULL,
                    phase TEXT NOT NULL,
                    title TEXT NOT NULL,
                    detail TEXT NOT NULL,
                    status TEXT NOT NULL DEFAULT 'info',
                    meta_json TEXT NOT NULL DEFAULT '{}'
                );
                CREATE INDEX IF NOT EXISTS idx_activity_inst_id
                    ON live_activity_log (instrument, id DESC);

                CREATE TABLE IF NOT EXISTS tracked_demo_trades (
                    position_id TEXT PRIMARY KEY,
                    instrument TEXT NOT NULL,
                    opened_at TEXT NOT NULL,
                    payload_json TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS pattern_mastery (
                    pattern_key TEXT PRIMARY KEY,
                    instrument TEXT NOT NULL,
                    archetype TEXT NOT NULL,
                    regime TEXT NOT NULL,
                    side TEXT NOT NULL,
                    score REAL NOT NULL DEFAULT 50.0,
                    wins INTEGER NOT NULL DEFAULT 0,
                    losses INTEGER NOT NULL DEFAULT 0,
                    breakevens INTEGER NOT NULL DEFAULT 0,
                    shadow_win_streak INTEGER NOT NULL DEFAULT 0,
                    streak INTEGER NOT NULL DEFAULT 0,
                    net_r REAL NOT NULL DEFAULT 0.0,
                    auto_muted INTEGER NOT NULL DEFAULT 0,
                    last_outcome TEXT NOT NULL DEFAULT '',
                    last_updated TEXT NOT NULL
                );
                CREATE INDEX IF NOT EXISTS idx_pattern_mastery_inst
                    ON pattern_mastery (instrument, score DESC);
                """
            )
            # Safe schema upgrade for existing DBs
            advice_cols = {
                row["name"]
                for row in conn.execute("PRAGMA table_info(advice)").fetchall()
            }
            if "h1_bias" not in advice_cols:
                conn.execute("ALTER TABLE advice ADD COLUMN h1_bias TEXT NOT NULL DEFAULT 'neutral'")
            if "recommended_risk_pct" not in advice_cols:
                conn.execute("ALTER TABLE advice ADD COLUMN recommended_risk_pct REAL")

            now = _to_iso(utc_now())
            conn.execute(
                "INSERT OR IGNORE INTO control_state (key, value, updated_at) VALUES (?, ?, ?)",
                ("kill_switch", "false", now),
            )
            conn.execute(
                "INSERT OR IGNORE INTO control_state (key, value, updated_at) VALUES (?, ?, ?)",
                ("engine_desired_status", EngineStatus.STOPPED.value, now),
            )
            conn.execute(
                "INSERT OR IGNORE INTO control_state (key, value, updated_at) VALUES (?, ?, ?)",
                ("live_prediction_enabled", "false", now),
            )
            conn.execute(
                "INSERT OR IGNORE INTO control_state (key, value, updated_at) VALUES (?, ?, ?)",
                ("live_prediction_symbol", "BTCUSD", now),
            )
            conn.execute(
                "INSERT OR IGNORE INTO control_state (key, value, updated_at) VALUES (?, ?, ?)",
                ("auto_trade_enabled", "false", now),
            )
            conn.execute(
                "INSERT OR IGNORE INTO control_state (key, value, updated_at) VALUES (?, ?, ?)",
                ("trading_mode", "ADAPTIVE_SNIPER", now),
            )
            conn.execute(
                "INSERT OR IGNORE INTO control_state (key, value, updated_at) VALUES (?, ?, ?)",
                ("online_reinforce_count", "0", now),
            )

    # --- Control State (persists across restarts) ---

    def _set_control(self, key: str, value: str) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO control_state (key, value, updated_at)
                VALUES (?, ?, ?)
                ON CONFLICT(key) DO UPDATE SET value = excluded.value, updated_at = excluded.updated_at
                """,
                (key, value, _to_iso(utc_now())),
            )

    def _get_control(self, key: str, default: str = "") -> str:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT value FROM control_state WHERE key = ?", (key,)
            ).fetchone()
            return row["value"] if row else default

    def is_kill_switch_active(self) -> bool:
        return self._get_control("kill_switch", "false").lower() == "true"

    def set_kill_switch(self, active: bool, reason: str = "") -> bool:
        self._set_control("kill_switch", "true" if active else "false")
        self._set_control("kill_switch_reason", reason)
        if active:
            self._set_control("live_prediction_enabled", "false")
            self._set_control("auto_trade_enabled", "false")
        self.log_decision(
            DecisionRecord(
                stage="control",
                instrument="SYSTEM",
                outcome="KILL_SWITCH_ON" if active else "KILL_SWITCH_OFF",
                reason=reason or ("Kill switch enabled" if active else "Kill switch cleared"),
            )
        )
        return active

    def is_live_prediction_enabled(self) -> bool:
        return self._get_control("live_prediction_enabled", "false").lower() == "true"

    def is_auto_trade_enabled(self) -> bool:
        return self._get_control("auto_trade_enabled", "false").lower() == "true"

    def set_auto_trade(self, enabled: bool, reason: str = "") -> bool:
        self._set_control("auto_trade_enabled", "true" if enabled else "false")
        target_sym = self.get_live_prediction_symbol()
        self.log_decision(
            DecisionRecord(
                stage="auto_trade",
                instrument=target_sym,
                outcome="AUTO_TRADE_ON" if enabled else "AUTO_TRADE_OFF",
                reason=reason or (f"Demo Auto-Trade set to YES ({target_sym})" if enabled else "Demo Auto-Trade set to NO"),
            )
        )
        return enabled

    def get_live_prediction_symbol(self, default: str = "BTCUSD") -> str:
        return self._get_control("live_prediction_symbol", default) or default

    def set_live_prediction(self, enabled: bool, symbol: str | None = None, reason: str = "") -> bool:
        self._set_control("live_prediction_enabled", "true" if enabled else "false")
        if symbol:
            self._set_control("live_prediction_symbol", symbol.strip().upper())
        target_sym = self.get_live_prediction_symbol()
        self.log_decision(
            DecisionRecord(
                stage="live_prediction",
                instrument=target_sym,
                outcome="LIVE_PREDICT_ON" if enabled else "LIVE_PREDICT_OFF",
                reason=reason or (f"24/7 live predictions turned {'ON' if enabled else 'OFF'} for {target_sym}"),
            )
        )
        return enabled

    def save_dragonfly_prediction(self, payload: dict) -> int:
        sig = payload.get("signal") or {}
        reg = payload.get("regime") or {}
        adj = payload.get("adjusted_probs") or {}
        mem = payload.get("experience_adjustment") or {}
        brain = ((payload.get("langgraph_brain") or {}).get("advice") or {})
        with self._connect() as conn:
            cur = conn.execute(
                """
                INSERT INTO dragonfly_predictions (
                    created_at, candle_time, instrument, direction, regime,
                    p_buy, p_sell, mem_delta, spotlight_surprise, cstmd1_gate,
                    abort_bars, brain_action, entry_price, stop_loss, take_profit,
                    reason, payload_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    _to_iso(utc_now()),
                    str(sig.get("candle_time", "")),
                    str(payload.get("instrument", "")).upper(),
                    str(sig.get("direction", "NO_TRADE")),
                    str(reg.get("name", "UNKNOWN")),
                    float(adj.get("STRIKE_BUY", 0.0)),
                    float(adj.get("STRIKE_SELL", 0.0)),
                    float(mem.get("delta", 0.0)),
                    float(payload.get("spotlight_surprise", 0.0)),
                    float(payload.get("cstmd1_gate", 0.0)),
                    int(payload.get("expected_abort_bars", 6)),
                    str(brain.get("action", "NONE")),
                    sig.get("entry_price"),
                    sig.get("stop_loss"),
                    sig.get("take_profit"),
                    str(sig.get("reason", "")),
                    json.dumps(payload, default=str),
                ),
            )
            return int(cur.lastrowid)

    def list_dragonfly_predictions(self, instrument: str | None = None, limit: int = 30) -> list[dict]:
        with self._connect() as conn:
            if instrument:
                rows = conn.execute(
                    "SELECT * FROM dragonfly_predictions WHERE instrument = ? ORDER BY created_at DESC, id DESC LIMIT ?",
                    (instrument.upper(), limit),
                ).fetchall()
            else:
                rows = conn.execute(
                    "SELECT * FROM dragonfly_predictions ORDER BY created_at DESC, id DESC LIMIT ?",
                    (limit,),
                ).fetchall()
        return [
            {
                "id": r["id"],
                "created_at": r["created_at"],
                "candle_time": r["candle_time"],
                "instrument": r["instrument"],
                "direction": r["direction"],
                "regime": r["regime"],
                "p_buy": round(float(r["p_buy"]), 3),
                "p_sell": round(float(r["p_sell"]), 3),
                "mem_delta": round(float(r["mem_delta"]), 3),
                "spotlight_surprise": round(float(r["spotlight_surprise"]), 3),
                "cstmd1_gate": round(float(r["cstmd1_gate"]), 3),
                "abort_bars": r["abort_bars"],
                "brain_action": r["brain_action"],
                "entry_price": r["entry_price"],
                "stop_loss": r["stop_loss"],
                "take_profit": r["take_profit"],
                "reason": r["reason"],
            }
            for r in rows
        ]


    def save_diagnosis(self, report: dict) -> int:
        with self._connect() as conn:
            cur = conn.execute(
                """
                INSERT INTO strategy_diagnoses (created_at, instrument, health_status, summary, report_json)
                VALUES (?, ?, ?, ?, ?)
                """,
                (
                    _to_iso(utc_now()),
                    str(report.get("symbol", "")).upper(),
                    str(report.get("health_status", "HEALTHY")),
                    str(report.get("summary", "")),
                    json.dumps(report, default=str),
                ),
            )
            return int(cur.lastrowid)

    def list_diagnoses(self, instrument: str | None = None, limit: int = 15) -> list[dict]:
        with self._connect() as conn:
            if instrument:
                rows = conn.execute(
                    "SELECT * FROM strategy_diagnoses WHERE instrument = ? ORDER BY created_at DESC, id DESC LIMIT ?",
                    (instrument.upper(), limit),
                ).fetchall()
            else:
                rows = conn.execute(
                    "SELECT * FROM strategy_diagnoses ORDER BY created_at DESC, id DESC LIMIT ?",
                    (limit,),
                ).fetchall()
        return [json.loads(r["report_json"]) for r in rows]

    # --- Permanent SL Post-Mortem Lessons (Never Repeat Mistakes) ---

    def save_sl_lesson(self, lesson: dict) -> int:
        with self._connect() as conn:
            cur = conn.execute(
                """
                INSERT INTO sl_lessons (
                    created_at, instrument, regime, side, entry_price, sl_price,
                    pnl_r, root_cause_code, why_sl_hit, solution_applied,
                    prevention_rule_json, tsdn_vector_json, times_prevented, active
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    lesson.get("created_at") or _to_iso(utc_now()),
                    str(lesson.get("instrument", "")).upper(),
                    str(lesson.get("regime", "TIGHT_SCALP")),
                    str(lesson.get("side", "BUY")).upper(),
                    float(lesson.get("entry_price", 0.0)),
                    float(lesson.get("sl_price", 0.0)),
                    float(lesson.get("pnl_r", -1.0)),
                    str(lesson.get("root_cause_code", "PATTERN_TRAP")),
                    str(lesson.get("why_sl_hit", "")),
                    str(lesson.get("solution_applied", "")),
                    json.dumps(lesson.get("prevention_rule") or {}, default=str),
                    json.dumps(lesson.get("tsdn_vector") or [0.0] * 16),
                    int(lesson.get("times_prevented", 0)),
                    1 if lesson.get("active", True) else 0,
                ),
            )
            return int(cur.lastrowid)

    def list_sl_lessons(
        self,
        instrument: str | None = None,
        *,
        active_only: bool = True,
        limit: int = 30,
    ) -> list[dict]:
        with self._connect() as conn:
            clauses: list[str] = []
            params: list = []
            if instrument:
                clauses.append("instrument = ?")
                params.append(instrument.upper())
            if active_only:
                clauses.append("active = 1")
            where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
            params.append(limit)
            rows = conn.execute(
                f"SELECT * FROM sl_lessons {where} ORDER BY id DESC LIMIT ?",
                params,
            ).fetchall()
        return [
            {
                "id": r["id"],
                "created_at": r["created_at"],
                "instrument": r["instrument"],
                "regime": r["regime"],
                "side": r["side"],
                "entry_price": r["entry_price"],
                "sl_price": r["sl_price"],
                "pnl_r": round(float(r["pnl_r"]), 3),
                "root_cause_code": r["root_cause_code"],
                "why_sl_hit": r["why_sl_hit"],
                "solution_applied": r["solution_applied"],
                "prevention_rule": json.loads(r["prevention_rule_json"]),
                "tsdn_vector": json.loads(r["tsdn_vector_json"]),
                "times_prevented": int(r["times_prevented"]),
                "active": bool(r["active"]),
            }
            for r in rows
        ]


    def increment_sl_lesson_prevented(self, lesson_id: int) -> None:
        with self._connect() as conn:
            conn.execute(
                "UPDATE sl_lessons SET times_prevented = times_prevented + 1 WHERE id = ?",
                (int(lesson_id),),
            )

    # --- Persistent Open Demo Trade Tracker (survives server restarts for automatic SL Autopsy) ---

    def save_tracked_demo_trade(self, position_id: str, instrument: str, payload: dict) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO tracked_demo_trades (position_id, instrument, opened_at, payload_json)
                VALUES (?, ?, ?, ?)
                ON CONFLICT(position_id) DO UPDATE SET payload_json = excluded.payload_json
                """,
                (str(position_id), instrument.strip().upper(), _to_iso(utc_now()), json.dumps(payload, default=str)),
            )

    def list_tracked_demo_trades(self, instrument: str | None = None) -> list[dict]:
        with self._connect() as conn:
            if instrument:
                rows = conn.execute(
                    "SELECT * FROM tracked_demo_trades WHERE instrument = ?",
                    (instrument.upper(),),
                ).fetchall()
            else:
                rows = conn.execute("SELECT * FROM tracked_demo_trades").fetchall()
        out = []
        for r in rows:
            data = json.loads(r["payload_json"])
            data["position_id"] = r["position_id"]
            data["instrument"] = r["instrument"]
            out.append(data)
        return out

    def delete_tracked_demo_trade(self, position_id: str) -> None:
        with self._connect() as conn:
            conn.execute("DELETE FROM tracked_demo_trades WHERE position_id = ?", (str(position_id),))

    # --- Live Dragonfly Brain Activity Feed ---

    def add_activity_event(
        self,
        *,
        instrument: str,
        phase: str,
        title: str,
        detail: str,
        status: str = "info",
        meta: dict | None = None,
    ) -> int:
        with self._connect() as conn:
            cur = conn.execute(
                """
                INSERT INTO live_activity_log (
                    created_at, instrument, phase, title, detail, status, meta_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    _to_iso(utc_now()),
                    instrument.strip().upper(),
                    phase.strip().upper(),
                    title,
                    detail,
                    status,
                    json.dumps(meta or {}, default=str),
                ),
            )
            # Keep activity table fast and bounded (~300 latest events)
            conn.execute(
                "DELETE FROM live_activity_log WHERE id NOT IN (SELECT id FROM live_activity_log ORDER BY id DESC LIMIT 300)"
            )
            return int(cur.lastrowid)

    def list_activity_events(self, instrument: str | None = None, limit: int = 35) -> list[dict]:
        with self._connect() as conn:
            if instrument:
                rows = conn.execute(
                    "SELECT * FROM live_activity_log WHERE instrument = ? ORDER BY id DESC LIMIT ?",
                    (instrument.upper(), limit),
                ).fetchall()
            else:
                rows = conn.execute(
                    "SELECT * FROM live_activity_log ORDER BY id DESC LIMIT ?",
                    (limit,),
                ).fetchall()
        return [
            {
                "id": r["id"],
                "created_at": r["created_at"],
                "instrument": r["instrument"],
                "phase": r["phase"],
                "title": r["title"],
                "detail": r["detail"],
                "status": r["status"],
                "meta": json.loads(r["meta_json"]),
            }
            for r in rows
        ]


    def get_kill_switch_reason(self) -> str:
        return self._get_control("kill_switch_reason", "")

    def get_engine_status(self) -> EngineStatus:
        raw = self._get_control("engine_desired_status", EngineStatus.STOPPED.value)
        try:
            return EngineStatus(raw)
        except ValueError:
            return EngineStatus.STOPPED

    def set_engine_status(self, status: EngineStatus, reason: str = "") -> EngineStatus:
        self._set_control("engine_desired_status", status.value)
        self.log_decision(
            DecisionRecord(
                stage="control",
                instrument="SYSTEM",
                outcome=f"ENGINE_{status.value}",
                reason=reason or f"Engine set to {status.value}",
            )
        )
        return status

    def set_engine_heartbeat(self, when: datetime | None = None) -> None:
        self._set_control("engine_last_heartbeat", _to_iso(when or utc_now()))

    def get_engine_heartbeat(self) -> datetime | None:
        raw = self._get_control("engine_last_heartbeat", "")
        return _from_iso(raw) if raw else None

    # --- Advice ---

    def save_advice(self, advice: AdviceRecord) -> AdviceRecord:
        with self._connect() as conn:
            cur = conn.execute(
                """
                INSERT INTO advice (
                    created_at, expires_at, instrument, action, size_multiplier,
                    market_bias, h1_bias, news_risk, trade_review, recommended_risk_pct,
                    summary, provider, thread_id
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    _to_iso(advice.created_at),
                    _to_iso(advice.expires_at),
                    advice.instrument,
                    advice.action.value,
                    advice.size_multiplier,
                    advice.market_bias,
                    advice.h1_bias,
                    advice.news_risk,
                    advice.trade_review,
                    advice.recommended_risk_pct,
                    advice.summary,
                    advice.provider,
                    advice.thread_id,
                ),
            )
            advice_id = cur.lastrowid
        return advice.model_copy(update={"id": advice_id})

    def get_latest_advice(self, instrument: str) -> AdviceRecord | None:
        records = self.list_advice(instrument=instrument, limit=1)
        return records[0] if records else None

    def list_advice(
        self, instrument: str | None = None, limit: int = 20
    ) -> list[AdviceRecord]:
        with self._connect() as conn:
            if instrument:
                rows = conn.execute(
                    """
                    SELECT * FROM advice
                    WHERE instrument = ?
                    ORDER BY created_at DESC, id DESC
                    LIMIT ?
                    """,
                    (instrument, limit),
                ).fetchall()
            else:
                rows = conn.execute(
                    """
                    SELECT * FROM advice
                    ORDER BY created_at DESC, id DESC
                    LIMIT ?
                    """,
                    (limit,),
                ).fetchall()
        return [
            AdviceRecord(
                id=row["id"],
                created_at=_from_iso(row["created_at"]),
                expires_at=_from_iso(row["expires_at"]),
                instrument=row["instrument"],
                action=AdviceAction(row["action"]),
                size_multiplier=row["size_multiplier"],
                market_bias=row["market_bias"],
                h1_bias=row["h1_bias"] if "h1_bias" in row.keys() and row["h1_bias"] else "neutral",
                news_risk=row["news_risk"],
                trade_review=row["trade_review"],
                recommended_risk_pct=row["recommended_risk_pct"] if "recommended_risk_pct" in row.keys() else None,
                summary=row["summary"],
                provider=row["provider"],
                thread_id=row["thread_id"],
            )
            for row in rows
        ]

    # --- Signals (idempotency guard) ---

    def has_processed_signal(self, signal_id: str) -> bool:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT 1 FROM processed_signals WHERE signal_id = ?", (signal_id,)
            ).fetchone()
            return row is not None

    def mark_signal_processed(self, signal_id: str, instrument: str) -> bool:
        """Atomically record a signal ID. Returns False if it was already processed."""
        with self._connect() as conn:
            cur = conn.execute(
                """
                INSERT OR IGNORE INTO processed_signals (signal_id, instrument, processed_at)
                VALUES (?, ?, ?)
                """,
                (signal_id, instrument, _to_iso(utc_now())),
            )
            return cur.rowcount == 1

    # --- Positions & Trades ---

    def save_position(self, position: Position) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO positions (
                    id, signal_id, instrument, direction, lots, entry_price,
                    stop_loss, take_profit, opened_at, status
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(id) DO UPDATE SET
                    stop_loss = excluded.stop_loss,
                    take_profit = excluded.take_profit,
                    status = excluded.status
                """,
                (
                    position.id,
                    position.signal_id,
                    position.instrument,
                    position.direction.value,
                    position.lots,
                    position.entry_price,
                    position.stop_loss,
                    position.take_profit,
                    _to_iso(position.opened_at),
                    position.status.value,
                ),
            )

    def list_positions(self, status: PositionStatus | None = PositionStatus.OPEN) -> list[Position]:
        with self._connect() as conn:
            if status is None:
                rows = conn.execute("SELECT * FROM positions ORDER BY opened_at DESC").fetchall()
            else:
                rows = conn.execute(
                    "SELECT * FROM positions WHERE status = ? ORDER BY opened_at DESC",
                    (status.value,),
                ).fetchall()
        return [
            Position(
                id=r["id"],
                signal_id=r["signal_id"],
                instrument=r["instrument"],
                direction=SignalDirection(r["direction"]),
                lots=r["lots"],
                entry_price=r["entry_price"],
                stop_loss=r["stop_loss"],
                take_profit=r["take_profit"],
                opened_at=_from_iso(r["opened_at"]),
                status=PositionStatus(r["status"]),
            )
            for r in rows
        ]


    def save_trade(self, trade: TradeRecord) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO trades (
                    id, position_id, signal_id, instrument, direction, lots,
                    entry_price, exit_price, stop_loss, take_profit,
                    realized_pnl, exit_reason, opened_at, closed_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    trade.id,
                    trade.position_id,
                    trade.signal_id,
                    trade.instrument,
                    trade.direction.value,
                    trade.lots,
                    trade.entry_price,
                    trade.exit_price,
                    trade.stop_loss,
                    trade.take_profit,
                    trade.realized_pnl,
                    trade.exit_reason,
                    _to_iso(trade.opened_at),
                    _to_iso(trade.closed_at),
                ),
            )

    def list_trades(self, limit: int = 50) -> list[TradeRecord]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM trades ORDER BY closed_at DESC LIMIT ?", (limit,)
            ).fetchall()
        return [
            TradeRecord(
                id=r["id"],
                position_id=r["position_id"],
                signal_id=r["signal_id"],
                instrument=r["instrument"],
                direction=SignalDirection(r["direction"]),
                lots=r["lots"],
                entry_price=r["entry_price"],
                exit_price=r["exit_price"],
                stop_loss=r["stop_loss"],
                take_profit=r["take_profit"],
                realized_pnl=r["realized_pnl"],
                exit_reason=r["exit_reason"],
                opened_at=_from_iso(r["opened_at"]),
                closed_at=_from_iso(r["closed_at"]),
            )
            for r in rows
        ]


    def get_daily_realized_pnl(self, day: datetime | None = None) -> float:
        target = (day or utc_now()).astimezone(timezone.utc)
        start = target.replace(hour=0, minute=0, second=0, microsecond=0)
        end = start.replace(hour=23, minute=59, second=59, microsecond=999999)
        with self._connect() as conn:
            row = conn.execute(
                """
                SELECT COALESCE(SUM(realized_pnl), 0.0) AS total
                FROM trades
                WHERE closed_at >= ? AND closed_at <= ?
                """,
                (_to_iso(start), _to_iso(end)),
            ).fetchone()
            return float(row["total"]) if row else 0.0

    # --- Decision Audit Log ---

    def log_decision(self, decision: DecisionRecord) -> DecisionRecord:
        with self._connect() as conn:
            cur = conn.execute(
                """
                INSERT INTO decisions (
                    created_at, stage, signal_id, instrument, outcome, reason, metadata_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    _to_iso(decision.created_at),
                    decision.stage,
                    decision.signal_id,
                    decision.instrument,
                    decision.outcome,
                    decision.reason,
                    json.dumps(decision.metadata, default=str),
                ),
            )
            decision_id = cur.lastrowid
        return decision.model_copy(update={"id": decision_id})

    def list_decisions(self, limit: int = 100) -> list[DecisionRecord]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM decisions ORDER BY created_at DESC, id DESC LIMIT ?",
                (limit,),
            ).fetchall()
        return [
            DecisionRecord(
                id=r["id"],
                created_at=_from_iso(r["created_at"]),
                stage=r["stage"],
                signal_id=r["signal_id"],
                instrument=r["instrument"],
                outcome=r["outcome"],
                reason=r["reason"],
                metadata=json.loads(r["metadata_json"] or "{}"),
            )
            for r in rows
        ]

    # --- Unified Adaptive Sniper Mode & Live Pattern Mastery ---

    def get_trading_mode(self) -> str:
        # Unified mode: seamlessly merges Sniper conviction + Try & Learn reinforcement
        return "ADAPTIVE_SNIPER"

    def set_trading_mode(self, mode: str, reason: str = "") -> str:
        clean = "ADAPTIVE_SNIPER"
        self._set_control("trading_mode", clean)
        self.log_decision(
            DecisionRecord(
                stage="trading_mode",
                instrument="SYSTEM",
                outcome=clean,
                reason=reason or "Unified Adaptive Sniper mode active",
            )
        )
        return clean

    def record_last_sl_time(self, instrument: str, when: datetime | None = None) -> None:
        self._set_control(f"last_sl_at:{instrument.upper()}", _to_iso(when or utc_now()))

    def get_last_sl_time(self, instrument: str) -> datetime | None:
        raw = self._get_control(f"last_sl_at:{instrument.upper()}", "")
        if not raw:
            return None
        try:
            return _from_iso(raw)
        except Exception:
            return None

    def get_online_reinforce_count(self) -> int:
        try:
            return int(self._get_control("online_reinforce_count", "0"))
        except Exception:
            return 0

    def increment_online_reinforce_count(self) -> int:
        nxt = self.get_online_reinforce_count() + 1
        self._set_control("online_reinforce_count", str(nxt))
        return nxt

    def get_pattern_mastery(self, pattern_key: str) -> dict[str, Any] | None:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM pattern_mastery WHERE pattern_key = ?",
                (pattern_key,),
            ).fetchone()
        return dict(row) if row else None

    def upsert_pattern_mastery(self, entry: dict[str, Any]) -> dict[str, Any]:
        now_iso = _to_iso(utc_now())
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO pattern_mastery (
                    pattern_key, instrument, archetype, regime, side,
                    score, wins, losses, breakevens, shadow_win_streak,
                    streak, net_r, auto_muted, last_outcome, last_updated
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(pattern_key) DO UPDATE SET
                    score = excluded.score,
                    wins = excluded.wins,
                    losses = excluded.losses,
                    breakevens = excluded.breakevens,
                    shadow_win_streak = excluded.shadow_win_streak,
                    streak = excluded.streak,
                    net_r = excluded.net_r,
                    auto_muted = excluded.auto_muted,
                    last_outcome = excluded.last_outcome,
                    last_updated = excluded.last_updated
                """,
                (
                    entry["pattern_key"],
                    entry["instrument"].upper(),
                    entry["archetype"],
                    entry["regime"],
                    entry["side"].upper(),
                    float(entry["score"]),
                    int(entry["wins"]),
                    int(entry["losses"]),
                    int(entry["breakevens"]),
                    int(entry.get("shadow_win_streak", 0)),
                    int(entry["streak"]),
                    float(entry["net_r"]),
                    1 if entry.get("auto_muted") else 0,
                    str(entry.get("last_outcome", "")),
                    now_iso,
                ),
            )
        return {**entry, "last_updated": now_iso}

    def list_pattern_mastery(self, instrument: str | None = None, limit: int = 50) -> list[dict[str, Any]]:
        with self._connect() as conn:
            if instrument:
                rows = conn.execute(
                    "SELECT * FROM pattern_mastery WHERE instrument = ? ORDER BY score DESC, wins DESC LIMIT ?",
                    (instrument.upper(), limit),
                ).fetchall()
            else:
                rows = conn.execute(
                    "SELECT * FROM pattern_mastery ORDER BY score DESC, wins DESC LIMIT ?",
                    (limit,),
                ).fetchall()
        return [dict(r) for r in rows]
