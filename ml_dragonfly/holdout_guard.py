"""Locked Final Holdout Protection — prevents training, backtesting, or normal loaders from touching holdout rows."""

from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd

DEFAULT_HOLDOUT_META_PATH = Path("data/holdout.json")
DEFAULT_HOLDOUT_DIR = Path("data/holdout")
DEFAULT_HOLDOUT_SYMBOL = "XAUUSD"
DEFAULT_EMBARGO_START_UTC = datetime(2026, 8, 14, 0, 0, tzinfo=timezone.utc)
DEFAULT_HOLDOUT_START_UTC = datetime(2026, 8, 15, 0, 0, tzinfo=timezone.utc)
DEFAULT_HOLDOUT_END_UTC = datetime(2026, 11, 15, 0, 0, tzinfo=timezone.utc)
DEFAULT_CONTAMINATED_START_UTC = datetime(2026, 11, 15, 0, 0, tzinfo=timezone.utc)


class HoldoutAccessError(PermissionError):
    """Raised when non-holdout code attempts to read or train/backtest on locked holdout data."""


class HoldoutIntegrityError(RuntimeError):
    """Raised when the locked holdout file fails SHA-256 or row-count verification."""


def sha256_file(path: str | Path) -> str:
    """Compute SHA-256 hex digest of a file in streaming chunks."""
    h = hashlib.sha256()
    with Path(path).open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def load_holdout_spec(meta_path: str | Path = DEFAULT_HOLDOUT_META_PATH) -> dict[str, Any]:
    """Return locked holdout metadata from holdout.json, or default XAUUSD holdout boundaries."""
    p = Path(meta_path)
    if p.exists():
        data = json.loads(p.read_text(encoding="utf-8"))
        if isinstance(data, dict):
            return data
    return {
        "symbol": DEFAULT_HOLDOUT_SYMBOL,
        "embargo_start_utc": DEFAULT_EMBARGO_START_UTC.isoformat(),
        "holdout_start_utc": DEFAULT_HOLDOUT_START_UTC.isoformat(),
        "holdout_end_utc": DEFAULT_HOLDOUT_END_UTC.isoformat(),
        "contaminated_start_utc": DEFAULT_CONTAMINATED_START_UTC.isoformat(),
    }


def assert_not_holdout_path(path: str | Path, *, meta_path: str | Path = DEFAULT_HOLDOUT_META_PATH) -> None:
    """Raise HoldoutAccessError if `path` points inside a holdout directory or matches the locked holdout file."""
    target = Path(path).resolve()
    parts = [part.lower() for part in target.parts]
    if "holdout" in parts:
        raise HoldoutAccessError(
            f"Refused to open locked holdout path via normal loader: {path}. "
            "Only ml_dragonfly.final_holdout_test may read the holdout file."
        )
    spec = load_holdout_spec(meta_path)
    for key in ("holdout_parquet", "warmup_parquet"):
        val = spec.get(key)
        if val and Path(val).resolve() == target:
            raise HoldoutAccessError(
                f"Refused to open locked holdout file via normal loader: {path}. "
                "Only ml_dragonfly.final_holdout_test may read the holdout file."
            )


def assert_no_holdout_rows(
    df: pd.DataFrame,
    *,
    symbol: str | None = None,
    meta_path: str | Path = DEFAULT_HOLDOUT_META_PATH,
    allow_holdout: bool = False,
) -> None:
    """Raise HoldoutAccessError if any timestamp in `df` overlaps the locked holdout window."""
    if allow_holdout or df is None or df.empty or "time" not in df.columns:
        return
    spec = load_holdout_spec(meta_path)
    locked_sym = str(spec.get("symbol", DEFAULT_HOLDOUT_SYMBOL)).upper()
    if symbol is not None and symbol.strip().upper() != locked_sym:
        return

    h_start = pd.to_datetime(spec["holdout_start_utc"], utc=True)
    h_end = pd.to_datetime(spec["holdout_end_utc"], utc=True)
    times = pd.to_datetime(df["time"], utc=True)
    overlap_mask = (times >= h_start) & (times < h_end)
    n_overlap = int(overlap_mask.sum())
    if n_overlap > 0:
        first_bad = times[overlap_mask].min().isoformat()
        last_bad = times[overlap_mask].max().isoformat()
        raise HoldoutAccessError(
            f"Refused to touch {n_overlap} locked holdout rows ({first_bad} .. {last_bad}) "
            f"inside [{h_start.isoformat()}, {h_end.isoformat()}). "
            "Normal training/backtesting/loading cannot access the locked holdout; "
            "use ml_dragonfly.final_holdout_test ONCE in Phase 5."
        )
