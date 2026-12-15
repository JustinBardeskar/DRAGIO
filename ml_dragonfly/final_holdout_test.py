"""Exclusive Locked Final Holdout Loader (Phase 5 ONLY).

This is the ONLY module permitted to open `data/holdout/XAUUSD_M1_holdout.parquet`.
Every access:
  1. Verifies the SHA-256 digest and row count against `data/holdout.json` BEFORE returning data.
  2. Appends an immutable audit entry (UTC timestamp, caller script, git commit hash, file, sha256, rows)
     to `data/holdout/holdout_access.log`.
"""

from __future__ import annotations

import json
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd

from ml_dragonfly.holdout_guard import (
    DEFAULT_HOLDOUT_DIR,
    DEFAULT_HOLDOUT_META_PATH,
    HoldoutIntegrityError,
    sha256_file,
)


def _get_git_commit_hash() -> str:
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"],
            stderr=subprocess.DEVNULL,
            text=True,
            timeout=3,
        ).strip()
        return out or "no-git"
    except Exception:
        return "no-git"


def load_locked_holdout(
    *,
    meta_path: str | Path = DEFAULT_HOLDOUT_META_PATH,
    access_log_path: str | Path | None = None,
    caller_script: str | None = None,
    include_warmup: bool = True,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    """Verify SHA-256 integrity, log access to holdout_access.log, and return `(warmup_df, holdout_df, meta)`."""
    meta_file = Path(meta_path)
    if not meta_file.exists():
        raise FileNotFoundError(f"Locked holdout metadata not found: {meta_file}")

    meta = json.loads(meta_file.read_text(encoding="utf-8"))
    holdout_path = Path(meta["holdout_parquet"])
    if not holdout_path.exists():
        raise FileNotFoundError(f"Locked holdout parquet not found: {holdout_path}")

    expected_sha = str(meta["holdout_sha256"])
    actual_sha = sha256_file(holdout_path)
    if actual_sha != expected_sha:
        raise HoldoutIntegrityError(
            f"Holdout SHA-256 mismatch for {holdout_path}: expected {expected_sha}, got {actual_sha}."
        )

    holdout_df = pd.read_parquet(holdout_path)
    holdout_df["time"] = pd.to_datetime(holdout_df["time"], utc=True)
    expected_rows = int(meta["holdout_rows"])
    if len(holdout_df) != expected_rows:
        raise HoldoutIntegrityError(
            f"Holdout row count mismatch for {holdout_path}: expected {expected_rows}, got {len(holdout_df)}."
        )

    warmup_df = pd.DataFrame(columns=holdout_df.columns)
    if include_warmup and meta.get("warmup_parquet"):
        warmup_path = Path(meta["warmup_parquet"])
        if not warmup_path.exists():
            raise FileNotFoundError(f"Holdout warmup parquet not found: {warmup_path}")
        expected_w_sha = str(meta["warmup_sha256"])
        actual_w_sha = sha256_file(warmup_path)
        if actual_w_sha != expected_w_sha:
            raise HoldoutIntegrityError(
                f"Warmup SHA-256 mismatch for {warmup_path}: expected {expected_w_sha}, got {actual_w_sha}."
            )
        warmup_df = pd.read_parquet(warmup_path)
        warmup_df["time"] = pd.to_datetime(warmup_df["time"], utc=True)
        expected_w_rows = int(meta["warmup_rows"])
        if len(warmup_df) != expected_w_rows:
            raise HoldoutIntegrityError(
                f"Warmup row count mismatch for {warmup_path}: expected {expected_w_rows}, got {len(warmup_df)}."
            )

    log_file = Path(access_log_path) if access_log_path is not None else (DEFAULT_HOLDOUT_DIR / "holdout_access.log")
    log_file.parent.mkdir(parents=True, exist_ok=True)
    ts = datetime.now(timezone.utc).isoformat()
    script_name = caller_script or (Path(sys.argv[0]).name if sys.argv else "unknown")
    git_hash = _get_git_commit_hash()
    log_line = (
        f"{ts} | script={script_name} | git={git_hash} | "
        f"holdout_file={holdout_path} | sha256={actual_sha} | rows={len(holdout_df)}\n"
    )
    with log_file.open("a", encoding="utf-8") as fh:
        fh.write(log_line)

    return warmup_df, holdout_df, meta
