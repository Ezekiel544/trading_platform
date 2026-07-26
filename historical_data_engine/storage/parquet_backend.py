"""
Parquet storage backend.

Layout on disk:

    root/
      <pair>/
        <timeframe>/
          2024-01.parquet
          2024-02.parquet
          ...
          _meta.json      <- cached row count / min / max timestamp

Partitioning by (pair, timeframe, year-month) keeps individual files
small enough to rewrite quickly on ingest, while `read()` only has to
open the partitions that actually overlap the requested date range --
this is what keeps retrieval fast even with millions of candles stored.

`_meta.json` avoids re-scanning every partition file just to answer
"how many candles do we have?" / "what's the date range?".
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

from ..models import Timeframe, CANDLE_COLUMNS
from .base import StorageBackend


def _month_key(ts: pd.Timestamp) -> str:
    return f"{ts.year:04d}-{ts.month:02d}"


class ParquetStorageBackend(StorageBackend):
    def __init__(self, root_dir: str | Path):
        self.root = Path(root_dir)
        self.root.mkdir(parents=True, exist_ok=True)

    # -- path helpers -----------------------------------------------------

    def _pair_dir(self, pair: str, timeframe: Timeframe) -> Path:
        d = self.root / pair / timeframe.value
        d.mkdir(parents=True, exist_ok=True)
        return d

    def _meta_path(self, pair: str, timeframe: Timeframe) -> Path:
        return self._pair_dir(pair, timeframe) / "_meta.json"

    # -- meta cache ---------------------------------------------------------

    def _load_meta(self, pair: str, timeframe: Timeframe) -> dict:
        p = self._meta_path(pair, timeframe)
        if not p.exists():
            return {"count": 0, "min_ts": None, "max_ts": None}
        with open(p) as f:
            return json.load(f)

    def _save_meta(self, pair: str, timeframe: Timeframe, meta: dict) -> None:
        with open(self._meta_path(pair, timeframe), "w") as f:
            json.dump(meta, f)

    def _refresh_meta_from_disk(self, pair: str, timeframe: Timeframe) -> dict:
        """Full recompute -- used after writes so meta never drifts from
        what's actually on disk."""
        d = self._pair_dir(pair, timeframe)
        total = 0
        min_ts = None
        max_ts = None
        for f in sorted(d.glob("*.parquet")):
            pf = pd.read_parquet(f, columns=["timestamp"])
            if pf.empty:
                continue
            total += len(pf)
            fmin, fmax = pf["timestamp"].min(), pf["timestamp"].max()
            min_ts = fmin if min_ts is None or fmin < min_ts else min_ts
            max_ts = fmax if max_ts is None or fmax > max_ts else max_ts
        meta = {
            "count": int(total),
            "min_ts": min_ts.isoformat() if min_ts is not None else None,
            "max_ts": max_ts.isoformat() if max_ts is not None else None,
        }
        self._save_meta(pair, timeframe, meta)
        return meta

    # -- StorageBackend interface ------------------------------------------

    def write(self, df: pd.DataFrame, pair: str, timeframe: Timeframe) -> int:
        if df.empty:
            return 0

        df = df.copy()
        df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True)
        df = df.sort_values("timestamp")
        df["_month"] = df["timestamp"].apply(_month_key)

        new_rows_total = 0
        d = self._pair_dir(pair, timeframe)

        for month, chunk in df.groupby("_month"):
            chunk = chunk.drop(columns="_month")
            path = d / f"{month}.parquet"

            if path.exists():
                existing = pd.read_parquet(path)
                existing["timestamp"] = pd.to_datetime(
                    existing["timestamp"], utc=True
                )
                before = set(existing["timestamp"])
                merged = pd.concat([existing, chunk], ignore_index=True)
                merged = merged.drop_duplicates(subset="timestamp", keep="last")
                merged = merged.sort_values("timestamp").reset_index(drop=True)
                new_rows_total += len(set(chunk["timestamp"]) - before)
            else:
                merged = chunk.drop_duplicates(
                    subset="timestamp", keep="last"
                ).sort_values("timestamp").reset_index(drop=True)
                new_rows_total += len(merged)

            merged = merged[[c for c in CANDLE_COLUMNS if c in merged.columns]]
            merged.to_parquet(path, index=False)

        self._refresh_meta_from_disk(pair, timeframe)
        return new_rows_total

    def read(
        self,
        pair: str,
        timeframe: Timeframe,
        start: datetime | None = None,
        end: datetime | None = None,
    ) -> pd.DataFrame:
        d = self._pair_dir(pair, timeframe)
        files = sorted(d.glob("*.parquet"))
        if not files:
            return pd.DataFrame(columns=CANDLE_COLUMNS)

        if start is not None and start.tzinfo is None:
            start = start.replace(tzinfo=timezone.utc)
        if end is not None and end.tzinfo is None:
            end = end.replace(tzinfo=timezone.utc)

        # Skip partitions that can't possibly overlap [start, end] based
        # on their filename (YYYY-MM) alone -- avoids reading files we
        # don't need.
        relevant_files = []
        for f in files:
            year, month = map(int, f.stem.split("-"))
            month_start = pd.Timestamp(year=year, month=month, day=1, tz="UTC")
            month_end = (month_start + pd.offsets.MonthEnd(1)) + pd.Timedelta(
                hours=23, minutes=59, seconds=59
            )
            if start is not None and month_end < start:
                continue
            if end is not None and month_start > end:
                continue
            relevant_files.append(f)

        if not relevant_files:
            return pd.DataFrame(columns=CANDLE_COLUMNS)

        frames = [pd.read_parquet(f) for f in relevant_files]
        out = pd.concat(frames, ignore_index=True)
        out["timestamp"] = pd.to_datetime(out["timestamp"], utc=True)

        if start is not None:
            out = out[out["timestamp"] >= start]
        if end is not None:
            out = out[out["timestamp"] <= end]

        return out.sort_values("timestamp").reset_index(drop=True)

    def list_pairs(self) -> list[str]:
        return sorted(
            p.name for p in self.root.iterdir() if p.is_dir()
        )

    def list_timeframes(self, pair: str) -> list[str]:
        pair_dir = self.root / pair
        if not pair_dir.exists():
            return []
        return sorted(p.name for p in pair_dir.iterdir() if p.is_dir())

    def candle_count(self, pair: str, timeframe: Timeframe) -> int:
        return self._load_meta(pair, timeframe).get("count", 0)

    def date_range(
        self, pair: str, timeframe: Timeframe
    ) -> tuple[datetime | None, datetime | None]:
        meta = self._load_meta(pair, timeframe)
        min_ts = (
            datetime.fromisoformat(meta["min_ts"]) if meta.get("min_ts") else None
        )
        max_ts = (
            datetime.fromisoformat(meta["max_ts"]) if meta.get("max_ts") else None
        )
        return min_ts, max_ts
