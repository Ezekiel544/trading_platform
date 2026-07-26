"""
Results Database: permanent storage for backtest runs and every trade
they produced. Backed by SQLite (stdlib, no extra dependency) so
results survive across processes -- "store every backtest permanently"
and "this makes experiments reproducible", per the spec.

JSON-shaped fields (confidence_breakdown, filter_results,
indicators_at_entry, params) are stored as JSON text columns -- SQLite
has no native nested-object type, and this keeps the schema simple
while remaining fully queryable via `trades_dataframe()`.
"""

from __future__ import annotations

import json
import sqlite3
from typing import Optional

import pandas as pd

from .models import RunMetadata, TradeRecord

_SCHEMA = """
CREATE TABLE IF NOT EXISTS runs (
    run_id TEXT PRIMARY KEY,
    created_at TEXT NOT NULL,
    strategy_name TEXT NOT NULL,
    strategy_version TEXT NOT NULL,
    strategy_params TEXT NOT NULL,
    filter_names TEXT NOT NULL,
    filter_params TEXT NOT NULL,
    dataset_description TEXT,
    pair TEXT NOT NULL,
    timeframe TEXT NOT NULL,
    expiry_candles INTEGER NOT NULL,
    start_timestamp TEXT NOT NULL,
    end_timestamp TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS trades (
    trade_id TEXT PRIMARY KEY,
    run_id TEXT NOT NULL REFERENCES runs(run_id),
    strategy_name TEXT NOT NULL,
    strategy_version TEXT NOT NULL,
    filter_configuration TEXT NOT NULL,
    pair TEXT NOT NULL,
    timeframe TEXT NOT NULL,
    signal_timestamp TEXT NOT NULL,
    entry_time TEXT NOT NULL,
    entry_price REAL NOT NULL,
    expiry_candles INTEGER NOT NULL,
    exit_time TEXT NOT NULL,
    exit_price REAL NOT NULL,
    direction TEXT NOT NULL,
    outcome TEXT NOT NULL,
    confidence REAL NOT NULL,
    confidence_breakdown TEXT NOT NULL,
    filter_results TEXT NOT NULL,
    indicators_at_entry TEXT NOT NULL,
    market_session TEXT NOT NULL,
    weekday INTEGER NOT NULL,
    hour INTEGER NOT NULL,
    market_state TEXT NOT NULL,
    volatility REAL NOT NULL,
    trend_strength REAL NOT NULL,
    params TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_trades_run_id ON trades(run_id);
CREATE INDEX IF NOT EXISTS idx_trades_pair ON trades(pair);
CREATE INDEX IF NOT EXISTS idx_trades_signal_timestamp ON trades(signal_timestamp);
"""


class ResultsDatabase:
    def __init__(self, path: str = ":memory:"):
        self.path = path
        self._conn = sqlite3.connect(path, check_same_thread=False)
        self._conn.executescript(_SCHEMA)
        self._conn.commit()

    def close(self) -> None:
        self._conn.close()

    # -- writes -----------------------------------------------------------------

    def save_run(self, run: RunMetadata) -> None:
        self._conn.execute(
            """INSERT OR REPLACE INTO runs VALUES
            (?,?,?,?,?,?,?,?,?,?,?,?,?)""",
            (
                run.run_id, run.created_at.isoformat(), run.strategy_name, run.strategy_version,
                json.dumps(run.strategy_params), json.dumps(run.filter_names),
                json.dumps(run.filter_params), run.dataset_description, run.pair, run.timeframe,
                run.expiry_candles, run.start_timestamp.isoformat(), run.end_timestamp.isoformat(),
            ),
        )
        self._conn.commit()

    def save_trade(self, trade: TradeRecord) -> None:
        self._conn.execute(
            """INSERT OR REPLACE INTO trades VALUES
            (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
            (
                trade.trade_id, trade.run_id, trade.strategy_name, trade.strategy_version,
                json.dumps(trade.filter_configuration), trade.pair, trade.timeframe,
                trade.signal_timestamp.isoformat(), trade.entry_time.isoformat(), trade.entry_price,
                trade.expiry_candles, trade.exit_time.isoformat(), trade.exit_price, trade.direction,
                trade.outcome.value, trade.confidence, json.dumps(trade.confidence_breakdown),
                json.dumps(trade.filter_results), json.dumps(trade.indicators_at_entry),
                trade.market_session, trade.weekday, trade.hour, trade.market_state,
                trade.volatility, trade.trend_strength, json.dumps(trade.params),
            ),
        )
        self._conn.commit()

    def save_trades(self, trades: list[TradeRecord]) -> None:
        for t in trades:
            self.save_trade(t)

    # -- reads --------------------------------------------------------------------

    def get_run(self, run_id: str) -> Optional[dict]:
        row = self._conn.execute("SELECT * FROM runs WHERE run_id = ?", (run_id,)).fetchone()
        if row is None:
            return None
        cols = [c[0] for c in self._conn.execute("SELECT * FROM runs LIMIT 0").description]
        d = dict(zip(cols, row))
        d["strategy_params"] = json.loads(d["strategy_params"])
        d["filter_names"] = json.loads(d["filter_names"])
        d["filter_params"] = json.loads(d["filter_params"])
        return d

    def list_runs(self) -> pd.DataFrame:
        return pd.read_sql_query("SELECT * FROM runs ORDER BY created_at DESC", self._conn)

    def trades_dataframe(self, run_id: Optional[str] = None) -> pd.DataFrame:
        if run_id:
            df = pd.read_sql_query("SELECT * FROM trades WHERE run_id = ?", self._conn, params=(run_id,))
        else:
            df = pd.read_sql_query("SELECT * FROM trades", self._conn)
        if df.empty:
            return df
        for col in ("signal_timestamp", "entry_time", "exit_time"):
            df[col] = pd.to_datetime(df[col])
        for col in ("filter_configuration", "confidence_breakdown", "filter_results", "indicators_at_entry", "params"):
            df[col] = df[col].apply(json.loads)
        return df

    def delete_run(self, run_id: str) -> None:
        self._conn.execute("DELETE FROM trades WHERE run_id = ?", (run_id,))
        self._conn.execute("DELETE FROM runs WHERE run_id = ?", (run_id,))
        self._conn.commit()
