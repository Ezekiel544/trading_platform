"""
Trading Research Platform - main entry point.

Fully automated workflow: load config -> connect -> download real
historical candles -> store them -> run backtest -> print analytics.

    python3 main.py

SWITCHING FROM STUB TO YOUR REAL IQ OPTION CONNECTOR REQUIRES NO EDITS
TO THIS FILE. Instead:

  1. Create a file named `my_iqoption_connector.py` next to this file.
  2. In it, define a class `MyIQOptionClient` implementing the
     `IQOptionClient` protocol documented in
     `historical_data_engine/ingestion/iqoption_provider.py`
     (connect, check_connect, get_candles, start_candles_stream,
     get_realtime_candles, stop_candles_stream) -- wrapping whatever
     real connector you already have.
  3. Copy `.env.example` to `.env` and fill in your real credentials.

That's it -- this file automatically detects `my_iqoption_connector.py`
and uses it; if it isn't present, it falls back to a stub (no network
access, no credentials needed) so the demo always runs.
"""

import logging
from datetime import datetime, timedelta, timezone

import numpy as np

from historical_data_engine import (
    HistoricalDataEngine, ParquetStorageBackend, Timeframe,
    IQOptionCandleProvider, ResilientIQOptionClient, load_iqoption_config, IQOptionConnectionError,
)
from backtesting_engine import BacktestEngine, compute_metrics

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
logger = logging.getLogger("main")


class StubIQOptionClient:
    """Fallback used only when `my_iqoption_connector.py` isn't present
    -- no network access, no credentials, deterministic sample data so
    the rest of the pipeline is always demonstrable. See module
    docstring for how to replace this with your real connector."""

    def __init__(self, n=3000, seed=42):
        self.connected = True
        rng = np.random.default_rng(seed)
        steps = rng.normal(0.00001, 0.0003, size=n)
        close = 1.1000 + np.cumsum(steps)
        open_ = np.concatenate([[close[0]], close[:-1]])
        spread = np.abs(rng.normal(0.0003, 0.0001, size=n)) + 0.0001
        high = np.maximum(open_, close) + spread
        low = np.minimum(open_, close) - spread
        volume = rng.uniform(100, 1000, size=n)
        start = datetime(2024, 1, 1, tzinfo=timezone.utc)

        self._all_candles = []
        for i in range(n):
            ts = start + timedelta(minutes=5 * i)
            self._all_candles.append({
                "from": ts.timestamp(), "open": float(open_[i]), "close": float(close[i]),
                "max": float(high[i]), "min": float(low[i]), "volume": float(volume[i]),
            })

    def connect(self):
        self.connected = True
        return True

    def check_connect(self):
        return self.connected

    def get_candles(self, active, interval_seconds, count, end_time):
        eligible = [c for c in self._all_candles if c["from"] <= end_time]
        eligible.sort(key=lambda c: c["from"])
        return eligible[-count:]

    def start_candles_stream(self, active, interval_seconds):
        pass

    def get_realtime_candles(self, active, interval_seconds):
        return {}

    def stop_candles_stream(self, active, interval_seconds):
        pass


def build_client():
    """Auto-detects a real connector; falls back to the stub if none
    is present. This is the ONLY function that changes behavior based
    on whether you've plugged in a real connector -- nothing else in
    this file, or the platform, needs to know or care."""
    try:
        from my_iqoption_connector import MyIQOptionClient
        logger.info("Found my_iqoption_connector.py -- using your real IQ Option connector")
        config = load_iqoption_config(".env")
        raw_client = MyIQOptionClient(email=config.email, password=config.password, account_type=config.account_type)
        return ResilientIQOptionClient(raw_client, config), config
    except ImportError:
        logger.warning(
            "No my_iqoption_connector.py found -- using StubIQOptionClient "
            "(no real network access or credentials). See main.py's docstring "
            "for how to switch to your real connector."
        )
        from historical_data_engine.ingestion.iqoption_config import IQOptionConfig
        stub_config = IQOptionConfig(email="stub@example.com", password="stub-password")
        return StubIQOptionClient(), stub_config


def main():
    print("Trading Research Platform")
    print("=" * 40)

    print("\n1. Building data client...")
    client, config = build_client()
    print(f"   Account type: {config.account_type}")

    print("\n2. Connecting and downloading historical candles...")
    provider = IQOptionCandleProvider(client)
    try:
        storage = ParquetStorageBackend("./data")
        hde = HistoricalDataEngine(storage)
        written = hde.ingest_from_provider(provider, "EURUSD", Timeframe.M5)
        print(f"   {written} candles ingested")
    except IQOptionConnectionError as e:
        print(f"   FAILED to connect: {e}")
        print("   Check your .env credentials and connector implementation.")
        return

    candles = hde.get_candles("EURUSD", Timeframe.M5)
    print(f"   {len(candles)} candles available in storage")

    print("\n3. Running backtest (MACD_CROSS strategy, ATR filter)...")
    engine = BacktestEngine()
    result = engine.run(candles, "MACD_CROSS", expiry_candles=5, filter_names=["ATR_FILTER"])
    print(f"   Accepted signals: {result.accepted_signals}")
    print(f"   Rejected signals: {result.rejected_signals}")
    print(f"   Trades taken:     {len(result.trades)}")

    print("\n4. Performance summary")
    metrics = compute_metrics(result.trades_dataframe, result.accepted_signals, result.rejected_signals)
    print(f"   Win rate:    {metrics.win_rate:.1%}")
    print(f"   Wins/Losses: {metrics.wins}/{metrics.losses}")
    print(f"   Profitability @ 85% payout: {metrics.profitability(0.85):.2f}")

    print("\nDone. See each module's README.md for more (strategies, filters, ")
    print("optimization, analytics, paper trading, signal intelligence).")


if __name__ == "__main__":
    main()