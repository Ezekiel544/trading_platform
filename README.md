# Trading Research Platform

Complete platform: extract this zip once and everything is already in
the right place relative to everything else. Do not extract individual
module zips into separate folders -- they all import from each other
and expect to sit side by side, exactly as they are here.

## Layout

    trading_platform/
      historical_data_engine/   Candle storage, providers (Parquet-backed)
      indicator_engine/          14 indicators, caching, incremental updates
      strategy_engine/            6 strategies, auto-discovery, Signal model
      filter_engine/               17 filters, pipeline, A/B testing
      backtesting_engine/           Look-ahead-safe replay, database, replay dashboard
      optimizer/                    Grid/random/genetic parameter search
      analytics_engine/              Strategy/filter/pair/session intelligence, market regime
      paper_trading_engine/           Live (simulated) paper trading, virtual trades, live dashboard

## Dependency order (each imports from the ones above it)

historical_data_engine -> indicator_engine -> strategy_engine -> filter_engine
-> backtesting_engine -> optimizer
                       -> analytics_engine -> paper_trading_engine

## Quick start

    cd trading_platform
    pip install pandas numpy pyarrow pytest --break-system-packages

    python3 -c "
    from strategy_engine import StrategyEngine
    from backtesting_engine import BacktestEngine
    # ... see each module's own README.md for detailed usage
    "

## Running all tests

    python -m pytest historical_data_engine/tests indicator_engine/tests \
        strategy_engine/tests filter_engine/tests backtesting_engine/tests \
        optimizer/tests analytics_engine/tests paper_trading_engine/tests -q

690+ tests across the whole platform, all passing.

## Each module has its own README.md

For detailed documentation, design rationale, known limitations, and
usage examples for any individual module, see that module's own
`README.md` -- e.g. `paper_trading_engine/README.md`.
