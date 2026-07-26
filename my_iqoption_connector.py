"""
Real IQ Option connector for the trading platform -- built strictly on
the method calls demonstrated working in your PullbackSniperBot script.
"""

from __future__ import annotations

import threading
import time
from typing import Optional

from iqoptionapi.stable_api import IQ_Option


class MyIQOptionClient:
    def __init__(self, email: str, password: str, account_type: str = "PRACTICE"):
        self.email = email
        self.account_type = account_type
        self.api = IQ_Option(email, password)
        self._connected = False

    def connect(self) -> bool:
        check, reason = self.api.connect()
        if not check:
            self._connected = False
            raise ConnectionError(f"IQ Option login failed: {reason}")
        self.api.change_balance(self.account_type)
        self._connected = True

        # The library ships with a hardcoded, frozen name->ID table for
        # assets (iqoptionapi/constants.py, literally commented
        # "~~~need to update~~~"). get_candles() rejects any active not
        # in that table with "Asset X not found on consts" -- which is
        # exactly why many newer OTC pairs (crypto, indices, meme
        # coins) failed even though they're real, tradeable assets on
        # your account. update_ACTIVES_OPCODE() is a built-in library
        # method that refreshes that table from the live server
        # (binary/turbo/crypto/forex/cfd actives) instead of the stale
        # bundled snapshot.
        #
        # It's run on a timed daemon thread rather than called directly:
        # internally it calls get_all_init(), which has its own `while
        # True` retry loop with NO timeout -- on a flaky connection it
        # can hang forever, exactly like get_all_open_time() did during
        # pair discovery. daemon=True means if it never returns, it's
        # killed outright at interpreter exit rather than blocking
        # shutdown. Either way, this is non-fatal: get_candles just
        # falls back to whatever the stale table already had.
        refresh_error: dict = {}

        def _refresh() -> None:
            try:
                self.api.update_ACTIVES_OPCODE()
            except Exception as e:
                refresh_error["error"] = e

        worker = threading.Thread(target=_refresh, name="refresh-actives", daemon=True)
        worker.start()
        worker.join(timeout=25.0)

        if worker.is_alive():
            print("Warning: refreshing the live asset ID table timed out (likely a "
                  "flaky connection); some newer pairs may still show 'not found on "
                  "consts' this run. Try --retry-errors again later.")
        elif "error" in refresh_error:
            print(f"Warning: could not refresh live asset ID table ({refresh_error['error']}); "
                  f"some newer pairs may still show 'not found on consts'.")

        return True

    def check_connect(self) -> bool:
        try:
            return bool(self.api.check_connect())
        except AttributeError:
            try:
                self.api.get_balance()
                return True
            except Exception:
                return False
        except Exception:
            return False

    def get_candles(self, active: str, interval_seconds: int, count: int, end_time: float) -> list[dict]:
        return self.api.get_candles(active, interval_seconds, count, end_time)

    def get_all_open_time(self):
        """Forwards to the underlying iqoptionapi client's asset list --
        used by ClientBackedOTCPairSource to discover which OTC pairs
        actually exist on this account right now, instead of relying on
        a static guessed list. If your installed iqoptionapi version
        doesn't expose this method (or returns a different shape),
        ClientBackedOTCPairSource falls back to the static list
        automatically -- nothing breaks, it just stops discovering live."""
        return self.api.get_all_open_time()

    def start_candles_stream(self, active: str, interval_seconds: int) -> None:
        pass

    def get_realtime_candles(self, active: str, interval_seconds: int) -> dict:
        raw = self.api.get_candles(active, interval_seconds, 2, time.time())
        return {c["from"]: c for c in raw}

    def stop_candles_stream(self, active: str, interval_seconds: int) -> None:
        pass