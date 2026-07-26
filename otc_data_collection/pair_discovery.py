"""
OTC pair discovery: figuring out WHICH pairs to scan/collect in the
first place.
"""

from __future__ import annotations

import logging
import threading
import time
from abc import ABC, abstractmethod
from typing import Any, Callable, Optional

logger = logging.getLogger("otc_data_collection.pair_discovery")

DEFAULT_OTC_PAIRS = [
    "EURUSD-OTC", "GBPUSD-OTC", "USDJPY-OTC", "AUDUSD-OTC", "NZDUSD-OTC",
    "EURJPY-OTC", "GBPJPY-OTC", "EURGBP-OTC", "EURAUD-OTC", "CADJPY-OTC",
    "CHFJPY-OTC", "USDCHF-OTC", "AUDJPY-OTC", "EURCAD-OTC", "USDCAD-OTC",
    "AUDCAD-OTC", "AUDCHF-OTC", "AUDNZD-OTC", "CADCHF-OTC", "GBPAUD-OTC",
    "GBPCAD-OTC", "GBPCHF-OTC", "GBPNZD-OTC", "NZDCAD-OTC", "NZDCHF-OTC",
    "NZDJPY-OTC", "EURCHF-OTC", "EURNZD-OTC",
]


class OTCPairSource(ABC):
    @abstractmethod
    def list_otc_pairs(self) -> list[str]:
        raise NotImplementedError


class StaticOTCPairList(OTCPairSource):
    def __init__(self, pairs: Optional[list[str]] = None):
        self.pairs = pairs or list(DEFAULT_OTC_PAIRS)

    def list_otc_pairs(self) -> list[str]:
        return list(self.pairs)


class ClientBackedOTCPairSource(OTCPairSource):
    def __init__(
        self,
        client: Any,
        method_name: str = "get_all_open_time",
        parser: Optional[Callable[[Any], list[str]]] = None,
        fallback: Optional[OTCPairSource] = None,
        timeout_seconds: float = 20.0,
        attempts: int = 3,
        retry_delay_seconds: float = 3.0,
    ):
        self.client = client
        self.method_name = method_name
        self.parser = parser or self._default_parser
        self.fallback = fallback or StaticOTCPairList()
        self.timeout_seconds = timeout_seconds
        self.attempts = max(1, attempts)
        self.retry_delay_seconds = retry_delay_seconds

    @staticmethod
    def _default_parser(raw: Any) -> list[str]:
        pairs = set()
        if isinstance(raw, dict):
            for category in raw.values():
                if isinstance(category, dict):
                    for name, info in category.items():
                        if "OTC" in name.upper():
                            pairs.add(name)
        return sorted(pairs)

    def list_otc_pairs(self) -> list[str]:
        method = getattr(self.client, self.method_name, None)
        if method is None:
            logger.warning(
                "%s has no %s() method -- using static pair list instead of live discovery",
                type(self.client).__name__, self.method_name,
            )
            return self.fallback.list_otc_pairs()

        for attempt in range(1, self.attempts + 1):
            raw, timed_out, error = self._call_with_timeout(method)

            if timed_out:
                logger.warning(
                    "%s() did not respond within %.0fs (attempt %d/%d, likely a flaky connection)",
                    self.method_name, self.timeout_seconds, attempt, self.attempts,
                )
            elif error is not None:
                logger.warning(
                    "%s() failed (attempt %d/%d): %s",
                    self.method_name, attempt, self.attempts, error,
                )
            else:
                parsed = self.parser(raw)
                if parsed:
                    logger.info("Discovered %d live OTC pairs via %s()", len(parsed), self.method_name)
                    return parsed
                logger.warning(
                    "%s() returned no OTC pairs after parsing (attempt %d/%d)",
                    self.method_name, attempt, self.attempts,
                )

            if attempt < self.attempts:
                time.sleep(self.retry_delay_seconds)

        logger.warning(
            "Live pair discovery did not succeed after %d attempt(s) -- "
            "using static pair list instead for this run",
            self.attempts,
        )
        return self.fallback.list_otc_pairs()

    def _call_with_timeout(self, method: Callable[[], Any]) -> tuple[Any, bool, Optional[Exception]]:
        """Runs `method()` on a daemon thread with a timeout. Returns
        (raw_result, timed_out, error). iqoptionapi's underlying
        implementation can hang indefinitely on a flaky connection (its
        own background thread has no timeout) rather than raising -- so
        this is bounded from our side instead. daemon=True is
        deliberate: if it never returns, it gets killed outright at
        interpreter exit instead of blocking shutdown the way a
        ThreadPoolExecutor worker thread would (those are joined by an
        atexit hook even after shutdown(wait=False))."""
        outcome: dict = {}

        def _call() -> None:
            try:
                outcome["raw"] = method()
            except Exception as e:  # noqa: BLE001
                outcome["error"] = e

        worker = threading.Thread(target=_call, name="pair-discovery", daemon=True)
        worker.start()
        worker.join(timeout=self.timeout_seconds)

        if worker.is_alive():
            return None, True, None
        if "error" in outcome:
            return None, False, outcome["error"]
        return outcome.get("raw"), False, None