from __future__ import annotations

import json
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import IO, TYPE_CHECKING, Sequence

from config.validator import RecorderConfig, TradingMode

if TYPE_CHECKING:
    from exchange.indodax_client import Ticker24hr


class MarketDataRecorder:
    def __init__(
        self,
        mode: TradingMode,
        recorder_dir: Path,
        config: RecorderConfig,
    ) -> None:
        self.mode = mode
        self.recorder_dir = recorder_dir.resolve()
        self.config = config
        self._last_record_mono: float = 0.0
        self._file_seq: int = 0
        self._current_path: Path | None = None
        self._handle: IO[str] | None = None
        self._current_bytes: int = 0

    @property
    def enabled(self) -> bool:
        return self.config.enabled

    @property
    def current_file_path(self) -> Path | None:
        return self._current_path

    def _max_bytes(self) -> int:
        return self.config.max_file_mb * 1024 * 1024

    def _open_next_file(self) -> None:
        self.close()
        self.recorder_dir.mkdir(parents=True, exist_ok=True)
        stamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
        self._file_seq += 1
        path = self.recorder_dir / f"market_{self.mode}_{stamp}_{self._file_seq:03d}.jsonl"
        self._handle = path.open("a", encoding="utf-8")
        self._current_path = path
        self._current_bytes = path.stat().st_size if path.exists() else 0

    def maybe_record_tickers(
        self,
        tickers: Sequence[Ticker24hr],
        timestamp_ms: int | None = None,
    ) -> int:
        if not self.config.enabled:
            return 0
        now_mono = time.monotonic()
        if (
            self._last_record_mono > 0.0
            and (now_mono - self._last_record_mono) < self.config.interval_sec
        ):
            return 0
        self._last_record_mono = now_mono
        ts_ms = timestamp_ms if timestamp_ms is not None else int(time.time() * 1000)

        if self._handle is None:
            self._open_next_file()

        max_b = self._max_bytes()
        written = 0
        for ticker in tickers:
            payload = {
                "timestamp_ms": ts_ms,
                "mode": self.mode,
                "symbol": ticker.symbol,
                "last": ticker.last_price,
                "bid": ticker.bid_price,
                "ask": ticker.ask_price,
                "quote_vol_24h": ticker.quote_volume,
                "chg_24h_pct": ticker.price_change_percent,
            }
            line = json.dumps(payload, separators=(",", ":"), ensure_ascii=False) + "\n"
            line_bytes = len(line.encode("utf-8"))
            if self._current_bytes > 0 and (self._current_bytes + line_bytes) > max_b:
                self._open_next_file()
            assert self._handle is not None
            self._handle.write(line)
            self._current_bytes += line_bytes
            written += 1

        if self._handle is not None:
            self._handle.flush()
        return written

    def close(self) -> None:
        if self._handle is not None:
            try:
                self._handle.flush()
            finally:
                self._handle.close()
                self._handle = None
