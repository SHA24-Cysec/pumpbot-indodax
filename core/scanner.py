from __future__ import annotations

import asyncio
import math
import time
from collections import deque
from dataclasses import dataclass
from decimal import Decimal

from pydantic import BaseModel, ConfigDict, Field

from config.validator import BotConfig, CandleTimeframe, PumpSignalBasis, PumpWeightsConfig
from core.risk import SizingResult, calculate_position_size, check_orderbook_depth
from core.strategy import TradePlan, compute_wilder_atr, evaluate_trade_plan
from exchange.indodax_client import (
    BookTicker,
    Candle,
    IndodaxAPIError,
    IndodaxPublicClient,
    OrderBook,
    PairInfo,
    Ticker24hr,
)
from storage.event_logger import EventLogger

_TIMEFRAME_SECONDS: dict[CandleTimeframe, int] = {
    "1": 60,
    "15": 900,
    "30": 1800,
    "60": 3600,
    "240": 14400,
    "1D": 86400,
    "3D": 259200,
    "1W": 604800,
}


@dataclass(frozen=True)
class TickerPoint:
    timestamp_ms: int
    last_price: float
    quote_volume_24h: float
    bid_price: float
    ask_price: float


@dataclass
class PendingRetestSetup:
    symbol: str
    breakout_level: float
    peak_price: float
    initial_atr: float
    pump_score: float
    created_at_ms: int
    expires_at_ms: int


@dataclass
class _CandleCacheEntry:
    fetched_at_monotonic: float
    candles: list[Candle]


class PumpMetrics(BaseModel):
    model_config = ConfigDict(extra="forbid")

    symbol: str
    pump_score: float
    volume_spike_ratio: float
    price_change_n_min_pct: float
    price_acceleration_pct: float
    volume_component_score: float
    change_component_score: float
    acceleration_component_score: float


class PumpCandidate(BaseModel):
    model_config = ConfigDict(extra="forbid")

    symbol: str
    display_symbol: str
    last_price: float
    bid_price: float
    ask_price: float
    spread_pct: float
    quote_volume_24h_idr: float
    pump_score: float
    volume_spike_ratio: float
    price_change_n_min_pct: float
    price_change_24h_pct: float = 0.0
    price_acceleration_pct: float
    atr: float | None = None
    atr_above_mean: float | None = None
    bid_depth_idr: float = 0.0
    ask_depth_idr: float = 0.0
    signal_ready: bool = False
    rejection_reason: str | None = None
    trade_plan: TradePlan | None = None
    sizing: SizingResult | None = None


class ScanCycleSummary(BaseModel):
    model_config = ConfigDict(extra="forbid")

    timestamp_ms: int
    total_idr_pairs: int
    eligible_pairs: int
    deep_scanned_pairs: int
    candidates: list[PumpCandidate] = Field(default_factory=list)
    approved_signals: list[PumpCandidate] = Field(default_factory=list)
    pending_retest_symbols: list[str] = Field(default_factory=list)
    cooldown_symbols: list[str] = Field(default_factory=list)
    stale_data: bool = False
    errors: list[str] = Field(default_factory=list)


class CooldownTracker:
    def __init__(self) -> None:
        self._until_ms: dict[str, int] = {}

    def record_sl_cooldown(
        self,
        symbol: str,
        cooldown_sec: float,
        now_ms: int | None = None,
    ) -> int:
        if cooldown_sec <= 0.0:
            self._until_ms.pop(symbol, None)
            return 0
        base_ms = now_ms if now_ms is not None else int(time.time() * 1000)
        until = base_ms + int(cooldown_sec * 1000)
        self._until_ms[symbol] = until
        return until

    def is_in_cooldown(self, symbol: str, now_ms: int | None = None) -> bool:
        until = self._until_ms.get(symbol)
        if until is None:
            return False
        current = now_ms if now_ms is not None else int(time.time() * 1000)
        if current >= until:
            self._until_ms.pop(symbol, None)
            return False
        return True

    def active_symbols(self, now_ms: int | None = None) -> list[str]:
        current = now_ms if now_ms is not None else int(time.time() * 1000)
        active: list[str] = []
        expired: list[str] = []
        for sym, until in self._until_ms.items():
            if current < until:
                active.append(sym)
            else:
                expired.append(sym)
        for sym in expired:
            self._until_ms.pop(sym, None)
        return sorted(active)


def compute_pump_score(
    candles: list[Candle],
    current_price: float,
    lookback_minutes: int,
    volume_lookback_candles: int,
    timeframe: CandleTimeframe,
    weights: PumpWeightsConfig,
    ticker_window: deque[TickerPoint] | None = None,
    now_ms: int | None = None,
    price_change_24h_pct: float = 0.0,
    signal_basis: PumpSignalBasis = "24h",
) -> PumpMetrics | None:
    if len(candles) < 3 or current_price <= 0.0:
        return None

    symbol_placeholder = "PAIR"
    tf_sec = _TIMEFRAME_SECONDS[timeframe]
    if len(candles) >= 5:
        baseline_slice = candles[-2 - volume_lookback_candles : -2]
        recent_vol = max(
            candles[-1].volume,
            (candles[-1].volume + candles[-2].volume) / 2.0,
        )
    else:
        baseline_slice = candles[:-1]
        recent_vol = candles[-1].volume

    avg_vol = (
        sum(c.volume for c in baseline_slice) / float(len(baseline_slice))
        if baseline_slice
        else 0.0
    )

    if avg_vol > 0.0:
        volume_spike_ratio = recent_vol / avg_vol
    elif recent_vol > 0.0:
        volume_spike_ratio = 5.0
    else:
        volume_spike_ratio = 0.0

    price_change_n_min_pct = 0.0
    price_acceleration_pct = 0.0
    used_window = False

    current_ms = now_ms if now_ms is not None else int(time.time() * 1000)
    window_ms = lookback_minutes * 60 * 1000
    if ticker_window and len(ticker_window) >= 3:
        oldest = ticker_window[0]
        span_ms = current_ms - oldest.timestamp_ms
        if span_ms >= int(window_ms * 0.6):
            target_start_ms = current_ms - window_ms
            target_mid_ms = current_ms - (window_ms // 2)
            start_pt = min(ticker_window, key=lambda p: abs(p.timestamp_ms - target_start_ms))
            mid_pt = min(ticker_window, key=lambda p: abs(p.timestamp_ms - target_mid_ms))
            if start_pt.last_price > 0.0 and mid_pt.last_price > 0.0:
                price_change_n_min_pct = (
                    (current_price - start_pt.last_price) / start_pt.last_price
                ) * 100.0
                r_prev = ((mid_pt.last_price - start_pt.last_price) / start_pt.last_price) * 100.0
                r_recent = ((current_price - mid_pt.last_price) / mid_pt.last_price) * 100.0
                price_acceleration_pct = r_recent - r_prev if r_recent > 0.0 else -abs(r_recent - r_prev)
                used_window = True

    if not used_window:
        lookback_bars = max(2, math.ceil((lookback_minutes * 60) / float(tf_sec)))
        start_idx = max(0, len(candles) - 1 - lookback_bars)
        mid_idx = min(len(candles) - 1, max(start_idx + 1, (start_idx + len(candles) - 1) // 2))
        start_px = candles[start_idx].close
        mid_px = candles[mid_idx].close
        if start_px <= 0.0 or mid_px <= 0.0:
            return None
        price_change_n_min_pct = ((current_price - start_px) / start_px) * 100.0
        r_prev = ((mid_px - start_px) / start_px) * 100.0
        r_recent = ((current_price - mid_px) / mid_px) * 100.0
        price_acceleration_pct = r_recent - r_prev if r_recent > 0.0 else -abs(r_recent - r_prev)

    vol_score = min(100.0, max(0.0, ((volume_spike_ratio - 1.0) / 4.0) * 100.0))
    chg_score = min(100.0, max(0.0, (price_change_n_min_pct / 5.0) * 100.0))
    acc_score = (
        min(100.0, max(0.0, (price_acceleration_pct / 2.5) * 100.0))
        if price_acceleration_pct > 0.0
        else 0.0
    )

    if signal_basis == "24h":
        day_chg_score = min(100.0, max(0.0, (price_change_24h_pct / 20.0) * 100.0))
        pump_score = (0.70 * day_chg_score) + (0.30 * vol_score)
        chg_score = day_chg_score
    else:
        total_w = weights.volume_spike + weights.price_change_pct + weights.price_acceleration
        pump_score = (
            weights.volume_spike * vol_score
            + weights.price_change_pct * chg_score
            + weights.price_acceleration * acc_score
        ) / total_w

    return PumpMetrics(
        symbol=symbol_placeholder,
        pump_score=pump_score,
        volume_spike_ratio=volume_spike_ratio,
        price_change_n_min_pct=price_change_n_min_pct,
        price_acceleration_pct=price_acceleration_pct,
        volume_component_score=vol_score,
        change_component_score=chg_score,
        acceleration_component_score=acc_score,
    )


class PumpScanner:
    def __init__(
        self,
        config: BotConfig,
        public_client: IndodaxPublicClient,
        event_logger: EventLogger | None = None,
        max_deep_candidates_per_scan: int = 10,
        cooldowns: CooldownTracker | None = None,
    ) -> None:
        self.config = config
        self.public_client = public_client
        self.event_logger = event_logger
        self.max_deep_candidates_per_scan = max(1, int(max_deep_candidates_per_scan))
        self.cooldowns = cooldowns or CooldownTracker()
        self.pending_retests: dict[str, PendingRetestSetup] = {}
        self._pairs_by_symbol: dict[str, PairInfo] = {}
        self._pairs_last_refresh: float = 0.0
        self._ticker_history: dict[str, deque[TickerPoint]] = {}
        self._candle_cache: dict[str, _CandleCacheEntry] = {}
        self._deep_semaphore = asyncio.Semaphore(4)
        self.last_summary: ScanCycleSummary | None = None
        self.last_tickers: list[Ticker24hr] = []

    @property
    def pairs_by_symbol(self) -> dict[str, PairInfo]:
        return self._pairs_by_symbol

    async def refresh_pairs_if_needed(self, force: bool = False) -> None:
        now_mono = time.monotonic()
        if (
            not force
            and self._pairs_by_symbol
            and (now_mono - self._pairs_last_refresh) < self.config.exchange.pair_refresh_interval_sec
        ):
            return
        idr_pairs = await self.public_client.get_idr_pairs(only_tradable=True)
        increments = await self.public_client.get_price_increments()
        updated: dict[str, PairInfo] = {}
        for pair in idr_pairs:
            inc = increments.get(pair.ticker_id)
            if inc is not None and inc > Decimal("0") and inc != pair.price_precision:
                pair = pair.model_copy(update={"price_precision": inc})
            updated[pair.symbol] = pair
        self._pairs_by_symbol = updated
        self._pairs_last_refresh = now_mono

    def _record_ticker_point(self, ticker: Ticker24hr, now_ms: int) -> None:
        max_window_ms = max(self.config.scanner.lookback_minutes * 3, 15) * 60 * 1000
        history = self._ticker_history.get(ticker.symbol)
        if history is None:
            history = deque(maxlen=600)
            self._ticker_history[ticker.symbol] = history
        history.append(
            TickerPoint(
                timestamp_ms=now_ms,
                last_price=ticker.last_price,
                quote_volume_24h=ticker.quote_volume,
                bid_price=ticker.bid_price,
                ask_price=ticker.ask_price,
            )
        )
        cutoff = now_ms - max_window_ms
        while history and history[0].timestamp_ms < cutoff:
            history.popleft()

    def _preliminary_rank_key(self, ticker: Ticker24hr, now_ms: int) -> float:
        if self.config.scanner.signal_basis == "24h":
            vol_bonus = math.log1p(max(0.0, ticker.quote_volume) / 1_000_000.0)
            return (ticker.price_change_percent * 10.0) + vol_bonus
        history = self._ticker_history.get(ticker.symbol)
        short_gain = 0.0
        vol_rate = 0.0
        if history and len(history) >= 2:
            target_ms = now_ms - (self.config.scanner.lookback_minutes * 60 * 1000)
            ref = min(history, key=lambda p: abs(p.timestamp_ms - target_ms))
            if ref.last_price > 0.0:
                short_gain = ((ticker.last_price - ref.last_price) / ref.last_price) * 100.0
            vol_delta = max(0.0, ticker.quote_volume - ref.quote_volume_24h)
            vol_rate = math.log1p(vol_delta / 1_000_000.0)
        return (short_gain * 3.0) + max(0.0, ticker.price_change_percent) + (vol_rate * 2.0)

    def _candle_cache_ttl(self) -> float:
        tf_sec = _TIMEFRAME_SECONDS[self.config.strategy.candle_timeframe]
        return min(30.0, max(10.0, tf_sec * 0.25))

    async def _get_candles_cached(self, symbol: str) -> list[Candle]:
        now_mono = time.monotonic()
        cached = self._candle_cache.get(symbol)
        if cached is not None and (now_mono - cached.fetched_at_monotonic) < self._candle_cache_ttl():
            return cached.candles

        tf = self.config.strategy.candle_timeframe
        tf_sec = _TIMEFRAME_SECONDS[tf]
        needed_bars = max(
            self.config.strategy.atr_period + 6,
            self.config.scanner.volume_lookback_candles + 6,
            math.ceil((self.config.scanner.lookback_minutes * 60) / float(tf_sec)) + 6,
        )
        to_ts = int(time.time())
        from_ts = max(0, to_ts - (needed_bars * tf_sec * 2))
        candles = await self.public_client.get_ohlcv(symbol, tf, from_ts, to_ts)
        self._candle_cache[symbol] = _CandleCacheEntry(
            fetched_at_monotonic=now_mono,
            candles=candles,
        )
        return candles

    def _evaluate_anti_fomo(
        self,
        symbol: str,
        current_price: float,
        atr: float,
        mean_close: float,
        atr_above_mean: float,
        pump_score: float,
        now_ms: int,
    ) -> tuple[bool, str | None]:
        mode = self.config.scanner.anti_fomo_mode
        if mode == "off":
            return True, None
        if mode == "reject":
            if atr_above_mean > self.config.scanner.max_atr_above_mean:
                return False, "anti_fomo_overextended"
            return True, None

        existing = self.pending_retests.get(symbol)
        if existing is None:
            if atr_above_mean > self.config.scanner.max_atr_above_mean:
                breakout_level = mean_close + (self.config.scanner.max_atr_above_mean * atr)
                expires_ms = now_ms + int(self.config.scanner.retest_max_wait_sec * 1000)
                self.pending_retests[symbol] = PendingRetestSetup(
                    symbol=symbol,
                    breakout_level=breakout_level,
                    peak_price=current_price,
                    initial_atr=atr,
                    pump_score=pump_score,
                    created_at_ms=now_ms,
                    expires_at_ms=expires_ms,
                )
                return False, "waiting_retest_setup"
            return True, None

        existing.peak_price = max(existing.peak_price, current_price)
        if now_ms > existing.expires_at_ms:
            self.pending_retests.pop(symbol, None)
            return False, "retest_timeout"
        if current_price <= mean_close:
            self.pending_retests.pop(symbol, None)
            return False, "retest_failed_support"

        pullback_target = existing.peak_price - (self.config.scanner.retest_pullback_atr * atr)
        if current_price <= pullback_target or atr_above_mean <= self.config.scanner.max_atr_above_mean:
            self.pending_retests.pop(symbol, None)
            return True, None
        return False, "waiting_retest_pullback"

    async def _evaluate_candidate(
        self,
        pair: PairInfo,
        ticker: Ticker24hr,
        equity_idr: float,
        free_idr: float,
        now_ms: int,
        errors: list[str],
    ) -> PumpCandidate | None:
        spread_pct = (
            (ticker.ask_price - ticker.bid_price) / ticker.ask_price
            if ticker.ask_price > 0.0
            else 1.0
        )
        async with self._deep_semaphore:
            try:
                candles = await self._get_candles_cached(pair.symbol)
            except IndodaxAPIError as exc:
                errors.append(f"{pair.symbol}:ohlcv:{exc}")
                return None

            metrics = compute_pump_score(
                candles=candles,
                current_price=ticker.last_price,
                lookback_minutes=self.config.scanner.lookback_minutes,
                volume_lookback_candles=self.config.scanner.volume_lookback_candles,
                timeframe=self.config.strategy.candle_timeframe,
                weights=self.config.scanner.weights,
                ticker_window=self._ticker_history.get(pair.symbol),
                now_ms=now_ms,
                price_change_24h_pct=ticker.price_change_percent,
                signal_basis=self.config.scanner.signal_basis,
            )
            if metrics is None:
                return PumpCandidate(
                    symbol=pair.symbol,
                    display_symbol=pair.display_symbol,
                    last_price=ticker.last_price,
                    bid_price=ticker.bid_price,
                    ask_price=ticker.ask_price,
                    spread_pct=spread_pct,
                    quote_volume_24h_idr=ticker.quote_volume,
                    pump_score=0.0,
                    volume_spike_ratio=0.0,
                    price_change_n_min_pct=0.0,
                    price_change_24h_pct=ticker.price_change_percent,
                    price_acceleration_pct=0.0,
                    signal_ready=False,
                    rejection_reason="insufficient_candles",
                )

            in_retest = pair.symbol in self.pending_retests
            if not in_retest:
                if self.config.scanner.signal_basis == "24h":
                    if ticker.price_change_percent < self.config.scanner.min_24h_change_pct:
                        return PumpCandidate(
                            symbol=pair.symbol,
                            display_symbol=pair.display_symbol,
                            last_price=ticker.last_price,
                            bid_price=ticker.bid_price,
                            ask_price=ticker.ask_price,
                            spread_pct=spread_pct,
                            quote_volume_24h_idr=ticker.quote_volume,
                            pump_score=metrics.pump_score,
                            volume_spike_ratio=metrics.volume_spike_ratio,
                            price_change_n_min_pct=metrics.price_change_n_min_pct,
                            price_change_24h_pct=ticker.price_change_percent,
                            price_acceleration_pct=metrics.price_acceleration_pct,
                            signal_ready=False,
                            rejection_reason="24h_change_below_minimum",
                        )
                else:
                    if metrics.price_change_n_min_pct <= 0.0:
                        return PumpCandidate(
                            symbol=pair.symbol,
                            display_symbol=pair.display_symbol,
                            last_price=ticker.last_price,
                            bid_price=ticker.bid_price,
                            ask_price=ticker.ask_price,
                            spread_pct=spread_pct,
                            quote_volume_24h_idr=ticker.quote_volume,
                            pump_score=metrics.pump_score,
                            volume_spike_ratio=metrics.volume_spike_ratio,
                            price_change_n_min_pct=metrics.price_change_n_min_pct,
                            price_change_24h_pct=ticker.price_change_percent,
                            price_acceleration_pct=metrics.price_acceleration_pct,
                            signal_ready=False,
                            rejection_reason="non_positive_momentum",
                        )
                    if metrics.pump_score < self.config.scanner.min_pump_score:
                        return PumpCandidate(
                            symbol=pair.symbol,
                            display_symbol=pair.display_symbol,
                            last_price=ticker.last_price,
                            bid_price=ticker.bid_price,
                            ask_price=ticker.ask_price,
                            spread_pct=spread_pct,
                            quote_volume_24h_idr=ticker.quote_volume,
                            pump_score=metrics.pump_score,
                            volume_spike_ratio=metrics.volume_spike_ratio,
                            price_change_n_min_pct=metrics.price_change_n_min_pct,
                            price_change_24h_pct=ticker.price_change_percent,
                            price_acceleration_pct=metrics.price_acceleration_pct,
                            signal_ready=False,
                            rejection_reason="pump_score_below_minimum",
                        )

            try:
                atr_res = compute_wilder_atr(candles, self.config.strategy.atr_period)
            except ValueError:
                return PumpCandidate(
                    symbol=pair.symbol,
                    display_symbol=pair.display_symbol,
                    last_price=ticker.last_price,
                    bid_price=ticker.bid_price,
                    ask_price=ticker.ask_price,
                    spread_pct=spread_pct,
                    quote_volume_24h_idr=ticker.quote_volume,
                    pump_score=metrics.pump_score,
                    volume_spike_ratio=metrics.volume_spike_ratio,
                    price_change_n_min_pct=metrics.price_change_n_min_pct,
                    price_change_24h_pct=ticker.price_change_percent,
                    price_acceleration_pct=metrics.price_acceleration_pct,
                    signal_ready=False,
                    rejection_reason="insufficient_candles_or_zero_atr",
                )

            atr_above_mean = (ticker.last_price - atr_res.mean_close) / atr_res.atr
            fomo_ok, fomo_reason = self._evaluate_anti_fomo(
                symbol=pair.symbol,
                current_price=ticker.last_price,
                atr=atr_res.atr,
                mean_close=atr_res.mean_close,
                atr_above_mean=atr_above_mean,
                pump_score=metrics.pump_score,
                now_ms=now_ms,
            )
            if not fomo_ok:
                return PumpCandidate(
                    symbol=pair.symbol,
                    display_symbol=pair.display_symbol,
                    last_price=ticker.last_price,
                    bid_price=ticker.bid_price,
                    ask_price=ticker.ask_price,
                    spread_pct=spread_pct,
                    quote_volume_24h_idr=ticker.quote_volume,
                    pump_score=metrics.pump_score,
                    volume_spike_ratio=metrics.volume_spike_ratio,
                    price_change_n_min_pct=metrics.price_change_n_min_pct,
                    price_change_24h_pct=ticker.price_change_percent,
                    price_acceleration_pct=metrics.price_acceleration_pct,
                    atr=atr_res.atr,
                    atr_above_mean=atr_above_mean,
                    signal_ready=False,
                    rejection_reason=fomo_reason,
                )

            book_ticker = BookTicker(
                symbol=pair.symbol,
                bid_price=ticker.bid_price,
                bid_qty=ticker.bid_qty,
                ask_price=ticker.ask_price,
                ask_qty=ticker.ask_qty,
            )
            plan, plan_reason = evaluate_trade_plan(
                symbol=pair.symbol,
                pair=pair,
                book_ticker=book_ticker,
                candles=candles,
                strategy_cfg=self.config.strategy,
                exec_cfg=self.config.execution,
                fee_cfg=self.config.fee_config,
                reference_price=ticker.last_price,
            )
            if plan is None:
                return PumpCandidate(
                    symbol=pair.symbol,
                    display_symbol=pair.display_symbol,
                    last_price=ticker.last_price,
                    bid_price=ticker.bid_price,
                    ask_price=ticker.ask_price,
                    spread_pct=spread_pct,
                    quote_volume_24h_idr=ticker.quote_volume,
                    pump_score=metrics.pump_score,
                    volume_spike_ratio=metrics.volume_spike_ratio,
                    price_change_n_min_pct=metrics.price_change_n_min_pct,
                    price_change_24h_pct=ticker.price_change_percent,
                    price_acceleration_pct=metrics.price_acceleration_pct,
                    atr=atr_res.atr,
                    atr_above_mean=atr_above_mean,
                    signal_ready=False,
                    rejection_reason=plan_reason,
                )

            sizing = calculate_position_size(
                pair=pair,
                equity_idr=equity_idr,
                free_idr=free_idr,
                entry_price=plan.entry_price,
                sl_price=plan.sl_price,
                strategy_cfg=self.config.strategy,
                fee_cfg=self.config.fee_config,
                entry_role=plan.entry_role,
            )
            if not sizing.approved:
                return PumpCandidate(
                    symbol=pair.symbol,
                    display_symbol=pair.display_symbol,
                    last_price=ticker.last_price,
                    bid_price=ticker.bid_price,
                    ask_price=ticker.ask_price,
                    spread_pct=spread_pct,
                    quote_volume_24h_idr=ticker.quote_volume,
                    pump_score=metrics.pump_score,
                    volume_spike_ratio=metrics.volume_spike_ratio,
                    price_change_n_min_pct=metrics.price_change_n_min_pct,
                    price_change_24h_pct=ticker.price_change_percent,
                    price_acceleration_pct=metrics.price_acceleration_pct,
                    atr=atr_res.atr,
                    atr_above_mean=atr_above_mean,
                    signal_ready=False,
                    rejection_reason=sizing.rejection_reason,
                    trade_plan=plan,
                    sizing=sizing,
                )

            try:
                depth_limit = max(20, self.config.scanner.orderbook_depth_levels)
                orderbook: OrderBook = await self.public_client.get_v2_depth(
                    pair.symbol, limit=depth_limit
                )
            except IndodaxAPIError as exc:
                errors.append(f"{pair.symbol}:depth:{exc}")
                return None

            if not orderbook.bids or not orderbook.asks:
                return PumpCandidate(
                    symbol=pair.symbol,
                    display_symbol=pair.display_symbol,
                    last_price=ticker.last_price,
                    bid_price=ticker.bid_price,
                    ask_price=ticker.ask_price,
                    spread_pct=spread_pct,
                    quote_volume_24h_idr=ticker.quote_volume,
                    pump_score=metrics.pump_score,
                    volume_spike_ratio=metrics.volume_spike_ratio,
                    price_change_n_min_pct=metrics.price_change_n_min_pct,
                    price_change_24h_pct=ticker.price_change_percent,
                    price_acceleration_pct=metrics.price_acceleration_pct,
                    atr=atr_res.atr,
                    atr_above_mean=atr_above_mean,
                    signal_ready=False,
                    rejection_reason="empty_orderbook",
                    trade_plan=plan,
                    sizing=sizing,
                )

            live_bid = orderbook.bids[0].price
            live_ask = orderbook.asks[0].price
            live_spread = (live_ask - live_bid) / live_ask if live_ask > 0.0 else 1.0
            if live_ask <= live_bid or live_spread > self.config.scanner.max_spread_pct:
                return PumpCandidate(
                    symbol=pair.symbol,
                    display_symbol=pair.display_symbol,
                    last_price=ticker.last_price,
                    bid_price=live_bid,
                    ask_price=live_ask,
                    spread_pct=live_spread,
                    quote_volume_24h_idr=ticker.quote_volume,
                    pump_score=metrics.pump_score,
                    volume_spike_ratio=metrics.volume_spike_ratio,
                    price_change_n_min_pct=metrics.price_change_n_min_pct,
                    price_change_24h_pct=ticker.price_change_percent,
                    price_acceleration_pct=metrics.price_acceleration_pct,
                    atr=atr_res.atr,
                    atr_above_mean=atr_above_mean,
                    signal_ready=False,
                    rejection_reason="spread_above_maximum",
                    trade_plan=plan,
                    sizing=sizing,
                )

            depth_ok, bid_depth_idr, ask_depth_idr, depth_reason = check_orderbook_depth(
                orderbook=orderbook,
                position_notional_idr=float(sizing.notional_idr),
                min_multiplier=self.config.scanner.min_orderbook_depth_multiplier,
                levels=self.config.scanner.orderbook_depth_levels,
            )
            if not depth_ok:
                return PumpCandidate(
                    symbol=pair.symbol,
                    display_symbol=pair.display_symbol,
                    last_price=ticker.last_price,
                    bid_price=live_bid,
                    ask_price=live_ask,
                    spread_pct=live_spread,
                    quote_volume_24h_idr=ticker.quote_volume,
                    pump_score=metrics.pump_score,
                    volume_spike_ratio=metrics.volume_spike_ratio,
                    price_change_n_min_pct=metrics.price_change_n_min_pct,
                    price_change_24h_pct=ticker.price_change_percent,
                    price_acceleration_pct=metrics.price_acceleration_pct,
                    atr=atr_res.atr,
                    atr_above_mean=atr_above_mean,
                    bid_depth_idr=bid_depth_idr,
                    ask_depth_idr=ask_depth_idr,
                    signal_ready=False,
                    rejection_reason=depth_reason,
                    trade_plan=plan,
                    sizing=sizing,
                )

            if self.public_client.is_data_stale():
                return PumpCandidate(
                    symbol=pair.symbol,
                    display_symbol=pair.display_symbol,
                    last_price=ticker.last_price,
                    bid_price=live_bid,
                    ask_price=live_ask,
                    spread_pct=live_spread,
                    quote_volume_24h_idr=ticker.quote_volume,
                    pump_score=metrics.pump_score,
                    volume_spike_ratio=metrics.volume_spike_ratio,
                    price_change_n_min_pct=metrics.price_change_n_min_pct,
                    price_change_24h_pct=ticker.price_change_percent,
                    price_acceleration_pct=metrics.price_acceleration_pct,
                    atr=atr_res.atr,
                    atr_above_mean=atr_above_mean,
                    bid_depth_idr=bid_depth_idr,
                    ask_depth_idr=ask_depth_idr,
                    signal_ready=False,
                    rejection_reason="stale_market_data",
                    trade_plan=plan,
                    sizing=sizing,
                )

            return PumpCandidate(
                symbol=pair.symbol,
                display_symbol=pair.display_symbol,
                last_price=ticker.last_price,
                bid_price=live_bid,
                ask_price=live_ask,
                spread_pct=live_spread,
                quote_volume_24h_idr=ticker.quote_volume,
                pump_score=metrics.pump_score,
                volume_spike_ratio=metrics.volume_spike_ratio,
                price_change_n_min_pct=metrics.price_change_n_min_pct,
                price_change_24h_pct=ticker.price_change_percent,
                price_acceleration_pct=metrics.price_acceleration_pct,
                atr=atr_res.atr,
                atr_above_mean=atr_above_mean,
                bid_depth_idr=bid_depth_idr,
                ask_depth_idr=ask_depth_idr,
                signal_ready=True,
                rejection_reason=None,
                trade_plan=plan,
                sizing=sizing,
            )

    async def scan_once(
        self,
        equity_idr: float,
        free_idr: float,
        excluded_symbols: set[str] | None = None,
    ) -> ScanCycleSummary:
        now_ms = int(time.time() * 1000)
        errors: list[str] = []

        await self.refresh_pairs_if_needed()
        tickers = await self.public_client.get_v2_ticker_24hr()
        ticker_map: dict[str, Ticker24hr] = {}
        for ticker in tickers:
            if ticker.symbol in self._pairs_by_symbol:
                ticker_map[ticker.symbol] = ticker
                self._record_ticker_point(ticker, now_ms)
        self.last_tickers = list(ticker_map.values())

        whitelist_set = set(self.config.scanner.whitelist)
        blacklist_set = set(self.config.scanner.blacklist)
        active_excluded = excluded_symbols or set()

        eligible: list[tuple[float, PairInfo, Ticker24hr]] = []
        for symbol, pair in self._pairs_by_symbol.items():
            if symbol in blacklist_set or symbol in active_excluded:
                continue
            if whitelist_set and symbol not in whitelist_set:
                continue
            if self.cooldowns.is_in_cooldown(symbol, now_ms=now_ms):
                continue
            ticker = ticker_map.get(symbol)
            if ticker is None:
                continue
            if (
                ticker.last_price <= 0.0
                or ticker.bid_price <= 0.0
                or ticker.ask_price <= 0.0
                or ticker.ask_price <= ticker.bid_price
            ):
                continue
            if ticker.quote_volume < self.config.scanner.min_24h_volume_idr:
                continue
            spread_pct = (ticker.ask_price - ticker.bid_price) / ticker.ask_price
            if spread_pct > self.config.scanner.max_spread_pct:
                continue
            rank = self._preliminary_rank_key(ticker, now_ms)
            if symbol in self.pending_retests:
                rank += 1_000_000.0
            eligible.append((rank, pair, ticker))

        eligible.sort(key=lambda item: item[0], reverse=True)
        if self.config.scanner.signal_basis == "24h":
            pumping_24h_count = sum(
                1
                for _, _, tk in eligible
                if tk.price_change_percent >= self.config.scanner.min_24h_change_pct
            )
            shortlist = eligible[: max(self.max_deep_candidates_per_scan, pumping_24h_count)]
        else:
            shortlist = eligible[: self.max_deep_candidates_per_scan]

        tasks = [
            self._evaluate_candidate(
                pair=pair,
                ticker=ticker,
                equity_idr=equity_idr,
                free_idr=free_idr,
                now_ms=now_ms,
                errors=errors,
            )
            for _, pair, ticker in shortlist
        ]
        evaluated_raw = await asyncio.gather(*tasks)
        candidates = [c for c in evaluated_raw if c is not None]
        if self.config.scanner.signal_basis == "24h":
            candidates.sort(
                key=lambda c: (c.signal_ready, c.price_change_24h_pct, c.pump_score),
                reverse=True,
            )
        else:
            candidates.sort(key=lambda c: (c.signal_ready, c.pump_score), reverse=True)
        approved = [c for c in candidates if c.signal_ready]

        for expired_sym in [
            sym for sym, setup in self.pending_retests.items() if now_ms > setup.expires_at_ms
        ]:
            self.pending_retests.pop(expired_sym, None)

        summary = ScanCycleSummary(
            timestamp_ms=now_ms,
            total_idr_pairs=len(self._pairs_by_symbol),
            eligible_pairs=len(eligible),
            deep_scanned_pairs=len(shortlist),
            candidates=candidates,
            approved_signals=approved,
            pending_retest_symbols=sorted(self.pending_retests.keys()),
            cooldown_symbols=self.cooldowns.active_symbols(now_ms=now_ms),
            stale_data=self.public_client.is_data_stale(),
            errors=errors,
        )
        self.last_summary = summary

        if self.event_logger is not None and approved:
            for sig in approved:
                await self.event_logger.emit(
                    "INFO",
                    "pump_signal_detected",
                    {
                        "symbol": sig.symbol,
                        "pump_score": round(sig.pump_score, 2),
                        "vol_spike": round(sig.volume_spike_ratio, 2),
                        "chg_n_min_pct": round(sig.price_change_n_min_pct, 2),
                        "chg_24h_pct": round(sig.price_change_24h_pct, 2),
                        "accel_pct": round(sig.price_acceleration_pct, 2),
                        "spread_pct": round(sig.spread_pct * 100.0, 4),
                        "net_rr": round(sig.trade_plan.net_rr, 3) if sig.trade_plan else 0.0,
                        "qty": str(sig.sizing.qty) if sig.sizing else "0",
                        "notional_idr": float(sig.sizing.notional_idr) if sig.sizing else 0.0,
                    },
                )
        return summary
