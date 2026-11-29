from __future__ import annotations

import asyncio
import hashlib
import hmac
import math
import random
import re
import time
import urllib.parse
import uuid
from collections import deque
from decimal import ROUND_DOWN, ROUND_UP, Decimal, InvalidOperation
from typing import Any

import httpx
from pydantic import BaseModel, ConfigDict

from config.validator import (
    CandleTimeframe,
    ExchangeConfig,
    SecretRedactor,
    normalize_pair_symbol,
)
from storage.event_logger import EventLogger

_CLIENT_ORDER_ID_RE = re.compile(r"^[A-Za-z0-9_-]{1,36}$")
_VALID_TIMEFRAMES: set[str] = {"1", "15", "30", "60", "240", "1D", "3D", "1W"}


class IndodaxAPIError(RuntimeError):
    def __init__(
        self,
        message: str,
        status_code: int | None = None,
        api_code: int | None = None,
    ) -> None:
        super().__init__(message)
        self.status_code = status_code
        self.api_code = api_code


class IndodaxRateLimitError(IndodaxAPIError):
    pass


class IndodaxAuthError(IndodaxAPIError):
    pass


class IndodaxValidationError(IndodaxAPIError):
    pass


class IndodaxNotFoundError(IndodaxAPIError):
    pass


class IndodaxServerError(IndodaxAPIError):
    pass


class PermissionSecurityError(IndodaxAuthError):
    pass


def _to_finite_float(value: Any, field_name: str, allow_zero: bool = True) -> float:
    try:
        parsed = float(value)
    except (TypeError, ValueError) as exc:
        raise IndodaxValidationError(f"invalid numeric field {field_name}: {value!r}") from exc
    if not math.isfinite(parsed):
        raise IndodaxValidationError(f"non-finite numeric field {field_name}: {value!r}")
    if allow_zero and parsed < 0.0:
        raise IndodaxValidationError(f"negative numeric field {field_name}: {parsed}")
    if not allow_zero and parsed <= 0.0:
        raise IndodaxValidationError(f"non-positive numeric field {field_name}: {parsed}")
    return parsed


def _to_positive_decimal(value: Any, field_name: str, default: Decimal | None = None) -> Decimal:
    if value is None and default is not None:
        return default
    try:
        parsed = Decimal(str(value))
    except (InvalidOperation, TypeError, ValueError) as exc:
        raise IndodaxValidationError(f"invalid decimal field {field_name}: {value!r}") from exc
    if not parsed.is_finite() or parsed <= 0:
        raise IndodaxValidationError(f"non-positive decimal field {field_name}: {value!r}")
    return parsed


def _to_non_negative_decimal(value: Any, field_name: str, default: Decimal) -> Decimal:
    if value is None:
        return default
    try:
        parsed = Decimal(str(value))
    except (InvalidOperation, TypeError, ValueError) as exc:
        raise IndodaxValidationError(f"invalid decimal field {field_name}: {value!r}") from exc
    if not parsed.is_finite() or parsed < 0:
        raise IndodaxValidationError(f"negative decimal field {field_name}: {value!r}")
    return parsed


def round_to_tick(
    price: float | Decimal,
    tick_size: Decimal,
    round_up: bool = False,
) -> Decimal:
    if tick_size <= 0:
        raise ValueError("tick_size must be > 0")
    price_dec = price if isinstance(price, Decimal) else Decimal(str(price))
    if not price_dec.is_finite() or price_dec <= 0:
        raise ValueError(f"price must be finite and > 0, got {price!r}")
    rounding = ROUND_UP if round_up else ROUND_DOWN
    units = (price_dec / tick_size).to_integral_value(rounding=rounding)
    return units * tick_size


def round_qty_step(
    qty: float | Decimal,
    step_size: Decimal,
    round_up: bool = False,
) -> Decimal:
    if step_size <= 0:
        raise ValueError("step_size must be > 0")
    qty_dec = qty if isinstance(qty, Decimal) else Decimal(str(qty))
    if not qty_dec.is_finite() or qty_dec <= 0:
        raise ValueError(f"qty must be finite and > 0, got {qty!r}")
    rounding = ROUND_UP if round_up else ROUND_DOWN
    units = (qty_dec / step_size).to_integral_value(rounding=rounding)
    return units * step_size


def format_decimal(value: Decimal) -> str:
    if value == 0:
        return "0"
    normalized = value.normalize()
    text = format(normalized, "f")
    if "." in text:
        text = text.rstrip("0").rstrip(".")
    return text or "0"


def generate_client_order_id(prefix: str = "idx") -> str:
    clean_prefix = re.sub(r"[^A-Za-z0-9_-]", "", prefix)[:10] or "idx"
    ts_part = format(int(time.time() * 1000), "x")
    rand_part = uuid.uuid4().hex[:10]
    candidate = f"{clean_prefix}-{ts_part}-{rand_part}"[:36]
    if not _CLIENT_ORDER_ID_RE.match(candidate):
        raise ValueError(f"generated invalid client_order_id: {candidate!r}")
    return candidate


def validate_client_order_id(client_order_id: str) -> str:
    if not isinstance(client_order_id, str) or not _CLIENT_ORDER_ID_RE.match(client_order_id):
        raise IndodaxValidationError(
            "client_order_id must be 1..36 chars of [A-Za-z0-9_-]"
        )
    return client_order_id


class PairInfo(BaseModel):
    model_config = ConfigDict(extra="ignore")

    id: str
    symbol: str
    display_symbol: str
    base_currency: str
    traded_currency: str
    ticker_id: str
    price_precision: Decimal
    quantity_increment: Decimal
    price_round: int = 8
    trade_min_base_currency: Decimal
    trade_min_traded_currency: Decimal
    is_maintenance: int = 0
    is_market_suspended: int = 0
    trade_fee_percent_maker: Decimal = Decimal("0.1")
    trade_fee_percent_taker: Decimal = Decimal("0.2")

    @property
    def is_tradable(self) -> bool:
        return self.is_maintenance == 0 and self.is_market_suspended == 0

    @classmethod
    def from_api(cls, raw: dict[str, Any]) -> PairInfo:
        raw_id = str(raw.get("id") or raw.get("symbol") or "").strip()
        base_currency = str(raw.get("base_currency") or "").lower()
        traded_currency = str(raw.get("traded_currency") or "").lower()
        if not base_currency or not traded_currency:
            raise IndodaxValidationError(f"missing currencies in pair payload: {raw_id}")
        if base_currency == "idr":
            try:
                symbol = normalize_pair_symbol(raw_id)
            except ValueError as exc:
                raise IndodaxValidationError(str(exc)) from exc
        else:
            symbol = raw_id.replace("_", "").replace("/", "").upper()
            if not symbol or not symbol.isalnum():
                raise IndodaxValidationError(f"invalid pair symbol: {raw_id}")
        pair_id = symbol.lower()
        display_symbol = str(raw.get("symbol") or symbol).strip().upper()
        ticker_id = str(raw.get("ticker_id") or f"{traded_currency}_{base_currency}").lower()
        price_precision = _to_positive_decimal(
            raw.get("price_precision") or raw.get("pricescale"),
            f"{symbol}.price_precision",
        )
        quantity_increment = _to_positive_decimal(
            raw.get("quantity_increment"),
            f"{symbol}.quantity_increment",
            default=Decimal("1e-8"),
        )
        trade_min_base = _to_positive_decimal(
            raw.get("trade_min_base_currency"),
            f"{symbol}.trade_min_base_currency",
            default=Decimal("10000"),
        )
        trade_min_traded = _to_positive_decimal(
            raw.get("trade_min_traded_currency"),
            f"{symbol}.trade_min_traded_currency",
            default=Decimal("1e-8"),
        )
        maker_fee = _to_non_negative_decimal(
            raw.get("trade_fee_percent_maker"),
            f"{symbol}.trade_fee_percent_maker",
            default=Decimal("0.1"),
        )
        taker_fee = _to_non_negative_decimal(
            raw.get("trade_fee_percent_taker"),
            f"{symbol}.trade_fee_percent_taker",
            default=Decimal("0.2"),
        )
        return cls(
            id=pair_id,
            symbol=symbol,
            display_symbol=display_symbol,
            base_currency=base_currency,
            traded_currency=traded_currency,
            ticker_id=ticker_id,
            price_precision=price_precision,
            quantity_increment=quantity_increment,
            price_round=max(0, int(raw.get("price_round") or 8)),
            trade_min_base_currency=trade_min_base,
            trade_min_traded_currency=trade_min_traded,
            is_maintenance=int(raw.get("is_maintenance") or 0),
            is_market_suspended=int(raw.get("is_market_suspended") or 0),
            trade_fee_percent_maker=maker_fee,
            trade_fee_percent_taker=taker_fee,
        )


class BookTicker(BaseModel):
    model_config = ConfigDict(extra="forbid")

    symbol: str
    bid_price: float
    bid_qty: float
    ask_price: float
    ask_qty: float


class Ticker24hr(BaseModel):
    model_config = ConfigDict(extra="forbid")

    symbol: str
    price_change: float
    price_change_percent: float
    last_price: float
    last_qty: float
    bid_price: float
    bid_qty: float
    ask_price: float
    ask_qty: float
    high_price: float
    low_price: float
    volume: float
    quote_volume: float
    open_time: int
    close_time: int


class OrderBookLevel(BaseModel):
    model_config = ConfigDict(extra="forbid")

    price: float
    qty: float


class OrderBook(BaseModel):
    model_config = ConfigDict(extra="forbid")

    symbol: str
    bids: list[OrderBookLevel]
    asks: list[OrderBookLevel]
    fetched_at_ms: int


class Candle(BaseModel):
    model_config = ConfigDict(extra="forbid")

    time_sec: int
    open: float
    high: float
    low: float
    close: float
    volume: float


class AssetBalance(BaseModel):
    model_config = ConfigDict(extra="forbid")

    asset: str
    free: float
    locked: float


class AccountInfo(BaseModel):
    model_config = ConfigDict(extra="forbid")

    can_trade: bool
    can_withdraw: bool
    can_withdraw_fiat: bool
    account_type: str
    balances: dict[str, AssetBalance]
    uid: int


class OrderResponse(BaseModel):
    model_config = ConfigDict(extra="forbid")

    symbol: str
    order_id: int | str
    client_order_id: str
    side: str
    order_type: str
    price: float | None = None
    orig_qty: float
    executed_qty: float
    status: str | None = None
    full_order_id: str | None = None
    time_ms: int | None = None
    raw: dict[str, Any]


class OrderHistoryEntry(BaseModel):
    model_config = ConfigDict(extra="forbid")

    order_id: str
    client_order_id: str
    symbol: str
    side: str
    order_type: str
    status: str
    price: float
    orig_qty: float
    executed_qty: float
    submit_time_ms: int
    finish_time_ms: int
    cancel_reason: str | None = None


class PublicTrade(BaseModel):
    model_config = ConfigDict(extra="forbid")

    trade_id: int
    price: float
    qty: float
    quote_qty: float
    time_ms: int
    is_best_match: bool = True


class MyTrade(BaseModel):
    model_config = ConfigDict(extra="forbid")

    trade_id: str
    order_id: str
    client_order_id: str
    symbol: str
    price: float
    qty: float
    quote_qty: float
    commission: float
    commission_asset: str
    is_buyer: bool
    is_maker: bool
    time_ms: int


class AsyncSlidingRateLimiter:
    def __init__(self, max_requests: int, window_sec: float) -> None:
        self.max_requests = max(1, int(max_requests))
        self.window_sec = float(window_sec)
        self._timestamps: deque[float] = deque()
        self._lock = asyncio.Lock()

    async def acquire(self) -> None:
        async with self._lock:
            while True:
                now = time.monotonic()
                cutoff = now - self.window_sec
                while self._timestamps and self._timestamps[0] <= cutoff:
                    self._timestamps.popleft()
                if len(self._timestamps) < self.max_requests:
                    self._timestamps.append(now)
                    return
                sleep_for = (self._timestamps[0] + self.window_sec) - now
                if sleep_for > 0:
                    await asyncio.sleep(sleep_for)


class _BaseIndodaxClient:
    def __init__(
        self,
        config: ExchangeConfig,
        redactor: SecretRedactor,
        event_logger: EventLogger | None = None,
    ) -> None:
        self.config = config
        self.redactor = redactor
        self.event_logger = event_logger
        self._client = httpx.AsyncClient(
            timeout=httpx.Timeout(config.request_timeout_sec),
            headers={
                "Accept": "application/json",
                "User-Agent": "IndodaxScalperBot/1.0",
            },
        )
        self.server_time_offset_ms: int = 0
        self.last_latency_ms: float = 0.0
        self.last_success_ms: int = 0
        self.consecutive_errors: int = 0

    async def close(self) -> None:
        await self._client.aclose()

    def data_age_sec(self) -> float:
        if self.last_success_ms <= 0:
            return float("inf")
        return max(0.0, (time.time() * 1000.0 - self.last_success_ms) / 1000.0)

    def is_data_stale(self) -> bool:
        return self.data_age_sec() > self.config.stale_data_max_age_sec

    def _safe_error_text(self, text: str) -> str:
        return self.redactor.redact(text)[:500]

    def _raise_api_error(
        self,
        status_code: int,
        payload: Any,
        raw_text: str,
    ) -> None:
        api_code: int | None = None
        msg = self._safe_error_text(raw_text)
        if isinstance(payload, dict):
            if "code" in payload:
                try:
                    api_code = int(payload["code"])
                except (TypeError, ValueError):
                    api_code = None
            if "msg" in payload:
                msg = self._safe_error_text(str(payload["msg"]))
            elif "error" in payload:
                msg = self._safe_error_text(str(payload["error"]))

        if status_code == 429 or api_code == -1003:
            raise IndodaxRateLimitError(msg, status_code=status_code, api_code=api_code)
        if status_code in (401, 403) or api_code in (-1002, -2014, -2015):
            raise IndodaxAuthError(msg, status_code=status_code, api_code=api_code)
        if status_code == 404 or api_code in (-1099, -2013, 1112):
            raise IndodaxNotFoundError(msg, status_code=status_code, api_code=api_code)
        if api_code in (-1021, -1022, -1102, 1109, -1111, -1121, -1130, -2010, -1016):
            raise IndodaxValidationError(msg, status_code=status_code, api_code=api_code)
        if status_code >= 500 or api_code == -1001:
            raise IndodaxServerError(msg, status_code=status_code, api_code=api_code)
        raise IndodaxAPIError(msg, status_code=status_code, api_code=api_code)

    async def _send_with_retry(
        self,
        method: str,
        url: str,
        limiters: list[AsyncSlidingRateLimiter],
        headers: dict[str, str] | None = None,
        content: str | None = None,
        on_timestamp_error: Any = None,
        prepare: Any = None,
        retryable: bool = True,
    ) -> Any:
        attempts = 1 if not retryable else (self.config.max_retries + 1)
        last_exc: Exception | None = None

        for attempt in range(attempts):
            req_url = url
            req_headers = headers
            req_content = content
            if prepare is not None:
                req_url, req_headers, req_content = await prepare()

            for limiter in limiters:
                await limiter.acquire()

            started = time.perf_counter()
            try:
                response = await self._client.request(
                    method=method,
                    url=req_url,
                    headers=req_headers,
                    content=req_content,
                )
                elapsed_ms = (time.perf_counter() - started) * 1000.0
                self.last_latency_ms = elapsed_ms

                raw_text = response.text
                try:
                    payload = response.json()
                except ValueError:
                    payload = None

                if response.status_code >= 400 or (
                    isinstance(payload, dict) and "code" in payload and int(payload["code"]) < 0
                ):
                    self._raise_api_error(response.status_code, payload, raw_text)

                if payload is None:
                    raise IndodaxServerError(
                        f"non-JSON response from {req_url}: {self._safe_error_text(raw_text)}",
                        status_code=response.status_code,
                    )

                self.last_success_ms = int(time.time() * 1000)
                self.consecutive_errors = 0
                return payload

            except IndodaxRateLimitError as exc:
                last_exc = exc
                self.consecutive_errors += 1
            except IndodaxServerError as exc:
                last_exc = exc
                self.consecutive_errors += 1
            except IndodaxValidationError as exc:
                if (
                    retryable
                    and exc.api_code == -1021
                    and on_timestamp_error is not None
                    and attempt < attempts - 1
                ):
                    await on_timestamp_error()
                    last_exc = exc
                    continue
                self.consecutive_errors += 1
                raise
            except (IndodaxAuthError, IndodaxNotFoundError):
                self.consecutive_errors += 1
                raise
            except (httpx.TimeoutException, httpx.TransportError) as exc:
                last_exc = IndodaxServerError(self._safe_error_text(str(exc)))
                self.consecutive_errors += 1

            if attempt >= attempts - 1:
                break

            base_delay = min(
                self.config.retry_max_delay_sec,
                self.config.retry_base_delay_sec * (2**attempt),
            )
            jitter = random.uniform(0.0, base_delay * 0.35)
            delay = base_delay + jitter
            log_url = req_url.split("?")[0] if req_url else url
            if self.event_logger is not None:
                self.event_logger.log_sync(
                    "WARNING",
                    "api_retry",
                    {
                        "method": method,
                        "url": self.redactor.redact(log_url),
                        "attempt": attempt + 1,
                        "delay_sec": round(delay, 3),
                        "error": self._safe_error_text(str(last_exc)),
                    },
                )
            await asyncio.sleep(delay)

        assert last_exc is not None
        raise last_exc


class IndodaxPublicClient(_BaseIndodaxClient):
    def __init__(
        self,
        config: ExchangeConfig,
        redactor: SecretRedactor,
        event_logger: EventLogger | None = None,
    ) -> None:
        super().__init__(config=config, redactor=redactor, event_logger=event_logger)
        self._v1_limiter = AsyncSlidingRateLimiter(config.public_v1_rpm, 60.0)
        self._v2_limiter = AsyncSlidingRateLimiter(config.public_v2_rpm, 60.0)

    async def get_server_time(self) -> int:
        url = f"{self.config.public_base_url}/api/server_time"
        payload = await self._send_with_retry("GET", url, [self._v1_limiter])
        if not isinstance(payload, dict) or "server_time" not in payload:
            raise IndodaxValidationError("invalid server_time payload")
        server_ms = int(payload["server_time"])
        local_ms = int(time.time() * 1000)
        self.server_time_offset_ms = server_ms - local_ms
        return server_ms

    async def get_pairs(self) -> list[PairInfo]:
        url = f"{self.config.public_base_url}/api/pairs"
        payload = await self._send_with_retry("GET", url, [self._v1_limiter])
        if not isinstance(payload, list):
            raise IndodaxValidationError("expected list from /api/pairs")
        pairs: list[PairInfo] = []
        for item in payload:
            if not isinstance(item, dict):
                continue
            try:
                pairs.append(PairInfo.from_api(item))
            except IndodaxValidationError:
                continue
        return pairs

    async def get_idr_pairs(self, only_tradable: bool = True) -> list[PairInfo]:
        pairs = await self.get_pairs()
        result = [p for p in pairs if p.base_currency == "idr"]
        if only_tradable:
            result = [p for p in result if p.is_tradable]
        return result

    async def get_price_increments(self) -> dict[str, Decimal]:
        url = f"{self.config.public_base_url}/api/price_increments"
        payload = await self._send_with_retry("GET", url, [self._v1_limiter])
        if not isinstance(payload, dict) or not isinstance(payload.get("increments"), dict):
            raise IndodaxValidationError("invalid /api/price_increments payload")
        result: dict[str, Decimal] = {}
        for ticker_id, raw_inc in payload["increments"].items():
            try:
                result[str(ticker_id).lower()] = _to_positive_decimal(
                    raw_inc, f"increment.{ticker_id}"
                )
            except IndodaxValidationError:
                continue
        return result

    async def get_v2_ticker_24hr(
        self,
        symbol: str | None = None,
        symbols: list[str] | None = None,
    ) -> list[Ticker24hr]:
        params: dict[str, str] = {"type": "FULL"}
        if symbol is not None:
            params["symbol"] = normalize_pair_symbol(symbol)
        elif symbols:
            params["symbols"] = ",".join(normalize_pair_symbol(s) for s in symbols)
        query = urllib.parse.urlencode(params)
        url = f"{self.config.v2_base_url}/api/v2/ticker/24hr?{query}"
        payload = await self._send_with_retry("GET", url, [self._v2_limiter])
        items = [payload] if isinstance(payload, dict) else payload
        if not isinstance(items, list):
            raise IndodaxValidationError("invalid /api/v2/ticker/24hr payload")
        parsed: list[Ticker24hr] = []
        for item in items:
            if not isinstance(item, dict):
                continue
            raw_sym = str(item.get("symbol") or "").upper()
            if not raw_sym.endswith("IDR"):
                continue
            try:
                parsed.append(
                    Ticker24hr(
                        symbol=normalize_pair_symbol(raw_sym),
                        price_change=float(item.get("priceChange") or 0.0),
                        price_change_percent=float(item.get("priceChangePercent") or 0.0),
                        last_price=_to_finite_float(item.get("lastPrice", 0), "lastPrice"),
                        last_qty=_to_finite_float(item.get("lastQty", 0), "lastQty"),
                        bid_price=_to_finite_float(item.get("bidPrice", 0), "bidPrice"),
                        bid_qty=_to_finite_float(item.get("bidQty", 0), "bidQty"),
                        ask_price=_to_finite_float(item.get("askPrice", 0), "askPrice"),
                        ask_qty=_to_finite_float(item.get("askQty", 0), "askQty"),
                        high_price=_to_finite_float(item.get("highPrice", 0), "highPrice"),
                        low_price=_to_finite_float(item.get("lowPrice", 0), "lowPrice"),
                        volume=_to_finite_float(item.get("volume", 0), "volume"),
                        quote_volume=_to_finite_float(item.get("quoteVolume", 0), "quoteVolume"),
                        open_time=int(item.get("openTime") or 0),
                        close_time=int(item.get("closeTime") or 0),
                    )
                )
            except (IndodaxValidationError, TypeError, ValueError):
                continue
        return parsed

    async def get_v2_book_ticker(
        self,
        symbol: str | None = None,
        symbols: list[str] | None = None,
    ) -> list[BookTicker]:
        params: dict[str, str] = {}
        if symbol is not None:
            params["symbol"] = normalize_pair_symbol(symbol)
        elif symbols:
            params["symbols"] = ",".join(normalize_pair_symbol(s) for s in symbols)
        query = urllib.parse.urlencode(params)
        url = f"{self.config.v2_base_url}/api/v2/ticker/bookTicker"
        if query:
            url = f"{url}?{query}"
        payload = await self._send_with_retry("GET", url, [self._v2_limiter])
        items = [payload] if isinstance(payload, dict) else payload
        if not isinstance(items, list):
            raise IndodaxValidationError("invalid /api/v2/ticker/bookTicker payload")
        parsed: list[BookTicker] = []
        for item in items:
            if not isinstance(item, dict):
                continue
            raw_sym = str(item.get("symbol") or "").upper()
            if not raw_sym.endswith("IDR"):
                continue
            try:
                parsed.append(
                    BookTicker(
                        symbol=normalize_pair_symbol(raw_sym),
                        bid_price=_to_finite_float(item.get("bidPrice", 0), "bidPrice"),
                        bid_qty=_to_finite_float(item.get("bidQty", 0), "bidQty"),
                        ask_price=_to_finite_float(item.get("askPrice", 0), "askPrice"),
                        ask_qty=_to_finite_float(item.get("askQty", 0), "askQty"),
                    )
                )
            except (IndodaxValidationError, TypeError, ValueError):
                continue
        return parsed

    async def get_v2_depth(self, symbol: str, limit: int = 100) -> OrderBook:
        norm_symbol = normalize_pair_symbol(symbol)
        if not (1 <= limit <= 5000):
            raise IndodaxValidationError("depth limit must be between 1 and 5000")
        query = urllib.parse.urlencode({"symbol": norm_symbol, "limit": limit})
        url = f"{self.config.v2_base_url}/api/v2/depth?{query}"
        payload = await self._send_with_retry("GET", url, [self._v2_limiter])
        if not isinstance(payload, dict):
            raise IndodaxValidationError("invalid /api/v2/depth payload")
        raw_bids = payload.get("bids")
        raw_asks = payload.get("asks")
        if not isinstance(raw_bids, list) or not isinstance(raw_asks, list):
            raise IndodaxValidationError("missing bids/asks in /api/v2/depth")
        bids: list[OrderBookLevel] = []
        asks: list[OrderBookLevel] = []
        for entry in raw_bids:
            if isinstance(entry, list) and len(entry) >= 2:
                bids.append(
                    OrderBookLevel(
                        price=_to_finite_float(entry[0], "bid.price", allow_zero=False),
                        qty=_to_finite_float(entry[1], "bid.qty", allow_zero=False),
                    )
                )
        for entry in raw_asks:
            if isinstance(entry, list) and len(entry) >= 2:
                asks.append(
                    OrderBookLevel(
                        price=_to_finite_float(entry[0], "ask.price", allow_zero=False),
                        qty=_to_finite_float(entry[1], "ask.qty", allow_zero=False),
                    )
                )
        bids.sort(key=lambda lvl: lvl.price, reverse=True)
        asks.sort(key=lambda lvl: lvl.price)
        return OrderBook(
            symbol=norm_symbol,
            bids=bids,
            asks=asks,
            fetched_at_ms=int(time.time() * 1000),
        )

    async def get_ohlcv(
        self,
        symbol: str,
        tf: CandleTimeframe,
        from_ts_sec: int,
        to_ts_sec: int,
    ) -> list[Candle]:
        norm_symbol = normalize_pair_symbol(symbol)
        if tf not in _VALID_TIMEFRAMES:
            raise IndodaxValidationError(f"unsupported timeframe: {tf!r}")
        if from_ts_sec < 0 or to_ts_sec <= from_ts_sec:
            raise IndodaxValidationError("invalid OHLCV time range")
        query = urllib.parse.urlencode(
            {
                "from": int(from_ts_sec),
                "to": int(to_ts_sec),
                "tf": tf,
                "symbol": norm_symbol,
            }
        )
        url = f"{self.config.public_base_url}/tradingview/history_v2?{query}"
        payload = await self._send_with_retry("GET", url, [self._v1_limiter])
        if not isinstance(payload, list):
            raise IndodaxValidationError("expected list from /tradingview/history_v2")
        candles: list[Candle] = []
        for item in payload:
            if not isinstance(item, dict):
                continue
            candles.append(
                Candle(
                    time_sec=int(item["Time"]),
                    open=_to_finite_float(item["Open"], "Open", allow_zero=False),
                    high=_to_finite_float(item["High"], "High", allow_zero=False),
                    low=_to_finite_float(item["Low"], "Low", allow_zero=False),
                    close=_to_finite_float(item["Close"], "Close", allow_zero=False),
                    volume=_to_finite_float(item.get("Volume", 0), "Volume", allow_zero=True),
                )
            )
        candles.sort(key=lambda c: c.time_sec)
        return candles

    async def get_v2_trades(self, symbol: str, limit: int = 100) -> list[PublicTrade]:
        norm_symbol = normalize_pair_symbol(symbol)
        if not (1 <= limit <= 500):
            raise IndodaxValidationError("trades limit must be between 1 and 500")
        query = urllib.parse.urlencode({"symbol": norm_symbol, "limit": limit})
        url = f"{self.config.v2_base_url}/api/v2/trades?{query}"
        payload = await self._send_with_retry("GET", url, [self._v2_limiter])
        if not isinstance(payload, list):
            raise IndodaxValidationError("expected list from /api/v2/trades")
        trades: list[PublicTrade] = []
        for item in payload:
            if not isinstance(item, dict):
                continue
            trades.append(
                PublicTrade(
                    trade_id=int(item.get("id") or 0),
                    price=_to_finite_float(item.get("price", 0), "trade.price", allow_zero=False),
                    qty=_to_finite_float(item.get("qty", 0), "trade.qty", allow_zero=False),
                    quote_qty=_to_finite_float(item.get("quoteQty", 0), "trade.quoteQty"),
                    time_ms=int(item.get("time") or 0),
                    is_best_match=bool(item.get("isBestMatch", True)),
                )
            )
        trades.sort(key=lambda t: (t.time_ms, t.trade_id))
        return trades


class IndodaxPrivateClient(_BaseIndodaxClient):
    def __init__(
        self,
        config: ExchangeConfig,
        api_key: str,
        api_secret: str,
        redactor: SecretRedactor,
        event_logger: EventLogger | None = None,
        public_client: IndodaxPublicClient | None = None,
    ) -> None:
        super().__init__(config=config, redactor=redactor, event_logger=event_logger)
        self._api_key = api_key.strip()
        self._api_secret = api_secret.strip()
        if not self._api_key or not self._api_secret:
            raise IndodaxAuthError("API key and secret must be non-empty")
        self.redactor.register(self._api_key)
        self.redactor.register(self._api_secret)
        self._public_client = public_client
        self._private_limiter = AsyncSlidingRateLimiter(config.private_v2_rpm, 60.0)
        self._cancel_limiter = AsyncSlidingRateLimiter(config.cancel_order_rps, 1.0)
        self._pair_order_limiters: dict[str, AsyncSlidingRateLimiter] = {}

    def _pair_limiter(self, symbol: str) -> AsyncSlidingRateLimiter:
        limiter = self._pair_order_limiters.get(symbol)
        if limiter is None:
            limiter = AsyncSlidingRateLimiter(self.config.create_order_rps_per_pair, 1.0)
            self._pair_order_limiters[symbol] = limiter
        return limiter

    async def sync_server_time(self) -> int:
        if self._public_client is not None:
            server_ms = await self._public_client.get_server_time()
            self.server_time_offset_ms = self._public_client.server_time_offset_ms
            return server_ms
        url = f"{self.config.public_base_url}/api/server_time"
        payload = await self._send_with_retry("GET", url, [self._private_limiter])
        server_ms = int(payload["server_time"])
        self.server_time_offset_ms = server_ms - int(time.time() * 1000)
        return server_ms

    def _sign_params(self, params: dict[str, Any]) -> tuple[str, str]:
        signed_params = dict(params)
        signed_params["timestamp"] = int(time.time() * 1000) + self.server_time_offset_ms
        signed_params["recvWindow"] = self.config.recv_window_ms
        encoded = urllib.parse.urlencode(signed_params)
        signature = hmac.new(
            self._api_secret.encode("utf-8"),
            encoded.encode("utf-8"),
            hashlib.sha256,
        ).hexdigest()
        return encoded, signature

    async def _signed_request(
        self,
        method: str,
        endpoint: str,
        params: dict[str, Any] | None = None,
        extra_limiters: list[AsyncSlidingRateLimiter] | None = None,
        retryable: bool = True,
    ) -> Any:
        if "withdraw" in endpoint.lower():
            raise PermissionSecurityError("withdraw endpoints are strictly forbidden")
        limiters = [self._private_limiter]
        if extra_limiters:
            limiters.extend(extra_limiters)

        async def _prepare() -> tuple[str, dict[str, str], str | None]:
            encoded, signature = self._sign_params(params or {})
            headers = {
                "Accept": "application/json",
                "User-Agent": "IndodaxScalperBot/1.0",
                "X-APIKEY": self._api_key,
                "Sign": signature,
            }
            if method == "POST":
                req_url = f"{self.config.v2_base_url}{endpoint}"
                headers["Content-Type"] = "application/x-www-form-urlencoded"
                return req_url, headers, encoded
            req_url = f"{self.config.v2_base_url}{endpoint}?{encoded}"
            return req_url, headers, None

        return await self._send_with_retry(
            method=method,
            url=f"{self.config.v2_base_url}{endpoint}",
            limiters=limiters,
            on_timestamp_error=self.sync_server_time,
            prepare=_prepare,
            retryable=retryable,
        )

    async def get_account(self, omit_zero_balances: bool = False) -> AccountInfo:
        params: dict[str, Any] = {}
        if omit_zero_balances:
            params["omitZeroBalances"] = "true"
        payload = await self._signed_request("GET", "/api/v2/account", params)
        if not isinstance(payload, dict):
            raise IndodaxValidationError("invalid /api/v2/account payload")
        balances: dict[str, AssetBalance] = {}
        for item in payload.get("balances", []):
            if not isinstance(item, dict):
                continue
            asset = str(item.get("asset") or "").upper()
            if not asset:
                continue
            balances[asset] = AssetBalance(
                asset=asset,
                free=_to_finite_float(item.get("free", 0), f"balance.{asset}.free"),
                locked=_to_finite_float(item.get("locked", 0), f"balance.{asset}.locked"),
            )
        return AccountInfo(
            can_trade=bool(payload.get("canTrade", False)),
            can_withdraw=bool(payload.get("canWithdraw", False)),
            can_withdraw_fiat=bool(payload.get("canWithdrawFiat", False)),
            account_type=str(payload.get("accountType") or ""),
            balances=balances,
            uid=int(payload.get("uid") or 0),
        )

    async def verify_permissions(self) -> AccountInfo:
        account = await self.get_account(omit_zero_balances=False)
        if account.can_withdraw or account.can_withdraw_fiat:
            raise PermissionSecurityError(
                "API key has withdrawal permissions enabled; use a trade-only key without withdraw permission"
            )
        if not account.can_trade:
            raise PermissionSecurityError("API key does not have spot trading permission enabled")
        return account

    def _parse_order_response(self, payload: dict[str, Any]) -> OrderResponse:
        symbol = normalize_pair_symbol(str(payload.get("symbol") or ""))
        raw_price = payload.get("price")
        price_val = (
            _to_finite_float(raw_price, "order.price", allow_zero=True)
            if raw_price is not None and str(raw_price) != ""
            else None
        )
        return OrderResponse(
            symbol=symbol,
            order_id=payload.get("orderId", ""),
            client_order_id=str(
                payload.get("clientOrderId") or payload.get("origClientOrderId") or ""
            ),
            side=str(payload.get("side") or "").upper(),
            order_type=str(payload.get("type") or "").upper(),
            price=price_val,
            orig_qty=_to_finite_float(payload.get("origQty", 0), "order.origQty"),
            executed_qty=_to_finite_float(payload.get("executedQty", 0), "order.executedQty"),
            status=str(payload["status"]).upper() if payload.get("status") else None,
            full_order_id=str(payload["fullOrderId"]) if payload.get("fullOrderId") else None,
            time_ms=int(payload["time"]) if payload.get("time") is not None else None,
            raw=self.redactor.redact_obj(payload),
        )

    async def create_order(
        self,
        symbol: str,
        side: str,
        order_type: str,
        quantity: Decimal | None = None,
        quote_order_qty: Decimal | None = None,
        price: Decimal | None = None,
        client_order_id: str | None = None,
        time_in_force: str | None = None,
        stp_mode: str = "EXPIRE_MAKER",
    ) -> OrderResponse:
        norm_symbol = normalize_pair_symbol(symbol)
        norm_side = side.strip().upper()
        norm_type = order_type.strip().upper()
        if norm_side not in {"BUY", "SELL"}:
            raise IndodaxValidationError(f"invalid order side: {side!r}")
        if norm_type not in {"LIMIT", "MARKET"}:
            raise IndodaxValidationError(f"unsupported order type: {order_type!r}")
        if stp_mode not in {"EXPIRE_MAKER", "EXPIRE_TAKER", "EXPIRE_BOTH"}:
            raise IndodaxValidationError(f"invalid stp_mode: {stp_mode!r}")

        cid = (
            validate_client_order_id(client_order_id)
            if client_order_id is not None
            else generate_client_order_id(norm_side.lower())
        )
        params: dict[str, Any] = {
            "symbol": norm_symbol,
            "side": norm_side,
            "type": norm_type,
            "newClientOrderId": cid,
            "selfTradePreventionMode": stp_mode,
        }

        if norm_type == "LIMIT":
            if price is None or price <= 0:
                raise IndodaxValidationError("LIMIT order requires positive price")
            if quantity is None or quantity <= 0:
                raise IndodaxValidationError("LIMIT order requires positive quantity")
            tif = (time_in_force or "GTC").upper()
            if tif not in {"GTC", "MOC"}:
                raise IndodaxValidationError(f"LIMIT order supports GTC/MOC only, got {tif!r}")
            params["price"] = format_decimal(price)
            params["quantity"] = format_decimal(quantity)
            params["timeInForce"] = tif
        else:
            if norm_side == "BUY":
                if quote_order_qty is None or quote_order_qty <= 0:
                    raise IndodaxValidationError("MARKET BUY requires positive quote_order_qty")
                if quantity is not None:
                    raise IndodaxValidationError("MARKET BUY cannot include quantity")
                params["quoteOrderQty"] = str(int(quote_order_qty))
            else:
                if quantity is None or quantity <= 0:
                    raise IndodaxValidationError("MARKET SELL requires positive quantity")
                if quote_order_qty is not None:
                    raise IndodaxValidationError("MARKET SELL cannot include quote_order_qty")
                params["quantity"] = format_decimal(quantity)
            if time_in_force is not None:
                tif = time_in_force.upper()
                if tif != "FOK":
                    raise IndodaxValidationError(f"MARKET order timeInForce must be FOK, got {tif!r}")
                params["timeInForce"] = tif

        try:
            payload = await self._signed_request(
                "POST",
                "/api/v2/order",
                params,
                extra_limiters=[self._pair_limiter(norm_symbol)],
                retryable=False,
            )
            return self._parse_order_response(payload)
        except (IndodaxServerError, IndodaxValidationError) as exc:
            if isinstance(exc, IndodaxValidationError) and exc.api_code != -2010:
                raise
            try:
                return await self.get_order(symbol=norm_symbol, orig_client_order_id=cid)
            except IndodaxNotFoundError:
                raise exc from None

    async def cancel_order(
        self,
        symbol: str,
        order_id: int | str | None = None,
        orig_client_order_id: str | None = None,
    ) -> OrderResponse:
        norm_symbol = normalize_pair_symbol(symbol)
        params: dict[str, Any] = {"symbol": norm_symbol}
        if order_id is not None:
            params["orderId"] = str(order_id)
        elif orig_client_order_id is not None:
            params["origClientOrderId"] = validate_client_order_id(orig_client_order_id)
        else:
            raise IndodaxValidationError("cancel_order requires order_id or orig_client_order_id")
        payload = await self._signed_request(
            "DELETE",
            "/api/v2/order",
            params,
            extra_limiters=[self._cancel_limiter],
        )
        return self._parse_order_response(payload)

    async def get_open_orders(self, symbol: str | None = None) -> list[OrderResponse]:
        params: dict[str, Any] = {}
        if symbol is not None:
            params["symbol"] = normalize_pair_symbol(symbol)
        payload = await self._signed_request("GET", "/api/v2/openOrders", params)
        if not isinstance(payload, list):
            raise IndodaxValidationError("expected list from /api/v2/openOrders")
        return [self._parse_order_response(item) for item in payload if isinstance(item, dict)]

    async def get_order(
        self,
        symbol: str,
        order_id: int | str | None = None,
        orig_client_order_id: str | None = None,
    ) -> OrderResponse:
        norm_symbol = normalize_pair_symbol(symbol)
        params: dict[str, Any] = {"symbol": norm_symbol}
        if order_id is not None:
            params["orderId"] = str(order_id)
        elif orig_client_order_id is not None:
            params["origClientOrderId"] = validate_client_order_id(orig_client_order_id)
        else:
            raise IndodaxValidationError("get_order requires order_id or orig_client_order_id")
        payload = await self._signed_request("GET", "/api/v2/order", params)
        if not isinstance(payload, dict):
            raise IndodaxValidationError("invalid /api/v2/order payload")
        return self._parse_order_response(payload)

    async def get_my_trades(
        self,
        symbol: str,
        order_id: str | None = None,
        client_order_id: str | None = None,
        start_time_ms: int | None = None,
        end_time_ms: int | None = None,
        limit: int = 500,
        sort: str = "desc",
    ) -> list[MyTrade]:
        norm_symbol = normalize_pair_symbol(symbol)
        if not (10 <= limit <= 1000):
            raise IndodaxValidationError("myTrades limit must be between 10 and 1000")
        params: dict[str, Any] = {
            "symbol": norm_symbol,
            "limit": limit,
            "sort": sort,
        }
        if order_id is not None:
            params["orderId"] = str(order_id)
        if client_order_id is not None:
            params["clientOrderId"] = validate_client_order_id(client_order_id)
        if start_time_ms is not None:
            params["startTime"] = int(start_time_ms)
        if end_time_ms is not None:
            params["endTime"] = int(end_time_ms)
        payload = await self._signed_request("GET", "/api/v2/myTrades", params)
        rows = payload.get("data", []) if isinstance(payload, dict) else payload
        if not isinstance(rows, list):
            raise IndodaxValidationError("invalid /api/v2/myTrades payload")
        trades: list[MyTrade] = []
        for item in rows:
            if not isinstance(item, dict):
                continue
            trades.append(
                MyTrade(
                    trade_id=str(item.get("tradeId") or ""),
                    order_id=str(item.get("orderId") or ""),
                    client_order_id=str(item.get("clientOrderId") or ""),
                    symbol=normalize_pair_symbol(str(item.get("symbol") or norm_symbol)),
                    price=_to_finite_float(item.get("price", 0), "myTrade.price", allow_zero=False),
                    qty=_to_finite_float(item.get("qty", 0), "myTrade.qty", allow_zero=False),
                    quote_qty=_to_finite_float(item.get("quoteQty", 0), "myTrade.quoteQty"),
                    commission=_to_finite_float(item.get("commission", 0), "myTrade.commission"),
                    commission_asset=str(item.get("commissionAsset") or "").upper(),
                    is_buyer=bool(item.get("isBuyer", False)),
                    is_maker=bool(item.get("isMaker", False)),
                    time_ms=int(item.get("time") or 0),
                )
            )
        return trades

    async def get_order_history(
        self,
        symbol: str,
        start_time_ms: int | None = None,
        end_time_ms: int | None = None,
        limit: int = 100,
        sort: str = "desc",
    ) -> list[OrderHistoryEntry]:
        norm_symbol = normalize_pair_symbol(symbol)
        if not (10 <= limit <= 1000):
            raise IndodaxValidationError("order history limit must be between 10 and 1000")
        params: dict[str, Any] = {
            "symbol": norm_symbol,
            "limit": limit,
            "sort": sort,
        }
        if start_time_ms is not None:
            params["startTime"] = int(start_time_ms)
        if end_time_ms is not None:
            params["endTime"] = int(end_time_ms)
        payload = await self._signed_request("GET", "/api/v2/order/histories", params)
        rows = payload.get("data", []) if isinstance(payload, dict) else payload
        if not isinstance(rows, list):
            raise IndodaxValidationError("invalid /api/v2/order/histories payload")
        entries: list[OrderHistoryEntry] = []
        for item in rows:
            if not isinstance(item, dict):
                continue
            entries.append(
                OrderHistoryEntry(
                    order_id=str(item.get("orderId") or ""),
                    client_order_id=str(item.get("clientOrderId") or ""),
                    symbol=normalize_pair_symbol(str(item.get("symbol") or norm_symbol)),
                    side=str(item.get("side") or "").upper(),
                    order_type=str(item.get("type") or "").upper(),
                    status=str(item.get("status") or "").upper(),
                    price=_to_finite_float(item.get("price", 0), "history.price"),
                    orig_qty=_to_finite_float(item.get("oriQty", 0), "history.oriQty"),
                    executed_qty=_to_finite_float(item.get("executedQty", 0), "history.executedQty"),
                    submit_time_ms=int(item.get("submitTime") or 0),
                    finish_time_ms=int(item.get("finishTime") or 0),
                    cancel_reason=(
                        str(item["cancelReason"]) if item.get("cancelReason") is not None else None
                    ),
                )
            )
        return entries
