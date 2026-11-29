from __future__ import annotations

import math
import re
import urllib.parse
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, SecretStr, field_validator, model_validator

TradingMode = Literal["paper", "live"]
AntiFomoMode = Literal["off", "reject", "retest"]
PumpSignalBasis = Literal["24h", "short_term"]
SlExitStrategy = Literal["market", "aggressive_limit"]
CandleTimeframe = Literal["1", "15", "30", "60", "240", "1D", "3D", "1W"]
LiquidityRole = Literal["maker", "taker"]

_PAIR_RE = re.compile(r"^[A-Z0-9]{2,20}IDR$")
_SECRET_FIELD_NAMES = (
    "X-APIKEY",
    "Key",
    "Sign",
    "signature",
    "api_key",
    "api_secret",
    "INDODAX_API_KEY",
    "INDODAX_API_SECRET",
)
_HEADER_SECRET_RE = re.compile(
    r"(?i)(X-APIKEY|Key|Sign|signature|api_key|api_secret|INDODAX_API_KEY|INDODAX_API_SECRET)"
    r"(\s*[:=]\s*['\"]?)([^\s'\",;&}\]]+)"
)
_JSON_SECRET_RE = re.compile(
    r'(?i)("(X-APIKEY|Key|Sign|signature|api_key|api_secret|INDODAX_API_KEY|INDODAX_API_SECRET)"\s*:\s*")([^"\\]+)'
)
_INDODAX_KEY_RE = re.compile(r"\b[A-Z0-9]{8}(?:-[A-Z0-9]{8}){4}\b")
_ALLOWED_EXCHANGE_HOST_SUFFIXES = (".indodax.com",)
_ALLOWED_EXCHANGE_HOSTS = {"indodax.com", "www.indodax.com", "api.indodax.com"}
_SECRET_KEY_NAMES = {name.lower() for name in _SECRET_FIELD_NAMES}


class ConfigValidationError(ValueError):
    pass


def normalize_pair_symbol(symbol: str) -> str:
    if not isinstance(symbol, str):
        raise ValueError("pair symbol must be a string")
    cleaned = symbol.strip().replace("_", "").replace("/", "").upper()
    if not _PAIR_RE.match(cleaned):
        raise ValueError(f"invalid IDR pair symbol: {symbol!r}")
    return cleaned


class SecretRedactor:
    def __init__(self, secrets: list[str] | None = None) -> None:
        self._literals: set[str] = set()
        if secrets:
            for item in secrets:
                self.register(item)

    def register(self, secret: str | None) -> None:
        if not secret or len(secret) < 4:
            return
        self._literals.add(secret)
        self._literals.add(urllib.parse.quote(secret, safe=""))
        self._literals.add(urllib.parse.quote_plus(secret))

    def redact(self, text: str) -> str:
        result = text
        for secret in sorted(self._literals, key=len, reverse=True):
            if secret in result:
                result = result.replace(secret, "***REDACTED***")
        result = _JSON_SECRET_RE.sub(r"\1***REDACTED***", result)
        result = _HEADER_SECRET_RE.sub(r"\1\2***REDACTED***", result)
        result = _INDODAX_KEY_RE.sub("***REDACTED_KEY***", result)
        return result

    def redact_obj(self, value: Any) -> Any:
        if isinstance(value, str):
            return self.redact(value)
        if isinstance(value, SecretStr):
            return "***REDACTED***"
        if isinstance(value, dict):
            redacted: dict[Any, Any] = {}
            for k, v in value.items():
                if isinstance(k, str) and k.lower() in _SECRET_KEY_NAMES:
                    redacted[self.redact_obj(k)] = "***REDACTED***"
                else:
                    redacted[self.redact_obj(k)] = self.redact_obj(v)
            return redacted
        if isinstance(value, list):
            return [self.redact_obj(v) for v in value]
        if isinstance(value, tuple):
            return tuple(self.redact_obj(v) for v in value)
        return value


class Credentials(BaseModel):
    model_config = ConfigDict(extra="forbid")

    api_key: SecretStr
    api_secret: SecretStr

    @field_validator("api_key", "api_secret")
    @classmethod
    def validate_non_empty_secret(cls, value: SecretStr) -> SecretStr:
        raw = value.get_secret_value().strip()
        if not raw:
            raise ValueError("credential cannot be empty")
        if raw != value.get_secret_value():
            return SecretStr(raw)
        return value

    def register_with(self, redactor: SecretRedactor) -> None:
        redactor.register(self.api_key.get_secret_value())
        redactor.register(self.api_secret.get_secret_value())


class ExchangeConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    public_base_url: str = "https://indodax.com"
    v2_base_url: str = "https://api.indodax.com"
    request_timeout_sec: float = Field(default=10.0, gt=0.0, le=60.0)
    recv_window_ms: int = Field(default=5000, ge=1000, le=60000)
    public_v1_rpm: int = Field(default=150, ge=1, le=180)
    public_v2_rpm: int = Field(default=240, ge=1, le=300)
    private_v2_rpm: int = Field(default=240, ge=1, le=300)
    create_order_rps_per_pair: int = Field(default=10, ge=1, le=20)
    cancel_order_rps: int = Field(default=20, ge=1, le=30)
    max_retries: int = Field(default=3, ge=0, le=10)
    retry_base_delay_sec: float = Field(default=0.5, gt=0.0, le=10.0)
    retry_max_delay_sec: float = Field(default=8.0, gt=0.0, le=60.0)
    stale_data_max_age_sec: float = Field(default=15.0, ge=1.0, le=300.0)
    pair_refresh_interval_sec: float = Field(default=300.0, ge=30.0, le=3600.0)
    use_native_stop_limit: bool = False

    @field_validator("public_base_url", "v2_base_url")
    @classmethod
    def validate_https_url(cls, value: str) -> str:
        cleaned = value.strip().rstrip("/")
        parsed = urllib.parse.urlparse(cleaned)
        host = (parsed.hostname or "").lower()
        if parsed.scheme != "https" or not host:
            raise ValueError(f"must be a valid https URL: {value!r}")
        if parsed.username or parsed.password:
            raise ValueError("exchange URL must not contain credentials")
        allowed = host in _ALLOWED_EXCHANGE_HOSTS or any(
            host.endswith(suffix) for suffix in _ALLOWED_EXCHANGE_HOST_SUFFIXES
        )
        if not allowed:
            raise ValueError(f"exchange URL host not allowed: {host!r}")
        return cleaned

    @field_validator("use_native_stop_limit")
    @classmethod
    def validate_native_stop_limit(cls, value: bool) -> bool:
        if value:
            raise ValueError(
                "Indodax Trade API V2 does not support STOP_LIMIT orders (-1130 stop_limit_not_available); keep use_native_stop_limit=false"
            )
        return value

    @model_validator(mode="after")
    def validate_retry_bounds(self) -> ExchangeConfig:
        if self.retry_max_delay_sec < self.retry_base_delay_sec:
            raise ValueError("retry_max_delay_sec must be >= retry_base_delay_sec")
        return self


class FeeConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    buy_maker_service_fee_rate: float = Field(default=0.001, ge=0.0, le=0.1)
    buy_taker_service_fee_rate: float = Field(default=0.002, ge=0.0, le=0.1)
    sell_maker_service_fee_rate: float = Field(default=0.001, ge=0.0, le=0.1)
    sell_taker_service_fee_rate: float = Field(default=0.002, ge=0.0, le=0.1)
    buy_tax_rate: float = Field(default=0.0, ge=0.0, le=0.1)
    sell_tax_rate: float = Field(default=0.0021, ge=0.0, le=0.1)
    cfx_fee_rate: float = Field(default=0.000111, ge=0.0, le=0.1)
    be_slippage_buffer_rate: float = Field(default=0.0005, ge=0.0, le=0.05)
    assume_sl_exit_taker: bool = True

    def buy_fee_rate(self, role: LiquidityRole) -> float:
        service = (
            self.buy_maker_service_fee_rate
            if role == "maker"
            else self.buy_taker_service_fee_rate
        )
        return service + self.buy_tax_rate + self.cfx_fee_rate

    def sell_fee_rate(self, role: LiquidityRole) -> float:
        service = (
            self.sell_maker_service_fee_rate
            if role == "maker"
            else self.sell_taker_service_fee_rate
        )
        return service + self.sell_tax_rate + self.cfx_fee_rate

    def roundtrip_cost_rate(
        self,
        entry_role: LiquidityRole,
        exit_role: LiquidityRole | None = None,
    ) -> float:
        resolved_exit: LiquidityRole = (
            exit_role
            if exit_role is not None
            else ("taker" if self.assume_sl_exit_taker else "maker")
        )
        return self.buy_fee_rate(entry_role) + self.sell_fee_rate(resolved_exit)

    def summary_rows(self) -> list[tuple[str, float, float, float, float]]:
        return [
            (
                "BUY Maker",
                self.buy_maker_service_fee_rate,
                self.buy_tax_rate,
                self.cfx_fee_rate,
                self.buy_fee_rate("maker"),
            ),
            (
                "BUY Taker",
                self.buy_taker_service_fee_rate,
                self.buy_tax_rate,
                self.cfx_fee_rate,
                self.buy_fee_rate("taker"),
            ),
            (
                "SELL Maker",
                self.sell_maker_service_fee_rate,
                self.sell_tax_rate,
                self.cfx_fee_rate,
                self.sell_fee_rate("maker"),
            ),
            (
                "SELL Taker",
                self.sell_taker_service_fee_rate,
                self.sell_tax_rate,
                self.cfx_fee_rate,
                self.sell_fee_rate("taker"),
            ),
        ]


class PumpWeightsConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    volume_spike: float = Field(default=0.40, ge=0.0, le=10.0)
    price_change_pct: float = Field(default=0.35, ge=0.0, le=10.0)
    price_acceleration: float = Field(default=0.25, ge=0.0, le=10.0)

    @model_validator(mode="after")
    def validate_positive_sum(self) -> PumpWeightsConfig:
        total = self.volume_spike + self.price_change_pct + self.price_acceleration
        if total <= 0.0:
            raise ValueError("pump weights sum must be > 0")
        return self


class BtcMarketFilterConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    enabled: bool = False
    lookback_minutes: int = Field(default=5, ge=1, le=240)
    drop_threshold_pct: float = Field(default=1.5, gt=0.0, le=50.0)


class ScannerConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    scan_interval_sec: float = Field(default=5.0, ge=1.0, le=300.0)
    signal_basis: PumpSignalBasis = "24h"
    min_24h_change_pct: float = Field(default=3.0, ge=-100.0, le=1000.0)
    entry_retry_cooldown_sec: float = Field(default=60.0, ge=0.0, le=3600.0)
    lookback_minutes: int = Field(default=5, ge=1, le=240)
    volume_lookback_candles: int = Field(default=20, ge=3, le=500)
    weights: PumpWeightsConfig = Field(default_factory=PumpWeightsConfig)
    min_pump_score: float = Field(default=40.0, ge=0.0, le=100.0)
    min_24h_volume_idr: float = Field(default=150_000_000.0, ge=0.0)
    max_spread_pct: float = Field(default=0.012, gt=0.0, le=0.5)
    min_orderbook_depth_multiplier: float = Field(default=1.5, ge=1.0, le=100.0)
    orderbook_depth_levels: int = Field(default=5, ge=1, le=50)
    anti_fomo_mode: AntiFomoMode = "off"
    max_atr_above_mean: float = Field(default=3.0, gt=0.0, le=50.0)
    retest_pullback_atr: float = Field(default=0.5, ge=0.0, le=10.0)
    retest_max_wait_sec: float = Field(default=120.0, ge=5.0, le=1800.0)
    cooldown_after_sl_sec: float = Field(default=900.0, ge=0.0, le=86400.0)
    whitelist: list[str] = Field(default_factory=list)
    blacklist: list[str] = Field(
        default_factory=lambda: ["USDTIDR", "USDCIDR", "USATIDR", "IDKIDR", "TUSDIDR"]
    )
    btc_market_filter: BtcMarketFilterConfig = Field(default_factory=BtcMarketFilterConfig)

    @field_validator("whitelist", "blacklist")
    @classmethod
    def validate_pair_lists(cls, items: list[str]) -> list[str]:
        seen: list[str] = []
        for item in items:
            normalized = normalize_pair_symbol(item)
            if normalized not in seen:
                seen.append(normalized)
        return seen

    @model_validator(mode="after")
    def validate_no_overlap(self) -> ScannerConfig:
        overlap = set(self.whitelist) & set(self.blacklist)
        if overlap:
            raise ValueError(f"pairs cannot be in both whitelist and blacklist: {sorted(overlap)}")
        return self


class StrategyConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    candle_timeframe: CandleTimeframe = "15"
    atr_period: int = Field(default=14, ge=2, le=200)
    sl_atr_multiplier: float = Field(default=1.5, gt=0.0, le=50.0)
    tp_atr_multiplier: float = Field(default=3.0, gt=0.0, le=100.0)
    min_net_rr: float = Field(default=1.1, gt=0.0, le=50.0)
    risk_pct_per_trade: float = Field(default=1.0, gt=0.0)
    high_risk_warning_pct: float = Field(default=5.0, gt=0.0, le=100.0)
    min_order_idr_override: float = Field(default=25000.0, ge=10000.0)

    @field_validator("risk_pct_per_trade")
    @classmethod
    def validate_finite_risk(cls, value: float) -> float:
        if not math.isfinite(value) or value <= 0.0:
            raise ValueError("risk_pct_per_trade must be finite and > 0")
        return value


class PartialTpConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    enabled: bool = False
    trigger_r: float = Field(default=1.5, gt=0.0, le=50.0)
    close_pct: float = Field(default=50.0, gt=0.0, lt=100.0)


class TimeStopConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    enabled: bool = True
    max_minutes: float = Field(default=60.0, gt=0.0, le=1440.0)
    min_gain_pct: float = Field(default=0.3, ge=0.0, le=100.0)


class CircuitBreakerConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    enabled: bool = True
    max_daily_loss_pct: float = Field(default=5.0, gt=0.0, le=100.0)
    max_concurrent_positions: int = Field(default=5, ge=1, le=100)


class ExecutionConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    entry_bid_offset_ticks: int = Field(default=1, ge=0, le=100)
    use_post_only: bool = True
    entry_fill_timeout_sec: float = Field(default=15.0, ge=1.0, le=600.0)
    max_entry_reprices: int = Field(default=3, ge=0, le=20)
    chase_guard_atr_multiplier: float = Field(default=1.5, gt=0.0, le=20.0)
    sl_exit_strategy: SlExitStrategy = "aggressive_limit"
    sl_limit_slippage_ticks: int = Field(default=3, ge=0, le=100)
    max_exit_slippage_pct: float = Field(default=0.02, gt=0.0, le=0.5)
    exit_retry_attempts: int = Field(default=3, ge=1, le=20)
    exit_retry_delay_sec: float = Field(default=1.0, gt=0.0, le=30.0)
    partial_tp: PartialTpConfig = Field(default_factory=PartialTpConfig)
    time_stop: TimeStopConfig = Field(default_factory=TimeStopConfig)
    circuit_breaker: CircuitBreakerConfig = Field(default_factory=CircuitBreakerConfig)


class StorageConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    log_max_bytes: int = Field(default=10 * 1024 * 1024, ge=65536, le=500 * 1024 * 1024)
    log_backup_count: int = Field(default=5, ge=1, le=50)
    equity_snapshot_interval_sec: float = Field(default=60.0, ge=5.0, le=3600.0)


class RecorderConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    enabled: bool = False
    interval_sec: float = Field(default=5.0, ge=1.0, le=300.0)
    max_file_mb: int = Field(default=50, ge=1, le=2048)


class UIConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    refresh_hz: float = Field(default=2.0, ge=0.5, le=10.0)
    max_events_shown: int = Field(default=15, ge=3, le=100)
    max_pumps_shown: int = Field(default=12, ge=3, le=50)


class BotConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    data_dir: str = "data"
    paper_initial_equity_idr: float = Field(default=10_000_000.0, gt=0.0)
    exchange: ExchangeConfig = Field(default_factory=ExchangeConfig)
    fee_config: FeeConfig = Field(default_factory=FeeConfig)
    scanner: ScannerConfig = Field(default_factory=ScannerConfig)
    strategy: StrategyConfig = Field(default_factory=StrategyConfig)
    execution: ExecutionConfig = Field(default_factory=ExecutionConfig)
    storage: StorageConfig = Field(default_factory=StorageConfig)
    recorder: RecorderConfig = Field(default_factory=RecorderConfig)
    ui: UIConfig = Field(default_factory=UIConfig)

    @field_validator("data_dir")
    @classmethod
    def validate_data_dir(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("data_dir cannot be empty")
        if ".." in cleaned.replace("\\", "/").split("/"):
            raise ValueError("data_dir cannot contain parent traversal '..'")
        return cleaned
