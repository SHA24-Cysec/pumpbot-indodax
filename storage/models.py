from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

from pydantic import BaseModel, ConfigDict, Field

from config.validator import TradingMode


class ModeMismatchError(RuntimeError):
    pass


class DatabaseError(RuntimeError):
    pass


@dataclass(frozen=True)
class ModePaths:
    mode: TradingMode
    base_dir: Path
    db_path: Path
    event_log_path: Path
    recorder_dir: Path


def resolve_mode_paths(data_root: Path, mode: TradingMode) -> ModePaths:
    mode_dir = (data_root / mode).resolve()
    return ModePaths(
        mode=mode,
        base_dir=mode_dir,
        db_path=mode_dir / f"{mode}.db",
        event_log_path=mode_dir / f"events_{mode}.log",
        recorder_dir=mode_dir / "market_data",
    )


class MetadataRecord(BaseModel):
    model_config = ConfigDict(extra="forbid")

    id: int = 1
    mode: TradingMode
    schema_version: int
    created_at: int
    updated_at: int


class PositionRecord(BaseModel):
    model_config = ConfigDict(extra="forbid")

    position_id: str
    mode: TradingMode
    symbol: str
    status: str
    side: str = "BUY"
    qty: float = Field(gt=0.0)
    remaining_qty: float = Field(ge=0.0)
    entry_price: float = Field(gt=0.0)
    sl_price: float = Field(gt=0.0)
    tp_price: float = Field(gt=0.0)
    initial_sl_price: float = Field(gt=0.0)
    r_distance: float = Field(gt=0.0)
    be_activated: bool = False
    be_price: float | None = None
    partial_tp_done: bool = False
    atr_at_entry: float = Field(gt=0.0)
    highest_price_since_entry: float = Field(gt=0.0)
    entry_order_id: str = ""
    entry_client_order_id: str = ""
    entry_fee_idr: float = Field(default=0.0, ge=0.0)
    entry_tax_idr: float = Field(default=0.0, ge=0.0)
    entry_cfx_fee_idr: float = Field(default=0.0, ge=0.0)
    entry_role: str = "maker"
    opened_at: int
    updated_at: int
    closed_at: int | None = None
    close_reason: str | None = None


class OrderRecord(BaseModel):
    model_config = ConfigDict(extra="forbid")

    client_order_id: str
    mode: TradingMode
    position_id: str | None = None
    symbol: str
    exchange_order_id: str | None = None
    full_order_id: str | None = None
    side: str
    order_type: str
    time_in_force: str | None = None
    price: float = Field(ge=0.0)
    orig_qty: float = Field(ge=0.0)
    executed_qty: float = Field(default=0.0, ge=0.0)
    quote_qty: float = Field(default=0.0, ge=0.0)
    status: str
    role: str | None = None
    fee_idr: float = Field(default=0.0, ge=0.0)
    tax_idr: float = Field(default=0.0, ge=0.0)
    cfx_fee_idr: float = Field(default=0.0, ge=0.0)
    is_exit: bool = False
    attempt: int = Field(default=1, ge=1)
    created_at: int
    updated_at: int
    raw_json: str = "{}"


class TradeRecord(BaseModel):
    model_config = ConfigDict(extra="forbid")

    trade_id: str
    mode: TradingMode
    position_id: str
    symbol: str
    entry_order_id: str = ""
    exit_order_id: str = ""
    entry_price: float = Field(gt=0.0)
    exit_price: float = Field(gt=0.0)
    qty: float = Field(gt=0.0)
    gross_pnl_idr: float
    total_fee_idr: float = Field(ge=0.0)
    total_tax_idr: float = Field(ge=0.0)
    total_cfx_fee_idr: float = Field(ge=0.0)
    net_pnl_idr: float
    r_multiple: float
    entry_role: str
    exit_role: str
    close_reason: str
    opened_at: int
    closed_at: int


class EventRecord(BaseModel):
    model_config = ConfigDict(extra="forbid")

    id: int | None = None
    mode: TradingMode
    timestamp_ms: int
    level: str
    event: str
    data: dict[str, Any] = Field(default_factory=dict)


class EquitySnapshotRecord(BaseModel):
    model_config = ConfigDict(extra="forbid")

    id: int | None = None
    mode: TradingMode
    timestamp_ms: int
    total_equity_idr: float = Field(ge=0.0)
    free_idr: float = Field(ge=0.0)
    locked_idr: float = Field(ge=0.0)
    open_positions_value_idr: float = Field(ge=0.0)
    unrealized_pnl_idr: float
    realized_pnl_idr: float
    open_positions_count: int = Field(ge=0)
