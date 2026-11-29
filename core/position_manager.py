from __future__ import annotations

import uuid
from datetime import datetime
from decimal import Decimal
from typing import Literal

from pydantic import BaseModel, ConfigDict

from config.validator import BotConfig, LiquidityRole
from core.scanner import CooldownTracker
from core.strategy import compute_break_even_price
from exchange.indodax_client import PairInfo, round_qty_step, round_to_tick
from storage.db import DatabaseManager
from storage.event_logger import EventLogger
from storage.models import PositionRecord, TradeRecord

ExitActionType = Literal[
    "STOP_LOSS",
    "BREAK_EVEN_SL",
    "TAKE_PROFIT",
    "PARTIAL_TP",
    "TIME_STOP",
    "MANUAL_CLOSE",
    "SHUTDOWN_CLOSE",
]


class ExitAction(BaseModel):
    model_config = ConfigDict(extra="forbid")

    position_id: str
    symbol: str
    action_type: ExitActionType
    qty: Decimal
    reference_price: float
    is_full_close: bool
    reason: str


class CircuitBreakerStatus(BaseModel):
    model_config = ConfigDict(extra="forbid")

    allowed: bool
    reason: str | None = None
    daily_realized_pnl_idr: float = 0.0
    daily_loss_pct: float = 0.0
    open_positions_count: int = 0


class PositionManager:
    def __init__(
        self,
        config: BotConfig,
        mode: Literal["paper", "live"],
        db: DatabaseManager,
        event_logger: EventLogger | None = None,
        cooldowns: CooldownTracker | None = None,
    ) -> None:
        self.config = config
        self.mode = mode
        self.db = db
        self.event_logger = event_logger
        self.cooldowns = cooldowns
        self._positions: dict[str, PositionRecord] = {}
        self._session_realized_pnl_idr: float = 0.0

    @property
    def session_realized_pnl_idr(self) -> float:
        return self._session_realized_pnl_idr

    def open_positions_list(self) -> list[PositionRecord]:
        return list(self._positions.values())

    def open_symbols(self) -> set[str]:
        return {p.symbol for p in self._positions.values()}

    def has_open_position(self, symbol: str) -> bool:
        return any(p.symbol == symbol for p in self._positions.values())

    def get_position(self, position_id: str) -> PositionRecord | None:
        return self._positions.get(position_id)

    async def load_open_positions(self) -> list[PositionRecord]:
        rows = await self.db.get_open_positions()
        self._positions = {row.position_id: row for row in rows}
        return rows

    async def open_position(
        self,
        symbol: str,
        pair: PairInfo,
        qty: Decimal,
        actual_entry_price: Decimal,
        planned_sl_price: Decimal,
        planned_tp_price: Decimal,
        atr_at_entry: float,
        entry_order_id: str,
        entry_client_order_id: str,
        entry_fee_idr: float,
        entry_tax_idr: float,
        entry_cfx_fee_idr: float,
        entry_role: LiquidityRole,
        opened_at_ms: int,
    ) -> PositionRecord:
        if qty <= 0 or actual_entry_price <= 0:
            raise ValueError("qty and actual_entry_price must be > 0")

        sl_dec = planned_sl_price
        if sl_dec >= actual_entry_price:
            raw_sl = float(actual_entry_price) - (self.config.strategy.sl_atr_multiplier * atr_at_entry)
            sl_dec = round_to_tick(max(float(pair.price_precision), raw_sl), pair.price_precision, round_up=False)
            if sl_dec >= actual_entry_price:
                sl_dec = max(pair.price_precision, actual_entry_price - pair.price_precision)

        tp_dec = planned_tp_price
        if tp_dec <= actual_entry_price:
            raw_tp = float(actual_entry_price) + (self.config.strategy.tp_atr_multiplier * atr_at_entry)
            tp_dec = round_to_tick(raw_tp, pair.price_precision, round_up=True)
            if tp_dec <= actual_entry_price:
                tp_dec = actual_entry_price + pair.price_precision

        r_dist = actual_entry_price - sl_dec
        be_calc = compute_break_even_price(
            entry_price=actual_entry_price,
            entry_role=entry_role,
            fee_config=self.config.fee_config,
            tick_size=pair.price_precision,
        )

        pos = PositionRecord(
            position_id=f"pos-{uuid.uuid4().hex[:12]}",
            mode=self.mode,
            symbol=symbol,
            status="OPEN",
            side="BUY",
            qty=float(qty),
            remaining_qty=float(qty),
            entry_price=float(actual_entry_price),
            sl_price=float(sl_dec),
            tp_price=float(tp_dec),
            initial_sl_price=float(sl_dec),
            r_distance=float(r_dist),
            be_activated=False,
            be_price=float(be_calc.be_price),
            partial_tp_done=False,
            atr_at_entry=atr_at_entry,
            highest_price_since_entry=float(actual_entry_price),
            entry_order_id=entry_order_id,
            entry_client_order_id=entry_client_order_id,
            entry_fee_idr=entry_fee_idr,
            entry_tax_idr=entry_tax_idr,
            entry_cfx_fee_idr=entry_cfx_fee_idr,
            entry_role=entry_role,
            opened_at=opened_at_ms,
            updated_at=opened_at_ms,
        )
        self._positions[pos.position_id] = pos
        await self.db.upsert_position(pos)
        if self.event_logger is not None:
            await self.event_logger.emit(
                "INFO",
                "position_opened",
                {
                    "position_id": pos.position_id,
                    "symbol": pos.symbol,
                    "qty": pos.qty,
                    "entry_price": pos.entry_price,
                    "sl_price": pos.sl_price,
                    "tp_price": pos.tp_price,
                    "be_price": pos.be_price,
                    "entry_role": pos.entry_role,
                },
            )
        return pos

    async def evaluate_position_tick(
        self,
        position_id: str,
        pair: PairInfo,
        bid_price: float,
        last_price: float,
        observed_high: float | None,
        now_ms: int,
    ) -> ExitAction | None:
        pos = self._positions.get(position_id)
        if pos is None or pos.status not in {"OPEN", "PARTIAL_TP"}:
            return None

        exit_mark = bid_price if bid_price > 0.0 else last_price
        if exit_mark <= 0.0:
            return None

        high_mark = max(exit_mark, last_price, observed_high or 0.0)
        high_changed = high_mark > pos.highest_price_since_entry
        if high_changed:
            pos.highest_price_since_entry = high_mark
            pos.updated_at = now_ms

        if exit_mark <= pos.sl_price:
            action_type: ExitActionType = "BREAK_EVEN_SL" if pos.be_activated else "STOP_LOSS"
            if high_changed:
                await self.db.upsert_position(pos)
            return ExitAction(
                position_id=pos.position_id,
                symbol=pos.symbol,
                action_type=action_type,
                qty=Decimal(str(pos.remaining_qty)),
                reference_price=exit_mark,
                is_full_close=True,
                reason=action_type,
            )

        one_r_target = pos.entry_price + pos.r_distance
        if not pos.be_activated and high_mark >= one_r_target:
            be_calc = compute_break_even_price(
                entry_price=Decimal(str(pos.entry_price)),
                entry_role="maker" if pos.entry_role == "maker" else "taker",
                fee_config=self.config.fee_config,
                tick_size=pair.price_precision,
            )
            be_val = float(be_calc.be_price)
            pos.be_activated = True
            pos.be_price = be_val
            if be_val > pos.sl_price:
                pos.sl_price = be_val
            pos.updated_at = now_ms
            await self.db.upsert_position(pos)
            if self.event_logger is not None:
                await self.event_logger.emit(
                    "INFO",
                    "break_even_activated",
                    {
                        "position_id": pos.position_id,
                        "symbol": pos.symbol,
                        "entry_price": pos.entry_price,
                        "one_r_target": one_r_target,
                        "observed_high": high_mark,
                        "new_sl_price": pos.sl_price,
                    },
                )
            if exit_mark <= pos.sl_price:
                return ExitAction(
                    position_id=pos.position_id,
                    symbol=pos.symbol,
                    action_type="BREAK_EVEN_SL",
                    qty=Decimal(str(pos.remaining_qty)),
                    reference_price=exit_mark,
                    is_full_close=True,
                    reason="BREAK_EVEN_SL",
                )
        elif high_changed:
            await self.db.upsert_position(pos)

        if exit_mark >= pos.tp_price:
            return ExitAction(
                position_id=pos.position_id,
                symbol=pos.symbol,
                action_type="TAKE_PROFIT",
                qty=Decimal(str(pos.remaining_qty)),
                reference_price=exit_mark,
                is_full_close=True,
                reason="TAKE_PROFIT",
            )

        partial_cfg = self.config.execution.partial_tp
        if partial_cfg.enabled and not pos.partial_tp_done:
            partial_target = pos.entry_price + (partial_cfg.trigger_r * pos.r_distance)
            if exit_mark >= partial_target:
                rem_dec = Decimal(str(pos.remaining_qty))
                raw_partial = rem_dec * (Decimal(str(partial_cfg.close_pct)) / Decimal("100"))
                if raw_partial >= pair.quantity_increment:
                    sell_qty = round_qty_step(raw_partial, pair.quantity_increment, round_up=False)
                    left_qty = rem_dec - sell_qty
                    min_base = max(
                        pair.trade_min_base_currency,
                        Decimal(str(self.config.strategy.min_order_idr_override)),
                    )
                    sell_notional = sell_qty * Decimal(str(exit_mark))
                    left_notional = left_qty * Decimal(str(exit_mark))
                    if (
                        sell_qty >= pair.trade_min_traded_currency
                        and left_qty >= pair.trade_min_traded_currency
                        and sell_notional >= min_base
                        and left_notional >= min_base
                    ):
                        return ExitAction(
                            position_id=pos.position_id,
                            symbol=pos.symbol,
                            action_type="PARTIAL_TP",
                            qty=sell_qty,
                            reference_price=exit_mark,
                            is_full_close=False,
                            reason="PARTIAL_TP",
                        )

        time_cfg = self.config.execution.time_stop
        if time_cfg.enabled:
            held_minutes = (now_ms - pos.opened_at) / 60_000.0
            gain_pct = ((exit_mark - pos.entry_price) / pos.entry_price) * 100.0
            if held_minutes >= time_cfg.max_minutes and gain_pct < time_cfg.min_gain_pct:
                return ExitAction(
                    position_id=pos.position_id,
                    symbol=pos.symbol,
                    action_type="TIME_STOP",
                    qty=Decimal(str(pos.remaining_qty)),
                    reference_price=exit_mark,
                    is_full_close=True,
                    reason="TIME_STOP",
                )

        return None

    async def apply_exit_fill(
        self,
        position_id: str,
        pair: PairInfo,
        exit_order_id: str,
        exit_qty: Decimal,
        avg_exit_price: float,
        exit_fee_idr: float,
        exit_tax_idr: float,
        exit_cfx_fee_idr: float,
        exit_role: LiquidityRole,
        close_reason: str,
        closed_at_ms: int,
    ) -> TradeRecord:
        pos = self._positions.get(position_id)
        if pos is None:
            raise KeyError(f"position not found: {position_id}")

        exit_qty_f = float(exit_qty)
        if exit_qty_f <= 0.0 or avg_exit_price <= 0.0:
            raise ValueError("exit_qty and avg_exit_price must be > 0")

        ratio = min(1.0, exit_qty_f / pos.qty)
        entry_fee_share = pos.entry_fee_idr * ratio
        entry_tax_share = pos.entry_tax_idr * ratio
        entry_cfx_share = pos.entry_cfx_fee_idr * ratio

        total_fee = entry_fee_share + exit_fee_idr
        total_tax = entry_tax_share + exit_tax_idr
        total_cfx = entry_cfx_share + exit_cfx_fee_idr

        gross_pnl = (avg_exit_price - pos.entry_price) * exit_qty_f
        net_pnl = gross_pnl - total_fee - total_tax - total_cfx
        risk_den = pos.r_distance * exit_qty_f
        r_mult = (net_pnl / risk_den) if risk_den > 0.0 else 0.0

        trade = TradeRecord(
            trade_id=f"trd-{uuid.uuid4().hex[:12]}",
            mode=self.mode,
            position_id=pos.position_id,
            symbol=pos.symbol,
            entry_order_id=pos.entry_order_id,
            exit_order_id=exit_order_id,
            entry_price=pos.entry_price,
            exit_price=avg_exit_price,
            qty=exit_qty_f,
            gross_pnl_idr=gross_pnl,
            total_fee_idr=total_fee,
            total_tax_idr=total_tax,
            total_cfx_fee_idr=total_cfx,
            net_pnl_idr=net_pnl,
            r_multiple=r_mult,
            entry_role=pos.entry_role,
            exit_role=exit_role,
            close_reason=close_reason,
            opened_at=pos.opened_at,
            closed_at=closed_at_ms,
        )
        await self.db.insert_trade(trade)
        self._session_realized_pnl_idr += net_pnl

        rem_dec = Decimal(str(pos.remaining_qty)) - exit_qty
        if rem_dec < 0:
            rem_dec = Decimal("0")
        pos.updated_at = closed_at_ms
        if rem_dec <= 0:
            pos.remaining_qty = 0.0
            pos.status = "CLOSED"
            pos.closed_at = closed_at_ms
            pos.close_reason = close_reason
            await self.db.upsert_position(pos)
            self._positions.pop(pos.position_id, None)
            if close_reason == "STOP_LOSS" and self.cooldowns is not None:
                self.cooldowns.record_sl_cooldown(
                    pos.symbol,
                    self.config.scanner.cooldown_after_sl_sec,
                    now_ms=closed_at_ms,
                )
        elif close_reason == "PARTIAL_TP":
            pos.remaining_qty = float(rem_dec)
            pos.partial_tp_done = True
            pos.status = "PARTIAL_TP"
            await self.db.upsert_position(pos)
        else:
            # Full-close reasons that only partially filled: keep remainder OPEN.
            pos.remaining_qty = float(rem_dec)
            pos.status = "OPEN"
            pos.close_reason = None
            await self.db.upsert_position(pos)

        if self.event_logger is not None:
            await self.event_logger.emit(
                "INFO",
                "position_exit_filled",
                {
                    "trade_id": trade.trade_id,
                    "position_id": pos.position_id,
                    "symbol": pos.symbol,
                    "close_reason": close_reason,
                    "qty": exit_qty_f,
                    "entry_price": pos.entry_price,
                    "exit_price": avg_exit_price,
                    "net_pnl_idr": round(net_pnl, 2),
                    "r_multiple": round(r_mult, 3),
                    "remaining_qty": pos.remaining_qty,
                },
            )
        return trade

    async def check_circuit_breaker(
        self,
        current_equity_idr: float,
        now_ms: int | None = None,
    ) -> CircuitBreakerStatus:
        cb = self.config.execution.circuit_breaker
        now_dt = (
            datetime.fromtimestamp(now_ms / 1000.0).astimezone()
            if now_ms is not None
            else datetime.now().astimezone()
        )
        day_start = now_dt.replace(hour=0, minute=0, second=0, microsecond=0)
        day_start_ms = int(day_start.timestamp() * 1000)
        today_trades = await self.db.get_trades_since(day_start_ms)
        daily_pnl = sum(t.net_pnl_idr for t in today_trades)

        base_eq = max(1.0, current_equity_idr - daily_pnl)
        loss_pct = (abs(daily_pnl) / base_eq * 100.0) if daily_pnl < 0.0 else 0.0
        open_cnt = len(self._positions)

        if not cb.enabled:
            return CircuitBreakerStatus(
                allowed=True,
                reason=None,
                daily_realized_pnl_idr=daily_pnl,
                daily_loss_pct=loss_pct,
                open_positions_count=open_cnt,
            )

        if open_cnt >= cb.max_concurrent_positions:
            return CircuitBreakerStatus(
                allowed=False,
                reason="max_concurrent_positions",
                daily_realized_pnl_idr=daily_pnl,
                daily_loss_pct=loss_pct,
                open_positions_count=open_cnt,
            )

        if daily_pnl < 0.0 and loss_pct >= cb.max_daily_loss_pct:
            return CircuitBreakerStatus(
                allowed=False,
                reason="max_daily_loss_reached",
                daily_realized_pnl_idr=daily_pnl,
                daily_loss_pct=loss_pct,
                open_positions_count=open_cnt,
            )

        return CircuitBreakerStatus(
            allowed=True,
            reason=None,
            daily_realized_pnl_idr=daily_pnl,
            daily_loss_pct=loss_pct,
            open_positions_count=open_cnt,
        )
