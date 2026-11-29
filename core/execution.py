from __future__ import annotations

import asyncio
import inspect
import json
import signal
import time
from decimal import Decimal
from typing import Any, Awaitable, Callable, Literal, Protocol

from pydantic import BaseModel, ConfigDict, Field

from config.validator import BotConfig, FeeConfig, LiquidityRole, SecretRedactor, TradingMode
from core.position_manager import ExitAction, PositionManager
from core.scanner import PumpCandidate
from exchange.indodax_client import (
    AccountInfo,
    IndodaxAPIError,
    IndodaxNotFoundError,
    IndodaxPublicClient,
    IndodaxValidationError,
    MyTrade,
    OrderBook,
    OrderHistoryEntry,
    OrderResponse,
    PairInfo,
    generate_client_order_id,
    round_qty_step,
    round_to_tick,
)
from core.strategy import compute_entry_price
from storage.db import DatabaseManager
from storage.event_logger import EventLogger
from storage.models import OrderRecord, PositionRecord, TradeRecord


class TradingClientProtocol(Protocol):
    async def get_account(self, omit_zero_balances: bool = False) -> AccountInfo: ...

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
    ) -> OrderResponse: ...

    async def cancel_order(
        self,
        symbol: str,
        order_id: int | str | None = None,
        orig_client_order_id: str | None = None,
    ) -> OrderResponse: ...

    async def get_open_orders(self, symbol: str | None = None) -> list[OrderResponse]: ...

    async def get_order(
        self,
        symbol: str,
        order_id: int | str | None = None,
        orig_client_order_id: str | None = None,
    ) -> OrderResponse: ...

    async def get_my_trades(
        self,
        symbol: str,
        order_id: str | None = None,
        client_order_id: str | None = None,
        start_time_ms: int | None = None,
        end_time_ms: int | None = None,
        limit: int = 500,
        sort: str = "desc",
    ) -> list[MyTrade]: ...

    async def get_order_history(
        self,
        symbol: str,
        start_time_ms: int | None = None,
        end_time_ms: int | None = None,
        limit: int = 100,
        sort: str = "desc",
    ) -> list[OrderHistoryEntry]: ...


class EntryExecutionResult(BaseModel):
    model_config = ConfigDict(extra="forbid")

    filled: bool
    symbol: str
    position: PositionRecord | None = None
    filled_qty: Decimal = Decimal("0")
    net_coin_qty: Decimal = Decimal("0")
    avg_entry_price: float = 0.0
    attempts: int = 0
    reason: str | None = None


class ExitExecutionResult(BaseModel):
    model_config = ConfigDict(extra="forbid")

    filled: bool
    position_id: str
    symbol: str
    trade: TradeRecord | None = None
    filled_qty: Decimal = Decimal("0")
    avg_exit_price: float = 0.0
    remaining_unfilled: Decimal = Decimal("0")
    attempts: int = 0
    reason: str | None = None


class ReconciliationMismatch(BaseModel):
    model_config = ConfigDict(extra="forbid")

    category: str
    symbol: str
    detail: str
    client_order_id: str | None = None
    exchange_order_id: str | None = None
    position_id: str | None = None


class ReconciliationReport(BaseModel):
    model_config = ConfigDict(extra="forbid")

    matched: bool
    mismatches: list[ReconciliationMismatch] = Field(default_factory=list)
    resolved_db_orders: int = 0
    open_positions_verified: int = 0
    untracked_balances: dict[str, float] = Field(default_factory=dict)


class ShutdownReport(BaseModel):
    model_config = ConfigDict(extra="forbid")

    canceled_open_orders: int = 0
    closed_positions: int = 0
    kept_open_positions: int = 0
    choice: Literal["none", "close", "keep"] = "none"
    errors: list[str] = Field(default_factory=list)


def _split_commission(
    total_comm_idr: float,
    side: str,
    role: LiquidityRole,
    fee_cfg: FeeConfig,
) -> tuple[float, float, float]:
    if total_comm_idr <= 0.0:
        return 0.0, 0.0, 0.0
    if side == "BUY":
        svc_r = fee_cfg.buy_maker_service_fee_rate if role == "maker" else fee_cfg.buy_taker_service_fee_rate
        tax_r = fee_cfg.buy_tax_rate
    else:
        svc_r = fee_cfg.sell_maker_service_fee_rate if role == "maker" else fee_cfg.sell_taker_service_fee_rate
        tax_r = fee_cfg.sell_tax_rate
    cfx_r = fee_cfg.cfx_fee_rate
    total_r = svc_r + tax_r + cfx_r
    if total_r <= 0.0:
        return total_comm_idr, 0.0, 0.0
    svc_idr = total_comm_idr * (svc_r / total_r)
    tax_idr = total_comm_idr * (tax_r / total_r)
    cfx_idr = max(0.0, total_comm_idr - svc_idr - tax_idr)
    return svc_idr, tax_idr, cfx_idr


def _summarize_fills(
    order_resp: OrderResponse,
    trades: list[MyTrade],
    pair: PairInfo,
    side: str,
    default_role: LiquidityRole,
    fee_cfg: FeeConfig,
) -> tuple[Decimal, Decimal, Decimal, float, float, float, LiquidityRole]:
    if trades:
        filled_qty = sum((Decimal(str(t.qty)) for t in trades), Decimal("0"))
        quote_idr = sum((Decimal(str(t.quote_qty)) for t in trades), Decimal("0"))
        avg_px = (quote_idr / filled_qty) if filled_qty > 0 else Decimal(str(order_resp.price or 0.0))
        role: LiquidityRole = "maker" if all(t.is_maker for t in trades) else "taker"
        base_asset = pair.traded_currency.upper()
        idr_comm = sum(
            t.commission for t in trades if t.commission_asset in {"", "IDR"}
        )
        coin_comm = sum(
            (Decimal(str(t.commission)) for t in trades if t.commission_asset == base_asset),
            Decimal("0"),
        )
        net_coin_qty = max(Decimal("0"), filled_qty - coin_comm) if side == "BUY" else filled_qty
        total_comm_idr = idr_comm + float(coin_comm * avg_px)
        svc_idr, tax_idr, cfx_idr = _split_commission(total_comm_idr, side, role, fee_cfg)
        return filled_qty, net_coin_qty, quote_idr, svc_idr, tax_idr, cfx_idr, role

    filled_qty = Decimal(str(order_resp.executed_qty))
    if filled_qty <= 0:
        return Decimal("0"), Decimal("0"), Decimal("0"), 0.0, 0.0, 0.0, default_role

    px_dec = Decimal(str(order_resp.price or 0.0))
    quote_idr = filled_qty * px_dec
    est_rate = (
        fee_cfg.buy_fee_rate(default_role)
        if side == "BUY"
        else fee_cfg.sell_fee_rate(default_role)
    )
    total_comm_idr = float(quote_idr) * est_rate
    svc_idr, tax_idr, cfx_idr = _split_commission(total_comm_idr, side, default_role, fee_cfg)
    return filled_qty, filled_qty, quote_idr, svc_idr, tax_idr, cfx_idr, default_role


def _estimate_bid_vwap(orderbook: OrderBook, qty: Decimal) -> float | None:
    if not orderbook.bids or qty <= 0:
        return None
    remaining = qty
    quote_sum = Decimal("0")
    filled = Decimal("0")
    for lvl in orderbook.bids:
        if remaining <= 0:
            break
        lvl_q = Decimal(str(lvl.qty))
        take = min(remaining, lvl_q)
        if take > 0:
            quote_sum += take * Decimal(str(lvl.price))
            filled += take
            remaining -= take
    if filled < qty:
        return None
    return float(quote_sum / filled)


class ExecutionEngine:
    def __init__(
        self,
        config: BotConfig,
        mode: TradingMode,
        public_client: IndodaxPublicClient,
        trading_client: TradingClientProtocol,
        db: DatabaseManager,
        position_manager: PositionManager,
        redactor: SecretRedactor | None = None,
        event_logger: EventLogger | None = None,
        entry_poll_interval_sec: float = 0.5,
        exit_poll_interval_sec: float = 0.4,
    ) -> None:
        self.config = config
        self.mode = mode
        self.public_client = public_client
        self.trading_client = trading_client
        self.db = db
        self.position_manager = position_manager
        self.redactor = redactor or SecretRedactor()
        self.event_logger = event_logger
        self.entry_poll_interval_sec = max(0.05, float(entry_poll_interval_sec))
        self.exit_poll_interval_sec = max(0.05, float(exit_poll_interval_sec))
        self.entries_halted: bool = False
        self.halt_reason: str | None = None
        self._active_entry_symbols: set[str] = set()
        self._active_exit_positions: set[str] = set()

    def halt_entries(self, reason: str) -> None:
        self.entries_halted = True
        self.halt_reason = reason

    def resume_entries(self) -> None:
        self.entries_halted = False
        self.halt_reason = None

    async def _persist_order_record(
        self,
        client_order_id: str,
        symbol: str,
        side: str,
        order_type: str,
        time_in_force: str | None,
        price: float,
        orig_qty: float,
        status: str,
        is_exit: bool,
        attempt: int,
        created_at_ms: int,
        position_id: str | None = None,
        resp: OrderResponse | None = None,
        executed_qty: float | None = None,
        quote_qty: float = 0.0,
        role: str | None = None,
        fee_idr: float = 0.0,
        tax_idr: float = 0.0,
        cfx_fee_idr: float = 0.0,
    ) -> None:
        now_ms = int(time.time() * 1000)
        raw_payload = resp.raw if resp is not None else {"status": status}
        rec = OrderRecord(
            client_order_id=client_order_id,
            mode=self.mode,
            position_id=position_id,
            symbol=symbol,
            exchange_order_id=str(resp.order_id) if resp is not None and resp.order_id != "" else None,
            full_order_id=resp.full_order_id if resp is not None else None,
            side=side,
            order_type=order_type,
            time_in_force=time_in_force,
            price=price,
            orig_qty=orig_qty,
            executed_qty=(
                executed_qty
                if executed_qty is not None
                else (resp.executed_qty if resp is not None else 0.0)
            ),
            quote_qty=quote_qty,
            status=status,
            role=role,
            fee_idr=fee_idr,
            tax_idr=tax_idr,
            cfx_fee_idr=cfx_fee_idr,
            is_exit=is_exit,
            attempt=attempt,
            created_at=created_at_ms,
            updated_at=now_ms,
            raw_json=json.dumps(
                self.redactor.redact_obj(raw_payload),
                separators=(",", ":"),
                default=str,
            ),
        )
        await self.db.upsert_order(rec)

    async def execute_entry(
        self,
        signal: PumpCandidate,
        pair: PairInfo,
    ) -> EntryExecutionResult:
        if self.entries_halted:
            return EntryExecutionResult(
                filled=False,
                symbol=signal.symbol,
                reason=f"entries_halted:{self.halt_reason or 'manual'}",
            )
        if signal.trade_plan is None or signal.sizing is None or not signal.sizing.approved:
            return EntryExecutionResult(
                filled=False,
                symbol=signal.symbol,
                reason="invalid_signal_plan",
            )
        if self.position_manager.has_open_position(signal.symbol):
            return EntryExecutionResult(
                filled=False,
                symbol=signal.symbol,
                reason="position_already_open",
            )
        if signal.symbol in self._active_entry_symbols:
            return EntryExecutionResult(
                filled=False,
                symbol=signal.symbol,
                reason="entry_already_in_progress",
            )

        self._active_entry_symbols.add(signal.symbol)
        try:
            return await self._run_entry_reprice_loop(signal, pair)
        finally:
            self._active_entry_symbols.discard(signal.symbol)

    async def _run_entry_reprice_loop(
        self,
        signal: PumpCandidate,
        pair: PairInfo,
    ) -> EntryExecutionResult:
        assert signal.trade_plan is not None and signal.sizing is not None
        plan = signal.trade_plan
        target_qty = signal.sizing.qty
        limit_price = plan.entry_price
        exec_cfg = self.config.execution
        min_base_idr = max(
            pair.trade_min_base_currency,
            Decimal(str(self.config.strategy.min_order_idr_override)),
        )
        tif = "MOC" if exec_cfg.use_post_only else "GTC"
        default_role: LiquidityRole = "maker" if exec_cfg.use_post_only else "taker"

        cum_filled_qty = Decimal("0")
        cum_net_coin_qty = Decimal("0")
        cum_quote_idr = Decimal("0")
        cum_fee_idr = 0.0
        cum_tax_idr = 0.0
        cum_cfx_idr = 0.0
        roles_seen: list[LiquidityRole] = []
        last_order_id = ""
        last_cid = ""
        attempts_done = 0
        stop_reason: str | None = None

        for attempt in range(1, exec_cfg.max_entry_reprices + 2):
            if self.entries_halted:
                stop_reason = f"entries_halted:{self.halt_reason or 'manual'}"
                break

            remaining_qty = round_qty_step(
                target_qty - cum_filled_qty, pair.quantity_increment, round_up=False
            )
            if remaining_qty < pair.trade_min_traded_currency:
                break

            if attempt > 1:
                try:
                    book = await self.public_client.get_v2_depth(signal.symbol, limit=5)
                except IndodaxAPIError as exc:
                    stop_reason = f"depth_error:{self.redactor.redact(str(exc))}"
                    break
                if not book.bids or not book.asks:
                    stop_reason = "empty_orderbook_reprice"
                    break
                new_px = compute_entry_price(
                    best_bid=book.bids[0].price,
                    best_ask=book.asks[0].price,
                    tick_size=pair.price_precision,
                    offset_ticks=exec_cfg.entry_bid_offset_ticks,
                    post_only=exec_cfg.use_post_only,
                )
                if new_px is None:
                    stop_reason = "invalid_reprice_quote"
                    break
                chase_atr = (float(new_px) - float(plan.entry_price)) / plan.atr
                if chase_atr > exec_cfg.chase_guard_atr_multiplier:
                    stop_reason = "chase_guard_triggered"
                    if self.event_logger is not None:
                        await self.event_logger.emit(
                            "INFO",
                            "entry_chase_guard_triggered",
                            {
                                "symbol": signal.symbol,
                                "attempt": attempt,
                                "planned_entry": float(plan.entry_price),
                                "reprice_candidate": float(new_px),
                                "chase_atr": round(chase_atr, 3),
                            },
                        )
                    break
                limit_price = new_px

            if (remaining_qty * limit_price) < min_base_idr:
                stop_reason = "remaining_below_min_order"
                break

            attempts_done = attempt
            cid = generate_client_order_id(f"buy{attempt}")
            created_ms = int(time.time() * 1000)
            await self._persist_order_record(
                client_order_id=cid,
                symbol=signal.symbol,
                side="BUY",
                order_type="LIMIT",
                time_in_force=tif,
                price=float(limit_price),
                orig_qty=float(remaining_qty),
                status="PENDING",
                is_exit=False,
                attempt=attempt,
                created_at_ms=created_ms,
            )

            try:
                resp = await self.trading_client.create_order(
                    symbol=signal.symbol,
                    side="BUY",
                    order_type="LIMIT",
                    quantity=remaining_qty,
                    price=limit_price,
                    client_order_id=cid,
                    time_in_force=tif,
                )
            except IndodaxValidationError as exc:
                safe_err = self.redactor.redact(str(exc))
                await self._persist_order_record(
                    client_order_id=cid,
                    symbol=signal.symbol,
                    side="BUY",
                    order_type="LIMIT",
                    time_in_force=tif,
                    price=float(limit_price),
                    orig_qty=float(remaining_qty),
                    status="REJECTED",
                    is_exit=False,
                    attempt=attempt,
                    created_at_ms=created_ms,
                )
                stop_reason = f"order_rejected:{safe_err}"
                if exec_cfg.use_post_only and attempt <= exec_cfg.max_entry_reprices:
                    continue
                break
            except IndodaxAPIError as exc:
                stop_reason = f"create_order_error:{self.redactor.redact(str(exc))}"
                await self._persist_order_record(
                    client_order_id=cid,
                    symbol=signal.symbol,
                    side="BUY",
                    order_type="LIMIT",
                    time_in_force=tif,
                    price=float(limit_price),
                    orig_qty=float(remaining_qty),
                    status="FAILED",
                    is_exit=False,
                    attempt=attempt,
                    created_at_ms=created_ms,
                )
                break

            status_now = (resp.status or "NEW").upper()
            await self._persist_order_record(
                client_order_id=cid,
                symbol=signal.symbol,
                side="BUY",
                order_type="LIMIT",
                time_in_force=tif,
                price=float(limit_price),
                orig_qty=float(remaining_qty),
                status=status_now,
                is_exit=False,
                attempt=attempt,
                created_at_ms=created_ms,
                resp=resp,
            )

            if status_now in {"EXPIRED", "CANCELED", "REJECTED"} and resp.executed_qty == 0.0:
                stop_reason = "post_only_rejected"
                continue

            deadline = time.monotonic() + exec_cfg.entry_fill_timeout_sec
            latest_resp = resp
            while (latest_resp.status or "NEW").upper() in {"NEW", "PARTIALLY_FILLED"}:
                if self.entries_halted:
                    stop_reason = f"entries_halted:{self.halt_reason or 'manual'}"
                    break
                if time.monotonic() >= deadline:
                    stop_reason = "entry_fill_timeout"
                    break
                sleep_for = min(self.entry_poll_interval_sec, max(0.01, deadline - time.monotonic()))
                await asyncio.sleep(sleep_for)
                try:
                    latest_resp = await self.trading_client.get_order(
                        symbol=signal.symbol,
                        order_id=latest_resp.order_id,
                        orig_client_order_id=cid,
                    )
                except IndodaxAPIError:
                    continue

            if (latest_resp.status or "").upper() in {"NEW", "PARTIALLY_FILLED"}:
                try:
                    latest_resp = await self.trading_client.cancel_order(
                        symbol=signal.symbol,
                        order_id=latest_resp.order_id,
                        orig_client_order_id=cid,
                    )
                except IndodaxNotFoundError:
                    try:
                        latest_resp = await self.trading_client.get_order(
                            symbol=signal.symbol,
                            order_id=latest_resp.order_id,
                            orig_client_order_id=cid,
                        )
                    except IndodaxAPIError:
                        pass
                except IndodaxAPIError:
                    pass

            trades: list[MyTrade] = []
            try:
                trades = await self.trading_client.get_my_trades(
                    symbol=signal.symbol,
                    order_id=latest_resp.full_order_id or str(latest_resp.order_id),
                    client_order_id=cid,
                )
            except IndodaxAPIError:
                trades = []

            f_qty, net_coin, q_idr, s_fee, t_fee, c_fee, f_role = _summarize_fills(
                order_resp=latest_resp,
                trades=trades,
                pair=pair,
                side="BUY",
                default_role=default_role,
                fee_cfg=self.config.fee_config,
            )
            final_status = (latest_resp.status or "CANCELED").upper()
            await self._persist_order_record(
                client_order_id=cid,
                symbol=signal.symbol,
                side="BUY",
                order_type="LIMIT",
                time_in_force=tif,
                price=float(limit_price),
                orig_qty=float(remaining_qty),
                status=final_status,
                is_exit=False,
                attempt=attempt,
                created_at_ms=created_ms,
                resp=latest_resp,
                executed_qty=float(f_qty),
                quote_qty=float(q_idr),
                role=f_role,
                fee_idr=s_fee,
                tax_idr=t_fee,
                cfx_fee_idr=c_fee,
            )

            if f_qty > 0:
                cum_filled_qty += f_qty
                cum_net_coin_qty += net_coin
                cum_quote_idr += q_idr
                cum_fee_idr += s_fee
                cum_tax_idr += t_fee
                cum_cfx_idr += c_fee
                roles_seen.append(f_role)
                last_order_id = latest_resp.full_order_id or str(latest_resp.order_id)
                last_cid = cid

            if cum_filled_qty >= target_qty:
                break

        if cum_net_coin_qty <= 0 or cum_filled_qty <= 0:
            return EntryExecutionResult(
                filled=False,
                symbol=signal.symbol,
                attempts=attempts_done,
                reason=stop_reason or "entry_unfilled",
            )

        avg_entry_dec = cum_quote_idr / cum_filled_qty
        if (
            cum_net_coin_qty < pair.trade_min_traded_currency
            or (cum_net_coin_qty * avg_entry_dec) < pair.trade_min_base_currency
        ):
            return await self._handle_entry_dust(
                signal=signal,
                pair=pair,
                plan=plan,
                cum_filled_qty=cum_filled_qty,
                cum_net_coin_qty=cum_net_coin_qty,
                avg_entry_dec=avg_entry_dec,
                attempts_done=attempts_done,
                last_order_id=last_order_id,
                last_cid=last_cid,
                cum_fee_idr=cum_fee_idr,
                cum_tax_idr=cum_tax_idr,
                cum_cfx_idr=cum_cfx_idr,
                final_role="maker" if all(r == "maker" for r in roles_seen) else "taker",
            )

        final_role: LiquidityRole = "maker" if all(r == "maker" for r in roles_seen) else "taker"
        pos = await self.position_manager.open_position(
            symbol=signal.symbol,
            pair=pair,
            qty=cum_net_coin_qty,
            actual_entry_price=avg_entry_dec,
            planned_sl_price=plan.sl_price,
            planned_tp_price=plan.tp_price,
            atr_at_entry=plan.atr,
            entry_order_id=last_order_id,
            entry_client_order_id=last_cid,
            entry_fee_idr=cum_fee_idr,
            entry_tax_idr=cum_tax_idr,
            entry_cfx_fee_idr=cum_cfx_idr,
            entry_role=final_role,
            opened_at_ms=int(time.time() * 1000),
        )
        return EntryExecutionResult(
            filled=True,
            symbol=signal.symbol,
            position=pos,
            filled_qty=cum_filled_qty,
            net_coin_qty=cum_net_coin_qty,
            avg_entry_price=float(avg_entry_dec),
            attempts=attempts_done,
            reason="partial_fill_opened" if cum_filled_qty < target_qty else None,
        )

    async def _handle_entry_dust(
        self,
        signal: PumpCandidate,
        pair: PairInfo,
        plan: Any,
        cum_filled_qty: Decimal,
        cum_net_coin_qty: Decimal,
        avg_entry_dec: Decimal,
        attempts_done: int,
        last_order_id: str,
        last_cid: str,
        cum_fee_idr: float,
        cum_tax_idr: float,
        cum_cfx_idr: float,
        final_role: LiquidityRole,
    ) -> EntryExecutionResult:
        if self.event_logger is not None:
            await self.event_logger.emit(
                "CRITICAL",
                "entry_partial_dust_below_min",
                {
                    "symbol": signal.symbol,
                    "filled_qty": float(cum_filled_qty),
                    "net_coin_qty": float(cum_net_coin_qty),
                    "avg_entry_price": float(avg_entry_dec),
                },
            )

        sold_qty = Decimal("0")
        try:
            dust_qty = round_qty_step(cum_net_coin_qty, pair.quantity_increment, round_up=False)
        except ValueError:
            dust_qty = Decimal("0")
        if dust_qty > 0:
            dust_cid = generate_client_order_id("dust")
            created_ms = int(time.time() * 1000)
            try:
                dust_resp = await self.trading_client.create_order(
                    symbol=signal.symbol,
                    side="SELL",
                    order_type="MARKET",
                    quantity=dust_qty,
                    client_order_id=dust_cid,
                )
                sold_qty = Decimal(str(dust_resp.executed_qty or 0.0))
                await self._persist_order_record(
                    client_order_id=dust_cid,
                    symbol=signal.symbol,
                    side="SELL",
                    order_type="MARKET",
                    time_in_force="FOK",
                    price=float(dust_resp.price or avg_entry_dec),
                    orig_qty=float(dust_qty),
                    status=(dust_resp.status or "UNKNOWN").upper(),
                    is_exit=True,
                    attempt=0,
                    created_at_ms=created_ms,
                    resp=dust_resp,
                    executed_qty=float(sold_qty),
                )
            except IndodaxAPIError as exc:
                await self._persist_order_record(
                    client_order_id=dust_cid,
                    symbol=signal.symbol,
                    side="SELL",
                    order_type="MARKET",
                    time_in_force="FOK",
                    price=float(avg_entry_dec),
                    orig_qty=float(dust_qty),
                    status="FAILED",
                    is_exit=True,
                    attempt=0,
                    created_at_ms=created_ms,
                )
                if self.event_logger is not None:
                    await self.event_logger.emit(
                        "CRITICAL",
                        "entry_dust_sell_failed",
                        {
                            "symbol": signal.symbol,
                            "error": self.redactor.redact(str(exc)),
                        },
                    )

        leftover = max(Decimal("0"), cum_net_coin_qty - sold_qty)
        if leftover <= 0:
            return EntryExecutionResult(
                filled=False,
                symbol=signal.symbol,
                filled_qty=cum_filled_qty,
                net_coin_qty=cum_net_coin_qty,
                avg_entry_price=float(avg_entry_dec),
                attempts=attempts_done,
                reason="partial_fill_dust_sold",
            )

        self.halt_entries(f"entry_partial_dust_unliquidated:{signal.symbol}")
        pos = await self.position_manager.open_position(
            symbol=signal.symbol,
            pair=pair,
            qty=leftover,
            actual_entry_price=avg_entry_dec,
            planned_sl_price=plan.sl_price,
            planned_tp_price=plan.tp_price,
            atr_at_entry=plan.atr,
            entry_order_id=last_order_id,
            entry_client_order_id=last_cid,
            entry_fee_idr=cum_fee_idr,
            entry_tax_idr=cum_tax_idr,
            entry_cfx_fee_idr=cum_cfx_idr,
            entry_role=final_role,
            opened_at_ms=int(time.time() * 1000),
        )
        return EntryExecutionResult(
            filled=True,
            symbol=signal.symbol,
            position=pos,
            filled_qty=cum_filled_qty,
            net_coin_qty=leftover,
            avg_entry_price=float(avg_entry_dec),
            attempts=attempts_done,
            reason="partial_fill_below_min_opened_halt",
        )

    async def execute_exit(
        self,
        action: ExitAction,
        pair: PairInfo,
    ) -> ExitExecutionResult:
        if action.position_id in self._active_exit_positions:
            return ExitExecutionResult(
                filled=False,
                position_id=action.position_id,
                symbol=action.symbol,
                reason="exit_already_in_progress",
            )
        self._active_exit_positions.add(action.position_id)
        try:
            return await self._run_exit_retry_loop(action, pair)
        finally:
            self._active_exit_positions.discard(action.position_id)

    async def _run_exit_retry_loop(
        self,
        action: ExitAction,
        pair: PairInfo,
    ) -> ExitExecutionResult:
        exec_cfg = self.config.execution
        target_qty = round_qty_step(action.qty, pair.quantity_increment, round_up=False)
        base_asset = pair.traded_currency.upper()

        try:
            acct = await self.trading_client.get_account(omit_zero_balances=True)
            bal = acct.balances.get(base_asset)
            if bal is not None:
                avail = round_qty_step(
                    Decimal(str(bal.free)), pair.quantity_increment, round_up=False
                )
                if avail > 0 and avail < target_qty:
                    target_qty = avail
        except IndodaxAPIError:
            pass

        if target_qty < pair.trade_min_traded_currency:
            return ExitExecutionResult(
                filled=False,
                position_id=action.position_id,
                symbol=action.symbol,
                reason="exit_qty_below_min_traded",
            )

        min_acceptable_px = round_to_tick(
            max(float(pair.price_precision), action.reference_price * (1.0 - exec_cfg.max_exit_slippage_pct)),
            pair.price_precision,
            round_up=True,
        )

        cum_exit_qty = Decimal("0")
        cum_quote_idr = Decimal("0")
        cum_fee_idr = 0.0
        cum_tax_idr = 0.0
        cum_cfx_idr = 0.0
        roles_seen: list[LiquidityRole] = []
        last_exit_order_id = ""
        attempts_done = 0
        last_reason: str | None = None
        is_sl_like = action.action_type in {
            "STOP_LOSS",
            "BREAK_EVEN_SL",
            "TIME_STOP",
            "SHUTDOWN_CLOSE",
            "MANUAL_CLOSE",
        }

        for attempt in range(1, exec_cfg.exit_retry_attempts + 1):
            remaining_qty = round_qty_step(
                target_qty - cum_exit_qty, pair.quantity_increment, round_up=False
            )
            if remaining_qty < pair.trade_min_traded_currency:
                break

            attempts_done = attempt
            try:
                book = await self.public_client.get_v2_depth(action.symbol, limit=20)
            except IndodaxAPIError as exc:
                last_reason = f"depth_error:{self.redactor.redact(str(exc))}"
                if attempt < exec_cfg.exit_retry_attempts:
                    await asyncio.sleep(exec_cfg.exit_retry_delay_sec)
                continue

            order_type = "LIMIT"
            tif: str | None = "GTC"
            limit_px: Decimal | None = None
            default_role: LiquidityRole = "taker"

            if is_sl_like and exec_cfg.sl_exit_strategy == "market":
                vwap = _estimate_bid_vwap(book, remaining_qty)
                if vwap is not None and vwap >= float(min_acceptable_px):
                    order_type = "MARKET"
                    tif = "FOK"
                else:
                    order_type = "LIMIT"
                    tif = "GTC"
                    limit_px = min_acceptable_px
                    last_reason = "exit_slippage_guard_limit_fallback"
                    if self.event_logger is not None:
                        await self.event_logger.emit(
                            "WARNING",
                            "exit_slippage_guard_triggered",
                            {
                                "position_id": action.position_id,
                                "symbol": action.symbol,
                                "strategy": "market_to_limit_fallback",
                                "vwap_bid": vwap,
                                "min_acceptable_price": float(min_acceptable_px),
                            },
                        )
            elif is_sl_like:
                if book.bids:
                    best_bid_dec = round_to_tick(
                        book.bids[0].price, pair.price_precision, round_up=False
                    )
                    raw_px = best_bid_dec - (
                        Decimal(exec_cfg.sl_limit_slippage_ticks) * pair.price_precision
                    )
                    limit_px = max(min_acceptable_px, raw_px)
                    if raw_px < min_acceptable_px and self.event_logger is not None:
                        await self.event_logger.emit(
                            "WARNING",
                            "exit_slippage_guard_triggered",
                            {
                                "position_id": action.position_id,
                                "symbol": action.symbol,
                                "strategy": "aggressive_limit",
                                "raw_limit_price": float(raw_px),
                                "clamped_price": float(limit_px),
                            },
                        )
                else:
                    limit_px = min_acceptable_px
            else:
                if book.bids:
                    best_bid_dec = round_to_tick(
                        book.bids[0].price, pair.price_precision, round_up=False
                    )
                    limit_px = max(min_acceptable_px, best_bid_dec)
                else:
                    limit_px = min_acceptable_px

            cid = generate_client_order_id(f"sell{attempt}")
            created_ms = int(time.time() * 1000)
            await self._persist_order_record(
                client_order_id=cid,
                symbol=action.symbol,
                side="SELL",
                order_type=order_type,
                time_in_force=tif,
                price=float(limit_px) if limit_px is not None else action.reference_price,
                orig_qty=float(remaining_qty),
                status="PENDING",
                is_exit=True,
                attempt=attempt,
                created_at_ms=created_ms,
                position_id=action.position_id,
            )

            try:
                resp = await self.trading_client.create_order(
                    symbol=action.symbol,
                    side="SELL",
                    order_type=order_type,
                    quantity=remaining_qty,
                    price=limit_px,
                    client_order_id=cid,
                    time_in_force=tif,
                )
            except IndodaxAPIError as exc:
                last_reason = f"exit_order_error:{self.redactor.redact(str(exc))}"
                await self._persist_order_record(
                    client_order_id=cid,
                    symbol=action.symbol,
                    side="SELL",
                    order_type=order_type,
                    time_in_force=tif,
                    price=float(limit_px) if limit_px is not None else action.reference_price,
                    orig_qty=float(remaining_qty),
                    status="FAILED",
                    is_exit=True,
                    attempt=attempt,
                    created_at_ms=created_ms,
                    position_id=action.position_id,
                )
                if attempt < exec_cfg.exit_retry_attempts:
                    await asyncio.sleep(exec_cfg.exit_retry_delay_sec)
                continue

            latest_resp = resp
            if (latest_resp.status or "NEW").upper() in {"NEW", "PARTIALLY_FILLED"}:
                deadline = time.monotonic() + min(2.0, exec_cfg.exit_retry_delay_sec)
                while (latest_resp.status or "NEW").upper() in {"NEW", "PARTIALLY_FILLED"}:
                    if time.monotonic() >= deadline:
                        break
                    await asyncio.sleep(
                        min(self.exit_poll_interval_sec, max(0.01, deadline - time.monotonic()))
                    )
                    try:
                        latest_resp = await self.trading_client.get_order(
                            symbol=action.symbol,
                            order_id=latest_resp.order_id,
                            orig_client_order_id=cid,
                        )
                    except IndodaxAPIError:
                        continue

            if (latest_resp.status or "").upper() in {"NEW", "PARTIALLY_FILLED"}:
                try:
                    latest_resp = await self.trading_client.cancel_order(
                        symbol=action.symbol,
                        order_id=latest_resp.order_id,
                        orig_client_order_id=cid,
                    )
                except IndodaxNotFoundError:
                    try:
                        latest_resp = await self.trading_client.get_order(
                            symbol=action.symbol,
                            order_id=latest_resp.order_id,
                            orig_client_order_id=cid,
                        )
                    except IndodaxAPIError:
                        pass
                except IndodaxAPIError:
                    pass

            trades: list[MyTrade] = []
            try:
                trades = await self.trading_client.get_my_trades(
                    symbol=action.symbol,
                    order_id=latest_resp.full_order_id or str(latest_resp.order_id),
                    client_order_id=cid,
                )
            except IndodaxAPIError:
                trades = []

            f_qty, _, q_idr, s_fee, t_fee, c_fee, f_role = _summarize_fills(
                order_resp=latest_resp,
                trades=trades,
                pair=pair,
                side="SELL",
                default_role=default_role,
                fee_cfg=self.config.fee_config,
            )
            await self._persist_order_record(
                client_order_id=cid,
                symbol=action.symbol,
                side="SELL",
                order_type=order_type,
                time_in_force=tif,
                price=float(limit_px) if limit_px is not None else float(latest_resp.price or action.reference_price),
                orig_qty=float(remaining_qty),
                status=(latest_resp.status or "CANCELED").upper(),
                is_exit=True,
                attempt=attempt,
                created_at_ms=created_ms,
                position_id=action.position_id,
                resp=latest_resp,
                executed_qty=float(f_qty),
                quote_qty=float(q_idr),
                role=f_role,
                fee_idr=s_fee,
                tax_idr=t_fee,
                cfx_fee_idr=c_fee,
            )

            if f_qty > 0:
                cum_exit_qty += f_qty
                cum_quote_idr += q_idr
                cum_fee_idr += s_fee
                cum_tax_idr += t_fee
                cum_cfx_idr += c_fee
                roles_seen.append(f_role)
                last_exit_order_id = latest_resp.full_order_id or str(latest_resp.order_id)

            if cum_exit_qty >= target_qty:
                break
            if attempt < exec_cfg.exit_retry_attempts:
                await asyncio.sleep(exec_cfg.exit_retry_delay_sec)

        if cum_exit_qty <= 0:
            return ExitExecutionResult(
                filled=False,
                position_id=action.position_id,
                symbol=action.symbol,
                remaining_unfilled=target_qty,
                attempts=attempts_done,
                reason=last_reason or "exit_unfilled",
            )

        avg_exit_px = float(cum_quote_idr / cum_exit_qty)
        final_role: LiquidityRole = "maker" if all(r == "maker" for r in roles_seen) else "taker"
        trade = await self.position_manager.apply_exit_fill(
            position_id=action.position_id,
            pair=pair,
            exit_order_id=last_exit_order_id,
            exit_qty=cum_exit_qty,
            avg_exit_price=avg_exit_px,
            exit_fee_idr=cum_fee_idr,
            exit_tax_idr=cum_tax_idr,
            exit_cfx_fee_idr=cum_cfx_idr,
            exit_role=final_role,
            close_reason=action.reason,
            closed_at_ms=int(time.time() * 1000),
        )
        rem_unfilled = max(Decimal("0"), target_qty - cum_exit_qty)
        if rem_unfilled > 0:
            self.halt_entries(
                f"partial_exit_unfilled:{action.symbol}:{action.reason}:left={rem_unfilled}"
            )
            if self.event_logger is not None:
                await self.event_logger.emit(
                    "CRITICAL",
                    "partial_exit_unfilled",
                    {
                        "position_id": action.position_id,
                        "symbol": action.symbol,
                        "close_reason": action.reason,
                        "filled_qty": float(cum_exit_qty),
                        "remaining_unfilled": float(rem_unfilled),
                    },
                )
        return ExitExecutionResult(
            filled=True,
            position_id=action.position_id,
            symbol=action.symbol,
            trade=trade,
            filled_qty=cum_exit_qty,
            avg_exit_price=avg_exit_px,
            remaining_unfilled=rem_unfilled,
            attempts=attempts_done,
            reason=last_reason if rem_unfilled > 0 else None,
        )


class StartupReconciler:
    def __init__(
        self,
        config: BotConfig,
        mode: TradingMode,
        trading_client: TradingClientProtocol,
        db: DatabaseManager,
        position_manager: PositionManager,
        redactor: SecretRedactor | None = None,
        event_logger: EventLogger | None = None,
    ) -> None:
        self.config = config
        self.mode = mode
        self.trading_client = trading_client
        self.db = db
        self.position_manager = position_manager
        self.redactor = redactor or SecretRedactor()
        self.event_logger = event_logger

    async def reconcile(
        self, pairs_by_symbol: dict[str, PairInfo]
    ) -> ReconciliationReport:
        open_positions = await self.position_manager.load_open_positions()
        db_open_orders = await self.db.get_open_orders()
        ex_open_orders = await self.trading_client.get_open_orders()
        account = await self.trading_client.get_account(omit_zero_balances=True)

        mismatches: list[ReconciliationMismatch] = []
        resolved_db_orders = 0

        ex_by_cid: dict[str, OrderResponse] = {
            o.client_order_id: o for o in ex_open_orders if o.client_order_id
        }
        db_by_cid: dict[str, OrderRecord] = {o.client_order_id: o for o in db_open_orders}
        open_pos_by_symbol: dict[str, PositionRecord] = {p.symbol: p for p in open_positions}

        for cid, ex_ord in ex_by_cid.items():
            if cid not in db_by_cid:
                mismatches.append(
                    ReconciliationMismatch(
                        category="unknown_exchange_open_order",
                        symbol=ex_ord.symbol,
                        detail=f"exchange open order {ex_ord.order_id} ({cid}) missing from DB",
                        client_order_id=cid,
                        exchange_order_id=str(ex_ord.order_id),
                    )
                )
        for ex_ord in ex_open_orders:
            if not ex_ord.client_order_id:
                mismatches.append(
                    ReconciliationMismatch(
                        category="unknown_exchange_open_order",
                        symbol=ex_ord.symbol,
                        detail=f"exchange open order {ex_ord.order_id} has empty clientOrderId",
                        exchange_order_id=str(ex_ord.order_id),
                    )
                )

        for cid, db_ord in db_by_cid.items():
            if cid not in ex_by_cid:
                try:
                    remote = await self.trading_client.get_order(
                        symbol=db_ord.symbol,
                        order_id=db_ord.exchange_order_id,
                        orig_client_order_id=cid,
                    )
                    new_status = (remote.status or "CANCELED").upper()
                    updated_rec = db_ord.model_copy(
                        update={
                            "exchange_order_id": str(remote.order_id),
                            "full_order_id": remote.full_order_id or db_ord.full_order_id,
                            "executed_qty": remote.executed_qty,
                            "status": new_status,
                            "updated_at": int(time.time() * 1000),
                            "raw_json": json.dumps(
                                self.redactor.redact_obj(remote.raw),
                                separators=(",", ":"),
                                default=str,
                            ),
                        }
                    )
                    await self.db.upsert_order(updated_rec)
                    resolved_db_orders += 1
                    if (
                        db_ord.side == "BUY"
                        and remote.executed_qty > 0.0
                        and db_ord.symbol not in open_pos_by_symbol
                    ):
                        mismatches.append(
                            ReconciliationMismatch(
                                category="orphan_filled_entry_without_position",
                                symbol=db_ord.symbol,
                                detail=(
                                    f"entry order {cid} executed qty={remote.executed_qty} "
                                    "but no OPEN position exists in DB"
                                ),
                                client_order_id=cid,
                                exchange_order_id=str(remote.order_id),
                            )
                        )
                except IndodaxNotFoundError:
                    updated_rec = db_ord.model_copy(
                        update={
                            "status": "UNKNOWN_NOT_FOUND",
                            "updated_at": int(time.time() * 1000),
                        }
                    )
                    await self.db.upsert_order(updated_rec)
                    resolved_db_orders += 1
                    if db_ord.status != "PENDING":
                        mismatches.append(
                            ReconciliationMismatch(
                                category="db_order_missing_on_exchange",
                                symbol=db_ord.symbol,
                                detail=f"DB open order {cid} not found on exchange",
                                client_order_id=cid,
                                exchange_order_id=db_ord.exchange_order_id,
                            )
                        )

        tracked_assets: set[str] = {"IDR"}
        for pos in open_positions:
            pair = pairs_by_symbol.get(pos.symbol)
            base_asset = pair.traded_currency.upper() if pair else pos.symbol[:-3]
            tracked_assets.add(base_asset)
            bal = account.balances.get(base_asset)
            held_total = (bal.free + bal.locked) if bal is not None else 0.0
            if held_total + 1e-9 < pos.remaining_qty * 0.99:
                mismatches.append(
                    ReconciliationMismatch(
                        category="missing_position_balance",
                        symbol=pos.symbol,
                        detail=(
                            f"DB position {pos.position_id} expects {pos.remaining_qty} {base_asset}, "
                            f"exchange holds {held_total}"
                        ),
                        position_id=pos.position_id,
                    )
                )

        untracked_balances: dict[str, float] = {}
        for asset, bal in account.balances.items():
            total_amt = bal.free + bal.locked
            if asset not in tracked_assets and total_amt > 0.0:
                untracked_balances[asset] = total_amt
                if asset == "IDR":
                    continue
                pair = pairs_by_symbol.get(f"{asset}IDR")
                dust_qty = float(pair.trade_min_traded_currency) if pair is not None else 0.0
                if total_amt > dust_qty:
                    mismatches.append(
                        ReconciliationMismatch(
                            category="untracked_non_idr_balance",
                            symbol=f"{asset}IDR" if pair is not None else asset,
                            detail=(
                                f"untracked {asset} balance {total_amt} above dust "
                                f"threshold {dust_qty}"
                            ),
                        )
                    )

        report = ReconciliationReport(
            matched=(len(mismatches) == 0),
            mismatches=mismatches,
            resolved_db_orders=resolved_db_orders,
            open_positions_verified=len(open_positions),
            untracked_balances=untracked_balances,
        )
        if self.event_logger is not None:
            level = "INFO" if report.matched else "CRITICAL"
            await self.event_logger.emit(
                level,
                "startup_reconciliation",
                {
                    "matched": report.matched,
                    "mismatch_count": len(mismatches),
                    "resolved_db_orders": resolved_db_orders,
                    "open_positions_verified": len(open_positions),
                    "untracked_assets": sorted(untracked_balances.keys()),
                },
            )
        return report


class CleanShutdownManager:
    def __init__(
        self,
        execution_engine: ExecutionEngine,
        position_manager: PositionManager,
        trading_client: TradingClientProtocol,
        event_logger: EventLogger | None = None,
    ) -> None:
        self.execution_engine = execution_engine
        self.position_manager = position_manager
        self.trading_client = trading_client
        self.event_logger = event_logger
        self.shutdown_event = asyncio.Event()
        self.signal_received: str | None = None

    def install_signal_handlers(self, loop: asyncio.AbstractEventLoop | None = None) -> None:
        target_loop = loop or asyncio.get_running_loop()
        for sig in (signal.SIGINT, signal.SIGTERM):
            try:
                target_loop.add_signal_handler(sig, self.request_shutdown, sig.name)
            except (NotImplementedError, RuntimeError):
                signal.signal(sig, lambda s, _f: self.request_shutdown(signal.Signals(s).name))

    def request_shutdown(self, reason: str = "USER_REQUEST") -> None:
        if not self.shutdown_event.is_set():
            self.signal_received = reason
            self.execution_engine.halt_entries(f"shutdown:{reason}")
            self.shutdown_event.set()

    async def execute_shutdown(
        self,
        pairs_by_symbol: dict[str, PairInfo],
        prompt_open_positions: Callable[
            [list[PositionRecord]], Literal["close", "keep"] | Awaitable[Literal["close", "keep"]]
        ],
    ) -> ShutdownReport:
        self.execution_engine.halt_entries(f"shutdown:{self.signal_received or 'REQUESTED'}")
        report = ShutdownReport()

        try:
            open_orders = await self.trading_client.get_open_orders()
        except IndodaxAPIError as exc:
            open_orders = []
            report.errors.append(f"list_open_orders:{exc}")

        for ord_resp in open_orders:
            try:
                await self.trading_client.cancel_order(
                    symbol=ord_resp.symbol,
                    order_id=ord_resp.order_id,
                    orig_client_order_id=ord_resp.client_order_id or None,
                )
                report.canceled_open_orders += 1
            except IndodaxAPIError as exc:
                report.errors.append(f"cancel:{ord_resp.symbol}:{exc}")

        open_positions = self.position_manager.open_positions_list()
        if not open_positions:
            if self.event_logger is not None:
                await self.event_logger.emit(
                    "INFO",
                    "clean_shutdown",
                    {
                        "signal": self.signal_received,
                        "canceled_open_orders": report.canceled_open_orders,
                        "choice": "none",
                    },
                )
            return report

        decision = prompt_open_positions(open_positions)
        if inspect.isawaitable(decision):
            resolved_choice: Literal["close", "keep"] = await decision
        else:
            resolved_choice = decision

        report.choice = resolved_choice
        if resolved_choice == "close":
            for pos in list(open_positions):
                pair = pairs_by_symbol.get(pos.symbol)
                if pair is None:
                    report.errors.append(f"missing_pair_info:{pos.symbol}")
                    continue
                action = ExitAction(
                    position_id=pos.position_id,
                    symbol=pos.symbol,
                    action_type="SHUTDOWN_CLOSE",
                    qty=Decimal(str(pos.remaining_qty)),
                    reference_price=pos.highest_price_since_entry or pos.entry_price,
                    is_full_close=True,
                    reason="SHUTDOWN_CLOSE",
                )
                res = await self.execution_engine.execute_exit(action, pair)
                if res.filled:
                    report.closed_positions += 1
                else:
                    report.errors.append(f"close_failed:{pos.symbol}:{res.reason}")
        else:
            report.kept_open_positions = len(open_positions)
            if self.event_logger is not None:
                await self.event_logger.emit(
                    "CRITICAL",
                    "shutdown_kept_open_positions",
                    {
                        "count": len(open_positions),
                        "symbols": [p.symbol for p in open_positions],
                        "warning": "positions left open without software SL/TP supervision",
                    },
                )

        if self.event_logger is not None:
            await self.event_logger.emit(
                "INFO",
                "clean_shutdown",
                {
                    "signal": self.signal_received,
                    "canceled_open_orders": report.canceled_open_orders,
                    "choice": report.choice,
                    "closed_positions": report.closed_positions,
                    "kept_open_positions": report.kept_open_positions,
                    "errors": report.errors,
                },
            )
        return report
