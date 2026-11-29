from __future__ import annotations

import asyncio
import time
from dataclasses import dataclass, field
from decimal import Decimal
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from config.validator import BotConfig, SecretRedactor, TradingMode
from core.execution import (
    CleanShutdownManager,
    ExecutionEngine,
    TradingClientProtocol,
)
from core.position_manager import CircuitBreakerStatus, ExitAction, PositionManager
from core.scanner import PumpCandidate, PumpScanner, ScanCycleSummary
from exchange.indodax_client import (
    BookTicker,
    IndodaxAPIError,
    IndodaxPublicClient,
    PairInfo,
)
from exchange.paper_simulator import PaperTradingSimulator
from storage.db import DatabaseManager
from storage.event_logger import EventLogger
from storage.models import EquitySnapshotRecord, PositionRecord, TradeRecord
from storage.recorder import MarketDataRecorder

CommandType = Literal[
    "pause",
    "resume",
    "kill_halt_only",
    "kill_close_all",
    "manual_close",
    "scan_now",
    "quit",
]


@dataclass(frozen=True)
class RuntimeCommand:
    command: CommandType
    position_id: str | None = None


class PositionView(BaseModel):
    model_config = ConfigDict(extra="forbid")

    position_id: str
    symbol: str
    status: str
    qty: float
    remaining_qty: float
    entry_price: float
    mark_price: float
    sl_price: float
    tp_price: float
    be_price: float | None = None
    be_activated: bool = False
    partial_tp_done: bool = False
    unrealized_pnl_idr: float = 0.0
    unrealized_pnl_pct: float = 0.0
    r_multiple_live: float = 0.0
    held_minutes: float = 0.0


class SessionMetrics(BaseModel):
    model_config = ConfigDict(extra="forbid")

    total_trades: int = 0
    wins: int = 0
    losses: int = 0
    winrate_pct: float = 0.0
    total_net_pnl_idr: float = 0.0
    total_fees_idr: float = 0.0
    expectancy_idr: float = 0.0
    avg_r_multiple: float = 0.0
    max_drawdown_pct: float = 0.0


class DashboardSnapshot(BaseModel):
    model_config = ConfigDict(extra="forbid")

    mode: TradingMode
    timestamp_ms: int
    bot_state: str
    entries_halted: bool = False
    halt_reason: str | None = None
    paused: bool = False
    killed: bool = False
    connection_status: str = "CONNECTED"
    stale_data: bool = False
    latency_ms: float = 0.0
    consecutive_errors: int = 0
    last_error: str | None = None
    total_equity_idr: float = 0.0
    free_idr: float = 0.0
    locked_idr: float = 0.0
    open_positions_value_idr: float = 0.0
    unrealized_pnl_idr: float = 0.0
    session_realized_pnl_idr: float = 0.0
    high_risk_warning: bool = False
    risk_pct_per_trade: float = 1.0
    anti_fomo_mode: str = "reject"
    partial_tp_enabled: bool = False
    time_stop_enabled: bool = True
    circuit_breaker_enabled: bool = False
    circuit_breaker: CircuitBreakerStatus = Field(
        default_factory=lambda: CircuitBreakerStatus(allowed=True)
    )
    session_metrics: SessionMetrics = Field(default_factory=SessionMetrics)
    positions: list[PositionView] = Field(default_factory=list)
    top_pumps: list[PumpCandidate] = Field(default_factory=list)
    total_idr_pairs: int = 0
    eligible_pairs: int = 0
    lookback_minutes: int = 5
    pending_retest_symbols: list[str] = Field(default_factory=list)
    cooldown_symbols: list[str] = Field(default_factory=list)
    recent_events: list[dict[str, Any]] = Field(default_factory=list)
    last_scan_ms: int = 0


def compute_session_metrics(
    trades: list[TradeRecord],
    initial_equity_hint: float = 0.0,
) -> SessionMetrics:
    if not trades:
        return SessionMetrics()
    total = len(trades)
    wins = sum(1 for t in trades if t.net_pnl_idr > 0.0)
    losses = sum(1 for t in trades if t.net_pnl_idr <= 0.0)
    winrate = (wins / total) * 100.0
    net_sum = sum(t.net_pnl_idr for t in trades)
    fee_sum = sum(
        t.total_fee_idr + t.total_tax_idr + t.total_cfx_fee_idr for t in trades
    )
    expectancy = net_sum / total
    avg_r = sum(t.r_multiple for t in trades) / total

    base = initial_equity_hint if initial_equity_hint > 0.0 else max(1.0, abs(net_sum))
    running_eq = base
    peak_eq = base
    max_dd = 0.0
    for trd in sorted(trades, key=lambda x: x.closed_at):
        running_eq += trd.net_pnl_idr
        if running_eq > peak_eq:
            peak_eq = running_eq
        if peak_eq > 0.0:
            dd = ((peak_eq - running_eq) / peak_eq) * 100.0
            if dd > max_dd:
                max_dd = dd

    return SessionMetrics(
        total_trades=total,
        wins=wins,
        losses=losses,
        winrate_pct=winrate,
        total_net_pnl_idr=net_sum,
        total_fees_idr=fee_sum,
        expectancy_idr=expectancy,
        avg_r_multiple=avg_r,
        max_drawdown_pct=max_dd,
    )


class TradingRuntime:
    def __init__(
        self,
        config: BotConfig,
        mode: TradingMode,
        public_client: IndodaxPublicClient,
        trading_client: TradingClientProtocol,
        db: DatabaseManager,
        scanner: PumpScanner,
        position_manager: PositionManager,
        execution_engine: ExecutionEngine,
        shutdown_manager: CleanShutdownManager,
        pairs_by_symbol: dict[str, PairInfo],
        event_logger: EventLogger | None = None,
        redactor: SecretRedactor | None = None,
        recorder: MarketDataRecorder | None = None,
        account_refresh_interval_sec: float = 15.0,
    ) -> None:
        self.config = config
        self.mode = mode
        self.public_client = public_client
        self.trading_client = trading_client
        self.db = db
        self.scanner = scanner
        self.position_manager = position_manager
        self.execution_engine = execution_engine
        self.shutdown_manager = shutdown_manager
        self.pairs_by_symbol = pairs_by_symbol
        self.event_logger = event_logger
        self.redactor = redactor or SecretRedactor()
        self.recorder = recorder
        self._account_refresh_interval_sec = max(1.0, float(account_refresh_interval_sec))

        self._commands: asyncio.Queue[RuntimeCommand] = asyncio.Queue()
        self._paused: bool = False
        self._killed: bool = False
        self._scan_requested: bool = True
        self._account_dirty: bool = True
        self._last_account_refresh_mono: float = 0.0
        self._last_scan_mono: float = 0.0
        self._last_equity_snapshot_mono: float = 0.0
        self._last_scan_summary: ScanCycleSummary | None = None
        self._mark_prices: dict[str, BookTicker] = {}
        self._connection_status: str = "CONNECTED"
        self._last_error: str | None = None
        self._free_idr: float = 0.0
        self._locked_idr: float = 0.0
        self._initial_equity_ref: float = (
            config.paper_initial_equity_idr if mode == "paper" else 0.0
        )
        self._peak_session_equity: float = 0.0
        self._cb_status: CircuitBreakerStatus = CircuitBreakerStatus(allowed=True)
        self._session_metrics: SessionMetrics = SessionMetrics()
        self._entry_task: asyncio.Task[Any] | None = None
        self._entry_task_symbol: str | None = None
        self._entry_retry_until_mono: dict[str, float] = {}
        self._snapshot: DashboardSnapshot = self._build_snapshot(int(time.time() * 1000))

    def snapshot(self) -> DashboardSnapshot:
        return self._snapshot

    def submit_command(self, cmd: RuntimeCommand) -> None:
        self._commands.put_nowait(cmd)

    async def refresh_account_and_metrics(self, force: bool = False) -> None:
        now_mono = time.monotonic()
        need_refresh = (
            force
            or self.mode == "paper"
            or self._account_dirty
            or self._last_account_refresh_mono == 0.0
            or (now_mono - self._last_account_refresh_mono) >= self._account_refresh_interval_sec
        )
        if not need_refresh:
            return
        acct = await self.trading_client.get_account(omit_zero_balances=False)
        idr_bal = acct.balances.get("IDR")
        self._free_idr = idr_bal.free if idr_bal else 0.0
        self._locked_idr = idr_bal.locked if idr_bal else 0.0
        if self._initial_equity_ref <= 0.0:
            self._initial_equity_ref = max(1.0, self._free_idr + self._locked_idr)
        trades = await self.db.get_trades()
        self._session_metrics = compute_session_metrics(
            trades, initial_equity_hint=self._initial_equity_ref
        )
        self._last_account_refresh_mono = time.monotonic()
        self._account_dirty = False

    async def _handle_commands(self) -> None:
        while not self._commands.empty():
            cmd = self._commands.get_nowait()
            if cmd.command == "pause":
                self._paused = True
                self.execution_engine.halt_entries("user_paused")
                if self.event_logger is not None:
                    await self.event_logger.emit("INFO", "bot_paused", {})
            elif cmd.command == "resume":
                if not self._killed:
                    self._paused = False
                    self.execution_engine.resume_entries()
                    if self.event_logger is not None:
                        await self.event_logger.emit("INFO", "bot_resumed", {})
            elif cmd.command == "scan_now":
                self._scan_requested = True
            elif cmd.command == "kill_halt_only":
                self._killed = True
                self._paused = True
                self.execution_engine.halt_entries("kill_switch")
                await self._cancel_all_open_orders("kill_switch_halt_only")
                self._account_dirty = True
                if self.event_logger is not None:
                    await self.event_logger.emit(
                        "CRITICAL", "kill_switch_activated", {"mode": "halt_and_cancel"}
                    )
            elif cmd.command == "kill_close_all":
                self._killed = True
                self._paused = True
                self.execution_engine.halt_entries("kill_switch")
                await self._cancel_all_open_orders("kill_switch_close_all")
                for pos in list(self.position_manager.open_positions_list()):
                    pair = self.pairs_by_symbol.get(pos.symbol)
                    if pair is None:
                        continue
                    mark = self._mark_prices.get(pos.symbol)
                    ref_px = mark.bid_price if mark and mark.bid_price > 0 else pos.entry_price
                    action = ExitAction(
                        position_id=pos.position_id,
                        symbol=pos.symbol,
                        action_type="MANUAL_CLOSE",
                        qty=Decimal(str(pos.remaining_qty)),
                        reference_price=ref_px,
                        is_full_close=True,
                        reason="KILL_SWITCH_CLOSE",
                    )
                    await self.execution_engine.execute_exit(action, pair)
                self._account_dirty = True
                if self.event_logger is not None:
                    await self.event_logger.emit(
                        "CRITICAL", "kill_switch_activated", {"mode": "halt_cancel_close_all"}
                    )
            elif cmd.command == "manual_close" and cmd.position_id is not None:
                pos = self.position_manager.get_position(cmd.position_id)
                if pos is not None:
                    pair = self.pairs_by_symbol.get(pos.symbol)
                    if pair is not None:
                        mark = self._mark_prices.get(pos.symbol)
                        ref_px = mark.bid_price if mark and mark.bid_price > 0 else pos.entry_price
                        action = ExitAction(
                            position_id=pos.position_id,
                            symbol=pos.symbol,
                            action_type="MANUAL_CLOSE",
                            qty=Decimal(str(pos.remaining_qty)),
                            reference_price=ref_px,
                            is_full_close=True,
                            reason="MANUAL_CLOSE",
                        )
                        await self.execution_engine.execute_exit(action, pair)
                        self._account_dirty = True
            elif cmd.command == "quit":
                self.shutdown_manager.request_shutdown("DASHBOARD_QUIT")

    async def _cancel_all_open_orders(self, context: str) -> None:
        try:
            open_orders = await self.trading_client.get_open_orders()
        except IndodaxAPIError as exc:
            if self.event_logger is not None:
                await self.event_logger.emit(
                    "ERROR",
                    "cancel_open_orders_failed",
                    {"context": context, "error": self.redactor.redact(str(exc))},
                )
            return
        for ord_resp in open_orders:
            try:
                await self.trading_client.cancel_order(
                    symbol=ord_resp.symbol,
                    order_id=ord_resp.order_id,
                    orig_client_order_id=ord_resp.client_order_id or None,
                )
            except IndodaxAPIError as exc:
                if self.event_logger is not None:
                    await self.event_logger.emit(
                        "WARNING",
                        "cancel_order_failed",
                        {
                            "context": context,
                            "symbol": ord_resp.symbol,
                            "error": self.redactor.redact(str(exc)),
                        },
                    )

    async def _monitor_open_positions(self, now_ms: int) -> None:
        open_positions = self.position_manager.open_positions_list()
        if not open_positions:
            return

        if isinstance(self.trading_client, PaperTradingSimulator):
            await self.trading_client.step_open_orders()

        symbols = sorted({pos.symbol for pos in open_positions})
        tickers = await self.public_client.get_v2_book_ticker(symbols=symbols)
        for bt in tickers:
            self._mark_prices[bt.symbol] = bt

        exited_any = False
        for pos in list(open_positions):
            pair = self.pairs_by_symbol.get(pos.symbol)
            if pair is None:
                continue
            bt = self._mark_prices.get(pos.symbol)
            if bt is None or bt.bid_price <= 0.0:
                continue
            last_px = bt.bid_price
            if self._last_scan_summary is not None:
                for cand in self._last_scan_summary.candidates:
                    if cand.symbol == pos.symbol and cand.last_price > 0.0:
                        last_px = cand.last_price
                        break
            action = await self.position_manager.evaluate_position_tick(
                position_id=pos.position_id,
                pair=pair,
                bid_price=bt.bid_price,
                last_price=last_px,
                observed_high=max(bt.bid_price, last_px),
                now_ms=now_ms,
            )
            if action is not None:
                res = await self.execution_engine.execute_exit(action, pair)
                if res.filled:
                    exited_any = True

        if exited_any:
            await self.refresh_account_and_metrics(force=True)

    def _compute_positions_value_and_upnl(self, now_ms: int) -> tuple[list[PositionView], float, float]:
        views: list[PositionView] = []
        total_val = 0.0
        total_upnl = 0.0
        for pos in self.position_manager.open_positions_list():
            bt = self._mark_prices.get(pos.symbol)
            mark = bt.bid_price if bt and bt.bid_price > 0.0 else pos.entry_price
            pos_val = pos.remaining_qty * mark
            upnl = (mark - pos.entry_price) * pos.remaining_qty
            upnl_pct = ((mark - pos.entry_price) / pos.entry_price * 100.0) if pos.entry_price > 0.0 else 0.0
            r_live = ((mark - pos.entry_price) / pos.r_distance) if pos.r_distance > 0.0 else 0.0
            held_min = max(0.0, (now_ms - pos.opened_at) / 60_000.0)
            total_val += pos_val
            total_upnl += upnl
            views.append(
                PositionView(
                    position_id=pos.position_id,
                    symbol=pos.symbol,
                    status=pos.status,
                    qty=pos.qty,
                    remaining_qty=pos.remaining_qty,
                    entry_price=pos.entry_price,
                    mark_price=mark,
                    sl_price=pos.sl_price,
                    tp_price=pos.tp_price,
                    be_price=pos.be_price,
                    be_activated=pos.be_activated,
                    partial_tp_done=pos.partial_tp_done,
                    unrealized_pnl_idr=upnl,
                    unrealized_pnl_pct=upnl_pct,
                    r_multiple_live=r_live,
                    held_minutes=held_min,
                )
            )
        return views, total_val, total_upnl

    def _build_snapshot(self, now_ms: int) -> DashboardSnapshot:
        views, pos_val, upnl = self._compute_positions_value_and_upnl(now_ms)
        total_equity = self._free_idr + self._locked_idr + pos_val
        if total_equity > self._peak_session_equity:
            self._peak_session_equity = total_equity

        if self._killed:
            bot_state = "KILLED"
        elif self.execution_engine.entries_halted:
            bot_state = "PAUSED" if self._paused else "HALTED"
        elif self.public_client.is_data_stale():
            bot_state = "STALE_DATA"
        else:
            bot_state = "RUNNING"

        scan = self._last_scan_summary
        recent_evts = (
            list(self.event_logger.recent_events)[-self.config.ui.max_events_shown :]
            if self.event_logger is not None
            else []
        )

        return DashboardSnapshot(
            mode=self.mode,
            timestamp_ms=now_ms,
            bot_state=bot_state,
            entries_halted=self.execution_engine.entries_halted,
            halt_reason=self.execution_engine.halt_reason,
            paused=self._paused,
            killed=self._killed,
            connection_status=self._connection_status,
            stale_data=self.public_client.is_data_stale(),
            latency_ms=self.public_client.last_latency_ms,
            consecutive_errors=self.public_client.consecutive_errors,
            last_error=self._last_error,
            total_equity_idr=total_equity,
            free_idr=self._free_idr,
            locked_idr=self._locked_idr,
            open_positions_value_idr=pos_val,
            unrealized_pnl_idr=upnl,
            session_realized_pnl_idr=self.position_manager.session_realized_pnl_idr,
            high_risk_warning=(
                self.config.strategy.risk_pct_per_trade
                >= self.config.strategy.high_risk_warning_pct
            ),
            risk_pct_per_trade=self.config.strategy.risk_pct_per_trade,
            anti_fomo_mode=self.config.scanner.anti_fomo_mode,
            partial_tp_enabled=self.config.execution.partial_tp.enabled,
            time_stop_enabled=self.config.execution.time_stop.enabled,
            circuit_breaker_enabled=self.config.execution.circuit_breaker.enabled,
            circuit_breaker=self._cb_status,
            session_metrics=self._session_metrics,
            positions=views,
            top_pumps=(scan.candidates[: self.config.ui.max_pumps_shown] if scan else []),
            total_idr_pairs=(scan.total_idr_pairs if scan else len(self.pairs_by_symbol)),
            eligible_pairs=(scan.eligible_pairs if scan else 0),
            lookback_minutes=self.config.scanner.lookback_minutes,
            pending_retest_symbols=(scan.pending_retest_symbols if scan else []),
            cooldown_symbols=self.scanner.cooldowns.active_symbols(now_ms=now_ms),
            recent_events=recent_evts,
            last_scan_ms=(scan.timestamp_ms if scan else 0),
        )

    def _active_entry_retry_exclusions(self, now_mono: float) -> set[str]:
        expired = [sym for sym, until in self._entry_retry_until_mono.items() if now_mono >= until]
        for sym in expired:
            self._entry_retry_until_mono.pop(sym, None)
        return set(self._entry_retry_until_mono.keys())

    async def wait_active_entry(self) -> None:
        if self._entry_task is not None:
            sym = self._entry_task_symbol
            try:
                res = await self._entry_task
                if getattr(res, "filled", False):
                    self._scan_requested = True
                elif sym is not None and self.config.scanner.entry_retry_cooldown_sec > 0.0:
                    self._entry_retry_until_mono[sym] = (
                        time.monotonic() + self.config.scanner.entry_retry_cooldown_sec
                    )
                    self._scan_requested = True
            except Exception as exc:
                self._last_error = self.redactor.redact(str(exc))
                if sym is not None and self.config.scanner.entry_retry_cooldown_sec > 0.0:
                    self._entry_retry_until_mono[sym] = (
                        time.monotonic() + self.config.scanner.entry_retry_cooldown_sec
                    )
            finally:
                self._entry_task = None
                self._entry_task_symbol = None
                self._account_dirty = True

    async def step_once(self, await_entry: bool = False) -> DashboardSnapshot:
        now_ms = int(time.time() * 1000)
        now_mono = time.monotonic()

        await self._handle_commands()
        if self.shutdown_manager.shutdown_event.is_set():
            if self._entry_task is not None and not self._entry_task.done():
                await self.wait_active_entry()
            self._snapshot = self._build_snapshot(now_ms)
            return self._snapshot

        if self._entry_task is not None and self._entry_task.done():
            await self.wait_active_entry()

        try:
            await self.refresh_account_and_metrics()
            await self._monitor_open_positions(now_ms)

            _, pos_val, _ = self._compute_positions_value_and_upnl(now_ms)
            total_eq = self._free_idr + self._locked_idr + pos_val
            self._cb_status = await self.position_manager.check_circuit_breaker(
                current_equity_idr=total_eq,
                now_ms=now_ms,
            )

            scan_due = (
                self._scan_requested
                or (now_mono - self._last_scan_mono) >= self.config.scanner.scan_interval_sec
            )
            if scan_due and not self._killed:
                self._scan_requested = False
                self._last_scan_mono = now_mono
                excluded = self.position_manager.open_symbols() | self._active_entry_retry_exclusions(
                    now_mono
                )
                summary = await self.scanner.scan_once(
                    equity_idr=total_eq,
                    free_idr=self._free_idr,
                    excluded_symbols=excluded,
                )
                self.pairs_by_symbol = dict(self.scanner.pairs_by_symbol)
                self._last_scan_summary = summary
                if self.recorder is not None and self.recorder.enabled:
                    self.recorder.maybe_record_tickers(self.scanner.last_tickers, timestamp_ms=now_ms)

                for cand in summary.candidates:
                    if cand.bid_price > 0.0 and cand.ask_price > 0.0:
                        self._mark_prices[cand.symbol] = BookTicker(
                            symbol=cand.symbol,
                            bid_price=cand.bid_price,
                            bid_qty=0.0,
                            ask_price=cand.ask_price,
                            ask_qty=0.0,
                        )

                if (
                    not self._paused
                    and not self.execution_engine.entries_halted
                    and not self.public_client.is_data_stale()
                    and self._cb_status.allowed
                    and summary.approved_signals
                    and (self._entry_task is None or self._entry_task.done())
                ):
                    for signal in summary.approved_signals:
                        self._cb_status = await self.position_manager.check_circuit_breaker(
                            current_equity_idr=total_eq,
                            now_ms=now_ms,
                        )
                        if not self._cb_status.allowed or self.execution_engine.entries_halted:
                            break
                        pair = self.pairs_by_symbol.get(signal.symbol)
                        if pair is None:
                            continue
                        if await_entry:
                            res = await self.execution_engine.execute_entry(signal, pair)
                            if res.filled:
                                await self.refresh_account_and_metrics(force=True)
                                if len(summary.approved_signals) > 1:
                                    self._scan_requested = True
                                break
                            if self.config.scanner.entry_retry_cooldown_sec > 0.0:
                                self._entry_retry_until_mono[signal.symbol] = (
                                    time.monotonic() + self.config.scanner.entry_retry_cooldown_sec
                                )
                        else:
                            self._entry_task_symbol = signal.symbol
                            self._entry_task = asyncio.create_task(
                                self.execution_engine.execute_entry(signal, pair)
                            )
                            break

            if (
                self._last_equity_snapshot_mono == 0.0
                or (now_mono - self._last_equity_snapshot_mono)
                >= self.config.storage.equity_snapshot_interval_sec
            ):
                self._last_equity_snapshot_mono = now_mono
                _, pos_val_now, upnl_now = self._compute_positions_value_and_upnl(now_ms)
                eq_now = self._free_idr + self._locked_idr + pos_val_now
                await self.db.insert_equity_snapshot(
                    EquitySnapshotRecord(
                        mode=self.mode,
                        timestamp_ms=now_ms,
                        total_equity_idr=eq_now,
                        free_idr=self._free_idr,
                        locked_idr=self._locked_idr,
                        open_positions_value_idr=pos_val_now,
                        unrealized_pnl_idr=upnl_now,
                        realized_pnl_idr=self.position_manager.session_realized_pnl_idr,
                        open_positions_count=len(self.position_manager.open_positions_list()),
                    )
                )

            if self._connection_status != "CONNECTED" and self.event_logger is not None:
                await self.event_logger.emit("INFO", "exchange_reconnected", {})
            self._connection_status = "CONNECTED"
            self._last_error = None
        except IndodaxAPIError as exc:
            self._connection_status = "RECONNECTING"
            self._last_error = self.redactor.redact(str(exc))
            if self.event_logger is not None:
                await self.event_logger.emit(
                    "WARNING",
                    "runtime_cycle_api_error",
                    {"error": self._last_error},
                )
        except Exception as exc:
            self._connection_status = "DEGRADED"
            self._last_error = self.redactor.redact(str(exc))
            if self.event_logger is not None:
                await self.event_logger.emit(
                    "ERROR",
                    "runtime_cycle_error",
                    {"error": self._last_error},
                )

        self._snapshot = self._build_snapshot(int(time.time() * 1000))
        return self._snapshot

    async def run_loop(
        self,
        max_cycles: int | None = None,
        tick_interval_sec: float = 1.0,
    ) -> None:
        cycles = 0
        while not self.shutdown_manager.shutdown_event.is_set():
            await self.step_once()
            cycles += 1
            if max_cycles is not None and cycles >= max_cycles:
                break
            if self.shutdown_manager.shutdown_event.is_set():
                break
            sleep_sec = max(0.1, min(tick_interval_sec, self.config.scanner.scan_interval_sec))
            try:
                await asyncio.wait_for(
                    self.shutdown_manager.shutdown_event.wait(),
                    timeout=sleep_sec,
                )
            except asyncio.TimeoutError:
                pass
