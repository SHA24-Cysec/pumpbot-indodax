from __future__ import annotations

import csv
import json
from collections import defaultdict
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from config.validator import SecretRedactor, TradingMode
from storage.db import DatabaseManager
from storage.models import EquitySnapshotRecord, TradeRecord

ExportTarget = Literal["all", "trades", "orders", "events", "equity"]


class CoinPerformanceStats(BaseModel):
    model_config = ConfigDict(extra="forbid")

    symbol: str
    trades: int
    wins: int
    losses: int
    winrate_pct: float
    gross_pnl_idr: float
    total_costs_idr: float
    net_pnl_idr: float
    avg_r_multiple: float


class PerformanceStats(BaseModel):
    model_config = ConfigDict(extra="forbid")

    mode: TradingMode
    total_trades: int = 0
    wins: int = 0
    losses: int = 0
    winrate_pct: float = 0.0
    gross_pnl_idr: float = 0.0
    total_fee_idr: float = 0.0
    total_tax_idr: float = 0.0
    total_cfx_fee_idr: float = 0.0
    total_costs_idr: float = 0.0
    net_pnl_idr: float = 0.0
    expectancy_idr: float = 0.0
    avg_r_multiple: float = 0.0
    avg_win_idr: float = 0.0
    avg_loss_idr: float = 0.0
    profit_factor: float | None = None
    max_drawdown_idr: float = 0.0
    max_drawdown_pct: float = 0.0
    per_coin: list[CoinPerformanceStats] = Field(default_factory=list)


def compute_performance_stats(
    mode: TradingMode,
    trades: list[TradeRecord],
    equity_snapshots: list[EquitySnapshotRecord] | None = None,
    initial_equity_hint: float = 0.0,
) -> PerformanceStats:
    ordered_trades = sorted(trades, key=lambda t: t.closed_at)
    total = len(ordered_trades)
    if total == 0:
        max_dd_idr = 0.0
        max_dd_pct = 0.0
        if equity_snapshots:
            peak_eq = 0.0
            for snap in sorted(equity_snapshots, key=lambda s: s.timestamp_ms):
                if snap.total_equity_idr > peak_eq:
                    peak_eq = snap.total_equity_idr
                if peak_eq > 0.0:
                    dd_idr = peak_eq - snap.total_equity_idr
                    dd_pct = (dd_idr / peak_eq) * 100.0
                    if dd_idr > max_dd_idr:
                        max_dd_idr = dd_idr
                    if dd_pct > max_dd_pct:
                        max_dd_pct = dd_pct
        return PerformanceStats(
            mode=mode,
            max_drawdown_idr=max_dd_idr,
            max_drawdown_pct=max_dd_pct,
        )

    win_pnls = [t.net_pnl_idr for t in ordered_trades if t.net_pnl_idr > 0.0]
    loss_pnls = [t.net_pnl_idr for t in ordered_trades if t.net_pnl_idr <= 0.0]
    wins = len(win_pnls)
    losses = len(loss_pnls)
    winrate_pct = (wins / total) * 100.0

    gross_pnl = sum(t.gross_pnl_idr for t in ordered_trades)
    total_fee = sum(t.total_fee_idr for t in ordered_trades)
    total_tax = sum(t.total_tax_idr for t in ordered_trades)
    total_cfx = sum(t.total_cfx_fee_idr for t in ordered_trades)
    total_costs = total_fee + total_tax + total_cfx
    net_pnl = sum(t.net_pnl_idr for t in ordered_trades)
    expectancy = net_pnl / total
    avg_r = sum(t.r_multiple for t in ordered_trades) / total
    avg_win = (sum(win_pnls) / wins) if wins > 0 else 0.0
    avg_loss = (sum(loss_pnls) / losses) if losses > 0 else 0.0

    sum_wins = sum(win_pnls)
    sum_losses_abs = abs(sum(loss_pnls))
    if sum_losses_abs > 0.0:
        profit_factor: float | None = sum_wins / sum_losses_abs
    else:
        profit_factor = None

    max_dd_idr = 0.0
    max_dd_pct = 0.0
    if equity_snapshots:
        peak_eq = 0.0
        for snap in sorted(equity_snapshots, key=lambda s: s.timestamp_ms):
            if snap.total_equity_idr > peak_eq:
                peak_eq = snap.total_equity_idr
            if peak_eq > 0.0:
                dd_idr = peak_eq - snap.total_equity_idr
                dd_pct = (dd_idr / peak_eq) * 100.0
                if dd_idr > max_dd_idr:
                    max_dd_idr = dd_idr
                if dd_pct > max_dd_pct:
                    max_dd_pct = dd_pct
    else:
        base = initial_equity_hint if initial_equity_hint > 0.0 else max(1.0, abs(net_pnl))
        running = base
        peak = base
        for trd in ordered_trades:
            running += trd.net_pnl_idr
            if running > peak:
                peak = running
            dd_idr = peak - running
            dd_pct = (dd_idr / peak * 100.0) if peak > 0.0 else 0.0
            if dd_idr > max_dd_idr:
                max_dd_idr = dd_idr
            if dd_pct > max_dd_pct:
                max_dd_pct = dd_pct

    by_coin: dict[str, list[TradeRecord]] = defaultdict(list)
    for trd in ordered_trades:
        by_coin[trd.symbol].append(trd)

    per_coin: list[CoinPerformanceStats] = []
    for symbol, coin_trades in by_coin.items():
        c_total = len(coin_trades)
        c_wins = sum(1 for t in coin_trades if t.net_pnl_idr > 0.0)
        c_losses = c_total - c_wins
        c_gross = sum(t.gross_pnl_idr for t in coin_trades)
        c_costs = sum(
            t.total_fee_idr + t.total_tax_idr + t.total_cfx_fee_idr for t in coin_trades
        )
        c_net = sum(t.net_pnl_idr for t in coin_trades)
        c_avg_r = sum(t.r_multiple for t in coin_trades) / c_total
        per_coin.append(
            CoinPerformanceStats(
                symbol=symbol,
                trades=c_total,
                wins=c_wins,
                losses=c_losses,
                winrate_pct=(c_wins / c_total) * 100.0,
                gross_pnl_idr=c_gross,
                total_costs_idr=c_costs,
                net_pnl_idr=c_net,
                avg_r_multiple=c_avg_r,
            )
        )
    per_coin.sort(key=lambda c: c.net_pnl_idr, reverse=True)

    return PerformanceStats(
        mode=mode,
        total_trades=total,
        wins=wins,
        losses=losses,
        winrate_pct=winrate_pct,
        gross_pnl_idr=gross_pnl,
        total_fee_idr=total_fee,
        total_tax_idr=total_tax,
        total_cfx_fee_idr=total_cfx,
        total_costs_idr=total_costs,
        net_pnl_idr=net_pnl,
        expectancy_idr=expectancy,
        avg_r_multiple=avg_r,
        avg_win_idr=avg_win,
        avg_loss_idr=avg_loss,
        profit_factor=profit_factor,
        max_drawdown_idr=max_dd_idr,
        max_drawdown_pct=max_dd_pct,
        per_coin=per_coin,
    )


def _write_csv(path: Path, fieldnames: list[str], rows: list[dict[str, object]]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)
    return path


async def export_csv_tables(
    db: DatabaseManager,
    output_dir: Path,
    target: ExportTarget = "all",
    redactor: SecretRedactor | None = None,
) -> dict[str, Path]:
    safe_redactor = redactor or SecretRedactor()
    resolved_dir = output_dir.resolve()
    resolved_dir.mkdir(parents=True, exist_ok=True)
    mode = db.mode
    exported: dict[str, Path] = {}

    if target in {"all", "trades"}:
        trades = await db.get_trades()
        fields = [
            "trade_id",
            "mode",
            "position_id",
            "symbol",
            "entry_order_id",
            "exit_order_id",
            "entry_price",
            "exit_price",
            "qty",
            "gross_pnl_idr",
            "total_fee_idr",
            "total_tax_idr",
            "total_cfx_fee_idr",
            "net_pnl_idr",
            "r_multiple",
            "entry_role",
            "exit_role",
            "close_reason",
            "opened_at",
            "closed_at",
        ]
        rows = [t.model_dump() for t in trades]
        exported["trades"] = _write_csv(resolved_dir / f"{mode}_trades.csv", fields, rows)

    if target in {"all", "orders"}:
        orders = await db.get_all_orders()
        fields = [
            "client_order_id",
            "mode",
            "position_id",
            "symbol",
            "exchange_order_id",
            "full_order_id",
            "side",
            "order_type",
            "time_in_force",
            "price",
            "orig_qty",
            "executed_qty",
            "quote_qty",
            "status",
            "role",
            "fee_idr",
            "tax_idr",
            "cfx_fee_idr",
            "is_exit",
            "attempt",
            "created_at",
            "updated_at",
            "raw_json",
        ]
        rows = []
        for ord_rec in orders:
            dump = ord_rec.model_dump()
            dump["raw_json"] = safe_redactor.redact(str(dump["raw_json"]))
            rows.append(dump)
        exported["orders"] = _write_csv(resolved_dir / f"{mode}_orders.csv", fields, rows)

    if target in {"all", "events"}:
        events = await db.get_all_events()
        fields = ["id", "mode", "timestamp_ms", "level", "event", "data_json"]
        rows = []
        for ev in events:
            data_str = safe_redactor.redact(
                json.dumps(
                    safe_redactor.redact_obj(ev.data),
                    separators=(",", ":"),
                    ensure_ascii=False,
                    default=str,
                )
            )
            rows.append(
                {
                    "id": ev.id,
                    "mode": ev.mode,
                    "timestamp_ms": ev.timestamp_ms,
                    "level": ev.level,
                    "event": safe_redactor.redact(ev.event),
                    "data_json": data_str,
                }
            )
        exported["events"] = _write_csv(resolved_dir / f"{mode}_events.csv", fields, rows)

    if target in {"all", "equity"}:
        snaps = await db.get_equity_snapshots()
        fields = [
            "id",
            "mode",
            "timestamp_ms",
            "total_equity_idr",
            "free_idr",
            "locked_idr",
            "open_positions_value_idr",
            "unrealized_pnl_idr",
            "realized_pnl_idr",
            "open_positions_count",
        ]
        rows = [s.model_dump() for s in snaps]
        exported["equity"] = _write_csv(resolved_dir / f"{mode}_equity.csv", fields, rows)

    return exported
