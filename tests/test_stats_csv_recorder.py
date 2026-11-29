from __future__ import annotations

import asyncio
import csv
import json
import time
from pathlib import Path

from config import RecorderConfig, SecretRedactor
from exchange import Ticker24hr
from storage import (
    DatabaseManager,
    EquitySnapshotRecord,
    MarketDataRecorder,
    OrderRecord,
    TradeRecord,
    compute_performance_stats,
    export_csv_tables,
)


def test_performance_stats_and_csv_export(tmp_path: Path) -> None:
    red = SecretRedactor(["SECRET_KEY_VALUE_1234"])

    async def _run() -> None:
        db = DatabaseManager(tmp_path / "paper.db", mode="paper", redactor=red)
        await db.initialize()
        try:
            empty_export = await export_csv_tables(db, tmp_path / "empty_out", target="all", redactor=red)
            assert set(empty_export.keys()) == {"trades", "orders", "events", "equity"}
            for p in empty_export.values():
                assert p.exists()

            t0 = int(time.time() * 1000)
            await db.insert_trade(
                TradeRecord(
                    trade_id="t1", mode="paper", position_id="p1", symbol="DOGEIDR",
                    entry_order_id="e1", exit_order_id="x1",
                    entry_price=1000.0, exit_price=1060.0, qty=100.0,
                    gross_pnl_idr=6000.0, total_fee_idr=300.0, total_tax_idr=222.6, total_cfx_fee_idr=22.9,
                    net_pnl_idr=5454.5, r_multiple=1.8, entry_role="maker", exit_role="taker",
                    close_reason="TAKE_PROFIT", opened_at=t0 - 60000, closed_at=t0,
                )
            )
            await db.insert_trade(
                TradeRecord(
                    trade_id="t2", mode="paper", position_id="p2", symbol="SHIBIDR",
                    entry_order_id="e2", exit_order_id="x2",
                    entry_price=500.0, exit_price=480.0, qty=100.0,
                    gross_pnl_idr=-2000.0, total_fee_idr=146.0, total_tax_idr=100.8, total_cfx_fee_idr=10.9,
                    net_pnl_idr=-2257.7, r_multiple=-1.1, entry_role="maker", exit_role="taker",
                    close_reason="STOP_LOSS", opened_at=t0 - 30000, closed_at=t0 + 1000,
                )
            )
            await db.insert_equity_snapshot(
                EquitySnapshotRecord(
                    mode="paper", timestamp_ms=t0 - 1000, total_equity_idr=10_005_454.5,
                    free_idr=10_005_454.5, locked_idr=0.0, open_positions_value_idr=0.0,
                    unrealized_pnl_idr=0.0, realized_pnl_idr=5454.5, open_positions_count=0,
                )
            )
            await db.insert_equity_snapshot(
                EquitySnapshotRecord(
                    mode="paper", timestamp_ms=t0 + 1000, total_equity_idr=10_003_196.8,
                    free_idr=10_003_196.8, locked_idr=0.0, open_positions_value_idr=0.0,
                    unrealized_pnl_idr=0.0, realized_pnl_idr=3196.8, open_positions_count=0,
                )
            )
            await db.insert_event(t0, "INFO", "secret_check", {"token": "SECRET_KEY_VALUE_1234"})
            await db.upsert_order(
                OrderRecord(
                    client_order_id="cid-1", mode="paper", position_id="p1", symbol="DOGEIDR",
                    exchange_order_id="1", full_order_id="dogeidr-limit-1", side="BUY",
                    order_type="LIMIT", time_in_force="MOC", price=1000.0, orig_qty=100.0,
                    executed_qty=100.0, quote_qty=100000.0, status="FILLED", role="maker",
                    fee_idr=100.0, tax_idr=0.0, cfx_fee_idr=11.1, is_exit=False, attempt=1,
                    created_at=t0, updated_at=t0, raw_json='{"secret":"SECRET_KEY_VALUE_1234"}',
                )
            )

            trades = await db.get_trades()
            snaps = await db.get_equity_snapshots()
            stats = compute_performance_stats("paper", trades, equity_snapshots=snaps)
            assert stats.total_trades == 2
            assert stats.wins == 1 and stats.losses == 1
            assert stats.winrate_pct == 50.0
            assert abs(stats.net_pnl_idr - 3196.8) < 1e-6
            assert stats.profit_factor is not None and stats.profit_factor > 2.0
            assert abs(stats.max_drawdown_idr - 2257.7) < 1e-3
            assert len(stats.per_coin) == 2
            assert stats.per_coin[0].symbol == "DOGEIDR"

            out = await export_csv_tables(db, tmp_path / "exports", target="all", redactor=red)
            with out["trades"].open(encoding="utf-8") as f:
                trd_rows = list(csv.DictReader(f))
            assert len(trd_rows) == 2

            ev_text = out["events"].read_text(encoding="utf-8")
            ord_text = out["orders"].read_text(encoding="utf-8")
            assert "SECRET_KEY_VALUE_1234" not in ev_text
            assert "SECRET_KEY_VALUE_1234" not in ord_text
        finally:
            await db.close()

    asyncio.run(_run())


def test_market_data_recorder_off_and_rotation(tmp_path: Path) -> None:
    ticker = Ticker24hr(
        symbol="DOGEIDR", price_change=10.0, price_change_percent=1.0,
        last_price=1000.0, last_qty=10.0,
        bid_price=999.0, bid_qty=1000.0, ask_price=1001.0, ask_qty=1000.0,
        high_price=1010.0, low_price=980.0, volume=100000.0, quote_volume=100_000_000.0,
        open_time=1700000000000, close_time=1700086400000,
    )

    rec_off = MarketDataRecorder("paper", tmp_path / "md_off", RecorderConfig(enabled=False))
    assert rec_off.maybe_record_tickers([ticker]) == 0
    assert not (tmp_path / "md_off").exists()

    rec_on = MarketDataRecorder(
        "paper",
        tmp_path / "md_on",
        RecorderConfig(enabled=True, interval_sec=1.0, max_file_mb=1),
    )
    rec_on._max_bytes = lambda: 250
    try:
        written = rec_on.maybe_record_tickers([ticker, ticker, ticker, ticker], timestamp_ms=1700000000000)
        assert written == 4
    finally:
        rec_on.close()

    files = sorted((tmp_path / "md_on").glob("market_paper_*.jsonl"))
    assert len(files) >= 2
    first_obj = json.loads(files[0].read_text(encoding="utf-8").splitlines()[0])
    assert first_obj["symbol"] == "DOGEIDR" and first_obj["mode"] == "paper"
