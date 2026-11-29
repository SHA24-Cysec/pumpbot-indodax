from __future__ import annotations

import asyncio
import io
import time
from decimal import Decimal
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock

from rich.console import Console

from config import load_config, SecretRedactor
from core import (
    CleanShutdownManager,
    CooldownTracker,
    DashboardSnapshot,
    ExecutionEngine,
    PositionManager,
    PositionView,
    PumpCandidate,
    PumpScanner,
    RuntimeCommand,
    SizingResult,
    StartupReconciler,
    TradePlan,
    TradingRuntime,
)
from exchange import (
    AccountInfo,
    AssetBalance,
    BookTicker,
    Candle,
    MyTrade,
    OrderBook,
    OrderBookLevel,
    OrderResponse,
    PairInfo,
    PaperTradingSimulator,
    PublicTrade,
    Ticker24hr,
)
from main import prompt_shutdown_open_positions
from storage import DatabaseManager, OrderRecord
from ui import DashboardController, render_dashboard, select_layout_tier

_PAIR = PairInfo(
    id="dogeidr",
    symbol="DOGEIDR",
    display_symbol="DOGEIDR",
    ticker_id="doge_idr",
    traded_currency="doge",
    base_currency="idr",
    price_precision=Decimal("1"),
    quantity_increment=Decimal("0.00000001"),
    trade_min_base_currency=Decimal("10000"),
    trade_min_traded_currency=Decimal("1"),
    is_maintenance=0,
    is_market_suspended=0,
)


def test_paper_simulator_partial_fill_moc_and_be_lifecycle(tmp_path: Path) -> None:
    cfg = load_config(None).model_copy(
        update={
            "execution": load_config(None).execution.model_copy(
                update={
                    "entry_fill_timeout_sec": 1.0,
                    "max_entry_reprices": 1,
                    "exit_retry_delay_sec": 0.05,
                    "partial_tp": load_config(None).execution.partial_tp.model_copy(
                        update={"enabled": True, "trigger_r": 1.5, "close_pct": 50.0}
                    ),
                }
            )
        }
    )
    red = SecretRedactor()

    async def _run() -> None:
        db = DatabaseManager(tmp_path / "paper.db", mode="paper", redactor=red)
        await db.initialize()
        try:
            now_ms = int(time.time() * 1000)
            state = {
                "asks": [OrderBookLevel(price=1002.0, qty=5000.0)],
                "bids": [OrderBookLevel(price=1000.0, qty=5000.0)],
                "trades": [],
            }
            pub = MagicMock()
            pub.get_v2_depth = AsyncMock(
                side_effect=lambda sym, limit=50: OrderBook(
                    symbol=sym, bids=list(state["bids"]), asks=list(state["asks"]), fetched_at_ms=now_ms
                )
            )
            pub.get_v2_trades = AsyncMock(side_effect=lambda sym, limit=100: list(state["trades"]))

            sim = PaperTradingSimulator(cfg, pub, db, redactor=red)
            await sim.initialize()

            moc_cross = await sim.create_order(
                symbol="DOGEIDR", side="BUY", order_type="LIMIT",
                quantity=Decimal("100"), price=Decimal("1002"), time_in_force="MOC",
            )
            assert moc_cross.status == "EXPIRED" and moc_cross.executed_qty == 0.0

            cd = CooldownTracker()
            pm = PositionManager(cfg, "paper", db, cooldowns=cd)
            ex = ExecutionEngine(
                cfg, "paper", pub, sim, db, pm, redactor=red,
                entry_poll_interval_sec=0.05, exit_poll_interval_sec=0.05,
            )

            cand = PumpCandidate(
                symbol="DOGEIDR", display_symbol="DOGEIDR",
                last_price=1001.0, bid_price=1000.0, ask_price=1002.0,
                spread_pct=0.002, quote_volume_24h_idr=1e9,
                pump_score=80.0, volume_spike_ratio=4.0,
                price_change_n_min_pct=3.0, price_acceleration_pct=1.5,
                signal_ready=True,
                trade_plan=TradePlan(
                    symbol="DOGEIDR", entry_price=Decimal("1001"), sl_price=Decimal("971"),
                    tp_price=Decimal("1061"), be_price=Decimal("1007"), r_distance=Decimal("30"),
                    atr=20.0, mean_close=990.0, atr_above_mean=0.6,
                    entry_role="maker", sl_exit_role="taker", tp_exit_role="taker",
                    spread_pct=0.002, net_reward_per_coin=50.0, net_risk_per_coin=36.0,
                    net_rr=1.39, be_roundtrip_cost_per_coin=Decimal("6"),
                ),
                sizing=SizingResult(
                    approved=True, symbol="DOGEIDR", qty=Decimal("200"),
                    entry_price=Decimal("1001"), sl_price=Decimal("971"), r_distance=Decimal("30"),
                    notional_idr=Decimal("200200"), estimated_buy_fee_idr=Decimal("222"),
                    total_required_idr=Decimal("200422"), risk_idr=Decimal("6000"),
                    actual_risk_idr=Decimal("6000"), risk_pct=1.0,
                ),
            )

            async def _fill_partial() -> None:
                await asyncio.sleep(0.15)
                state["trades"].append(
                    PublicTrade(trade_id=1, price=1001.0, qty=120.0, quote_qty=120120.0, time_ms=int(time.time() * 1000) + 100)
                )

            bg = asyncio.create_task(_fill_partial())
            entry_res = await ex.execute_entry(cand, _PAIR)
            await bg
            assert entry_res.filled is True
            assert entry_res.position is not None
            assert entry_res.position.qty == 120.0

            pos = entry_res.position
            assert await pm.evaluate_position_tick(pos.position_id, _PAIR, 1020.0, 1020.0, None, now_ms) is None
            assert pos.be_activated is False

            assert await pm.evaluate_position_tick(pos.position_id, _PAIR, 1031.0, 1031.0, 1032.0, now_ms) is None
            assert pos.be_activated is True
            be_sl = pos.sl_price
            assert be_sl == float(pos.be_price)

            assert await pm.evaluate_position_tick(pos.position_id, _PAIR, 1044.0, 1044.0, 1044.0, now_ms) is None
            assert pos.sl_price == be_sl

            act_ptp = await pm.evaluate_position_tick(pos.position_id, _PAIR, 1047.0, 1047.0, 1047.0, now_ms)
            assert act_ptp is not None and act_ptp.action_type == "PARTIAL_TP"
            assert act_ptp.qty == Decimal("60")
            state["bids"] = [OrderBookLevel(price=1047.0, qty=5000.0)]
            ptp_res = await ex.execute_exit(act_ptp, _PAIR)
            assert ptp_res.filled is True and pos.remaining_qty == 60.0

            act_be = await pm.evaluate_position_tick(pos.position_id, _PAIR, be_sl, be_sl, None, now_ms)
            assert act_be is not None and act_be.action_type == "BREAK_EVEN_SL"
            state["bids"] = [OrderBookLevel(price=be_sl, qty=5000.0)]
            be_res = await ex.execute_exit(act_be, _PAIR)
            assert be_res.filled is True
            assert len(pm.open_positions_list()) == 0
        finally:
            await db.close()

    asyncio.run(_run())


def test_reconciliation_mismatches_and_clean_shutdown(tmp_path: Path) -> None:
    cfg = load_config(None)
    red = SecretRedactor()
    pairs = {"DOGEIDR": _PAIR}

    async def _run() -> None:
        db = DatabaseManager(tmp_path / "live.db", mode="live", redactor=red)
        await db.initialize()
        try:
            now_ms = int(time.time() * 1000)
            pm = PositionManager(cfg, "live", db)
            await pm.open_position(
                symbol="DOGEIDR", pair=_PAIR, qty=Decimal("50"),
                actual_entry_price=Decimal("1000"), planned_sl_price=Decimal("970"),
                planned_tp_price=Decimal("1060"), atr_at_entry=20.0,
                entry_order_id="e1", entry_client_order_id="c1",
                entry_fee_idr=50.0, entry_tax_idr=0.0, entry_cfx_fee_idr=5.0,
                entry_role="maker", opened_at_ms=now_ms,
            )

            cli_ok = MagicMock()
            cli_ok.get_open_orders = AsyncMock(return_value=[])
            cli_ok.get_account = AsyncMock(
                return_value=AccountInfo(
                    can_trade=True, can_withdraw=False, can_withdraw_fiat=False, account_type="SPOT",
                    balances={
                        "IDR": AssetBalance(asset="IDR", free=1_000_000.0, locked=0.0),
                        "DOGE": AssetBalance(asset="DOGE", free=50.0, locked=0.0),
                    },
                    uid=1,
                )
            )
            rep_ok = await StartupReconciler(cfg, "live", cli_ok, db, pm, redactor=red).reconcile(pairs)
            assert rep_ok.matched is True

            cli_untracked = MagicMock()
            cli_untracked.get_open_orders = AsyncMock(return_value=[])
            cli_untracked.get_account = AsyncMock(
                return_value=AccountInfo(
                    can_trade=True, can_withdraw=False, can_withdraw_fiat=False, account_type="SPOT",
                    balances={
                        "IDR": AssetBalance(asset="IDR", free=1_000_000.0, locked=0.0),
                        "DOGE": AssetBalance(asset="DOGE", free=50.0, locked=0.0),
                        "ETH": AssetBalance(asset="ETH", free=0.5, locked=0.0),
                    },
                    uid=1,
                )
            )
            rep_untracked = await StartupReconciler(
                cfg, "live", cli_untracked, db, pm, redactor=red
            ).reconcile(pairs)
            assert rep_untracked.matched is False
            assert any(m.category == "untracked_non_idr_balance" for m in rep_untracked.mismatches)

            cli_bad_bal = MagicMock()
            cli_bad_bal.get_open_orders = AsyncMock(
                return_value=[
                    OrderResponse(
                        symbol="DOGEIDR", order_id=901, client_order_id="stray-order",
                        side="BUY", order_type="LIMIT", price=990.0, orig_qty=20.0,
                        executed_qty=0.0, status="NEW", raw={},
                    )
                ]
            )
            cli_bad_bal.get_account = AsyncMock(
                return_value=AccountInfo(
                    can_trade=True, can_withdraw=False, can_withdraw_fiat=False, account_type="SPOT",
                    balances={"IDR": AssetBalance(asset="IDR", free=1_000_000.0, locked=0.0)},
                    uid=1,
                )
            )
            rep_bad = await StartupReconciler(cfg, "live", cli_bad_bal, db, pm, redactor=red).reconcile(pairs)
            assert rep_bad.matched is False
            cats = {m.category for m in rep_bad.mismatches}
            assert "unknown_exchange_open_order" in cats
            assert "missing_position_balance" in cats

            await db.upsert_order(
                OrderRecord(
                    client_order_id="orphan-buy",
                    mode="live",
                    position_id=None,
                    symbol="BTCIDR",
                    exchange_order_id="5001",
                    full_order_id="btcidr-limit-5001",
                    side="BUY",
                    order_type="LIMIT",
                    time_in_force="MOC",
                    price=1e9,
                    orig_qty=0.01,
                    executed_qty=0.0,
                    quote_qty=0.0,
                    status="NEW",
                    role="maker",
                    fee_idr=0.0,
                    tax_idr=0.0,
                    cfx_fee_idr=0.0,
                    is_exit=False,
                    attempt=1,
                    created_at=now_ms,
                    updated_at=now_ms,
                    raw_json="{}",
                )
            )
            cli_ok.get_order = AsyncMock(
                return_value=OrderResponse(
                    symbol="BTCIDR", order_id=5001, client_order_id="orphan-buy",
                    side="BUY", order_type="LIMIT", price=1e9, orig_qty=0.01,
                    executed_qty=0.01, status="FILLED", full_order_id="btcidr-limit-5001", raw={},
                )
            )
            rep_orphan = await StartupReconciler(cfg, "live", cli_ok, db, pm, redactor=red).reconcile(pairs)
            assert rep_orphan.matched is False
            assert any(m.category == "orphan_filled_entry_without_position" for m in rep_orphan.mismatches)

            pub = MagicMock()
            pub.get_v2_depth = AsyncMock(
                return_value=OrderBook(
                    symbol="DOGEIDR",
                    bids=[OrderBookLevel(price=1005.0, qty=5000.0)],
                    asks=[OrderBookLevel(price=1006.0, qty=5000.0)],
                    fetched_at_ms=now_ms,
                )
            )
            ex = ExecutionEngine(cfg, "live", pub, cli_ok, db, pm, redactor=red)
            sd_keep = await CleanShutdownManager(ex, pm, cli_ok).execute_shutdown(pairs, lambda _p: "keep")
            assert sd_keep.choice == "keep" and sd_keep.kept_open_positions == 1

            cli_ok.create_order = AsyncMock(
                return_value=OrderResponse(
                    symbol="DOGEIDR", order_id=999, client_order_id="sell-sd",
                    side="SELL", order_type="LIMIT", price=1005.0, orig_qty=50.0,
                    executed_qty=50.0, status="FILLED", full_order_id="dogeidr-limit-999", raw={},
                )
            )
            cli_ok.get_my_trades = AsyncMock(
                return_value=[
                    MyTrade(
                        trade_id="t99", order_id="dogeidr-limit-999", client_order_id="sell-sd",
                        symbol="DOGEIDR", price=1005.0, qty=50.0, quote_qty=50250.0,
                        commission=211.6, commission_asset="IDR", is_buyer=False, is_maker=False, time_ms=now_ms,
                    )
                ]
            )
            sd_close = await CleanShutdownManager(ex, pm, cli_ok).execute_shutdown(pairs, lambda _p: "close")
            assert sd_close.choice == "close" and sd_close.closed_positions == 1
            assert len(pm.open_positions_list()) == 0
        finally:
            await db.close()

    asyncio.run(_run())


def test_dashboard_controls_and_adaptive_sizes() -> None:
    cmds: list[RuntimeCommand] = []
    ctrl = DashboardController(cmds.append)
    snap = DashboardSnapshot(
        mode="live",
        timestamp_ms=1,
        bot_state="RUNNING",
        lookback_minutes=5,
        positions=[
            PositionView(
                position_id="p1", symbol="DOGEIDR", status="OPEN",
                qty=100, remaining_qty=100, entry_price=1000, mark_price=1010,
                sl_price=970, tp_price=1060, be_activated=True,
            )
        ],
        top_pumps=[
            PumpCandidate(
                symbol="NIGHTIDR", display_symbol="NIGHTIDR",
                last_price=1044.0, bid_price=1043.0, ask_price=1046.0,
                spread_pct=0.0029, quote_volume_24h_idr=504_723_503.0,
                pump_score=35.6, volume_spike_ratio=4.56,
                price_change_n_min_pct=-0.87, price_change_24h_pct=13.23,
                price_acceleration_pct=0.2,
                signal_ready=False, rejection_reason="non_positive_momentum",
            ),
            PumpCandidate(
                symbol="TAGIDR", display_symbol="TAGIDR",
                last_price=10.7, bid_price=10.6, ask_price=10.7,
                spread_pct=0.0033, quote_volume_24h_idr=1_181_641_104.0,
                pump_score=65.4, volume_spike_ratio=3.20,
                price_change_n_min_pct=2.50, price_change_24h_pct=27.93,
                price_acceleration_pct=1.1,
                signal_ready=True,
            ),
        ],
    )
    assert select_layout_tier(78, 22) == "compact"
    assert select_layout_tier(115, 32) == "medium"
    assert select_layout_tier(160, 44) == "wide"

    assert ctrl.handle_key("k", snap) is True
    assert ctrl.state.pending_action == "confirm_kill"
    assert ctrl.handle_key("n", snap) is True
    assert not cmds

    assert ctrl.handle_key("k", snap) is True
    assert ctrl.handle_key("h", snap) is True
    assert cmds[-1].command == "kill_halt_only"

    for w, h in [(78, 22), (115, 32), (160, 44)]:
        buf = io.StringIO()
        Console(width=w, height=h, file=buf, force_terminal=True).print(
            render_dashboard(snap, ctrl, w, h)
        )
        out = buf.getvalue()
        assert "DOGEIDR" in out
        assert "NIGHTIDR" in out
        assert "TAGIDR" in out
        assert "5m%" in out
        assert "24h%" in out
        assert "27.9" in out


def test_live_runtime_throttles_get_account(tmp_path: Path) -> None:
    cfg = load_config(None)
    red = SecretRedactor()

    async def _run() -> None:
        db = DatabaseManager(tmp_path / "live.db", mode="live", redactor=red)
        await db.initialize()
        try:
            pub = MagicMock()
            pub.get_idr_pairs = AsyncMock(return_value=[_PAIR])
            pub.get_price_increments = AsyncMock(return_value={"doge_idr": Decimal("1")})
            pub.get_v2_ticker_24hr = AsyncMock(return_value=[])
            pub.is_data_stale = MagicMock(return_value=False)
            pub.last_latency_ms = 20.0
            pub.consecutive_errors = 0

            cli = MagicMock()
            cli.get_account = AsyncMock(
                return_value=AccountInfo(
                    can_trade=True,
                    can_withdraw=False,
                    can_withdraw_fiat=False,
                    account_type="SPOT",
                    balances={"IDR": AssetBalance(asset="IDR", free=2_000_000.0, locked=0.0)},
                    uid=1,
                )
            )
            cli.get_open_orders = AsyncMock(return_value=[])

            pm = PositionManager(cfg, "live", db)
            scanner = PumpScanner(cfg, pub)
            ex = ExecutionEngine(cfg, "live", pub, cli, db, pm, redactor=red)
            sd = CleanShutdownManager(ex, pm, cli)
            rt = TradingRuntime(
                config=cfg,
                mode="live",
                public_client=pub,
                trading_client=cli,
                db=db,
                scanner=scanner,
                position_manager=pm,
                execution_engine=ex,
                shutdown_manager=sd,
                pairs_by_symbol={"DOGEIDR": _PAIR},
                redactor=red,
                account_refresh_interval_sec=30.0,
            )
            await rt.step_once()
            await rt.step_once()
            await rt.step_once()
            assert cli.get_account.await_count == 1

            rt.submit_command(RuntimeCommand(command="kill_halt_only"))
            await rt.step_once()
            assert cli.get_account.await_count == 2
        finally:
            await db.close()

    asyncio.run(_run())


def test_runtime_enters_all_24h_pumps_and_skips_unfilled(tmp_path: Path) -> None:
    cfg = load_config(None).model_copy(
        update={
            "scanner": load_config(None).scanner.model_copy(
                update={"entry_retry_cooldown_sec": 60.0}
            ),
            "execution": load_config(None).execution.model_copy(
                update={"entry_fill_timeout_sec": 1.0, "max_entry_reprices": 0}
            ),
        }
    )
    red = SecretRedactor()

    p_night = _PAIR.model_copy(update={"id": "nightidr", "symbol": "NIGHTIDR", "display_symbol": "NIGHTIDR", "ticker_id": "night_idr", "traded_currency": "night"})
    p_lista = _PAIR.model_copy(update={"id": "listaidr", "symbol": "LISTAIDR", "display_symbol": "LISTAIDR", "ticker_id": "lista_idr", "traded_currency": "lista"})
    candles = [
        Candle(
            time_sec=1700000000 + i * 900,
            open=1000.0,
            high=1030.0,
            low=990.0,
            close=1010.0,
            volume=200.0,
        )
        for i in range(25)
    ]

    async def _run() -> None:
        db = DatabaseManager(tmp_path / "paper.db", mode="paper", redactor=red)
        await db.initialize()
        try:
            now_ms = int(time.time() * 1000)
            pub = MagicMock()
            pub.get_idr_pairs = AsyncMock(return_value=[p_night, p_lista])
            pub.get_price_increments = AsyncMock(return_value={"night_idr": Decimal("1"), "lista_idr": Decimal("1")})
            pub.is_data_stale = MagicMock(return_value=False)
            pub.last_latency_ms = 10.0
            pub.consecutive_errors = 0
            pub.get_v2_ticker_24hr = AsyncMock(
                return_value=[
                    Ticker24hr(
                        symbol="NIGHTIDR", price_change=170.0, price_change_percent=17.0,
                        last_price=1010.0, last_qty=10.0,
                        bid_price=1009.0, bid_qty=1000.0, ask_price=1011.0, ask_qty=1000.0,
                        high_price=1030.0, low_price=850.0, volume=1e6, quote_volume=5e8,
                        open_time=1700000000000, close_time=1700086400000,
                    ),
                    Ticker24hr(
                        symbol="LISTAIDR", price_change=110.0, price_change_percent=11.0,
                        last_price=1010.0, last_qty=10.0,
                        bid_price=1009.0, bid_qty=1000.0, ask_price=1011.0, ask_qty=1000.0,
                        high_price=1030.0, low_price=900.0, volume=1e6, quote_volume=3e8,
                        open_time=1700000000000, close_time=1700086400000,
                    ),
                ]
            )
            pub.get_ohlcv = AsyncMock(return_value=candles)
            pub.get_v2_depth = AsyncMock(
                side_effect=lambda sym, limit=20: OrderBook(
                    symbol=sym,
                    bids=[OrderBookLevel(price=1009.0 - i, qty=50000.0) for i in range(10)],
                    asks=[OrderBookLevel(price=1011.0 + i, qty=50000.0) for i in range(10)],
                    fetched_at_ms=now_ms,
                )
            )
            pub.get_v2_book_ticker = AsyncMock(
                return_value=[
                    BookTicker(symbol="LISTAIDR", bid_price=1009.0, bid_qty=1000.0, ask_price=1011.0, ask_qty=1000.0)
                ]
            )
            pub.get_v2_trades = AsyncMock(return_value=[])

            sim = PaperTradingSimulator(cfg, pub, db, redactor=red)
            await sim.initialize()
            pm = PositionManager(cfg, "paper", db)
            scanner = PumpScanner(cfg, pub)
            ex = ExecutionEngine(
                cfg, "paper", pub, sim, db, pm, redactor=red,
                entry_poll_interval_sec=0.05, exit_poll_interval_sec=0.05,
            )

            async def _fake_execute_entry(sig: PumpCandidate, pair: PairInfo):
                from core.execution import EntryExecutionResult
                if sig.symbol == "NIGHTIDR":
                    return EntryExecutionResult(filled=False, symbol=sig.symbol, reason="entry_timeout")
                pos = await pm.open_position(
                    symbol=sig.symbol,
                    pair=pair,
                    qty=Decimal("100"),
                    actual_entry_price=Decimal("1010"),
                    planned_sl_price=Decimal("970"),
                    planned_tp_price=Decimal("1080"),
                    atr_at_entry=25.0,
                    entry_order_id="sim-1",
                    entry_client_order_id="cid-1",
                    entry_fee_idr=112.0,
                    entry_tax_idr=0.0,
                    entry_cfx_fee_idr=11.0,
                    entry_role="maker",
                    opened_at_ms=now_ms,
                )
                return EntryExecutionResult(
                    filled=True,
                    symbol=sig.symbol,
                    filled_qty=Decimal("100"),
                    net_coin_qty=Decimal("100"),
                    avg_entry_price=1010.0,
                    position=pos,
                )

            ex.execute_entry = AsyncMock(side_effect=_fake_execute_entry)
            sd = CleanShutdownManager(ex, pm, sim)
            rt = TradingRuntime(
                config=cfg,
                mode="paper",
                public_client=pub,
                trading_client=sim,
                db=db,
                scanner=scanner,
                position_manager=pm,
                execution_engine=ex,
                shutdown_manager=sd,
                pairs_by_symbol={"NIGHTIDR": p_night, "LISTAIDR": p_lista},
                redactor=red,
            )

            await rt.step_once(await_entry=True)
            assert "LISTAIDR" in pm.open_symbols()
            assert "NIGHTIDR" in rt._entry_retry_until_mono
        finally:
            await db.close()

    asyncio.run(_run())


def test_prompt_shutdown_eof_closes_not_keep() -> None:
    console = Console(file=io.StringIO())

    def _raise_eof(*_args: object, **_kwargs: object) -> str:
        raise EOFError

    console.input = _raise_eof  # type: ignore[method-assign]
    pos = MagicMock(
        symbol="DOGEIDR",
        remaining_qty=10.0,
        entry_price=1000.0,
        sl_price=970.0,
        tp_price=1060.0,
    )
    assert prompt_shutdown_open_positions(console, [pos]) == "close"


def test_partial_full_close_keeps_remaining_open(tmp_path: Path) -> None:
    cfg = load_config(None)
    red = SecretRedactor()

    async def _run() -> None:
        db = DatabaseManager(tmp_path / "paper.db", mode="paper", redactor=red)
        await db.initialize()
        try:
            pm = PositionManager(cfg, "paper", db)
            now_ms = int(time.time() * 1000)
            pos = await pm.open_position(
                symbol="DOGEIDR",
                pair=_PAIR,
                qty=Decimal("100"),
                actual_entry_price=Decimal("1000"),
                planned_sl_price=Decimal("970"),
                planned_tp_price=Decimal("1060"),
                atr_at_entry=20.0,
                entry_order_id="e1",
                entry_client_order_id="c1",
                entry_fee_idr=50.0,
                entry_tax_idr=0.0,
                entry_cfx_fee_idr=5.0,
                entry_role="maker",
                opened_at_ms=now_ms,
            )
            await pm.apply_exit_fill(
                position_id=pos.position_id,
                pair=_PAIR,
                exit_order_id="x1",
                exit_qty=Decimal("40"),
                avg_exit_price=970.0,
                exit_fee_idr=10.0,
                exit_tax_idr=5.0,
                exit_cfx_fee_idr=1.0,
                exit_role="taker",
                close_reason="STOP_LOSS",
                closed_at_ms=now_ms + 1000,
            )
            still = pm.get_position(pos.position_id)
            assert still is not None
            assert still.status == "OPEN"
            assert still.remaining_qty == 60.0
        finally:
            await db.close()

    asyncio.run(_run())
