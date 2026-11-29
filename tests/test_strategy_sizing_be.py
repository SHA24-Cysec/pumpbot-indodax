from __future__ import annotations

import asyncio
from decimal import Decimal
from unittest.mock import AsyncMock, MagicMock

import pytest

from config import load_config
from core import (
    PumpScanner,
    calculate_position_size,
    check_orderbook_depth,
    compute_break_even_price,
    compute_entry_price,
    compute_wilder_atr,
    evaluate_trade_plan,
)
from exchange import (
    BookTicker,
    Candle,
    OrderBook,
    OrderBookLevel,
    PairInfo,
    Ticker24hr,
    round_qty_step,
    round_to_tick,
)


def _sample_pair(
    symbol: str = "DOGEIDR",
    tick: Decimal = Decimal("1"),
    qty_step: Decimal = Decimal("0.00000001"),
    min_base: Decimal = Decimal("10000"),
    min_traded: Decimal = Decimal("1"),
) -> PairInfo:
    return PairInfo(
        id=symbol.lower(),
        symbol=symbol,
        display_symbol=symbol,
        ticker_id=f"{symbol[:-3].lower()}_idr",
        traded_currency=symbol[:-3].lower(),
        base_currency="idr",
        price_precision=tick,
        quantity_increment=qty_step,
        trade_min_base_currency=min_base,
        trade_min_traded_currency=min_traded,
        is_maintenance=0,
        is_market_suspended=0,
    )


def test_tick_and_quantity_rounding() -> None:
    assert round_to_tick(123456.0, Decimal("1000"), round_up=False) == Decimal("123000")
    assert round_to_tick(123001.0, Decimal("1000"), round_up=True) == Decimal("124000")
    assert round_to_tick(0.12345, Decimal("0.001"), round_up=False) == Decimal("0.123")
    assert round_to_tick(0.12301, Decimal("0.001"), round_up=True) == Decimal("0.124")
    assert round_qty_step(Decimal("12.34567899"), Decimal("0.01"), round_up=False) == Decimal("12.34")
    assert round_qty_step(Decimal("12.341"), Decimal("1"), round_up=False) == Decimal("12")


def test_post_only_entry_clamping() -> None:
    assert compute_entry_price(1000.0, 1005.0, Decimal("1"), offset_ticks=1, post_only=True) == Decimal("1001")
    assert compute_entry_price(1000.0, 1001.0, Decimal("1"), offset_ticks=3, post_only=True) == Decimal("1000")
    assert compute_entry_price(1000.0, 1002.0, Decimal("1"), offset_ticks=5, post_only=True) == Decimal("1001")
    assert compute_entry_price(1000.0, 1000.0, Decimal("1"), offset_ticks=0, post_only=True) is None


def test_break_even_with_fees_tax_cfx_and_buffer() -> None:
    cfg = load_config(None)
    for tick, entry in [
        (Decimal("1000"), Decimal("1000000")),
        (Decimal("1"), Decimal("1050")),
        (Decimal("0.001"), Decimal("9.500")),
    ]:
        be = compute_break_even_price(entry, "maker", cfg.fee_config, tick)
        buy_r = Decimal(str(cfg.fee_config.buy_fee_rate("maker")))
        sell_r = Decimal(str(cfg.fee_config.sell_fee_rate("taker")))
        assert be.be_price > entry
        assert be.be_price % tick == Decimal("0")
        assert be.be_price * (Decimal("1") - sell_r) >= entry * (Decimal("1") + buy_r)


def test_wilder_atr_and_net_rr_evaluation() -> None:
    cfg = load_config(None)
    pair = _sample_pair()
    candles = [
        Candle(
            time_sec=1700000000 + i * 60,
            open=1000.0 + i * 2.0,
            high=1010.0 + i * 2.0,
            low=995.0 + i * 2.0,
            close=1004.0 + i * 2.0,
            volume=100.0,
        )
        for i in range(25)
    ]
    atr_res = compute_wilder_atr(candles, 14)
    assert atr_res.atr > 0.0

    plan, reason = evaluate_trade_plan(
        symbol="DOGEIDR",
        pair=pair,
        book_ticker=BookTicker(symbol="DOGEIDR", bid_price=1050.0, bid_qty=1000.0, ask_price=1052.0, ask_qty=1000.0),
        candles=candles,
        strategy_cfg=cfg.strategy,
        exec_cfg=cfg.execution,
        fee_cfg=cfg.fee_config,
    )
    assert reason is None and plan is not None
    assert plan.sl_price < plan.entry_price < plan.be_price < plan.tp_price
    assert plan.net_rr >= cfg.strategy.min_net_rr

    bad_plan, bad_reason = evaluate_trade_plan(
        symbol="DOGEIDR",
        pair=pair,
        book_ticker=BookTicker(symbol="DOGEIDR", bid_price=1000.0, bid_qty=100.0, ask_price=1012.0, ask_qty=100.0),
        candles=candles,
        strategy_cfg=cfg.strategy,
        exec_cfg=cfg.execution,
        fee_cfg=cfg.fee_config,
    )
    assert bad_plan is None and bad_reason == "net_rr_below_minimum"


def test_unrestricted_sizing_balance_cap_and_depth() -> None:
    cfg = load_config(None)
    pair = _sample_pair()

    high_cfg = cfg.strategy.model_copy(update={"risk_pct_per_trade": 45.0})
    res = calculate_position_size(
        pair=pair,
        equity_idr=10_000_000.0,
        free_idr=1_500_000.0,
        entry_price=Decimal("1000"),
        sl_price=Decimal("970"),
        strategy_cfg=high_cfg,
        fee_cfg=cfg.fee_config,
        entry_role="maker",
    )
    assert res.approved is True
    assert res.high_risk_warning is True
    assert res.balance_capped is True
    assert res.total_required_idr <= Decimal("1500000")

    tiny_res = calculate_position_size(
        pair=pair,
        equity_idr=10_000_000.0,
        free_idr=12_000.0,
        entry_price=Decimal("1000"),
        sl_price=Decimal("970"),
        strategy_cfg=cfg.strategy,
        fee_cfg=cfg.fee_config,
        entry_role="maker",
    )
    assert tiny_res.approved is False
    assert tiny_res.rejection_reason == "insufficient_free_idr"

    ob = OrderBook(
        symbol="DOGEIDR",
        bids=[OrderBookLevel(price=1000.0 - i, qty=2000.0) for i in range(5)],
        asks=[OrderBookLevel(price=1002.0 + i, qty=2000.0) for i in range(5)],
        fetched_at_ms=1700000000000,
    )
    ok, _, _, err = check_orderbook_depth(ob, 1_000_000.0, 3.0, 5)
    assert ok is True and err is None
    ok_fail, _, _, err_fail = check_orderbook_depth(ob, 5_000_000.0, 3.0, 5)
    assert ok_fail is False and err_fail == "insufficient_ask_depth"


def test_scanner_anti_fomo_and_no_btc_filter() -> None:
    cfg = load_config(None)
    btc_pair = _sample_pair("BTCIDR", tick=Decimal("1000"), min_traded=Decimal("0.0001"))
    doge_pair = _sample_pair("DOGEIDR")

    pump_candles = [
        Candle(time_sec=1700000000 + i * 60, open=1000.0, high=1010.0, low=995.0, close=1000.0, volume=100.0)
        for i in range(20)
    ] + [
        Candle(time_sec=1700001200, open=1000.0, high=1015.0, low=1000.0, close=1015.0, volume=200.0),
        Candle(time_sec=1700001260, open=1015.0, high=1030.0, low=1015.0, close=1030.0, volume=400.0),
        Candle(time_sec=1700001320, open=1030.0, high=1080.0, low=1030.0, close=1080.0, volume=1200.0),
    ]
    btc_crash = [
        Candle(time_sec=1700000000 + i * 60, open=1e9, high=1.001e9, low=0.999e9, close=1e9, volume=1.0)
        for i in range(22)
    ] + [
        Candle(time_sec=1700001320, open=1e9, high=1e9, low=0.85e9, close=0.85e9, volume=50.0),
    ]

    pub = MagicMock()
    pub.get_idr_pairs = AsyncMock(return_value=[btc_pair, doge_pair])
    pub.get_price_increments = AsyncMock(return_value={"btc_idr": Decimal("1000"), "doge_idr": Decimal("1")})
    pub.is_data_stale = MagicMock(return_value=False)
    doge_px = [1080.0]
    pub.get_v2_ticker_24hr = AsyncMock(
        side_effect=lambda: [
            Ticker24hr(
                symbol="BTCIDR", price_change=-150_000_000.0, price_change_percent=-15.0,
                last_price=850_000_000.0, last_qty=0.1,
                bid_price=849_000_000.0, bid_qty=1.0, ask_price=850_000_000.0, ask_qty=1.0,
                high_price=1e9, low_price=850_000_000.0, volume=50.0, quote_volume=5e10,
                open_time=1700000000000, close_time=1700086400000,
            ),
            Ticker24hr(
                symbol="DOGEIDR", price_change=80.0, price_change_percent=8.0,
                last_price=doge_px[0], last_qty=100.0,
                bid_price=doge_px[0] - 1.0, bid_qty=10000.0, ask_price=doge_px[0] + 1.0, ask_qty=10000.0,
                high_price=1080.0, low_price=995.0, volume=1e6, quote_volume=2e9,
                open_time=1700000000000, close_time=1700086400000,
            ),
        ]
    )
    pub.get_ohlcv = AsyncMock(side_effect=lambda sym, tf, f, t: pump_candles if sym == "DOGEIDR" else btc_crash)
    pub.get_v2_depth = AsyncMock(
        side_effect=lambda sym, limit=20: OrderBook(
            symbol=sym,
            bids=[OrderBookLevel(price=doge_px[0] - 1.0 - i, qty=50000.0) for i in range(10)],
            asks=[OrderBookLevel(price=doge_px[0] + 1.0 + i, qty=50000.0) for i in range(10)],
            fetched_at_ms=1700000000000,
        )
    )

    async def _run() -> None:
        cfg_retest = cfg.model_copy(
            update={
                "scanner": cfg.scanner.model_copy(
                    update={"anti_fomo_mode": "retest", "max_atr_above_mean": 3.0, "retest_pullback_atr": 0.5}
                )
            }
        )
        scanner = PumpScanner(cfg_retest, pub)
        s1 = await scanner.scan_once(10_000_000.0, 10_000_000.0)
        assert not s1.approved_signals
        assert "DOGEIDR" in s1.pending_retest_symbols

        doge_px[0] = 1055.0
        scanner._candle_cache.clear()
        pump_candles.append(
            Candle(time_sec=1700001380, open=1080.0, high=1080.0, low=1052.0, close=1055.0, volume=300.0)
        )
        s2 = await scanner.scan_once(10_000_000.0, 10_000_000.0)
        assert len(s2.approved_signals) == 1
        assert s2.approved_signals[0].symbol == "DOGEIDR"
        assert s2.approved_signals[0].price_change_24h_pct == 8.0

        cfg_reject = cfg.model_copy(
            update={"scanner": cfg.scanner.model_copy(update={"anti_fomo_mode": "reject", "max_atr_above_mean": 2.0})}
        )
        scanner_rej = PumpScanner(cfg_reject, pub)
        doge_px[0] = 1080.0
        s_rej = await scanner_rej.scan_once(10_000_000.0, 10_000_000.0)
        assert not s_rej.approved_signals
        doge_c = [c for c in s_rej.candidates if c.symbol == "DOGEIDR"]
        assert doge_c and doge_c[0].rejection_reason == "anti_fomo_overextended"
        assert doge_c[0].price_change_24h_pct == 8.0

        cfg_24h = cfg.model_copy(
            update={
                "scanner": cfg.scanner.model_copy(
                    update={
                        "signal_basis": "24h",
                        "min_24h_change_pct": 3.0,
                        "anti_fomo_mode": "off",
                    }
                )
            }
        )
        doge_px[0] = 1080.0
        scanner_direct = PumpScanner(cfg_24h, pub)
        s_direct = await scanner_direct.scan_once(10_000_000.0, 10_000_000.0)
        assert len(s_direct.approved_signals) == 1
        assert s_direct.approved_signals[0].symbol == "DOGEIDR"
        assert s_direct.approved_signals[0].signal_ready is True

    asyncio.run(_run())


def test_scanner_24h_direct_entry_approves_all_pumps() -> None:
    cfg = load_config(None)
    p1 = _sample_pair("NIGHTIDR")
    p2 = _sample_pair("LISTAIDR")
    p3 = _sample_pair("FLATIDR")

    steady_up = [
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

    pub = MagicMock()
    pub.get_idr_pairs = AsyncMock(return_value=[p1, p2, p3])
    pub.get_price_increments = AsyncMock(
        return_value={"night_idr": Decimal("1"), "lista_idr": Decimal("1"), "flat_idr": Decimal("1")}
    )
    pub.is_data_stale = MagicMock(return_value=False)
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
                symbol="LISTAIDR", price_change=40.0, price_change_percent=4.0,
                last_price=1010.0, last_qty=10.0,
                bid_price=1009.0, bid_qty=1000.0, ask_price=1011.0, ask_qty=1000.0,
                high_price=1030.0, low_price=960.0, volume=1e6, quote_volume=3e8,
                open_time=1700000000000, close_time=1700086400000,
            ),
            Ticker24hr(
                symbol="FLATIDR", price_change=5.0, price_change_percent=0.5,
                last_price=1010.0, last_qty=10.0,
                bid_price=1009.0, bid_qty=1000.0, ask_price=1011.0, ask_qty=1000.0,
                high_price=1030.0, low_price=990.0, volume=1e6, quote_volume=3e8,
                open_time=1700000000000, close_time=1700086400000,
            ),
        ]
    )
    pub.get_ohlcv = AsyncMock(return_value=steady_up)
    pub.get_v2_depth = AsyncMock(
        side_effect=lambda sym, limit=20: OrderBook(
            symbol=sym,
            bids=[OrderBookLevel(price=1009.0 - i, qty=50000.0) for i in range(10)],
            asks=[OrderBookLevel(price=1011.0 + i, qty=50000.0) for i in range(10)],
            fetched_at_ms=1700000000000,
        )
    )

    async def _run() -> None:
        scanner = PumpScanner(cfg, pub, max_deep_candidates_per_scan=1)
        summary = await scanner.scan_once(10_000_000.0, 10_000_000.0)
        syms = [s.symbol for s in summary.approved_signals]
        assert syms == ["NIGHTIDR", "LISTAIDR"]
        flat = [c for c in summary.candidates if c.symbol == "FLATIDR"]
        if flat:
            assert flat[0].rejection_reason == "24h_change_below_minimum"

    asyncio.run(_run())
