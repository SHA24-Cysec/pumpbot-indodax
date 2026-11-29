from __future__ import annotations

import math
from decimal import Decimal

from pydantic import BaseModel, ConfigDict

from config.validator import (
    ExecutionConfig,
    FeeConfig,
    LiquidityRole,
    StrategyConfig,
)
from exchange.indodax_client import (
    BookTicker,
    Candle,
    PairInfo,
    round_to_tick,
)


class InsufficientCandleDataError(ValueError):
    pass


class ATRResult(BaseModel):
    model_config = ConfigDict(extra="forbid")

    atr: float
    mean_close: float
    latest_close: float
    candles_used: int


class BreakEvenCalc(BaseModel):
    model_config = ConfigDict(extra="forbid")

    entry_price: Decimal
    be_price: Decimal
    roundtrip_cost_per_coin: Decimal
    buy_fee_rate: float
    sell_fee_rate: float
    slippage_buffer_rate: float


class TradePlan(BaseModel):
    model_config = ConfigDict(extra="forbid")

    symbol: str
    entry_price: Decimal
    sl_price: Decimal
    tp_price: Decimal
    be_price: Decimal
    r_distance: Decimal
    atr: float
    mean_close: float
    atr_above_mean: float
    entry_role: LiquidityRole
    sl_exit_role: LiquidityRole
    tp_exit_role: LiquidityRole
    spread_pct: float
    net_reward_per_coin: float
    net_risk_per_coin: float
    net_rr: float
    be_roundtrip_cost_per_coin: Decimal


def normalize_candles(candles: list[Candle]) -> list[Candle]:
    by_ts: dict[int, Candle] = {}
    for candle in candles:
        if (
            candle.open > 0
            and candle.high >= candle.low > 0
            and candle.close > 0
            and math.isfinite(candle.volume)
            and candle.volume >= 0
        ):
            by_ts[candle.time_sec] = candle
    return [by_ts[ts] for ts in sorted(by_ts)]


def compute_wilder_atr(candles: list[Candle], period: int) -> ATRResult:
    if period < 2:
        raise ValueError("atr period must be >= 2")
    ordered = normalize_candles(candles)
    if len(ordered) < period + 1:
        raise InsufficientCandleDataError(
            f"need at least {period + 1} candles for ATR({period}), got {len(ordered)}"
        )

    true_ranges: list[float] = []
    for idx in range(1, len(ordered)):
        curr = ordered[idx]
        prev_close = ordered[idx - 1].close
        tr = max(
            curr.high - curr.low,
            abs(curr.high - prev_close),
            abs(curr.low - prev_close),
        )
        if not math.isfinite(tr) or tr < 0.0:
            raise ValueError(f"invalid true range at index {idx}")
        true_ranges.append(tr)

    atr = sum(true_ranges[:period]) / float(period)
    for tr in true_ranges[period:]:
        atr = ((atr * (period - 1)) + tr) / float(period)

    if not math.isfinite(atr) or atr <= 0.0:
        raise InsufficientCandleDataError("computed ATR is zero or non-finite")

    recent_closes = [c.close for c in ordered[-period:]]
    mean_close = sum(recent_closes) / float(len(recent_closes))

    return ATRResult(
        atr=atr,
        mean_close=mean_close,
        latest_close=ordered[-1].close,
        candles_used=len(ordered),
    )


def compute_entry_price(
    best_bid: float,
    best_ask: float,
    tick_size: Decimal,
    offset_ticks: int,
    post_only: bool,
) -> Decimal | None:
    if (
        not math.isfinite(best_bid)
        or not math.isfinite(best_ask)
        or best_bid <= 0.0
        or best_ask <= 0.0
        or best_ask <= best_bid
    ):
        return None

    bid_dec = round_to_tick(best_bid, tick_size, round_up=False)
    ask_dec = round_to_tick(best_ask, tick_size, round_up=True)
    if bid_dec <= 0 or ask_dec <= bid_dec:
        return None

    candidate = bid_dec + (Decimal(offset_ticks) * tick_size)
    if post_only:
        max_maker_bid = ask_dec - tick_size
        if max_maker_bid <= 0:
            return None
        if max_maker_bid < bid_dec:
            return bid_dec if bid_dec < ask_dec else None
        return min(candidate, max_maker_bid)
    return min(candidate, ask_dec)


def compute_break_even_price(
    entry_price: Decimal,
    entry_role: LiquidityRole,
    fee_config: FeeConfig,
    tick_size: Decimal,
    exit_role: LiquidityRole | None = None,
) -> BreakEvenCalc:
    if entry_price <= 0:
        raise ValueError("entry_price must be > 0")
    resolved_exit: LiquidityRole = (
        exit_role
        if exit_role is not None
        else ("taker" if fee_config.assume_sl_exit_taker else "maker")
    )
    buy_rate = fee_config.buy_fee_rate(entry_role)
    sell_rate = fee_config.sell_fee_rate(resolved_exit)
    buf_rate = fee_config.be_slippage_buffer_rate

    buy_dec = Decimal(str(buy_rate))
    sell_dec = Decimal(str(sell_rate))
    buf_dec = Decimal(str(buf_rate))
    if sell_dec >= Decimal("1"):
        raise ValueError("sell_fee_rate must be < 1.0")

    raw_be = (entry_price * (Decimal("1") + buy_dec)) / (Decimal("1") - sell_dec) + (
        entry_price * buf_dec
    )
    be_price = round_to_tick(raw_be, tick_size, round_up=True)
    if be_price <= entry_price:
        be_price = entry_price + tick_size
    roundtrip_cost_per_coin = be_price - entry_price
    return BreakEvenCalc(
        entry_price=entry_price,
        be_price=be_price,
        roundtrip_cost_per_coin=roundtrip_cost_per_coin,
        buy_fee_rate=buy_rate,
        sell_fee_rate=sell_rate,
        slippage_buffer_rate=buf_rate,
    )


def evaluate_trade_plan(
    symbol: str,
    pair: PairInfo,
    book_ticker: BookTicker,
    candles: list[Candle],
    strategy_cfg: StrategyConfig,
    exec_cfg: ExecutionConfig,
    fee_cfg: FeeConfig,
    reference_price: float | None = None,
) -> tuple[TradePlan | None, str | None]:
    try:
        atr_res = compute_wilder_atr(candles, strategy_cfg.atr_period)
    except InsufficientCandleDataError:
        return None, "insufficient_candles_or_zero_atr"
    except ValueError:
        return None, "invalid_candle_data"

    entry_price = compute_entry_price(
        best_bid=book_ticker.bid_price,
        best_ask=book_ticker.ask_price,
        tick_size=pair.price_precision,
        offset_ticks=exec_cfg.entry_bid_offset_ticks,
        post_only=exec_cfg.use_post_only,
    )
    if entry_price is None or entry_price <= 0:
        return None, "invalid_entry_quote"

    entry_f = float(entry_price)
    raw_sl = entry_f - (strategy_cfg.sl_atr_multiplier * atr_res.atr)
    if not math.isfinite(raw_sl) or raw_sl <= 0.0:
        return None, "sl_non_positive"

    sl_price = round_to_tick(raw_sl, pair.price_precision, round_up=False)
    if sl_price <= 0 or sl_price >= entry_price:
        return None, "sl_invalid_after_tick"

    raw_tp = entry_f + (strategy_cfg.tp_atr_multiplier * atr_res.atr)
    if not math.isfinite(raw_tp) or raw_tp <= entry_f:
        return None, "tp_invalid"

    tp_price = round_to_tick(raw_tp, pair.price_precision, round_up=True)
    if tp_price <= entry_price:
        return None, "tp_invalid_after_tick"

    r_distance = entry_price - sl_price
    if r_distance <= 0:
        return None, "zero_r_distance"

    entry_role: LiquidityRole = "maker" if exec_cfg.use_post_only else "taker"
    sl_exit_role: LiquidityRole = "taker" if fee_cfg.assume_sl_exit_taker else "maker"
    tp_exit_role: LiquidityRole = "taker"

    entry_cost_per_coin = entry_f * fee_cfg.buy_fee_rate(entry_role)
    tp_exit_cost_per_coin = float(tp_price) * fee_cfg.sell_fee_rate(tp_exit_role)
    sl_exit_cost_per_coin = float(sl_price) * fee_cfg.sell_fee_rate(sl_exit_role)
    spread_per_coin = max(0.0, book_ticker.ask_price - book_ticker.bid_price)
    spread_pct = spread_per_coin / book_ticker.ask_price if book_ticker.ask_price > 0 else 1.0

    net_reward_per_coin = (
        float(tp_price - entry_price)
        - entry_cost_per_coin
        - tp_exit_cost_per_coin
        - spread_per_coin
    )
    net_risk_per_coin = float(r_distance) + entry_cost_per_coin + sl_exit_cost_per_coin

    if net_reward_per_coin <= 0.0 or net_risk_per_coin <= 0.0:
        return None, "net_rr_non_positive"

    net_rr = net_reward_per_coin / net_risk_per_coin
    if net_rr < strategy_cfg.min_net_rr:
        return None, "net_rr_below_minimum"

    be_calc = compute_break_even_price(
        entry_price=entry_price,
        entry_role=entry_role,
        fee_config=fee_cfg,
        tick_size=pair.price_precision,
        exit_role=sl_exit_role,
    )

    ref_px = reference_price if reference_price is not None and reference_price > 0 else atr_res.latest_close
    atr_above_mean = (ref_px - atr_res.mean_close) / atr_res.atr

    plan = TradePlan(
        symbol=symbol,
        entry_price=entry_price,
        sl_price=sl_price,
        tp_price=tp_price,
        be_price=be_calc.be_price,
        r_distance=r_distance,
        atr=atr_res.atr,
        mean_close=atr_res.mean_close,
        atr_above_mean=atr_above_mean,
        entry_role=entry_role,
        sl_exit_role=sl_exit_role,
        tp_exit_role=tp_exit_role,
        spread_pct=spread_pct,
        net_reward_per_coin=net_reward_per_coin,
        net_risk_per_coin=net_risk_per_coin,
        net_rr=net_rr,
        be_roundtrip_cost_per_coin=be_calc.roundtrip_cost_per_coin,
    )
    return plan, None
