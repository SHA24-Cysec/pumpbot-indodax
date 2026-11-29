from __future__ import annotations

import math
from decimal import Decimal, ROUND_FLOOR

from pydantic import BaseModel, ConfigDict, Field

from config.validator import FeeConfig, LiquidityRole, StrategyConfig
from exchange.indodax_client import OrderBook, PairInfo, round_qty_step


class SizingResult(BaseModel):
    model_config = ConfigDict(extra="forbid")

    approved: bool
    symbol: str
    qty: Decimal
    entry_price: Decimal
    sl_price: Decimal
    r_distance: Decimal
    notional_idr: Decimal
    estimated_buy_fee_idr: Decimal
    total_required_idr: Decimal
    risk_idr: Decimal
    actual_risk_idr: Decimal
    risk_pct: float
    balance_capped: bool = False
    high_risk_warning: bool = False
    warnings: list[str] = Field(default_factory=list)
    rejection_reason: str | None = None


def _reject_sizing(
    symbol: str,
    entry_price: Decimal,
    sl_price: Decimal,
    risk_pct: float,
    warnings: list[str],
    high_risk_warning: bool,
    reason: str,
) -> SizingResult:
    r_dist = entry_price - sl_price if entry_price > sl_price else Decimal("0")
    return SizingResult(
        approved=False,
        symbol=symbol,
        qty=Decimal("0"),
        entry_price=entry_price,
        sl_price=sl_price,
        r_distance=r_dist,
        notional_idr=Decimal("0"),
        estimated_buy_fee_idr=Decimal("0"),
        total_required_idr=Decimal("0"),
        risk_idr=Decimal("0"),
        actual_risk_idr=Decimal("0"),
        risk_pct=risk_pct,
        balance_capped=False,
        high_risk_warning=high_risk_warning,
        warnings=warnings,
        rejection_reason=reason,
    )


def calculate_position_size(
    pair: PairInfo,
    equity_idr: float,
    free_idr: float,
    entry_price: Decimal,
    sl_price: Decimal,
    strategy_cfg: StrategyConfig,
    fee_cfg: FeeConfig,
    entry_role: LiquidityRole,
) -> SizingResult:
    warnings: list[str] = []
    risk_pct = float(strategy_cfg.risk_pct_per_trade)
    high_risk_warning = risk_pct >= strategy_cfg.high_risk_warning_pct
    if high_risk_warning:
        warnings.append(
            f"high_risk_pct:{risk_pct:.2f}%>={strategy_cfg.high_risk_warning_pct:.2f}%"
        )

    if not math.isfinite(equity_idr) or equity_idr <= 0.0:
        return _reject_sizing(
            pair.symbol,
            entry_price,
            sl_price,
            risk_pct,
            warnings,
            high_risk_warning,
            "invalid_equity",
        )
    if not math.isfinite(free_idr) or free_idr <= 0.0:
        return _reject_sizing(
            pair.symbol,
            entry_price,
            sl_price,
            risk_pct,
            warnings,
            high_risk_warning,
            "insufficient_free_idr",
        )
    if not math.isfinite(risk_pct) or risk_pct <= 0.0:
        return _reject_sizing(
            pair.symbol,
            entry_price,
            sl_price,
            risk_pct,
            warnings,
            high_risk_warning,
            "invalid_risk_pct",
        )
    if entry_price <= 0 or sl_price <= 0 or entry_price <= sl_price:
        return _reject_sizing(
            pair.symbol,
            entry_price,
            sl_price,
            risk_pct,
            warnings,
            high_risk_warning,
            "invalid_entry_or_sl",
        )

    r_distance = entry_price - sl_price
    equity_dec = Decimal(str(equity_idr))
    free_dec = Decimal(str(free_idr))
    risk_pct_dec = Decimal(str(risk_pct))
    risk_idr = equity_dec * (risk_pct_dec / Decimal("100"))
    raw_qty = risk_idr / r_distance

    buy_rate_dec = Decimal(str(fee_cfg.buy_fee_rate(entry_role)))
    cost_per_coin = entry_price * (Decimal("1") + buy_rate_dec)
    if cost_per_coin <= 0:
        return _reject_sizing(
            pair.symbol,
            entry_price,
            sl_price,
            risk_pct,
            warnings,
            high_risk_warning,
            "invalid_cost_per_coin",
        )

    max_affordable_qty = free_dec / cost_per_coin
    balance_capped = max_affordable_qty < raw_qty
    capped_qty = min(raw_qty, max_affordable_qty)
    if balance_capped:
        warnings.append("qty_capped_by_free_idr")

    if capped_qty < pair.quantity_increment:
        reason = "insufficient_free_idr" if balance_capped else "below_qty_increment"
        return _reject_sizing(
            pair.symbol,
            entry_price,
            sl_price,
            risk_pct,
            warnings,
            high_risk_warning,
            reason,
        )

    qty = round_qty_step(capped_qty, pair.quantity_increment, round_up=False)
    if qty <= 0:
        return _reject_sizing(
            pair.symbol,
            entry_price,
            sl_price,
            risk_pct,
            warnings,
            high_risk_warning,
            "qty_rounded_to_zero",
        )

    notional_idr = qty * entry_price
    est_buy_fee_idr = notional_idr * buy_rate_dec
    total_required_idr = notional_idr + est_buy_fee_idr

    if total_required_idr > free_dec:
        max_steps = (free_dec / (cost_per_coin * pair.quantity_increment)).to_integral_value(
            rounding=ROUND_FLOOR
        )
        qty = max_steps * pair.quantity_increment
        notional_idr = qty * entry_price
        est_buy_fee_idr = notional_idr * buy_rate_dec
        total_required_idr = notional_idr + est_buy_fee_idr

    min_base_idr = max(
        pair.trade_min_base_currency,
        Decimal(str(strategy_cfg.min_order_idr_override)),
    )
    if qty < pair.trade_min_traded_currency or notional_idr < min_base_idr:
        required_min_total = min_base_idr * (Decimal("1") + buy_rate_dec)
        reason = "insufficient_free_idr" if free_dec < required_min_total else "below_min_order"
        return _reject_sizing(
            pair.symbol,
            entry_price,
            sl_price,
            risk_pct,
            warnings,
            high_risk_warning,
            reason,
        )

    actual_risk_idr = qty * r_distance
    return SizingResult(
        approved=True,
        symbol=pair.symbol,
        qty=qty,
        entry_price=entry_price,
        sl_price=sl_price,
        r_distance=r_distance,
        notional_idr=notional_idr,
        estimated_buy_fee_idr=est_buy_fee_idr,
        total_required_idr=total_required_idr,
        risk_idr=risk_idr,
        actual_risk_idr=actual_risk_idr,
        risk_pct=risk_pct,
        balance_capped=balance_capped,
        high_risk_warning=high_risk_warning,
        warnings=warnings,
        rejection_reason=None,
    )


def check_orderbook_depth(
    orderbook: OrderBook,
    position_notional_idr: float,
    min_multiplier: float,
    levels: int,
) -> tuple[bool, float, float, str | None]:
    if not orderbook.bids or not orderbook.asks:
        return False, 0.0, 0.0, "empty_orderbook"
    if not math.isfinite(position_notional_idr) or position_notional_idr <= 0.0:
        return False, 0.0, 0.0, "invalid_position_notional"

    bid_depth_idr = sum(lvl.price * lvl.qty for lvl in orderbook.bids[:levels])
    ask_depth_idr = sum(lvl.price * lvl.qty for lvl in orderbook.asks[:levels])
    required_depth = position_notional_idr * min_multiplier

    if ask_depth_idr < required_depth:
        return False, bid_depth_idr, ask_depth_idr, "insufficient_ask_depth"
    if bid_depth_idr < required_depth:
        return False, bid_depth_idr, ask_depth_idr, "insufficient_bid_depth"
    return True, bid_depth_idr, ask_depth_idr, None
