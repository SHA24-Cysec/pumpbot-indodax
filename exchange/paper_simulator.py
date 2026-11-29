from __future__ import annotations

import asyncio
import json
import time
from dataclasses import dataclass, field
from decimal import Decimal
from typing import Any

from config.validator import (
    BotConfig,
    LiquidityRole,
    SecretRedactor,
    normalize_pair_symbol,
)
from exchange.indodax_client import (
    AccountInfo,
    AssetBalance,
    IndodaxNotFoundError,
    IndodaxPublicClient,
    IndodaxValidationError,
    MyTrade,
    OrderBook,
    OrderHistoryEntry,
    OrderResponse,
    PublicTrade,
    format_decimal,
    generate_client_order_id,
    validate_client_order_id,
)
from storage.db import DatabaseManager
from storage.event_logger import EventLogger
from storage.models import OrderRecord


@dataclass
class _PaperOrderState:
    client_order_id: str
    exchange_order_id: int
    full_order_id: str
    symbol: str
    base_asset: str
    side: str
    order_type: str
    time_in_force: str
    price: Decimal
    orig_qty: Decimal
    executed_qty: Decimal
    quote_qty: Decimal
    status: str
    reserved_fee_rate: Decimal
    locked_remaining: Decimal
    fee_idr: Decimal
    tax_idr: Decimal
    cfx_fee_idr: Decimal
    is_maker: bool | None
    created_at_ms: int
    updated_at_ms: int
    cancel_reason: str | None = None
    trades: list[MyTrade] = field(default_factory=list)


class PaperTradingSimulator:
    def __init__(
        self,
        config: BotConfig,
        public_client: IndodaxPublicClient,
        db: DatabaseManager,
        redactor: SecretRedactor | None = None,
        event_logger: EventLogger | None = None,
    ) -> None:
        if db.mode != "paper":
            raise ValueError("PaperTradingSimulator requires a paper-mode DatabaseManager")
        self.config = config
        self.public_client = public_client
        self.db = db
        self.redactor = redactor or SecretRedactor()
        self.event_logger = event_logger
        self._lock = asyncio.Lock()
        self._balances: dict[str, tuple[Decimal, Decimal]] = {}
        self._orders_by_cid: dict[str, _PaperOrderState] = {}
        self._cid_by_exid: dict[str, str] = {}
        self._cid_by_full_id: dict[str, str] = {}
        self._next_order_seq: int = 100000
        self._next_trade_seq: int = 1
        self._consumed_public_trades: dict[str, set[int]] = {}
        self._initialized: bool = False

    def _base_asset(self, symbol: str) -> str:
        norm = normalize_pair_symbol(symbol)
        return norm[:-3]

    async def initialize(self) -> AccountInfo:
        async with self._lock:
            persisted = await self.db.get_paper_balances()
            if not persisted:
                initial_idr = Decimal(str(self.config.paper_initial_equity_idr))
                self._balances = {"IDR": (initial_idr, Decimal("0"))}
                await self.db.save_paper_balances(self._balances)
            else:
                self._balances = dict(persisted)
                if "IDR" not in self._balances:
                    self._balances["IDR"] = (Decimal("0"), Decimal("0"))

            open_orders = await self.db.get_open_orders()
            for rec in open_orders:
                seq = 0
                if rec.exchange_order_id and rec.exchange_order_id.isdigit():
                    seq = int(rec.exchange_order_id)
                    self._next_order_seq = max(self._next_order_seq, seq + 1)
                else:
                    self._next_order_seq += 1
                    seq = self._next_order_seq
                orig_q = Decimal(str(rec.orig_qty))
                exec_q = Decimal(str(rec.executed_qty))
                rem_q = max(Decimal("0"), orig_q - exec_q)
                px = Decimal(str(rec.price))
                tif = rec.time_in_force or "GTC"
                if rec.side == "BUY":
                    role: LiquidityRole = "maker" if tif == "MOC" else "taker"
                    res_rate = Decimal(str(self.config.fee_config.buy_fee_rate(role)))
                    locked_rem = rem_q * px * (Decimal("1") + res_rate)
                else:
                    res_rate = Decimal("0")
                    locked_rem = rem_q
                full_id = rec.full_order_id or f"{rec.symbol.lower()}-{rec.order_type.lower()}-{seq}"
                state = _PaperOrderState(
                    client_order_id=rec.client_order_id,
                    exchange_order_id=seq,
                    full_order_id=full_id,
                    symbol=rec.symbol,
                    base_asset=self._base_asset(rec.symbol),
                    side=rec.side,
                    order_type=rec.order_type,
                    time_in_force=tif,
                    price=px,
                    orig_qty=orig_q,
                    executed_qty=exec_q,
                    quote_qty=Decimal(str(rec.quote_qty)),
                    status=rec.status,
                    reserved_fee_rate=res_rate,
                    locked_remaining=locked_rem,
                    fee_idr=Decimal(str(rec.fee_idr)),
                    tax_idr=Decimal(str(rec.tax_idr)),
                    cfx_fee_idr=Decimal(str(rec.cfx_fee_idr)),
                    is_maker=(rec.role == "maker") if rec.role else None,
                    created_at_ms=rec.created_at,
                    updated_at_ms=rec.updated_at,
                )
                self._orders_by_cid[state.client_order_id] = state
                self._cid_by_exid[str(seq)] = state.client_order_id
                self._cid_by_full_id[full_id] = state.client_order_id

            self._initialized = True
            return self._build_account_info()

    def _get_bal(self, asset: str) -> tuple[Decimal, Decimal]:
        return self._balances.get(asset.upper(), (Decimal("0"), Decimal("0")))

    def _set_bal(self, asset: str, free: Decimal, locked: Decimal) -> None:
        if free < Decimal("-0.00000001") or locked < Decimal("-0.00000001"):
            raise IndodaxValidationError(
                f"negative paper balance invariant violated for {asset}: free={free}, locked={locked}"
            )
        clamped_free = max(Decimal("0"), free)
        clamped_locked = max(Decimal("0"), locked)
        self._balances[asset.upper()] = (clamped_free, clamped_locked)

    def _build_account_info(self) -> AccountInfo:
        balances: dict[str, AssetBalance] = {}
        for asset, (free, locked) in self._balances.items():
            if free > 0 or locked > 0 or asset == "IDR":
                balances[asset] = AssetBalance(
                    asset=asset,
                    free=float(free),
                    locked=float(locked),
                )
        return AccountInfo(
            can_trade=True,
            can_withdraw=False,
            can_withdraw_fiat=False,
            account_type="PAPER_SIMULATOR",
            balances=balances,
            uid=0,
        )

    def _to_order_response(self, st: _PaperOrderState) -> OrderResponse:
        return OrderResponse(
            symbol=st.symbol,
            order_id=st.exchange_order_id,
            client_order_id=st.client_order_id,
            side=st.side,
            order_type=st.order_type,
            price=float(st.price) if st.price > 0 else None,
            orig_qty=float(st.orig_qty),
            executed_qty=float(st.executed_qty),
            status=st.status,
            full_order_id=st.full_order_id,
            time_ms=st.updated_at_ms,
            raw={
                "symbol": st.symbol,
                "orderId": st.exchange_order_id,
                "fullOrderId": st.full_order_id,
                "clientOrderId": st.client_order_id,
                "side": st.side,
                "type": st.order_type,
                "timeInForce": st.time_in_force,
                "price": format_decimal(st.price),
                "origQty": format_decimal(st.orig_qty),
                "executedQty": format_decimal(st.executed_qty),
                "cummulativeQuoteQty": format_decimal(st.quote_qty),
                "status": st.status,
                "cancelReason": st.cancel_reason,
                "paper": True,
            },
        )

    async def _persist_order(self, st: _PaperOrderState) -> None:
        role: str | None = None
        if st.is_maker is True:
            role = "maker"
        elif st.is_maker is False:
            role = "taker"
        rec = OrderRecord(
            client_order_id=st.client_order_id,
            mode="paper",
            position_id=None,
            symbol=st.symbol,
            exchange_order_id=str(st.exchange_order_id),
            full_order_id=st.full_order_id,
            side=st.side,
            order_type=st.order_type,
            time_in_force=st.time_in_force,
            price=float(st.price),
            orig_qty=float(st.orig_qty),
            executed_qty=float(st.executed_qty),
            quote_qty=float(st.quote_qty),
            status=st.status,
            role=role,
            fee_idr=float(st.fee_idr),
            tax_idr=float(st.tax_idr),
            cfx_fee_idr=float(st.cfx_fee_idr),
            is_exit=(st.side == "SELL"),
            attempt=1,
            created_at=st.created_at_ms,
            updated_at=st.updated_at_ms,
            raw_json=json.dumps(
                self.redactor.redact_obj(self._to_order_response(st).raw),
                separators=(",", ":"),
                default=str,
            ),
        )
        await self.db.upsert_order(rec)

    def _fee_breakdown(
        self,
        side: str,
        quote_idr: Decimal,
        role: LiquidityRole,
    ) -> tuple[Decimal, Decimal, Decimal]:
        fc = self.config.fee_config
        if side == "BUY":
            svc_rate = Decimal(
                str(fc.buy_maker_service_fee_rate if role == "maker" else fc.buy_taker_service_fee_rate)
            )
            tax_rate = Decimal(str(fc.buy_tax_rate))
        else:
            svc_rate = Decimal(
                str(fc.sell_maker_service_fee_rate if role == "maker" else fc.sell_taker_service_fee_rate)
            )
            tax_rate = Decimal(str(fc.sell_tax_rate))
        cfx_rate = Decimal(str(fc.cfx_fee_rate))
        return quote_idr * svc_rate, quote_idr * tax_rate, quote_idr * cfx_rate

    def _apply_buy_fill(
        self,
        st: _PaperOrderState,
        fill_qty: Decimal,
        fill_price: Decimal,
        role: LiquidityRole,
        now_ms: int,
    ) -> None:
        if fill_qty <= 0:
            return
        quote_amt = fill_qty * fill_price
        svc_fee, tax_fee, cfx_fee = self._fee_breakdown("BUY", quote_amt, role)
        total_commission = svc_fee + tax_fee + cfx_fee
        total_spent = quote_amt + total_commission

        new_exec = st.executed_qty + fill_qty
        new_rem = st.orig_qty - new_exec
        if new_rem <= Decimal("0"):
            released_lock = st.locked_remaining
        else:
            est_release = fill_qty * st.price * (Decimal("1") + st.reserved_fee_rate)
            released_lock = min(st.locked_remaining, est_release)

        idr_free, idr_locked = self._get_bal("IDR")
        refund = released_lock - total_spent
        if idr_free + refund < Decimal("0"):
            raise IndodaxValidationError("insufficient IDR balance to settle paper buy fill")

        self._set_bal("IDR", idr_free + refund, idr_locked - released_lock)
        base_free, base_locked = self._get_bal(st.base_asset)
        self._set_bal(st.base_asset, base_free + fill_qty, base_locked)

        st.locked_remaining -= released_lock
        st.executed_qty = new_exec
        st.quote_qty += quote_amt
        st.fee_idr += svc_fee
        st.tax_idr += tax_fee
        st.cfx_fee_idr += cfx_fee
        st.is_maker = role == "maker"
        st.updated_at_ms = now_ms
        st.status = "FILLED" if new_rem <= Decimal("0") else "PARTIALLY_FILLED"

        trade_id = f"paper-trd-{self._next_trade_seq}"
        self._next_trade_seq += 1
        st.trades.append(
            MyTrade(
                trade_id=trade_id,
                order_id=st.full_order_id,
                client_order_id=st.client_order_id,
                symbol=st.symbol,
                price=float(fill_price),
                qty=float(fill_qty),
                quote_qty=float(quote_amt),
                commission=float(total_commission),
                commission_asset="IDR",
                is_buyer=True,
                is_maker=(role == "maker"),
                time_ms=now_ms,
            )
        )

    def _apply_sell_fill(
        self,
        st: _PaperOrderState,
        fill_qty: Decimal,
        fill_price: Decimal,
        role: LiquidityRole,
        now_ms: int,
    ) -> None:
        if fill_qty <= 0:
            return
        quote_amt = fill_qty * fill_price
        svc_fee, tax_fee, cfx_fee = self._fee_breakdown("SELL", quote_amt, role)
        total_commission = svc_fee + tax_fee + cfx_fee
        net_proceeds = max(Decimal("0"), quote_amt - total_commission)

        base_free, base_locked = self._get_bal(st.base_asset)
        used_lock = min(base_locked, fill_qty)
        self._set_bal(st.base_asset, base_free, base_locked - used_lock)

        idr_free, idr_locked = self._get_bal("IDR")
        self._set_bal("IDR", idr_free + net_proceeds, idr_locked)

        st.locked_remaining = max(Decimal("0"), st.locked_remaining - fill_qty)
        st.executed_qty += fill_qty
        st.quote_qty += quote_amt
        st.fee_idr += svc_fee
        st.tax_idr += tax_fee
        st.cfx_fee_idr += cfx_fee
        st.is_maker = role == "maker"
        st.updated_at_ms = now_ms
        new_rem = st.orig_qty - st.executed_qty
        st.status = "FILLED" if new_rem <= Decimal("0") else "PARTIALLY_FILLED"

        trade_id = f"paper-trd-{self._next_trade_seq}"
        self._next_trade_seq += 1
        st.trades.append(
            MyTrade(
                trade_id=trade_id,
                order_id=st.full_order_id,
                client_order_id=st.client_order_id,
                symbol=st.symbol,
                price=float(fill_price),
                qty=float(fill_qty),
                quote_qty=float(quote_amt),
                commission=float(total_commission),
                commission_asset="IDR",
                is_buyer=False,
                is_maker=(role == "maker"),
                time_ms=now_ms,
            )
        )

    async def _fetch_book_and_trades(
        self, symbol: str, include_trades: bool
    ) -> tuple[OrderBook, list[PublicTrade]]:
        orderbook = await self.public_client.get_v2_depth(symbol, limit=50)
        trades: list[PublicTrade] = []
        if include_trades:
            try:
                trades = await self.public_client.get_v2_trades(symbol, limit=100)
            except Exception:
                trades = []
        return orderbook, trades

    def _match_resting_order(
        self,
        st: _PaperOrderState,
        orderbook: OrderBook,
        public_trades: list[PublicTrade],
        now_ms: int,
    ) -> bool:
        if st.status not in {"NEW", "PARTIALLY_FILLED"}:
            return False
        changed = False
        remaining = st.orig_qty - st.executed_qty
        if remaining <= 0:
            return False

        if st.side == "BUY":
            if orderbook.asks and Decimal(str(orderbook.asks[0].price)) <= st.price:
                for lvl in orderbook.asks:
                    if remaining <= 0:
                        break
                    lvl_px = Decimal(str(lvl.price))
                    if lvl_px > st.price:
                        break
                    fill_q = min(remaining, Decimal(str(lvl.qty)))
                    if fill_q > 0:
                        self._apply_buy_fill(st, fill_q, st.price, "maker", now_ms)
                        remaining = st.orig_qty - st.executed_qty
                        changed = True
            if remaining > 0 and public_trades:
                seen = self._consumed_public_trades.setdefault(st.symbol, set())
                for trd in public_trades:
                    if remaining <= 0:
                        break
                    if trd.time_ms < st.created_at_ms or trd.trade_id in seen:
                        continue
                    if Decimal(str(trd.price)) <= st.price:
                        seen.add(trd.trade_id)
                        fill_q = min(remaining, Decimal(str(trd.qty)))
                        if fill_q > 0:
                            self._apply_buy_fill(st, fill_q, st.price, "maker", now_ms)
                            remaining = st.orig_qty - st.executed_qty
                            changed = True
        else:
            if orderbook.bids and Decimal(str(orderbook.bids[0].price)) >= st.price:
                for lvl in orderbook.bids:
                    if remaining <= 0:
                        break
                    lvl_px = Decimal(str(lvl.price))
                    if lvl_px < st.price:
                        break
                    fill_q = min(remaining, Decimal(str(lvl.qty)))
                    if fill_q > 0:
                        self._apply_sell_fill(st, fill_q, st.price, "maker", now_ms)
                        remaining = st.orig_qty - st.executed_qty
                        changed = True
            if remaining > 0 and public_trades:
                seen = self._consumed_public_trades.setdefault(st.symbol, set())
                for trd in public_trades:
                    if remaining <= 0:
                        break
                    if trd.time_ms < st.created_at_ms or trd.trade_id in seen:
                        continue
                    if Decimal(str(trd.price)) >= st.price:
                        seen.add(trd.trade_id)
                        fill_q = min(remaining, Decimal(str(trd.qty)))
                        if fill_q > 0:
                            self._apply_sell_fill(st, fill_q, st.price, "maker", now_ms)
                            remaining = st.orig_qty - st.executed_qty
                            changed = True

        return changed

    async def get_account(self, omit_zero_balances: bool = False) -> AccountInfo:
        if not self._initialized:
            await self.initialize()
        async with self._lock:
            info = self._build_account_info()
            if omit_zero_balances:
                filtered = {
                    k: v for k, v in info.balances.items() if (v.free + v.locked) > 0.0
                }
                return info.model_copy(update={"balances": filtered})
            return info

    async def step_open_orders(self, symbol: str | None = None) -> None:
        if not self._initialized:
            await self.initialize()
        async with self._lock:
            open_states = [
                st
                for st in self._orders_by_cid.values()
                if st.status in {"NEW", "PARTIALLY_FILLED"}
                and (symbol is None or st.symbol == normalize_pair_symbol(symbol))
            ]
            if not open_states:
                return
            symbols = sorted({st.symbol for st in open_states})
            now_ms = int(time.time() * 1000)

        market_snapshots: dict[str, tuple[OrderBook, list[PublicTrade]]] = {}
        for sym in symbols:
            market_snapshots[sym] = await self._fetch_book_and_trades(sym, include_trades=True)

        async with self._lock:
            any_changed = False
            for st in open_states:
                book, trades = market_snapshots[st.symbol]
                if self._match_resting_order(st, book, trades, now_ms):
                    await self._persist_order(st)
                    any_changed = True
            if any_changed:
                await self.db.save_paper_balances(self._balances)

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
    ) -> OrderResponse:
        if not self._initialized:
            await self.initialize()

        norm_symbol = normalize_pair_symbol(symbol)
        norm_side = side.strip().upper()
        norm_type = order_type.strip().upper()
        if norm_side not in {"BUY", "SELL"}:
            raise IndodaxValidationError(f"invalid order side: {side!r}")
        if norm_type not in {"LIMIT", "MARKET"}:
            raise IndodaxValidationError(f"unsupported order type: {order_type!r}")
        if stp_mode not in {"EXPIRE_MAKER", "EXPIRE_TAKER", "EXPIRE_BOTH"}:
            raise IndodaxValidationError(f"invalid stp_mode: {stp_mode!r}")

        cid = (
            validate_client_order_id(client_order_id)
            if client_order_id is not None
            else generate_client_order_id(norm_side.lower())
        )
        tif = (time_in_force or ("GTC" if norm_type == "LIMIT" else "FOK")).upper()
        if norm_type == "LIMIT":
            if price is None or price <= 0 or quantity is None or quantity <= 0:
                raise IndodaxValidationError("LIMIT order requires positive price and quantity")
            if tif not in {"GTC", "MOC"}:
                raise IndodaxValidationError(f"LIMIT timeInForce must be GTC or MOC, got {tif!r}")
        else:
            if norm_side == "BUY" and (quote_order_qty is None or quote_order_qty <= 0):
                raise IndodaxValidationError("MARKET BUY requires positive quote_order_qty")
            if norm_side == "SELL" and (quantity is None or quantity <= 0):
                raise IndodaxValidationError("MARKET SELL requires positive quantity")

        orderbook = await self.public_client.get_v2_depth(norm_symbol, limit=50)
        now_ms = int(time.time() * 1000)

        async with self._lock:
            if cid in self._orders_by_cid:
                raise IndodaxValidationError(f"duplicate client_order_id: {cid}")

            self._next_order_seq += 1
            ex_id = self._next_order_seq
            full_id = f"{norm_symbol.lower()}-{norm_type.lower()}-{ex_id}"
            base_asset = self._base_asset(norm_symbol)

            if norm_side == "BUY" and norm_type == "LIMIT":
                assert price is not None and quantity is not None
                best_ask = Decimal(str(orderbook.asks[0].price)) if orderbook.asks else None
                if tif == "MOC" and best_ask is not None and price >= best_ask:
                    st = _PaperOrderState(
                        client_order_id=cid,
                        exchange_order_id=ex_id,
                        full_order_id=full_id,
                        symbol=norm_symbol,
                        base_asset=base_asset,
                        side=norm_side,
                        order_type=norm_type,
                        time_in_force=tif,
                        price=price,
                        orig_qty=quantity,
                        executed_qty=Decimal("0"),
                        quote_qty=Decimal("0"),
                        status="EXPIRED",
                        reserved_fee_rate=Decimal("0"),
                        locked_remaining=Decimal("0"),
                        fee_idr=Decimal("0"),
                        tax_idr=Decimal("0"),
                        cfx_fee_idr=Decimal("0"),
                        is_maker=True,
                        created_at_ms=now_ms,
                        updated_at_ms=now_ms,
                        cancel_reason="post_only_would_cross",
                    )
                    self._register_order(st)
                    await self._persist_order(st)
                    return self._to_order_response(st)

                res_role: LiquidityRole = "maker" if tif == "MOC" else "taker"
                res_rate = Decimal(str(self.config.fee_config.buy_fee_rate(res_role)))
                lock_idr = quantity * price * (Decimal("1") + res_rate)
                idr_free, idr_locked = self._get_bal("IDR")
                if idr_free < lock_idr:
                    raise IndodaxValidationError(
                        f"insufficient paper IDR balance: free={idr_free}, needed={lock_idr}"
                    )
                self._set_bal("IDR", idr_free - lock_idr, idr_locked + lock_idr)

                st = _PaperOrderState(
                    client_order_id=cid,
                    exchange_order_id=ex_id,
                    full_order_id=full_id,
                    symbol=norm_symbol,
                    base_asset=base_asset,
                    side=norm_side,
                    order_type=norm_type,
                    time_in_force=tif,
                    price=price,
                    orig_qty=quantity,
                    executed_qty=Decimal("0"),
                    quote_qty=Decimal("0"),
                    status="NEW",
                    reserved_fee_rate=res_rate,
                    locked_remaining=lock_idr,
                    fee_idr=Decimal("0"),
                    tax_idr=Decimal("0"),
                    cfx_fee_idr=Decimal("0"),
                    is_maker=(tif == "MOC"),
                    created_at_ms=now_ms,
                    updated_at_ms=now_ms,
                )
                if tif == "GTC" and best_ask is not None and price >= best_ask:
                    remaining = quantity
                    for lvl in orderbook.asks:
                        if remaining <= 0:
                            break
                        lvl_px = Decimal(str(lvl.price))
                        if lvl_px > price:
                            break
                        fill_q = min(remaining, Decimal(str(lvl.qty)))
                        if fill_q > 0:
                            self._apply_buy_fill(st, fill_q, lvl_px, "taker", now_ms)
                            remaining = st.orig_qty - st.executed_qty
                self._register_order(st)
                await self._persist_order(st)
                await self.db.save_paper_balances(self._balances)
                return self._to_order_response(st)

            if norm_side == "BUY" and norm_type == "MARKET":
                assert quote_order_qty is not None
                if not orderbook.asks:
                    raise IndodaxValidationError(f"empty asks for MARKET BUY {norm_symbol}")
                idr_free, idr_locked = self._get_bal("IDR")
                if idr_free < quote_order_qty:
                    raise IndodaxValidationError(
                        f"insufficient paper IDR balance: free={idr_free}, needed={quote_order_qty}"
                    )
                taker_rate = Decimal(str(self.config.fee_config.buy_fee_rate("taker")))
                rem_budget = quote_order_qty
                total_qty = Decimal("0")
                fills: list[tuple[Decimal, Decimal]] = []
                for lvl in orderbook.asks:
                    if rem_budget <= 0:
                        break
                    lvl_px = Decimal(str(lvl.price))
                    lvl_qty = Decimal(str(lvl.qty))
                    max_q_by_budget = rem_budget / (lvl_px * (Decimal("1") + taker_rate))
                    fill_q = min(lvl_qty, max_q_by_budget)
                    if fill_q <= 0:
                        continue
                    fills.append((fill_q, lvl_px))
                    total_qty += fill_q
                    rem_budget -= fill_q * lvl_px * (Decimal("1") + taker_rate)
                if total_qty <= 0:
                    raise IndodaxValidationError(f"no executable ask liquidity for {norm_symbol}")
                self._set_bal("IDR", idr_free - quote_order_qty, idr_locked + quote_order_qty)
                avg_px = sum(q * p for q, p in fills) / total_qty
                st = _PaperOrderState(
                    client_order_id=cid,
                    exchange_order_id=ex_id,
                    full_order_id=full_id,
                    symbol=norm_symbol,
                    base_asset=base_asset,
                    side=norm_side,
                    order_type=norm_type,
                    time_in_force=tif,
                    price=avg_px,
                    orig_qty=total_qty,
                    executed_qty=Decimal("0"),
                    quote_qty=Decimal("0"),
                    status="NEW",
                    reserved_fee_rate=taker_rate,
                    locked_remaining=quote_order_qty,
                    fee_idr=Decimal("0"),
                    tax_idr=Decimal("0"),
                    cfx_fee_idr=Decimal("0"),
                    is_maker=False,
                    created_at_ms=now_ms,
                    updated_at_ms=now_ms,
                )
                for fill_q, lvl_px in fills:
                    self._apply_buy_fill(st, fill_q, lvl_px, "taker", now_ms)
                self._register_order(st)
                await self._persist_order(st)
                await self.db.save_paper_balances(self._balances)
                return self._to_order_response(st)

            assert quantity is not None
            base_free, base_locked = self._get_bal(base_asset)
            if base_free < quantity:
                raise IndodaxValidationError(
                    f"insufficient paper {base_asset} balance: free={base_free}, needed={quantity}"
                )

            if norm_type == "LIMIT":
                assert price is not None
                best_bid = Decimal(str(orderbook.bids[0].price)) if orderbook.bids else None
                if tif == "MOC" and best_bid is not None and price <= best_bid:
                    st = _PaperOrderState(
                        client_order_id=cid,
                        exchange_order_id=ex_id,
                        full_order_id=full_id,
                        symbol=norm_symbol,
                        base_asset=base_asset,
                        side=norm_side,
                        order_type=norm_type,
                        time_in_force=tif,
                        price=price,
                        orig_qty=quantity,
                        executed_qty=Decimal("0"),
                        quote_qty=Decimal("0"),
                        status="EXPIRED",
                        reserved_fee_rate=Decimal("0"),
                        locked_remaining=Decimal("0"),
                        fee_idr=Decimal("0"),
                        tax_idr=Decimal("0"),
                        cfx_fee_idr=Decimal("0"),
                        is_maker=True,
                        created_at_ms=now_ms,
                        updated_at_ms=now_ms,
                        cancel_reason="post_only_would_cross",
                    )
                    self._register_order(st)
                    await self._persist_order(st)
                    return self._to_order_response(st)

                self._set_bal(base_asset, base_free - quantity, base_locked + quantity)
                st = _PaperOrderState(
                    client_order_id=cid,
                    exchange_order_id=ex_id,
                    full_order_id=full_id,
                    symbol=norm_symbol,
                    base_asset=base_asset,
                    side=norm_side,
                    order_type=norm_type,
                    time_in_force=tif,
                    price=price,
                    orig_qty=quantity,
                    executed_qty=Decimal("0"),
                    quote_qty=Decimal("0"),
                    status="NEW",
                    reserved_fee_rate=Decimal("0"),
                    locked_remaining=quantity,
                    fee_idr=Decimal("0"),
                    tax_idr=Decimal("0"),
                    cfx_fee_idr=Decimal("0"),
                    is_maker=(tif == "MOC"),
                    created_at_ms=now_ms,
                    updated_at_ms=now_ms,
                )
                if tif == "GTC" and best_bid is not None and price <= best_bid:
                    remaining = quantity
                    for lvl in orderbook.bids:
                        if remaining <= 0:
                            break
                        lvl_px = Decimal(str(lvl.price))
                        if lvl_px < price:
                            break
                        fill_q = min(remaining, Decimal(str(lvl.qty)))
                        if fill_q > 0:
                            self._apply_sell_fill(st, fill_q, lvl_px, "taker", now_ms)
                            remaining = st.orig_qty - st.executed_qty
                self._register_order(st)
                await self._persist_order(st)
                await self.db.save_paper_balances(self._balances)
                return self._to_order_response(st)

            if not orderbook.bids:
                raise IndodaxValidationError(f"empty bids for MARKET SELL {norm_symbol}")
            total_bid_qty = sum(Decimal(str(lvl.qty)) for lvl in orderbook.bids)
            if tif == "FOK" and total_bid_qty < quantity:
                st = _PaperOrderState(
                    client_order_id=cid,
                    exchange_order_id=ex_id,
                    full_order_id=full_id,
                    symbol=norm_symbol,
                    base_asset=base_asset,
                    side=norm_side,
                    order_type=norm_type,
                    time_in_force=tif,
                    price=Decimal(str(orderbook.bids[0].price)),
                    orig_qty=quantity,
                    executed_qty=Decimal("0"),
                    quote_qty=Decimal("0"),
                    status="EXPIRED",
                    reserved_fee_rate=Decimal("0"),
                    locked_remaining=Decimal("0"),
                    fee_idr=Decimal("0"),
                    tax_idr=Decimal("0"),
                    cfx_fee_idr=Decimal("0"),
                    is_maker=False,
                    created_at_ms=now_ms,
                    updated_at_ms=now_ms,
                    cancel_reason="fok_insufficient_depth",
                )
                self._register_order(st)
                await self._persist_order(st)
                return self._to_order_response(st)

            self._set_bal(base_asset, base_free - quantity, base_locked + quantity)
            st = _PaperOrderState(
                client_order_id=cid,
                exchange_order_id=ex_id,
                full_order_id=full_id,
                symbol=norm_symbol,
                base_asset=base_asset,
                side=norm_side,
                order_type=norm_type,
                time_in_force=tif,
                price=Decimal(str(orderbook.bids[0].price)),
                orig_qty=quantity,
                executed_qty=Decimal("0"),
                quote_qty=Decimal("0"),
                status="NEW",
                reserved_fee_rate=Decimal("0"),
                locked_remaining=quantity,
                fee_idr=Decimal("0"),
                tax_idr=Decimal("0"),
                cfx_fee_idr=Decimal("0"),
                is_maker=False,
                created_at_ms=now_ms,
                updated_at_ms=now_ms,
            )
            remaining = quantity
            for lvl in orderbook.bids:
                if remaining <= 0:
                    break
                fill_q = min(remaining, Decimal(str(lvl.qty)))
                if fill_q > 0:
                    self._apply_sell_fill(st, fill_q, Decimal(str(lvl.price)), "taker", now_ms)
                    remaining = st.orig_qty - st.executed_qty
            if st.executed_qty > 0:
                st.price = st.quote_qty / st.executed_qty
            if remaining > 0:
                cur_free, cur_locked = self._get_bal(base_asset)
                release_q = min(cur_locked, remaining)
                self._set_bal(base_asset, cur_free + release_q, cur_locked - release_q)
                st.locked_remaining = Decimal("0")
                st.status = "EXPIRED"
                st.cancel_reason = "orderbook_exhausted"
            self._register_order(st)
            await self._persist_order(st)
            await self.db.save_paper_balances(self._balances)
            return self._to_order_response(st)

    def _register_order(self, st: _PaperOrderState) -> None:
        self._orders_by_cid[st.client_order_id] = st
        self._cid_by_exid[str(st.exchange_order_id)] = st.client_order_id
        self._cid_by_full_id[st.full_order_id] = st.client_order_id

    def _resolve_order_unlocked(
        self,
        symbol: str,
        order_id: int | str | None,
        orig_client_order_id: str | None,
    ) -> _PaperOrderState:
        norm_symbol = normalize_pair_symbol(symbol)
        cid: str | None = None
        if orig_client_order_id is not None:
            cid = validate_client_order_id(orig_client_order_id)
        elif order_id is not None:
            key = str(order_id)
            cid = self._cid_by_exid.get(key) or self._cid_by_full_id.get(key)
        else:
            raise IndodaxValidationError("requires order_id or orig_client_order_id")

        st = self._orders_by_cid.get(cid) if cid is not None else None
        if st is None or st.symbol != norm_symbol:
            raise IndodaxNotFoundError(f"paper order not found for {norm_symbol}: {cid or order_id}")
        return st

    async def get_order(
        self,
        symbol: str,
        order_id: int | str | None = None,
        orig_client_order_id: str | None = None,
    ) -> OrderResponse:
        if not self._initialized:
            await self.initialize()
        await self.step_open_orders(symbol=symbol)
        async with self._lock:
            st = self._resolve_order_unlocked(symbol, order_id, orig_client_order_id)
            return self._to_order_response(st)

    async def get_open_orders(self, symbol: str | None = None) -> list[OrderResponse]:
        if not self._initialized:
            await self.initialize()
        await self.step_open_orders(symbol=symbol)
        norm = normalize_pair_symbol(symbol) if symbol is not None else None
        async with self._lock:
            return [
                self._to_order_response(st)
                for st in self._orders_by_cid.values()
                if st.status in {"NEW", "PARTIALLY_FILLED"}
                and (norm is None or st.symbol == norm)
            ]

    async def cancel_order(
        self,
        symbol: str,
        order_id: int | str | None = None,
        orig_client_order_id: str | None = None,
    ) -> OrderResponse:
        if not self._initialized:
            await self.initialize()
        await self.step_open_orders(symbol=symbol)
        async with self._lock:
            st = self._resolve_order_unlocked(symbol, order_id, orig_client_order_id)
            if st.status not in {"NEW", "PARTIALLY_FILLED"}:
                return self._to_order_response(st)
            now_ms = int(time.time() * 1000)
            if st.side == "BUY":
                idr_free, idr_locked = self._get_bal("IDR")
                release = min(idr_locked, st.locked_remaining)
                self._set_bal("IDR", idr_free + release, idr_locked - release)
                st.locked_remaining = Decimal("0")
            else:
                base_free, base_locked = self._get_bal(st.base_asset)
                release = min(base_locked, st.locked_remaining)
                self._set_bal(st.base_asset, base_free + release, base_locked - release)
                st.locked_remaining = Decimal("0")
            st.status = "CANCELED"
            st.cancel_reason = "user_canceled"
            st.updated_at_ms = now_ms
            await self._persist_order(st)
            await self.db.save_paper_balances(self._balances)
            return self._to_order_response(st)

    async def get_my_trades(
        self,
        symbol: str,
        order_id: str | None = None,
        client_order_id: str | None = None,
        start_time_ms: int | None = None,
        end_time_ms: int | None = None,
        limit: int = 500,
        sort: str = "desc",
    ) -> list[MyTrade]:
        if not self._initialized:
            await self.initialize()
        norm_symbol = normalize_pair_symbol(symbol)
        async with self._lock:
            if client_order_id is not None:
                st = self._orders_by_cid.get(validate_client_order_id(client_order_id))
                trades = list(st.trades) if st and st.symbol == norm_symbol else []
            elif order_id is not None:
                cid = self._cid_by_full_id.get(order_id) or self._cid_by_exid.get(order_id)
                st = self._orders_by_cid.get(cid) if cid else None
                trades = list(st.trades) if st and st.symbol == norm_symbol else []
            else:
                trades = [
                    trd
                    for st in self._orders_by_cid.values()
                    if st.symbol == norm_symbol
                    for trd in st.trades
                ]
        if start_time_ms is not None:
            trades = [t for t in trades if t.time_ms >= start_time_ms]
        if end_time_ms is not None:
            trades = [t for t in trades if t.time_ms <= end_time_ms]
        trades.sort(key=lambda t: t.time_ms, reverse=(sort == "desc"))
        return trades[:limit]

    async def get_order_history(
        self,
        symbol: str,
        start_time_ms: int | None = None,
        end_time_ms: int | None = None,
        limit: int = 100,
        sort: str = "desc",
    ) -> list[OrderHistoryEntry]:
        if not self._initialized:
            await self.initialize()
        norm_symbol = normalize_pair_symbol(symbol)
        async with self._lock:
            rows: list[OrderHistoryEntry] = []
            for st in self._orders_by_cid.values():
                if st.symbol != norm_symbol or st.status in {"NEW", "PARTIALLY_FILLED"}:
                    continue
                if start_time_ms is not None and st.created_at_ms < start_time_ms:
                    continue
                if end_time_ms is not None and st.created_at_ms > end_time_ms:
                    continue
                rows.append(
                    OrderHistoryEntry(
                        order_id=st.full_order_id,
                        client_order_id=st.client_order_id,
                        symbol=st.symbol,
                        side=st.side,
                        order_type=st.order_type,
                        status=st.status,
                        price=float(st.price),
                        orig_qty=float(st.orig_qty),
                        executed_qty=float(st.executed_qty),
                        submit_time_ms=st.created_at_ms,
                        finish_time_ms=st.updated_at_ms,
                        cancel_reason=st.cancel_reason,
                    )
                )
        rows.sort(key=lambda r: r.submit_time_ms, reverse=(sort == "desc"))
        return rows[:limit]
