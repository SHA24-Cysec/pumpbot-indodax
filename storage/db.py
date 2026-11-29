from __future__ import annotations

import asyncio
import fcntl
import json
import os
import time
from decimal import Decimal
from pathlib import Path
from typing import Any

import aiosqlite

from config.validator import SecretRedactor, TradingMode
from storage.models import (
    DatabaseError,
    EquitySnapshotRecord,
    EventRecord,
    MetadataRecord,
    ModeMismatchError,
    OrderRecord,
    PositionRecord,
    TradeRecord,
)

SCHEMA_VERSION = 1
_HELD_DB_LOCKS: set[str] = set()


class DatabaseManager:
    def __init__(
        self,
        db_path: Path,
        mode: TradingMode,
        redactor: SecretRedactor | None = None,
    ) -> None:
        self.db_path = db_path.resolve()
        self.mode = mode
        self.redactor = redactor or SecretRedactor()
        self._conn: aiosqlite.Connection | None = None
        self._lock = asyncio.Lock()
        self._lock_fd: int | None = None
        self._lock_key: str | None = None

    @property
    def is_connected(self) -> bool:
        return self._conn is not None

    async def initialize(self) -> MetadataRecord:
        expected_name = f"{self.mode}.db"
        if self.db_path.name != expected_name:
            raise ModeMismatchError(
                f"database filename {self.db_path.name!r} does not match process mode {self.mode!r}"
            )
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._acquire_exclusive_lock()
        conn: aiosqlite.Connection | None = None
        try:
            conn = await aiosqlite.connect(str(self.db_path))
            conn.row_factory = aiosqlite.Row
            await conn.execute("PRAGMA journal_mode=WAL;")
            await conn.execute("PRAGMA foreign_keys=ON;")
            await conn.execute("PRAGMA busy_timeout=5000;")
            await self._create_schema(conn)
            metadata = await self._verify_or_init_metadata(conn)
            await conn.commit()
        except Exception:
            if conn is not None:
                await conn.close()
            self._release_exclusive_lock()
            raise
        self._conn = conn
        return metadata

    def _acquire_exclusive_lock(self) -> None:
        key = str(self.db_path)
        if key in _HELD_DB_LOCKS:
            raise DatabaseError(
                f"another instance already holds an exclusive lock on {self.db_path}"
            )
        lock_path = Path(str(self.db_path) + ".lock")
        fd = os.open(str(lock_path), os.O_CREAT | os.O_RDWR, 0o644)
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            os.close(fd)
            raise DatabaseError(
                f"another process already holds an exclusive lock on {self.db_path}"
            ) from None
        try:
            os.ftruncate(fd, 0)
            os.write(fd, f"{os.getpid()}\n".encode("utf-8"))
            os.fsync(fd)
        except OSError:
            pass
        _HELD_DB_LOCKS.add(key)
        self._lock_fd = fd
        self._lock_key = key

    def _release_exclusive_lock(self) -> None:
        if self._lock_key is not None:
            _HELD_DB_LOCKS.discard(self._lock_key)
            self._lock_key = None
        if self._lock_fd is not None:
            try:
                fcntl.flock(self._lock_fd, fcntl.LOCK_UN)
            except OSError:
                pass
            try:
                os.close(self._lock_fd)
            except OSError:
                pass
            self._lock_fd = None

    async def close(self) -> None:
        async with self._lock:
            if self._conn is not None:
                await self._conn.close()
                self._conn = None
            self._release_exclusive_lock()

    def _require_conn(self) -> aiosqlite.Connection:
        if self._conn is None:
            raise DatabaseError("database connection is not initialized")
        return self._conn

    async def _create_schema(self, conn: aiosqlite.Connection) -> None:
        await conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS metadata (
                id INTEGER PRIMARY KEY CHECK (id = 1),
                mode TEXT NOT NULL CHECK (mode IN ('paper', 'live')),
                schema_version INTEGER NOT NULL,
                created_at INTEGER NOT NULL,
                updated_at INTEGER NOT NULL
            );

            CREATE TABLE IF NOT EXISTS positions (
                position_id TEXT PRIMARY KEY,
                mode TEXT NOT NULL CHECK (mode IN ('paper', 'live')),
                symbol TEXT NOT NULL,
                status TEXT NOT NULL,
                side TEXT NOT NULL,
                qty REAL NOT NULL,
                remaining_qty REAL NOT NULL,
                entry_price REAL NOT NULL,
                sl_price REAL NOT NULL,
                tp_price REAL NOT NULL,
                initial_sl_price REAL NOT NULL,
                r_distance REAL NOT NULL,
                be_activated INTEGER NOT NULL,
                be_price REAL,
                partial_tp_done INTEGER NOT NULL,
                atr_at_entry REAL NOT NULL,
                highest_price_since_entry REAL NOT NULL,
                entry_order_id TEXT NOT NULL,
                entry_client_order_id TEXT NOT NULL,
                entry_fee_idr REAL NOT NULL,
                entry_tax_idr REAL NOT NULL,
                entry_cfx_fee_idr REAL NOT NULL,
                entry_role TEXT NOT NULL,
                opened_at INTEGER NOT NULL,
                updated_at INTEGER NOT NULL,
                closed_at INTEGER,
                close_reason TEXT
            );

            CREATE TABLE IF NOT EXISTS orders (
                client_order_id TEXT PRIMARY KEY,
                mode TEXT NOT NULL CHECK (mode IN ('paper', 'live')),
                position_id TEXT,
                symbol TEXT NOT NULL,
                exchange_order_id TEXT,
                full_order_id TEXT,
                side TEXT NOT NULL,
                order_type TEXT NOT NULL,
                time_in_force TEXT,
                price REAL NOT NULL,
                orig_qty REAL NOT NULL,
                executed_qty REAL NOT NULL,
                quote_qty REAL NOT NULL,
                status TEXT NOT NULL,
                role TEXT,
                fee_idr REAL NOT NULL,
                tax_idr REAL NOT NULL,
                cfx_fee_idr REAL NOT NULL,
                is_exit INTEGER NOT NULL,
                attempt INTEGER NOT NULL,
                created_at INTEGER NOT NULL,
                updated_at INTEGER NOT NULL,
                raw_json TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS trades (
                trade_id TEXT PRIMARY KEY,
                mode TEXT NOT NULL CHECK (mode IN ('paper', 'live')),
                position_id TEXT NOT NULL,
                symbol TEXT NOT NULL,
                entry_order_id TEXT NOT NULL,
                exit_order_id TEXT NOT NULL,
                entry_price REAL NOT NULL,
                exit_price REAL NOT NULL,
                qty REAL NOT NULL,
                gross_pnl_idr REAL NOT NULL,
                total_fee_idr REAL NOT NULL,
                total_tax_idr REAL NOT NULL,
                total_cfx_fee_idr REAL NOT NULL,
                net_pnl_idr REAL NOT NULL,
                r_multiple REAL NOT NULL,
                entry_role TEXT NOT NULL,
                exit_role TEXT NOT NULL,
                close_reason TEXT NOT NULL,
                opened_at INTEGER NOT NULL,
                closed_at INTEGER NOT NULL
            );

            CREATE TABLE IF NOT EXISTS events (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                mode TEXT NOT NULL CHECK (mode IN ('paper', 'live')),
                timestamp_ms INTEGER NOT NULL,
                level TEXT NOT NULL,
                event TEXT NOT NULL,
                data_json TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS equity_snapshots (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                mode TEXT NOT NULL CHECK (mode IN ('paper', 'live')),
                timestamp_ms INTEGER NOT NULL,
                total_equity_idr REAL NOT NULL,
                free_idr REAL NOT NULL,
                locked_idr REAL NOT NULL,
                open_positions_value_idr REAL NOT NULL,
                unrealized_pnl_idr REAL NOT NULL,
                realized_pnl_idr REAL NOT NULL,
                open_positions_count INTEGER NOT NULL
            );

            CREATE TABLE IF NOT EXISTS paper_balances (
                asset TEXT PRIMARY KEY,
                free TEXT NOT NULL,
                locked TEXT NOT NULL,
                updated_at INTEGER NOT NULL
            );

            CREATE INDEX IF NOT EXISTS idx_positions_status ON positions(status);
            CREATE INDEX IF NOT EXISTS idx_orders_symbol_status ON orders(symbol, status);
            CREATE INDEX IF NOT EXISTS idx_trades_closed_at ON trades(closed_at);
            CREATE INDEX IF NOT EXISTS idx_events_timestamp ON events(timestamp_ms);
            CREATE INDEX IF NOT EXISTS idx_equity_timestamp ON equity_snapshots(timestamp_ms);
            """
        )

    async def _verify_or_init_metadata(self, conn: aiosqlite.Connection) -> MetadataRecord:
        cursor = await conn.execute(
            "SELECT id, mode, schema_version, created_at, updated_at FROM metadata WHERE id = 1"
        )
        row = await cursor.fetchone()
        now_ms = int(time.time() * 1000)
        if row is None:
            await conn.execute(
                """
                INSERT INTO metadata (id, mode, schema_version, created_at, updated_at)
                VALUES (?, ?, ?, ?, ?)
                """,
                (1, self.mode, SCHEMA_VERSION, now_ms, now_ms),
            )
            return MetadataRecord(
                id=1,
                mode=self.mode,
                schema_version=SCHEMA_VERSION,
                created_at=now_ms,
                updated_at=now_ms,
            )
        db_mode = str(row["mode"])
        if db_mode != self.mode:
            raise ModeMismatchError(
                f"database mode mismatch: db={db_mode!r}, process={self.mode!r}"
            )
        await conn.execute(
            "UPDATE metadata SET updated_at = ? WHERE id = 1",
            (now_ms,),
        )
        return MetadataRecord(
            id=int(row["id"]),
            mode=self.mode,
            schema_version=int(row["schema_version"]),
            created_at=int(row["created_at"]),
            updated_at=now_ms,
        )

    async def get_metadata(self) -> MetadataRecord:
        async with self._lock:
            conn = self._require_conn()
            cursor = await conn.execute(
                "SELECT id, mode, schema_version, created_at, updated_at FROM metadata WHERE id = 1"
            )
            row = await cursor.fetchone()
            if row is None:
                raise DatabaseError("metadata row missing")
            return MetadataRecord(
                id=int(row["id"]),
                mode=row["mode"],
                schema_version=int(row["schema_version"]),
                created_at=int(row["created_at"]),
                updated_at=int(row["updated_at"]),
            )

    async def insert_event(
        self,
        timestamp_ms: int,
        level: str,
        event: str,
        data: dict[str, Any],
    ) -> None:
        safe_event = self.redactor.redact(event)
        safe_data = self.redactor.redact_obj(data)
        data_json = self.redactor.redact(
            json.dumps(safe_data, separators=(",", ":"), ensure_ascii=False, default=str)
        )
        async with self._lock:
            conn = self._require_conn()
            await conn.execute(
                """
                INSERT INTO events (mode, timestamp_ms, level, event, data_json)
                VALUES (?, ?, ?, ?, ?)
                """,
                (self.mode, timestamp_ms, level.upper(), safe_event, data_json),
            )
            await conn.commit()

    async def get_recent_events(self, limit: int = 50) -> list[EventRecord]:
        safe_limit = max(1, min(int(limit), 1000))
        async with self._lock:
            conn = self._require_conn()
            cursor = await conn.execute(
                """
                SELECT id, mode, timestamp_ms, level, event, data_json
                FROM events
                ORDER BY id DESC
                LIMIT ?
                """,
                (safe_limit,),
            )
            rows = await cursor.fetchall()
        results: list[EventRecord] = []
        for row in rows:
            results.append(
                EventRecord(
                    id=int(row["id"]),
                    mode=row["mode"],
                    timestamp_ms=int(row["timestamp_ms"]),
                    level=str(row["level"]),
                    event=str(row["event"]),
                    data=json.loads(row["data_json"]),
                )
            )
        return results

    async def insert_equity_snapshot(self, snapshot: EquitySnapshotRecord) -> None:
        if snapshot.mode != self.mode:
            raise ModeMismatchError(
                f"snapshot mode {snapshot.mode!r} does not match db mode {self.mode!r}"
            )
        async with self._lock:
            conn = self._require_conn()
            await conn.execute(
                """
                INSERT INTO equity_snapshots (
                    mode, timestamp_ms, total_equity_idr, free_idr, locked_idr,
                    open_positions_value_idr, unrealized_pnl_idr, realized_pnl_idr,
                    open_positions_count
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    self.mode,
                    snapshot.timestamp_ms,
                    snapshot.total_equity_idr,
                    snapshot.free_idr,
                    snapshot.locked_idr,
                    snapshot.open_positions_value_idr,
                    snapshot.unrealized_pnl_idr,
                    snapshot.realized_pnl_idr,
                    snapshot.open_positions_count,
                ),
            )
            await conn.commit()

    async def get_equity_snapshots(self, limit: int | None = None) -> list[EquitySnapshotRecord]:
        async with self._lock:
            conn = self._require_conn()
            if limit is not None:
                safe_limit = max(1, int(limit))
                cursor = await conn.execute(
                    """
                    SELECT id, mode, timestamp_ms, total_equity_idr, free_idr, locked_idr,
                           open_positions_value_idr, unrealized_pnl_idr, realized_pnl_idr,
                           open_positions_count
                    FROM equity_snapshots
                    ORDER BY id DESC
                    LIMIT ?
                    """,
                    (safe_limit,),
                )
            else:
                cursor = await conn.execute(
                    """
                    SELECT id, mode, timestamp_ms, total_equity_idr, free_idr, locked_idr,
                           open_positions_value_idr, unrealized_pnl_idr, realized_pnl_idr,
                           open_positions_count
                    FROM equity_snapshots
                    ORDER BY id ASC
                    """
                )
            rows = await cursor.fetchall()
        return [
            EquitySnapshotRecord(
                id=int(row["id"]),
                mode=row["mode"],
                timestamp_ms=int(row["timestamp_ms"]),
                total_equity_idr=float(row["total_equity_idr"]),
                free_idr=float(row["free_idr"]),
                locked_idr=float(row["locked_idr"]),
                open_positions_value_idr=float(row["open_positions_value_idr"]),
                unrealized_pnl_idr=float(row["unrealized_pnl_idr"]),
                realized_pnl_idr=float(row["realized_pnl_idr"]),
                open_positions_count=int(row["open_positions_count"]),
            )
            for row in rows
        ]

    async def upsert_position(self, position: PositionRecord) -> None:
        if position.mode != self.mode:
            raise ModeMismatchError(
                f"position mode {position.mode!r} does not match db mode {self.mode!r}"
            )
        async with self._lock:
            conn = self._require_conn()
            await conn.execute(
                """
                INSERT INTO positions (
                    position_id, mode, symbol, status, side, qty, remaining_qty,
                    entry_price, sl_price, tp_price, initial_sl_price, r_distance,
                    be_activated, be_price, partial_tp_done, atr_at_entry,
                    highest_price_since_entry, entry_order_id, entry_client_order_id,
                    entry_fee_idr, entry_tax_idr, entry_cfx_fee_idr, entry_role,
                    opened_at, updated_at, closed_at, close_reason
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(position_id) DO UPDATE SET
                    status = excluded.status,
                    remaining_qty = excluded.remaining_qty,
                    sl_price = excluded.sl_price,
                    tp_price = excluded.tp_price,
                    be_activated = excluded.be_activated,
                    be_price = excluded.be_price,
                    partial_tp_done = excluded.partial_tp_done,
                    highest_price_since_entry = excluded.highest_price_since_entry,
                    entry_fee_idr = excluded.entry_fee_idr,
                    entry_tax_idr = excluded.entry_tax_idr,
                    entry_cfx_fee_idr = excluded.entry_cfx_fee_idr,
                    entry_role = excluded.entry_role,
                    updated_at = excluded.updated_at,
                    closed_at = excluded.closed_at,
                    close_reason = excluded.close_reason
                """,
                (
                    position.position_id,
                    self.mode,
                    position.symbol,
                    position.status,
                    position.side,
                    position.qty,
                    position.remaining_qty,
                    position.entry_price,
                    position.sl_price,
                    position.tp_price,
                    position.initial_sl_price,
                    position.r_distance,
                    int(position.be_activated),
                    position.be_price,
                    int(position.partial_tp_done),
                    position.atr_at_entry,
                    position.highest_price_since_entry,
                    position.entry_order_id,
                    position.entry_client_order_id,
                    position.entry_fee_idr,
                    position.entry_tax_idr,
                    position.entry_cfx_fee_idr,
                    position.entry_role,
                    position.opened_at,
                    position.updated_at,
                    position.closed_at,
                    position.close_reason,
                ),
            )
            await conn.commit()

    async def get_open_positions(self) -> list[PositionRecord]:
        async with self._lock:
            conn = self._require_conn()
            cursor = await conn.execute(
                """
                SELECT * FROM positions
                WHERE status IN ('OPEN', 'PARTIAL_TP')
                ORDER BY opened_at ASC
                """
            )
            rows = await cursor.fetchall()
        return [
            PositionRecord(
                position_id=str(row["position_id"]),
                mode=row["mode"],
                symbol=str(row["symbol"]),
                status=str(row["status"]),
                side=str(row["side"]),
                qty=float(row["qty"]),
                remaining_qty=float(row["remaining_qty"]),
                entry_price=float(row["entry_price"]),
                sl_price=float(row["sl_price"]),
                tp_price=float(row["tp_price"]),
                initial_sl_price=float(row["initial_sl_price"]),
                r_distance=float(row["r_distance"]),
                be_activated=bool(row["be_activated"]),
                be_price=float(row["be_price"]) if row["be_price"] is not None else None,
                partial_tp_done=bool(row["partial_tp_done"]),
                atr_at_entry=float(row["atr_at_entry"]),
                highest_price_since_entry=float(row["highest_price_since_entry"]),
                entry_order_id=str(row["entry_order_id"]),
                entry_client_order_id=str(row["entry_client_order_id"]),
                entry_fee_idr=float(row["entry_fee_idr"]),
                entry_tax_idr=float(row["entry_tax_idr"]),
                entry_cfx_fee_idr=float(row["entry_cfx_fee_idr"]),
                entry_role=str(row["entry_role"]),
                opened_at=int(row["opened_at"]),
                updated_at=int(row["updated_at"]),
                closed_at=int(row["closed_at"]) if row["closed_at"] is not None else None,
                close_reason=str(row["close_reason"]) if row["close_reason"] is not None else None,
            )
            for row in rows
        ]

    async def upsert_order(self, order: OrderRecord) -> None:
        if order.mode != self.mode:
            raise ModeMismatchError(
                f"order mode {order.mode!r} does not match db mode {self.mode!r}"
            )
        safe_raw = self.redactor.redact(order.raw_json)
        async with self._lock:
            conn = self._require_conn()
            await conn.execute(
                """
                INSERT INTO orders (
                    client_order_id, mode, position_id, symbol, exchange_order_id,
                    full_order_id, side, order_type, time_in_force, price,
                    orig_qty, executed_qty, quote_qty, status, role,
                    fee_idr, tax_idr, cfx_fee_idr, is_exit, attempt,
                    created_at, updated_at, raw_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(client_order_id) DO UPDATE SET
                    position_id = COALESCE(excluded.position_id, orders.position_id),
                    exchange_order_id = COALESCE(excluded.exchange_order_id, orders.exchange_order_id),
                    full_order_id = COALESCE(excluded.full_order_id, orders.full_order_id),
                    executed_qty = excluded.executed_qty,
                    quote_qty = excluded.quote_qty,
                    status = excluded.status,
                    role = excluded.role,
                    fee_idr = excluded.fee_idr,
                    tax_idr = excluded.tax_idr,
                    cfx_fee_idr = excluded.cfx_fee_idr,
                    updated_at = excluded.updated_at,
                    raw_json = excluded.raw_json
                """,
                (
                    order.client_order_id,
                    self.mode,
                    order.position_id,
                    order.symbol,
                    order.exchange_order_id,
                    order.full_order_id,
                    order.side,
                    order.order_type,
                    order.time_in_force,
                    order.price,
                    order.orig_qty,
                    order.executed_qty,
                    order.quote_qty,
                    order.status,
                    order.role,
                    order.fee_idr,
                    order.tax_idr,
                    order.cfx_fee_idr,
                    int(order.is_exit),
                    order.attempt,
                    order.created_at,
                    order.updated_at,
                    safe_raw,
                ),
            )
            await conn.commit()

    async def get_open_orders(self) -> list[OrderRecord]:
        async with self._lock:
            conn = self._require_conn()
            cursor = await conn.execute(
                """
                SELECT * FROM orders
                WHERE status IN ('NEW', 'PARTIALLY_FILLED', 'PENDING')
                ORDER BY created_at ASC
                """
            )
            rows = await cursor.fetchall()
        return [
            OrderRecord(
                client_order_id=str(row["client_order_id"]),
                mode=row["mode"],
                position_id=str(row["position_id"]) if row["position_id"] is not None else None,
                symbol=str(row["symbol"]),
                exchange_order_id=(
                    str(row["exchange_order_id"]) if row["exchange_order_id"] is not None else None
                ),
                full_order_id=str(row["full_order_id"]) if row["full_order_id"] is not None else None,
                side=str(row["side"]),
                order_type=str(row["order_type"]),
                time_in_force=str(row["time_in_force"]) if row["time_in_force"] is not None else None,
                price=float(row["price"]),
                orig_qty=float(row["orig_qty"]),
                executed_qty=float(row["executed_qty"]),
                quote_qty=float(row["quote_qty"]),
                status=str(row["status"]),
                role=str(row["role"]) if row["role"] is not None else None,
                fee_idr=float(row["fee_idr"]),
                tax_idr=float(row["tax_idr"]),
                cfx_fee_idr=float(row["cfx_fee_idr"]),
                is_exit=bool(row["is_exit"]),
                attempt=int(row["attempt"]),
                created_at=int(row["created_at"]),
                updated_at=int(row["updated_at"]),
                raw_json=str(row["raw_json"]),
            )
            for row in rows
        ]

    async def insert_trade(self, trade: TradeRecord) -> None:
        if trade.mode != self.mode:
            raise ModeMismatchError(
                f"trade mode {trade.mode!r} does not match db mode {self.mode!r}"
            )
        async with self._lock:
            conn = self._require_conn()
            await conn.execute(
                """
                INSERT OR REPLACE INTO trades (
                    trade_id, mode, position_id, symbol, entry_order_id, exit_order_id,
                    entry_price, exit_price, qty, gross_pnl_idr, total_fee_idr,
                    total_tax_idr, total_cfx_fee_idr, net_pnl_idr, r_multiple,
                    entry_role, exit_role, close_reason, opened_at, closed_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    trade.trade_id,
                    self.mode,
                    trade.position_id,
                    trade.symbol,
                    trade.entry_order_id,
                    trade.exit_order_id,
                    trade.entry_price,
                    trade.exit_price,
                    trade.qty,
                    trade.gross_pnl_idr,
                    trade.total_fee_idr,
                    trade.total_tax_idr,
                    trade.total_cfx_fee_idr,
                    trade.net_pnl_idr,
                    trade.r_multiple,
                    trade.entry_role,
                    trade.exit_role,
                    trade.close_reason,
                    trade.opened_at,
                    trade.closed_at,
                ),
            )
            await conn.commit()

    async def get_trades(self, limit: int | None = None) -> list[TradeRecord]:
        async with self._lock:
            conn = self._require_conn()
            if limit is not None:
                safe_limit = max(1, int(limit))
                cursor = await conn.execute(
                    "SELECT * FROM trades ORDER BY closed_at DESC LIMIT ?",
                    (safe_limit,),
                )
            else:
                cursor = await conn.execute("SELECT * FROM trades ORDER BY closed_at ASC")
            rows = await cursor.fetchall()
        return [
            TradeRecord(
                trade_id=str(row["trade_id"]),
                mode=row["mode"],
                position_id=str(row["position_id"]),
                symbol=str(row["symbol"]),
                entry_order_id=str(row["entry_order_id"]),
                exit_order_id=str(row["exit_order_id"]),
                entry_price=float(row["entry_price"]),
                exit_price=float(row["exit_price"]),
                qty=float(row["qty"]),
                gross_pnl_idr=float(row["gross_pnl_idr"]),
                total_fee_idr=float(row["total_fee_idr"]),
                total_tax_idr=float(row["total_tax_idr"]),
                total_cfx_fee_idr=float(row["total_cfx_fee_idr"]),
                net_pnl_idr=float(row["net_pnl_idr"]),
                r_multiple=float(row["r_multiple"]),
                entry_role=str(row["entry_role"]),
                exit_role=str(row["exit_role"]),
                close_reason=str(row["close_reason"]),
                opened_at=int(row["opened_at"]),
                closed_at=int(row["closed_at"]),
            )
            for row in rows
        ]

    async def get_trades_since(self, since_ms: int) -> list[TradeRecord]:
        async with self._lock:
            conn = self._require_conn()
            cursor = await conn.execute(
                "SELECT * FROM trades WHERE closed_at >= ? ORDER BY closed_at ASC",
                (int(since_ms),),
            )
            rows = await cursor.fetchall()
        return [
            TradeRecord(
                trade_id=str(row["trade_id"]),
                mode=row["mode"],
                position_id=str(row["position_id"]),
                symbol=str(row["symbol"]),
                entry_order_id=str(row["entry_order_id"]),
                exit_order_id=str(row["exit_order_id"]),
                entry_price=float(row["entry_price"]),
                exit_price=float(row["exit_price"]),
                qty=float(row["qty"]),
                gross_pnl_idr=float(row["gross_pnl_idr"]),
                total_fee_idr=float(row["total_fee_idr"]),
                total_tax_idr=float(row["total_tax_idr"]),
                total_cfx_fee_idr=float(row["total_cfx_fee_idr"]),
                net_pnl_idr=float(row["net_pnl_idr"]),
                r_multiple=float(row["r_multiple"]),
                entry_role=str(row["entry_role"]),
                exit_role=str(row["exit_role"]),
                close_reason=str(row["close_reason"]),
                opened_at=int(row["opened_at"]),
                closed_at=int(row["closed_at"]),
            )
            for row in rows
        ]

    async def get_order_by_client_id(self, client_order_id: str) -> OrderRecord | None:
        async with self._lock:
            conn = self._require_conn()
            cursor = await conn.execute(
                "SELECT * FROM orders WHERE client_order_id = ?",
                (client_order_id,),
            )
            row = await cursor.fetchone()
        if row is None:
            return None
        return OrderRecord(
            client_order_id=str(row["client_order_id"]),
            mode=row["mode"],
            position_id=str(row["position_id"]) if row["position_id"] is not None else None,
            symbol=str(row["symbol"]),
            exchange_order_id=(
                str(row["exchange_order_id"]) if row["exchange_order_id"] is not None else None
            ),
            full_order_id=str(row["full_order_id"]) if row["full_order_id"] is not None else None,
            side=str(row["side"]),
            order_type=str(row["order_type"]),
            time_in_force=str(row["time_in_force"]) if row["time_in_force"] is not None else None,
            price=float(row["price"]),
            orig_qty=float(row["orig_qty"]),
            executed_qty=float(row["executed_qty"]),
            quote_qty=float(row["quote_qty"]),
            status=str(row["status"]),
            role=str(row["role"]) if row["role"] is not None else None,
            fee_idr=float(row["fee_idr"]),
            tax_idr=float(row["tax_idr"]),
            cfx_fee_idr=float(row["cfx_fee_idr"]),
            is_exit=bool(row["is_exit"]),
            attempt=int(row["attempt"]),
            created_at=int(row["created_at"]),
            updated_at=int(row["updated_at"]),
            raw_json=str(row["raw_json"]),
        )

    async def get_paper_balances(self) -> dict[str, tuple[Decimal, Decimal]]:
        if self.mode != "paper":
            raise ModeMismatchError("paper_balances is restricted to paper mode")
        async with self._lock:
            conn = self._require_conn()
            cursor = await conn.execute("SELECT asset, free, locked FROM paper_balances")
            rows = await cursor.fetchall()
        return {
            str(row["asset"]).upper(): (Decimal(str(row["free"])), Decimal(str(row["locked"])))
            for row in rows
        }

    async def save_paper_balances(
        self, balances: dict[str, tuple[Decimal, Decimal]]
    ) -> None:
        if self.mode != "paper":
            raise ModeMismatchError("paper_balances is restricted to paper mode")
        now_ms = int(time.time() * 1000)
        async with self._lock:
            conn = self._require_conn()
            await conn.execute("DELETE FROM paper_balances")
            for asset, (free, locked) in balances.items():
                if free == Decimal("0") and locked == Decimal("0") and asset.upper() != "IDR":
                    continue
                await conn.execute(
                    """
                    INSERT INTO paper_balances (asset, free, locked, updated_at)
                    VALUES (?, ?, ?, ?)
                    """,
                    (asset.upper(), str(free), str(locked), now_ms),
                )
            await conn.commit()

    def _row_to_order(self, row: aiosqlite.Row) -> OrderRecord:
        return OrderRecord(
            client_order_id=str(row["client_order_id"]),
            mode=row["mode"],
            position_id=str(row["position_id"]) if row["position_id"] is not None else None,
            symbol=str(row["symbol"]),
            exchange_order_id=(
                str(row["exchange_order_id"]) if row["exchange_order_id"] is not None else None
            ),
            full_order_id=str(row["full_order_id"]) if row["full_order_id"] is not None else None,
            side=str(row["side"]),
            order_type=str(row["order_type"]),
            time_in_force=str(row["time_in_force"]) if row["time_in_force"] is not None else None,
            price=float(row["price"]),
            orig_qty=float(row["orig_qty"]),
            executed_qty=float(row["executed_qty"]),
            quote_qty=float(row["quote_qty"]),
            status=str(row["status"]),
            role=str(row["role"]) if row["role"] is not None else None,
            fee_idr=float(row["fee_idr"]),
            tax_idr=float(row["tax_idr"]),
            cfx_fee_idr=float(row["cfx_fee_idr"]),
            is_exit=bool(row["is_exit"]),
            attempt=int(row["attempt"]),
            created_at=int(row["created_at"]),
            updated_at=int(row["updated_at"]),
            raw_json=str(row["raw_json"]),
        )

    async def get_all_orders(self, limit: int | None = None) -> list[OrderRecord]:
        async with self._lock:
            conn = self._require_conn()
            if limit is not None:
                safe_limit = max(1, int(limit))
                cursor = await conn.execute(
                    "SELECT * FROM orders ORDER BY created_at DESC LIMIT ?",
                    (safe_limit,),
                )
            else:
                cursor = await conn.execute("SELECT * FROM orders ORDER BY created_at ASC")
            rows = await cursor.fetchall()
        return [self._row_to_order(row) for row in rows]

    async def get_all_events(self, limit: int | None = None) -> list[EventRecord]:
        async with self._lock:
            conn = self._require_conn()
            if limit is not None:
                safe_limit = max(1, int(limit))
                cursor = await conn.execute(
                    """
                    SELECT id, mode, timestamp_ms, level, event, data_json
                    FROM events
                    ORDER BY id DESC
                    LIMIT ?
                    """,
                    (safe_limit,),
                )
            else:
                cursor = await conn.execute(
                    """
                    SELECT id, mode, timestamp_ms, level, event, data_json
                    FROM events
                    ORDER BY id ASC
                    """
                )
            rows = await cursor.fetchall()
        return [
            EventRecord(
                id=int(row["id"]),
                mode=row["mode"],
                timestamp_ms=int(row["timestamp_ms"]),
                level=str(row["level"]),
                event=str(row["event"]),
                data=json.loads(row["data_json"]),
            )
            for row in rows
        ]
