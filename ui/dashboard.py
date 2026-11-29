from __future__ import annotations

import asyncio
import select
import sys
import time
from dataclasses import dataclass
from datetime import datetime
from typing import Any, Callable, Literal

from rich import box
from rich.console import Console, RenderableType
from rich.layout import Layout
from rich.live import Live
from rich.panel import Panel
from rich.table import Table
from rich.text import Text

from core.runtime import DashboardSnapshot, RuntimeCommand, TradingRuntime

try:
    import termios
    import tty
except ImportError:
    termios = None
    tty = None

PendingConfirmType = Literal[
    "none",
    "confirm_resume",
    "confirm_kill",
    "select_close_position",
    "confirm_close_single",
    "confirm_quit",
]


@dataclass
class DashboardUIState:
    pending_action: PendingConfirmType = "none"
    target_position_id: str | None = None
    target_symbol: str | None = None
    prompt_text: str = ""
    feedback_text: str = ""
    feedback_until_monotonic: float = 0.0


class DashboardController:
    def __init__(self, submit_command: Callable[[RuntimeCommand], None]) -> None:
        self._submit_command = submit_command
        self.state = DashboardUIState()

    def _set_feedback(self, message: str, duration_sec: float = 4.0) -> None:
        self.state.feedback_text = message
        self.state.feedback_until_monotonic = time.monotonic() + duration_sec

    def _clear_prompt(self) -> None:
        self.state.pending_action = "none"
        self.state.target_position_id = None
        self.state.target_symbol = None
        self.state.prompt_text = ""

    def active_feedback(self) -> str:
        if self.state.feedback_text and time.monotonic() <= self.state.feedback_until_monotonic:
            return self.state.feedback_text
        return ""

    def handle_key(self, raw_key: str, snapshot: DashboardSnapshot) -> bool:
        if not raw_key:
            return False
        key = raw_key[0]
        lower = key.lower()

        if self.state.pending_action == "confirm_resume":
            if lower == "y":
                self._clear_prompt()
                self._submit_command(RuntimeCommand("resume"))
                self._set_feedback("Permintaan resume entri dikirim.")
                return True
            if lower == "n" or key == "\x1b":
                self._clear_prompt()
                self._set_feedback("Resume dibatalkan.")
                return True
            return False

        if self.state.pending_action == "confirm_kill":
            if lower == "c":
                self._clear_prompt()
                self._submit_command(RuntimeCommand("kill_close_all"))
                self._set_feedback("KILL SWITCH AKTIF: halt + cancel order + tutup semua posisi!")
                return True
            if lower == "h":
                self._clear_prompt()
                self._submit_command(RuntimeCommand("kill_halt_only"))
                self._set_feedback("KILL SWITCH AKTIF: halt + cancel order (posisi dibiarkan).")
                return True
            if lower == "n" or key == "\x1b":
                self._clear_prompt()
                self._set_feedback("Kill switch dibatalkan.")
                return True
            return False

        if self.state.pending_action == "select_close_position":
            if key == "\x1b" or lower == "n":
                self._clear_prompt()
                self._set_feedback("Tutup manual dibatalkan.")
                return True
            if key.isdigit():
                idx = int(key) - 1
                if 0 <= idx < len(snapshot.positions):
                    pos = snapshot.positions[idx]
                    self.state.pending_action = "confirm_close_single"
                    self.state.target_position_id = pos.position_id
                    self.state.target_symbol = pos.symbol
                    self.state.prompt_text = (
                        f"KONFIRMASI tutup manual {pos.symbol} (qty={pos.remaining_qty:.6g})? [Y] Ya / [N/Esc] Batal"
                    )
                    return True
            self._set_feedback("Nomor posisi tidak valid.")
            return False

        if self.state.pending_action == "confirm_close_single":
            if lower == "y" and self.state.target_position_id is not None:
                pos_id = self.state.target_position_id
                sym = self.state.target_symbol or pos_id
                self._clear_prompt()
                self._submit_command(RuntimeCommand("manual_close", position_id=pos_id))
                self._set_feedback(f"Perintah tutup manual {sym} dikirim.")
                return True
            if lower == "n" or key == "\x1b":
                self._clear_prompt()
                self._set_feedback("Tutup manual dibatalkan.")
                return True
            return False

        if self.state.pending_action == "confirm_quit":
            if lower == "y":
                self._clear_prompt()
                self._submit_command(RuntimeCommand("quit"))
                self._set_feedback("Memulai clean shutdown...")
                return True
            if lower == "n" or key == "\x1b":
                self._clear_prompt()
                self._set_feedback("Keluar dibatalkan.")
                return True
            return False

        if lower == "p":
            if snapshot.killed:
                self._set_feedback("Bot dalam status KILLED. Mulai ulang untuk reset.")
                return False
            if snapshot.paused or snapshot.entries_halted:
                self.state.pending_action = "confirm_resume"
                self.state.prompt_text = "KONFIRMASI resume entri baru? [Y] Ya / [N/Esc] Batal"
                return True
            self._submit_command(RuntimeCommand("pause"))
            self._set_feedback("Bot di-PAUSE (entri baru dihentikan).")
            return True

        if lower == "k":
            self.state.pending_action = "confirm_kill"
            self.state.prompt_text = (
                "KILL SWITCH: [C] Halt+Cancel+Tutup Semua | [H] Halt+Cancel (Biarkan Posisi) | [N/Esc] Batal"
            )
            return True

        if lower == "x":
            if not snapshot.positions:
                self._set_feedback("Tidak ada posisi terbuka untuk ditutup.")
                return False
            if len(snapshot.positions) == 1:
                pos = snapshot.positions[0]
                self.state.pending_action = "confirm_close_single"
                self.state.target_position_id = pos.position_id
                self.state.target_symbol = pos.symbol
                self.state.prompt_text = (
                    f"KONFIRMASI tutup manual {pos.symbol} (qty={pos.remaining_qty:.6g})? [Y] Ya / [N/Esc] Batal"
                )
                return True
            max_choice = min(9, len(snapshot.positions))
            self.state.pending_action = "select_close_position"
            self.state.prompt_text = (
                f"Pilih nomor posisi [1-{max_choice}] untuk tutup manual, atau [Esc] batal"
            )
            return True

        if lower == "r":
            self._submit_command(RuntimeCommand("scan_now"))
            self._set_feedback("Scan pasar segera diminta.")
            return True

        if lower == "q":
            self.state.pending_action = "confirm_quit"
            self.state.prompt_text = "KONFIRMASI keluar & clean shutdown? [Y] Ya / [N/Esc] Batal"
            return True

        return False


class TerminalKeyReader:
    def __init__(self) -> None:
        self._fd: int | None = None
        self._old_attrs: list[Any] | None = None

    @property
    def is_active(self) -> bool:
        return self._fd is not None

    def __enter__(self) -> TerminalKeyReader:
        if termios is None or tty is None:
            return self
        try:
            if sys.stdin.isatty():
                fd = sys.stdin.fileno()
                old = termios.tcgetattr(fd)
                tty.setcbreak(fd)
                self._fd = fd
                self._old_attrs = old
        except Exception:
            self._fd = None
            self._old_attrs = None
        return self

    def __exit__(self, *_args: object) -> None:
        if self._fd is not None and self._old_attrs is not None and termios is not None:
            try:
                termios.tcsetattr(self._fd, termios.TCSADRAIN, self._old_attrs)
            except Exception:
                pass
        self._fd = None
        self._old_attrs = None

    def poll_keys(self, max_keys: int = 8) -> list[str]:
        if self._fd is None:
            return []
        keys: list[str] = []
        for _ in range(max_keys):
            ready, _, _ = select.select([self._fd], [], [], 0.0)
            if not ready:
                break
            ch = sys.stdin.read(1)
            if not ch:
                break
            keys.append(ch)
        return keys


def select_layout_tier(width: int, height: int) -> Literal["compact", "medium", "wide"]:
    if width < 95 or height < 26:
        return "compact"
    if width < 135 or height < 38:
        return "medium"
    return "wide"


def _fmt_idr(value: float) -> str:
    return f"Rp {value:,.0f}"


def _fmt_signed_idr(value: float) -> str:
    sign = "+" if value > 0 else ""
    return f"{sign}Rp {value:,.0f}"


def _fmt_price(value: float) -> str:
    if value >= 1000.0:
        return f"{value:,.0f}"
    if value >= 1.0:
        text = f"{value:,.2f}"
        if "." in text:
            text = text.rstrip("0").rstrip(".")
        return text
    return f"{value:.6f}".rstrip("0").rstrip(".")


def _build_header_panel(snapshot: DashboardSnapshot, compact: bool) -> Panel:
    if snapshot.mode == "live":
        banner_style = "bold white on red"
        border_style = "bright_red"
        mode_label = "MODE: LIVE TRADING (DANA NYATA)"
        sub_note = "PERINGATAN: SL/TP software aktif hanya selama bot berjalan!"
    else:
        banner_style = "bold white on grey23"
        border_style = "bright_black"
        mode_label = "MODE: PAPER TRADING (SIMULASI LIVE)"
        sub_note = "Simulasi orderbook live | Data DB & log terpisah dari LIVE"

    state_color = {
        "RUNNING": "bright_green",
        "PAUSED": "yellow",
        "HALTED": "bright_red",
        "KILLED": "bold white on red",
        "STALE_DATA": "bold yellow",
    }.get(snapshot.bot_state, "cyan")

    conn_color = "green" if snapshot.connection_status == "CONNECTED" else "bold red"
    text = Text()
    text.append(f" {mode_label} ", style=banner_style)
    text.append("  |  State: ")
    text.append(snapshot.bot_state, style=state_color)
    if snapshot.halt_reason:
        text.append(f" ({snapshot.halt_reason})", style="yellow")
    text.append("  |  Conn: ")
    text.append(snapshot.connection_status, style=conn_color)
    text.append(f" ({snapshot.latency_ms:.0f}ms, err={snapshot.consecutive_errors})")

    if snapshot.high_risk_warning:
        text.append(
            f"  |  RISIKO TINGGI ({snapshot.risk_pct_per_trade:.1f}%/trade)",
            style="bold yellow on red",
        )

    if not compact:
        text.append("\n")
        text.append(sub_note, style="italic")
        text.append("  |  Fee: cocokkan dengan Profil Indodax", style="yellow")
        if snapshot.stale_data:
            text.append("  |  DATA STALE!", style="bold red")
        if snapshot.last_error:
            text.append(f"  |  Err: {snapshot.last_error[:60]}", style="red")

    return Panel(text, box=box.ROUNDED, border_style=border_style)


def _build_portfolio_panel(snapshot: DashboardSnapshot, compact: bool) -> Panel:
    if compact:
        upnl_style = "green" if snapshot.unrealized_pnl_idr >= 0 else "red"
        rpnl_style = "green" if snapshot.session_realized_pnl_idr >= 0 else "red"
        m = snapshot.session_metrics
        txt = Text()
        txt.append(f"Eq: {_fmt_idr(snapshot.total_equity_idr)} | Free: {_fmt_idr(snapshot.free_idr)} | Pos: {_fmt_idr(snapshot.open_positions_value_idr)}\n")
        txt.append("uPnL: ")
        txt.append(_fmt_signed_idr(snapshot.unrealized_pnl_idr), style=upnl_style)
        txt.append(" | rPnL: ")
        txt.append(_fmt_signed_idr(snapshot.session_realized_pnl_idr), style=rpnl_style)
        txt.append(f" | T={m.total_trades} WR={m.winrate_pct:.0f}% DD={m.max_drawdown_pct:.1f}%")
        return Panel(txt, title="Portofolio", box=box.ROUNDED)

    grid = Table.grid(expand=True)
    grid.add_column(ratio=1)
    grid.add_column(justify="right", ratio=1)

    upnl_style = "green" if snapshot.unrealized_pnl_idr >= 0 else "red"
    rpnl_style = "green" if snapshot.session_realized_pnl_idr >= 0 else "red"

    grid.add_row("Total Ekuitas", f"[bold]{_fmt_idr(snapshot.total_equity_idr)}[/bold]")
    grid.add_row("IDR Free / Locked", f"{_fmt_idr(snapshot.free_idr)} / {_fmt_idr(snapshot.locked_idr)}")
    grid.add_row("Nilai Posisi", _fmt_idr(snapshot.open_positions_value_idr))
    grid.add_row("Unrealized PnL", f"[{upnl_style}]{_fmt_signed_idr(snapshot.unrealized_pnl_idr)}[/{upnl_style}]")
    grid.add_row("Realized PnL (Sesi)", f"[{rpnl_style}]{_fmt_signed_idr(snapshot.session_realized_pnl_idr)}[/{rpnl_style}]")

    m = snapshot.session_metrics
    if not snapshot.circuit_breaker_enabled:
        cb_txt = "OFF"
    elif not snapshot.circuit_breaker.allowed:
        cb_txt = f"TRIP ({snapshot.circuit_breaker.reason or 'halt'})"
    else:
        cb_txt = f"ON (loss={snapshot.circuit_breaker.daily_loss_pct:.2f}%)"
    grid.add_row(
        "Stats",
        f"T={m.total_trades} | WR={m.winrate_pct:.1f}% | AvgR={m.avg_r_multiple:.2f} | DD={m.max_drawdown_pct:.2f}%",
    )
    grid.add_row(
        "Fitur",
        f"FOMO={snapshot.anti_fomo_mode} | PTP={'ON' if snapshot.partial_tp_enabled else 'OFF'} | "
        f"TStop={'ON' if snapshot.time_stop_enabled else 'OFF'} | CB={cb_txt}",
    )
    grid.add_row(
        "Scan",
        f"Pair={snapshot.eligible_pairs}/{snapshot.total_idr_pairs} | "
        f"Retest={len(snapshot.pending_retest_symbols)} | CD={len(snapshot.cooldown_symbols)}",
    )

    return Panel(grid, title="Portofolio & Ringkasan", box=box.ROUNDED)


def _build_positions_panel(snapshot: DashboardSnapshot, max_rows: int, compact: bool) -> Panel:
    table = Table(
        expand=True,
        box=(None if compact else box.SIMPLE),
        pad_edge=False,
        padding=(0, 1),
    )
    table.add_column("Pair", style="bold", no_wrap=True)
    if not compact:
        table.add_column("Qty", justify="right", no_wrap=True)
    table.add_column("Entry", justify="right", no_wrap=True)
    table.add_column("Mark", justify="right", no_wrap=True)
    table.add_column("uPnL", justify="right", no_wrap=True)
    if not compact:
        table.add_column("SL", justify="right", no_wrap=True)
        table.add_column("TP", justify="right", no_wrap=True)
        table.add_column("BE", justify="center", no_wrap=True)
        table.add_column("Age", justify="right", no_wrap=True)

    shown = snapshot.positions[:max_rows]
    for idx, pos in enumerate(shown, start=1):
        pnl_color = "green" if pos.unrealized_pnl_idr >= 0 else "red"
        be_badge = "[green]BE[/green]" if pos.be_activated else "[dim]-[/dim]"
        upnl_str = (
            f"{pos.unrealized_pnl_idr:+,.0f} ({pos.unrealized_pnl_pct:+.1f}%)"
            if compact
            else f"{pos.unrealized_pnl_idr:+,.0f} ({pos.unrealized_pnl_pct:+.2f}%)"
        )
        pair_label = f"{idx}.{pos.symbol}"
        row = [pair_label]
        if not compact:
            row.append(f"{pos.remaining_qty:.4g}")
        row.extend(
            [
                _fmt_price(pos.entry_price),
                _fmt_price(pos.mark_price),
                f"[{pnl_color}]{upnl_str}[/{pnl_color}]",
            ]
        )
        if not compact:
            row.extend(
                [
                    _fmt_price(pos.sl_price),
                    _fmt_price(pos.tp_price),
                    be_badge,
                    f"{pos.held_minutes:.0f}m",
                ]
            )
        table.add_row(*row)

    if not shown:
        return Panel(
            Text("Belum ada posisi terbuka.", style="dim"),
            title="Posisi Aktif (0)",
            box=box.ROUNDED,
        )
    return Panel(table, title=f"Posisi Aktif ({len(snapshot.positions)})", box=box.ROUNDED)


def _build_pumps_panel(snapshot: DashboardSnapshot, max_rows: int, compact: bool) -> Panel:
    table = Table(
        expand=True,
        box=(None if compact else box.SIMPLE),
        pad_edge=False,
        padding=(0, 1),
    )
    short_chg_label = f"{snapshot.lookback_minutes}m%"
    table.add_column("Pair", style="bold", no_wrap=True, min_width=8)
    table.add_column("Last", justify="right", no_wrap=True, min_width=5)
    table.add_column("Score", justify="right", no_wrap=True, min_width=5)
    if not compact:
        table.add_column("Vol x", justify="right", no_wrap=True, min_width=5)
    table.add_column(short_chg_label, justify="right", no_wrap=True, min_width=6)
    table.add_column("24h%", justify="right", no_wrap=True, min_width=6)
    if not compact:
        table.add_column("R:R", justify="right", no_wrap=True, min_width=4)
    table.add_column("Status", no_wrap=True, overflow="ellipsis")

    for cand in snapshot.top_pumps[:max_rows]:
        status_limit = 14 if compact else 18
        status_txt = (
            "[green]SIGNAL_READY[/green]"
            if cand.signal_ready
            else f"[yellow]{(cand.rejection_reason or 'filtered')[:status_limit]}[/yellow]"
        )
        short_pct_txt = f"{cand.price_change_n_min_pct:+.1f}%"
        day_pct_txt = f"{cand.price_change_24h_pct:+.1f}%"
        row = [
            cand.symbol,
            _fmt_price(cand.last_price),
            f"{cand.pump_score:.1f}",
        ]
        if not compact:
            row.append(f"{cand.volume_spike_ratio:.2f}x")
        row.extend([short_pct_txt, day_pct_txt])
        if not compact:
            rr_txt = f"{cand.trade_plan.net_rr:.2f}" if cand.trade_plan else "-"
            row.append(rr_txt)
        row.append(status_txt)
        table.add_row(*row)

    if not snapshot.top_pumps:
        return Panel(
            Text("Menunggu hasil scan pump pasar IDR...", style="dim"),
            title="Pump Scanner (Tanpa Filter BTC)",
            box=box.ROUNDED,
        )
    return Panel(
        table,
        title=f"Pump Scanner Top ({snapshot.eligible_pairs}/{snapshot.total_idr_pairs})",
        box=box.ROUNDED,
    )


def _build_events_panel(snapshot: DashboardSnapshot, max_rows: int) -> Panel:
    txt = Text()
    items = list(reversed(snapshot.recent_events[-max_rows:]))
    for idx, ev in enumerate(items):
        if idx > 0:
            txt.append("\n")
        ts_raw = str(ev.get("timestamp") or "")
        ts_short = ts_raw[11:19] if len(ts_raw) >= 19 else ts_raw
        level = str(ev.get("level") or "INFO")
        name = str(ev.get("event") or "")
        data = ev.get("data") or {}
        color = {
            "CRITICAL": "bold red",
            "ERROR": "red",
            "WARNING": "yellow",
        }.get(level, "cyan")
        txt.append(f"[{ts_short} {level}]", style=color)
        txt.append(f" {name}")
        if isinstance(data, dict) and data:
            summary_bits = ", ".join(f"{k}={v}" for k, v in list(data.items())[:3])
            if summary_bits:
                txt.append(f": {summary_bits[:65]}")

    if not items:
        txt.append("Belum ada event tercatat.", style="dim")
    return Panel(txt, title="Log Event Terbaru", box=box.ROUNDED)


def _build_footer_panel(
    snapshot: DashboardSnapshot,
    controller: DashboardController,
    compact: bool = False,
) -> Panel:
    ui_state = controller.state
    if ui_state.pending_action != "none":
        txt = Text(f" {ui_state.prompt_text}", style="bold white on dark_red")
        return Panel(txt, box=box.ROUNDED, border_style="bright_red")

    if compact:
        pause_label = "[P]Resume" if (snapshot.paused or snapshot.entries_halted) else "[P]Pause"
        txt = Text(f" {pause_label} [K]Kill [X]Close [R]Scan [Q]Quit", style="bold")
    else:
        pause_label = "[P] Resume" if (snapshot.paused or snapshot.entries_halted) else "[P] Pause"
        txt = Text(
            f" {pause_label}  |  [K] Kill Switch  |  [X] Tutup Posisi  |  [R] Rescan  |  [Q] Keluar",
            style="bold",
        )
    fb = controller.active_feedback()
    if fb:
        txt.append(f"  >> {fb}", style="bold cyan")
    return Panel(txt, box=box.ROUNDED)


def render_dashboard(
    snapshot: DashboardSnapshot,
    controller: DashboardController,
    width: int,
    height: int,
) -> RenderableType:
    tier = select_layout_tier(width, height)

    if tier == "compact":
        layout = Layout()
        show_pumps = bool(snapshot.top_pumps) or not snapshot.positions
        max_pos = max(2, (height - 14) // (2 if show_pumps else 1))
        max_pump = max(2, (height - 14) // 2)
        sections: list[Layout] = [
            Layout(_build_header_panel(snapshot, compact=True), size=3),
            Layout(_build_portfolio_panel(snapshot, compact=True), size=4),
        ]
        if snapshot.positions:
            sections.append(
                Layout(_build_positions_panel(snapshot, max_rows=max_pos, compact=True), ratio=1)
            )
        if show_pumps:
            sections.append(
                Layout(_build_pumps_panel(snapshot, max_rows=max_pump, compact=True), ratio=1)
            )
        sections.extend(
            [
                Layout(_build_events_panel(snapshot, max_rows=1), size=3),
                Layout(_build_footer_panel(snapshot, controller, compact=True), size=3),
            ]
        )
        layout.split_column(*sections)
        return layout

    if tier == "medium":
        layout = Layout()
        top_row = Layout()
        top_row.split_row(
            Layout(_build_portfolio_panel(snapshot, compact=False), ratio=5),
            Layout(_build_positions_panel(snapshot, max_rows=6, compact=True), ratio=6),
        )
        bottom_row = Layout()
        bottom_row.split_row(
            Layout(_build_pumps_panel(snapshot, max_rows=8, compact=True), ratio=6),
            Layout(_build_events_panel(snapshot, max_rows=8), ratio=5),
        )
        layout.split_column(
            Layout(_build_header_panel(snapshot, compact=False), size=4),
            Layout(top_row, ratio=4),
            Layout(bottom_row, ratio=5),
            Layout(_build_footer_panel(snapshot, controller), size=3),
        )
        return layout

    layout = Layout()
    left_col = Layout()
    left_col.split_column(
        Layout(_build_portfolio_panel(snapshot, compact=False), size=11),
        Layout(_build_positions_panel(snapshot, max_rows=10, compact=False), ratio=1),
    )
    right_col = Layout()
    right_col.split_column(
        Layout(_build_pumps_panel(snapshot, max_rows=12, compact=False), ratio=3),
        Layout(_build_events_panel(snapshot, max_rows=12), ratio=2),
    )
    body = Layout()
    body.split_row(
        Layout(left_col, ratio=6),
        Layout(right_col, ratio=6),
    )
    layout.split_column(
        Layout(_build_header_panel(snapshot, compact=False), size=4),
        Layout(body, ratio=1),
        Layout(_build_footer_panel(snapshot, controller, compact=False), size=3),
    )
    return layout


class DashboardApp:
    def __init__(
        self,
        runtime: TradingRuntime,
        console: Console | None = None,
        refresh_hz: float | None = None,
    ) -> None:
        self.runtime = runtime
        self.console = console or Console()
        self.refresh_hz = refresh_hz or runtime.config.ui.refresh_hz
        self.controller = DashboardController(runtime.submit_command)

    async def run(self, max_cycles: int | None = None) -> None:
        render_interval = 1.0 / max(0.5, float(self.refresh_hz))
        runtime_task = asyncio.create_task(
            self.runtime.run_loop(max_cycles=max_cycles, tick_interval_sec=1.0)
        )

        with TerminalKeyReader() as key_reader:
            with Live(
                render_dashboard(
                    self.runtime.snapshot(),
                    self.controller,
                    self.console.size.width,
                    self.console.size.height,
                ),
                console=self.console,
                screen=True,
                auto_refresh=False,
            ) as live:
                last_render = time.monotonic()
                try:
                    while not runtime_task.done():
                        key_handled = False
                        for key in key_reader.poll_keys():
                            if self.controller.handle_key(key, self.runtime.snapshot()):
                                key_handled = True
                        now_mono = time.monotonic()
                        if key_handled or (now_mono - last_render) >= render_interval:
                            snap = self.runtime.snapshot()
                            live.update(
                                render_dashboard(
                                    snap,
                                    self.controller,
                                    self.console.size.width,
                                    self.console.size.height,
                                ),
                                refresh=True,
                            )
                            last_render = now_mono
                        await asyncio.sleep(min(0.1, render_interval))
                finally:
                    if not runtime_task.done():
                        self.runtime.shutdown_manager.request_shutdown("UI_EXIT")
                    await runtime_task
