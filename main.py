from __future__ import annotations

import argparse
import asyncio
import sys
from pathlib import Path
from typing import Literal

from rich import box
from rich.console import Console
from rich.panel import Panel
from rich.table import Table

from config import (
    BotConfig,
    ConfigValidationError,
    SecretRedactor,
    TradingMode,
    load_config,
    load_credentials,
    resolve_data_root,
)
from core import (
    CleanShutdownManager,
    CooldownTracker,
    ExecutionEngine,
    PositionManager,
    PumpScanner,
    ReconciliationReport,
    StartupReconciler,
    TradingClientProtocol,
    TradingRuntime,
)
from exchange import (
    IndodaxAPIError,
    IndodaxPrivateClient,
    IndodaxPublicClient,
    PaperTradingSimulator,
    PermissionSecurityError,
)
from storage import (
    DatabaseManager,
    EventLogger,
    ExportTarget,
    MarketDataRecorder,
    ModeMismatchError,
    PositionRecord,
    compute_performance_stats,
    export_csv_tables,
    resolve_mode_paths,
)
from ui import DashboardApp


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Indodax Spot Scalping Bot (IDR Pairs)")
    parser.add_argument(
        "--mode",
        choices=["paper", "live"],
        required=True,
        help="Execution mode: paper or live",
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=None,
        help="Path to YAML configuration file",
    )
    parser.add_argument(
        "--env-file",
        type=Path,
        default=None,
        help="Path to external .env file outside repository",
    )
    parser.add_argument(
        "--check-only",
        action="store_true",
        help="Run foundation and API connectivity checks then exit",
    )
    parser.add_argument(
        "--scan-once",
        action="store_true",
        help="Run one pump scanner, ATR strategy, and sizing pass then exit",
    )
    parser.add_argument(
        "--headless",
        action="store_true",
        help="Run trading loop without interactive terminal UI",
    )
    parser.add_argument(
        "--max-cycles",
        type=int,
        default=None,
        help="Optional cycle limit before clean shutdown",
    )
    parser.add_argument(
        "--stats",
        action="store_true",
        help="Print trading performance statistics and PnL per coin from DB then exit",
    )
    parser.add_argument(
        "--export-csv",
        choices=["all", "trades", "orders", "events", "equity"],
        default=None,
        help="Export database tables to CSV then exit",
    )
    parser.add_argument(
        "--export-dir",
        type=Path,
        default=None,
        help="Optional output directory for --export-csv (default: data/{mode}/exports)",
    )
    return parser.parse_args(argv)


def render_startup_banners(console: Console, mode: TradingMode, config: BotConfig) -> None:
    if mode == "live":
        console.print(
            Panel(
                "[bold white]MODE: LIVE TRADING (DANA NYATA)[/bold white]\n"
                "[yellow]PERINGATAN: SL dan TP dikelola oleh software. "
                "Jika bot mati/terputus, posisi terbuka berada tanpa pengawasan.[/yellow]",
                style="bold white on red",
                border_style="bright_red",
            )
        )
    else:
        console.print(
            Panel(
                "[bold]MODE: PAPER TRADING (SIMULASI DATA PASAR LIVE)[/bold]\n"
                "Tanpa API key privat. Order disimulasikan dari orderbook live.",
                style="white on grey23",
                border_style="bright_black",
            )
        )

    fee_table = Table(title="Konfigurasi Biaya & Pajak Aktif (IDR Market)")
    fee_table.add_column("Sisi / Peran", style="bold")
    fee_table.add_column("Service Fee", justify="right")
    fee_table.add_column("Pajak", justify="right")
    fee_table.add_column("Biaya Bursa / CFX", justify="right")
    fee_table.add_column("All-in Total", justify="right", style="cyan")
    for label, svc, tax, cfx, total in config.fee_config.summary_rows():
        fee_table.add_row(
            label,
            f"{svc * 100:.4f}%",
            f"{tax * 100:.4f}%",
            f"{cfx * 100:.4f}%",
            f"{total * 100:.4f}%",
        )
    console.print(fee_table)
    console.print(
        "[bold yellow]PERINGATAN FEE: cocokkan dengan menu Profil Indodax -> Pengaturan -> Biaya Trading.[/bold yellow]"
    )
    if config.strategy.risk_pct_per_trade >= config.strategy.high_risk_warning_pct:
        console.print(
            f"[bold red]PERINGATAN RISIKO: risk_pct_per_trade={config.strategy.risk_pct_per_trade:.2f}% "
            f">= {config.strategy.high_risk_warning_pct:.2f}% per trade.[/bold red]"
        )


def confirm_live_mode(console: Console) -> bool:
    try:
        answer = console.input(
            "[bold red]Ketik tepat kata LIVE untuk melanjutkan ke mode LIVE: [/bold red]"
        )
    except EOFError:
        return False
    return answer.strip() == "LIVE"


def prompt_reconciliation_mismatch(
    console: Console,
    report: ReconciliationReport,
) -> Literal["halt", "resume", "abort"]:
    table = Table(title="PERINGATAN REKONSILIASI STARTUP (MISMATCH)")
    table.add_column("Kategori", style="bold red")
    table.add_column("Pair")
    table.add_column("Detail")
    for item in report.mismatches:
        table.add_row(item.category, item.symbol, item.detail)
    console.print(table)
    console.print(
        "[bold yellow]Entri baru otomatis DIHENTIKAN (HALT) sampai diselesaikan.[/bold yellow]"
    )
    try:
        choice = console.input(
            "Pilih tindakan ([1] Tetap HALT entri baru, [2] Lanjutkan entri setelah cek manual, [3] Keluar): "
        ).strip()
    except EOFError:
        return "abort"
    if choice == "2":
        return "resume"
    if choice == "3":
        return "abort"
    return "halt"


def prompt_shutdown_open_positions(
    console: Console,
    open_positions: list[PositionRecord],
) -> Literal["close", "keep"]:
    console.print(
        f"[bold yellow]Terdapat {len(open_positions)} posisi terbuka saat shutdown:[/bold yellow]"
    )
    for pos in open_positions:
        console.print(
            f"  - {pos.symbol}: qty={pos.remaining_qty}, entry={pos.entry_price:,.4f}, sl={pos.sl_price:,.4f}, tp={pos.tp_price:,.4f}"
        )
    if not sys.stdin.isatty():
        console.print(
            "[bold red]Shutdown non-TTY/headless: menutup semua posisi terbuka "
            "(tidak meninggalkan posisi tanpa pengawasan).[/bold red]"
        )
        return "close"
    try:
        choice = console.input(
            "Tutup semua posisi sekarang ([C]lose) atau biarkan terbuka tanpa pengawasan ([K]eep)? [c/K]: "
        ).strip().lower()
    except EOFError:
        console.print(
            "[bold red]EOF pada prompt shutdown: menutup semua posisi terbuka "
            "(tidak default keep).[/bold red]"
        )
        return "close"
    if choice in {"c", "close"}:
        return "close"
    return "keep"


def render_stats_report(console: Console, mode: TradingMode, stats) -> None:
    summary = Table(title=f"Statistik Performa ({mode.upper()})")
    summary.add_column("Metrik", style="bold")
    summary.add_column("Nilai", justify="right")
    summary.add_row("Total Trades", str(stats.total_trades))
    summary.add_row("Menang / Kalah", f"{stats.wins} / {stats.losses}")
    summary.add_row("Winrate", f"{stats.winrate_pct:.2f}%")
    summary.add_row("Gross PnL", f"Rp {stats.gross_pnl_idr:,.2f}")
    summary.add_row("Total Service Fee", f"Rp {stats.total_fee_idr:,.2f}")
    summary.add_row("Total Pajak (PMK 50)", f"Rp {stats.total_tax_idr:,.2f}")
    summary.add_row("Total Biaya Bursa/CFX", f"Rp {stats.total_cfx_fee_idr:,.2f}")
    summary.add_row("Net PnL", f"Rp {stats.net_pnl_idr:,.2f}")
    summary.add_row("Expectancy / Trade", f"Rp {stats.expectancy_idr:,.2f}")
    summary.add_row("Avg R-Multiple", f"{stats.avg_r_multiple:.3f}R")
    summary.add_row(
        "Profit Factor",
        f"{stats.profit_factor:.3f}" if stats.profit_factor is not None else "N/A",
    )
    summary.add_row(
        "Max Drawdown",
        f"Rp {stats.max_drawdown_idr:,.2f} ({stats.max_drawdown_pct:.2f}%)",
    )
    console.print(summary)

    if stats.per_coin:
        coin_tbl = Table(title="PnL per Koin")
        coin_tbl.add_column("Pair", style="bold")
        coin_tbl.add_column("Trades", justify="right")
        coin_tbl.add_column("W/L", justify="right")
        coin_tbl.add_column("Winrate", justify="right")
        coin_tbl.add_column("Biaya+Pajak", justify="right")
        coin_tbl.add_column("Net PnL", justify="right")
        coin_tbl.add_column("Avg R", justify="right")
        for coin in stats.per_coin:
            coin_tbl.add_row(
                coin.symbol,
                str(coin.trades),
                f"{coin.wins}/{coin.losses}",
                f"{coin.winrate_pct:.1f}%",
                f"Rp {coin.total_costs_idr:,.0f}",
                f"Rp {coin.net_pnl_idr:,.0f}",
                f"{coin.avg_r_multiple:.2f}R",
            )
        console.print(coin_tbl)


async def run_readonly_cli_tools(
    console: Console,
    config: BotConfig,
    mode: TradingMode,
    redactor: SecretRedactor,
    show_stats: bool,
    export_target: ExportTarget | None,
    export_dir: Path | None,
) -> int:
    data_root = resolve_data_root(config)
    paths = resolve_mode_paths(data_root, mode)
    db = DatabaseManager(paths.db_path, mode=mode, redactor=redactor)
    try:
        await db.initialize()
        if show_stats:
            trades = await db.get_trades()
            snapshots = await db.get_equity_snapshots()
            stats = compute_performance_stats(
                mode=mode,
                trades=trades,
                equity_snapshots=snapshots,
                initial_equity_hint=(
                    config.paper_initial_equity_idr if mode == "paper" else 0.0
                ),
            )
            render_stats_report(console, mode, stats)
        if export_target is not None:
            target_dir = export_dir if export_dir is not None else (paths.base_dir / "exports")
            exported = await export_csv_tables(
                db=db,
                output_dir=target_dir,
                target=export_target,
                redactor=redactor,
            )
            for name, out_path in exported.items():
                console.print(f"[green]CSV exported ({name}):[/green] {out_path}")
        return 0
    except ModeMismatchError as exc:
        console.print(f"[bold red]Mode DB Mismatch:[/bold red] {redactor.redact(str(exc))}")
        return 1
    finally:
        await db.close()


async def run_foundation(args: argparse.Namespace) -> int:
    console = Console()
    mode: TradingMode = args.mode
    redactor = SecretRedactor()

    try:
        config = load_config(args.config)
    except ConfigValidationError as exc:
        console.print(f"[bold red]Config Error:[/bold red] {redactor.redact(str(exc))}")
        return 1

    if args.stats or args.export_csv is not None:
        return await run_readonly_cli_tools(
            console=console,
            config=config,
            mode=mode,
            redactor=redactor,
            show_stats=bool(args.stats),
            export_target=args.export_csv,
            export_dir=args.export_dir,
        )

    try:
        credentials = load_credentials(mode=mode, env_file=args.env_file, redactor=redactor)
    except ConfigValidationError as exc:
        console.print(f"[bold red]Credential Error:[/bold red] {redactor.redact(str(exc))}")
        return 1

    render_startup_banners(console, mode, config)

    if mode == "live":
        if not confirm_live_mode(console):
            console.print("[yellow]Konfirmasi LIVE dibatalkan oleh pengguna.[/yellow]")
            return 1

    data_root = resolve_data_root(config)
    paths = resolve_mode_paths(data_root, mode)

    db = DatabaseManager(paths.db_path, mode=mode, redactor=redactor)
    event_logger = EventLogger(
        mode=mode,
        log_path=paths.event_log_path,
        redactor=redactor,
        max_bytes=config.storage.log_max_bytes,
        backup_count=config.storage.log_backup_count,
    )

    public_client: IndodaxPublicClient | None = None
    private_client: IndodaxPrivateClient | None = None
    trading_client: TradingClientProtocol | None = None
    recorder = MarketDataRecorder(
        mode=mode,
        recorder_dir=paths.recorder_dir,
        config=config.recorder,
    )

    try:
        metadata = await db.initialize()
        event_logger.attach_db(db)

        public_client = IndodaxPublicClient(
            config=config.exchange,
            redactor=redactor,
            event_logger=event_logger,
        )
        server_time = await public_client.get_server_time()
        idr_pairs = await public_client.get_idr_pairs(only_tradable=True)
        pairs_by_symbol = {p.symbol: p for p in idr_pairs}

        startup_data: dict[str, object] = {
            "mode": mode,
            "db_path": str(paths.db_path),
            "schema_version": metadata.schema_version,
            "server_time_ms": server_time,
            "clock_offset_ms": public_client.server_time_offset_ms,
            "latency_ms": round(public_client.last_latency_ms, 2),
            "tradable_idr_pairs": len(idr_pairs),
        }

        if mode == "live":
            assert credentials is not None
            private_client = IndodaxPrivateClient(
                config=config.exchange,
                api_key=credentials.api_key.get_secret_value(),
                api_secret=credentials.api_secret.get_secret_value(),
                redactor=redactor,
                event_logger=event_logger,
                public_client=public_client,
            )
            await private_client.sync_server_time()
            account = await private_client.verify_permissions()
            trading_client = private_client
            idr_bal = account.balances.get("IDR")
            startup_data["uid"] = account.uid
            startup_data["idr_free"] = idr_bal.free if idr_bal else 0.0
            startup_data["idr_locked"] = idr_bal.locked if idr_bal else 0.0
            console.print(
                f"[green]Private API terverifikasi (uid={account.uid}, trade=True, withdraw=False, "
                f"IDR free={startup_data['idr_free']:,.0f}).[/green]"
            )
        else:
            simulator = PaperTradingSimulator(
                config=config,
                public_client=public_client,
                db=db,
                redactor=redactor,
                event_logger=event_logger,
            )
            account = await simulator.initialize()
            trading_client = simulator
            idr_bal = account.balances.get("IDR")
            startup_data["idr_free"] = idr_bal.free if idr_bal else config.paper_initial_equity_idr
            startup_data["idr_locked"] = idr_bal.locked if idr_bal else 0.0

        cooldowns = CooldownTracker()
        position_manager = PositionManager(
            config=config,
            mode=mode,
            db=db,
            event_logger=event_logger,
            cooldowns=cooldowns,
        )
        execution_engine = ExecutionEngine(
            config=config,
            mode=mode,
            public_client=public_client,
            trading_client=trading_client,
            db=db,
            position_manager=position_manager,
            redactor=redactor,
            event_logger=event_logger,
        )
        reconciler = StartupReconciler(
            config=config,
            mode=mode,
            trading_client=trading_client,
            db=db,
            position_manager=position_manager,
            redactor=redactor,
            event_logger=event_logger,
        )
        reconcile_report = await reconciler.reconcile(pairs_by_symbol)
        if not reconcile_report.matched:
            execution_engine.halt_entries("reconciliation_mismatch")
            if not args.check_only:
                decision = prompt_reconciliation_mismatch(console, reconcile_report)
                if decision == "abort":
                    return 1
                if decision == "resume":
                    execution_engine.resume_entries()
            else:
                console.print(
                    f"[bold red]Rekonsiliasi mismatch ({len(reconcile_report.mismatches)} item); entri baru HALT.[/bold red]"
                )
                return 1
        elif reconcile_report.untracked_balances:
            console.print(
                f"[yellow]Info saldo non-bot terdeteksi: {reconcile_report.untracked_balances}[/yellow]"
            )

        await event_logger.emit("INFO", "foundation_initialized", startup_data)
        console.print(
            f"[green]Sistem siap:[/green] mode={mode}, pair IDR aktif={len(idr_pairs)}, "
            f"posisi_terbuka={len(position_manager.open_positions_list())}, "
            f"latency={public_client.last_latency_ms:.1f}ms, db={paths.db_path}"
        )

        if args.scan_once:
            free_idr = float(startup_data.get("idr_free", 0.0))
            equity_idr = free_idr + float(startup_data.get("idr_locked", 0.0))

            scanner = PumpScanner(
                config=config,
                public_client=public_client,
                event_logger=event_logger,
            )
            summary = await scanner.scan_once(
                equity_idr=equity_idr,
                free_idr=free_idr,
                excluded_symbols=position_manager.open_symbols(),
            )
            scan_table = Table(
                title=(
                    f"Hasil Pump Scan ({summary.eligible_pairs}/{summary.total_idr_pairs} pair lolos awal, "
                    f"deep={summary.deep_scanned_pairs}, sinyal={len(summary.approved_signals)})"
                ),
                box=box.SIMPLE_HEAD,
                pad_edge=False,
                padding=(0, 1),
            )
            scan_table.add_column("Pair", style="bold", no_wrap=True, min_width=7)
            scan_table.add_column("Last", justify="right", no_wrap=True, min_width=6)
            scan_table.add_column("Score", justify="right", no_wrap=True, min_width=5)
            scan_table.add_column("Vol x", justify="right", no_wrap=True, min_width=5)
            scan_table.add_column(f"{config.scanner.lookback_minutes}m%", justify="right", no_wrap=True, min_width=7)
            scan_table.add_column("24h%", justify="right", no_wrap=True, min_width=7)
            scan_table.add_column("Sprd%", justify="right", no_wrap=True, min_width=5)
            scan_table.add_column("R:R", justify="right", no_wrap=True, min_width=4)
            scan_table.add_column("Status", min_width=12)
            for cand in summary.candidates:
                net_rr_txt = f"{cand.trade_plan.net_rr:.2f}" if cand.trade_plan else "-"
                status_txt = (
                    "[green]SIGNAL_READY[/green]"
                    if cand.signal_ready
                    else f"[yellow]{cand.rejection_reason or 'filtered'}[/yellow]"
                )
                last_txt = (
                    f"{cand.last_price:,.0f}"
                    if cand.last_price >= 100.0
                    else (f"{cand.last_price:,.2f}" if cand.last_price >= 1.0 else f"{cand.last_price:.4f}")
                )
                scan_table.add_row(
                    cand.symbol,
                    last_txt,
                    f"{cand.pump_score:.1f}",
                    f"{cand.volume_spike_ratio:.2f}x",
                    f"{cand.price_change_n_min_pct:+.2f}%",
                    f"{cand.price_change_24h_pct:+.2f}%",
                    f"{cand.spread_pct * 100:.2f}%",
                    net_rr_txt,
                    status_txt,
                )
            console.print(scan_table)
            if summary.errors:
                console.print(f"[yellow]Scan warnings: {len(summary.errors)}[/yellow]")
        elif not args.check_only:
            scanner = PumpScanner(
                config=config,
                public_client=public_client,
                event_logger=event_logger,
                cooldowns=cooldowns,
            )
            shutdown_mgr = CleanShutdownManager(
                execution_engine=execution_engine,
                position_manager=position_manager,
                trading_client=trading_client,
                event_logger=event_logger,
            )
            shutdown_mgr.install_signal_handlers()
            runtime = TradingRuntime(
                config=config,
                mode=mode,
                public_client=public_client,
                trading_client=trading_client,
                db=db,
                scanner=scanner,
                position_manager=position_manager,
                execution_engine=execution_engine,
                shutdown_manager=shutdown_mgr,
                pairs_by_symbol=pairs_by_symbol,
                event_logger=event_logger,
                redactor=redactor,
                recorder=recorder,
            )
            if args.headless:
                await runtime.run_loop(max_cycles=args.max_cycles)
            else:
                app = DashboardApp(runtime=runtime, console=console)
                await app.run(max_cycles=args.max_cycles)

            shutdown_mgr.request_shutdown("LOOP_EXITED")
            await runtime.wait_active_entry()

            def _shutdown_prompt(pos_list: list[PositionRecord]) -> Literal["close", "keep"]:
                if args.headless or not sys.stdin.isatty():
                    console.print(
                        f"[bold red]Shutdown non-interaktif: menutup {len(pos_list)} posisi terbuka "
                        "(tidak meninggalkan posisi tanpa pengawasan).[/bold red]"
                    )
                    return "close"
                return prompt_shutdown_open_positions(console, pos_list)

            sd_report = await shutdown_mgr.execute_shutdown(
                pairs_by_symbol=runtime.pairs_by_symbol,
                prompt_open_positions=_shutdown_prompt,
            )
            console.print(
                f"[cyan]Shutdown selesai:[/cyan] cancel_orders={sd_report.canceled_open_orders}, "
                f"closed={sd_report.closed_positions}, kept_open={sd_report.kept_open_positions}"
            )
        return 0
    except ModeMismatchError as exc:
        msg = redactor.redact(str(exc))
        event_logger.log_sync("CRITICAL", "mode_mismatch", {"error": msg})
        console.print(f"[bold red]Mode DB Mismatch:[/bold red] {msg}")
        return 1
    except PermissionSecurityError as exc:
        msg = redactor.redact(str(exc))
        await event_logger.emit("CRITICAL", "permission_security_error", {"error": msg})
        console.print(f"[bold red]Security Permission Error:[/bold red] {msg}")
        return 1
    except IndodaxAPIError as exc:
        msg = redactor.redact(str(exc))
        await event_logger.emit("ERROR", "exchange_connection_error", {"error": msg})
        console.print(f"[bold red]Exchange API Error:[/bold red] {msg}")
        return 1
    finally:
        recorder.close()
        if private_client is not None:
            await private_client.close()
        if public_client is not None:
            await public_client.close()
        await db.close()
        event_logger.close()


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    return asyncio.run(run_foundation(args))


if __name__ == "__main__":
    sys.exit(main())
