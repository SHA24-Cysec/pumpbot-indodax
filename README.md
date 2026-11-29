# Indodax Spot Scalping Bot (IDR Pairs)

Bot trading scalping spot Indodax (long-only, seluruh pair IDR) berbasis Python 3.11+, `asyncio`, `SQLite`, dan `Rich`.

## Referensi Dokumentasi Resmi Indodax

- **INDODAX Trade API 2.0 (Public & Private)**: v2.0 (`https://github.com/btcid/indodax-official-api-docs`, commit terakhir 2026-11-10).
- **Public REST API & TradingView History**: (`https://github.com/btcid/indodax-official-api-docs/blob/master/Public-RestAPI.md`).
- **Struktur Biaya & Pajak (berlaku 25 November 2026)**: PMK No. 50 Tahun 2025 & Penyesuaian Biaya Bursa ICEx (`https://blog.indodax.com/en_US/informasi-biaya-bursa/`, `https://help.indodax.com/hc/en-us/articles/4416646599705-Details-of-Transaction-Fees-on-INDODAX`).
  - Default `fee_config` (Mode PRO IDR): BUY Maker `0.1111%`, BUY Taker `0.2111%`, SELL Maker `0.3211%`, SELL Taker `0.4211%` (Service + PPh 0.21% jual + Biaya Bursa `0.0111%`).
  - **Wajib cocokkan** nilai di `fee_config` dengan menu **Profil Indodax -> Pengaturan -> Biaya Trading** akun Anda.
- **Stop-Limit Native Tidak Didukung**: `POST /api/v2/order` TAPI v2 hanya mendukung `LIMIT` (`GTC`/`MOC`) dan `MARKET` (`FOK`). `STOP_LIMIT` ditolak (`-1130 stop_limit_not_available`), sehingga SL dan TP wajib dikelola oleh software.

## Arsitektur Modul

- `config/`: `config.example.yaml`, `.env.example`, loader, dan validator Pydantic (`BotConfig`, `SecretRedactor`).
- `core/`:
  - `scanner.py`: multi-stage pump scanner seluruh pair IDR (tanpa filter BTC) dengan mode default `24h` (`min_24h_change_pct: 3.0`) untuk entry langsung pada seluruh koin yang sedang pump 24 jam, opsi mode `short_term`, filter likuiditas/spread/kedalaman orderbook, opsi anti-FOMO (`off`/`reject`/`retest`), dan cooldown SL per koin.
  - `strategy.py`: Wilder ATR, entry limit `MOC` di dekat bid, SL/TP berbasis ATR, validasi net R:R pasca biaya/pajak/spread, dan kalkulator `BE+costs`.
  - `risk.py`: position sizing berbasis `risk%` ekuitas (`equity * risk% / SL distance`), clamping saldo `free_idr` + fee, pembulatan `quantity_increment` & min order.
  - `position_manager.py`: manajemen posisi aktif (software SL/TP, aktivasi BE+costs setelah `high >= entry + 1R`, partial TP opsional, time stop, circuit breaker opsional).
  - `execution.py`: limit entry dengan timeout/cancel-replace + chase guard + partial fill aktual, exit SL (`market` / `aggressive_limit`) + slippage guard & retry, rekonsiliasi startup, dan clean shutdown.
  - `runtime.py`: loop eksekusi non-blocking, auto-reconnect, dan ringkasan metrik sesi.
- `exchange/`: `indodax_client.py` (HMAC-SHA256, rate limiter sliding-window, backoff+jitter) dan `paper_simulator.py` (simulasi orderbook & trade live tanpa fill mid/close ideal).
- `storage/`: `db.py` (SQLite WAL terpisah `paper.db` / `live.db` dengan validasi mode), `event_logger.py` (JSON-lines rotating log dengan redaksi rahasia), `analytics.py` (statistik & ekspor CSV), dan `recorder.py` (perekam data pasar per mode opsional, default off).
- `ui/`: `dashboard.py` (dashboard terminal Rich adaptif terhadap ukuran terminal, baca state 1-arah, kontrol keyboard terkonfirmasi).

## Keamanan & Pemisahan Mode

- Mode wajib dipilih secara eksplisit lewat `--mode paper` atau `--mode live` (tidak ada default diam-diam ke `live`).
- Mode `paper` memakai data publik live tanpa API key, menyimpan database di `data/paper/paper.db` dan log di `data/paper/events_paper.log`.
- Mode `live` membaca `INDODAX_API_KEY` dan `INDODAX_API_SECRET` dari environment variable atau file `.env` **di luar repositori** (`--env-file /path/ke/luar/.env` atau `INDODAX_ENV_FILE`), wajib mengetik `LIVE` saat startup, dan memverifikasi `canTrade=True`, `canWithdraw=False`, `canWithdrawFiat=False`.
- File `.env` di dalam folder repo atau `config/` ditolak oleh loader. Semua query SQL memakai parameterisasi, dan seluruh kredensial diredaksi di log maupun UI.
- **Peringatan Mode Live**: SL/TP dijalankan oleh software. Jika proses bot berhenti atau koneksi terputus, posisi terbuka tidak diawasi otomatis.

## Cara Menjalankan

```bash
pip install -r requirements.txt

# 1. Cek fondasi, koneksi API publik, & rekonsiliasi awal (paper)
python3 main.py --mode paper --check-only

# 2. Uji satu siklus pump scanner & strategi ATR
python3 main.py --mode paper --scan-once

# 3. Jalankan dashboard interaktif mode paper
python3 main.py --mode paper

# 4. Jalankan mode live dengan .env di luar repo
python3 main.py --mode live --env-file ~/.config/indodax-scalper/.env

# 5. Statistik performa & ekspor CSV per mode
python3 main.py --mode paper --stats
python3 main.py --mode paper --export-csv all

# 6. Jalankan unit test kritis
python3 -m pytest tests -v
```

## Kontrol Keyboard Dashboard

- `[P]` Pause entri baru / Resume (butuh konfirmasi `[Y]`).
- `[K]` Kill Switch dengan konfirmasi: `[C]` halt + cancel order + tutup semua posisi, `[H]` halt + cancel order (biarkan posisi), atau `[N/Esc]` batal.
- `[X]` Tutup manual posisi terbuka (pemilihan nomor & konfirmasi `[Y]`).
- `[R]` Paksa scan ulang pasar segera.
- `[Q]` Keluar dengan clean shutdown (membatalkan order pending dan menanyakan tutup vs biarkan posisi terbuka).
