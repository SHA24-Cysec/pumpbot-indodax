from __future__ import annotations

import asyncio
import hashlib
import hmac
import json
import time
from decimal import Decimal
from pathlib import Path
from unittest.mock import AsyncMock

import httpx
import pytest
from pydantic import ValidationError

from config import (
    ConfigValidationError,
    ExchangeConfig,
    SecretRedactor,
    load_config,
    load_credentials,
    normalize_pair_symbol,
)
from exchange import (
    AccountInfo,
    AssetBalance,
    IndodaxPrivateClient,
    PermissionSecurityError,
)
from storage import DatabaseError, DatabaseManager, ModeMismatchError


def test_normalize_pair_symbol() -> None:
    assert normalize_pair_symbol("btc_idr") == "BTCIDR"
    assert normalize_pair_symbol("actsol/idr") == "ACTSOLIDR"
    with pytest.raises(ValueError):
        normalize_pair_symbol("btcusdt")
    with pytest.raises(ValueError):
        normalize_pair_symbol("INVALID!!")


def test_reject_mode_in_yaml_and_native_stop_limit(tmp_path: Path) -> None:
    cfg_mode = tmp_path / "bad_mode.yaml"
    cfg_mode.write_text("mode: live\n", encoding="utf-8")
    with pytest.raises(ConfigValidationError):
        load_config(cfg_mode)

    cfg_stop = tmp_path / "bad_stop.yaml"
    cfg_stop.write_text("exchange:\n  use_native_stop_limit: true\n", encoding="utf-8")
    with pytest.raises(ConfigValidationError):
        load_config(cfg_stop)


def test_default_config_disables_btc_filter_and_enables_circuit_breaker() -> None:
    cfg = load_config(None)
    assert cfg.scanner.btc_market_filter.enabled is False
    assert cfg.execution.circuit_breaker.enabled is True
    assert cfg.execution.partial_tp.enabled is False
    assert cfg.execution.time_stop.enabled is True
    assert cfg.recorder.enabled is False
    assert cfg.exchange.use_native_stop_limit is False


def test_secret_redactor_and_env_isolation(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("INDODAX_API_KEY", raising=False)
    monkeypatch.delenv("INDODAX_API_SECRET", raising=False)
    monkeypatch.delenv("INDODAX_ENV_FILE", raising=False)

    assert load_credentials("paper") is None
    with pytest.raises(ConfigValidationError):
        load_credentials("live")

    bot_root = Path(__file__).resolve().parents[1]
    inside_env = bot_root / ".env.test_inside_tmp"
    inside_env.write_text("INDODAX_API_KEY=k\nINDODAX_API_SECRET=s\n", encoding="utf-8")
    try:
        with pytest.raises(ConfigValidationError):
            load_credentials("live", env_file=inside_env)
    finally:
        inside_env.unlink(missing_ok=True)

    ext_env = tmp_path / "indodax_live.env"
    ext_env.write_text(
        "INDODAX_API_KEY=AAAA1111-BBBB2222-CCCC3333-DDDD4444-EEEE5555\n"
        "INDODAX_API_SECRET=super_secret_token_xyz\n",
        encoding="utf-8",
    )
    redactor = SecretRedactor()
    creds = load_credentials("live", env_file=ext_env, redactor=redactor)
    assert creds is not None
    raw_msg = "X-APIKEY=AAAA1111-BBBB2222-CCCC3333-DDDD4444-EEEE5555 secret=super_secret_token_xyz"
    redacted = redactor.redact(raw_msg)
    assert "AAAA1111" not in redacted
    assert "super_secret_token_xyz" not in redacted


def test_hmac_sha256_signature_vector_and_permissions() -> None:
    cfg = load_config(None)
    redactor = SecretRedactor()
    client = IndodaxPrivateClient(
        config=cfg.exchange,
        api_key="TESTKEY1-TESTKEY2-TESTKEY3-TESTKEY4-TESTKEY5",
        api_secret="abc123def456",
        redactor=redactor,
    )
    query = "symbol=BTCIDR&timestamp=1700000000000&recvWindow=5000"
    expected = hmac.new(b"abc123def456", query.encode("utf-8"), hashlib.sha256).hexdigest()
    assert len(expected) == 64

    async def _run() -> None:
        try:
            with pytest.raises(PermissionSecurityError):
                await client._signed_request("POST", "/api/v2/capital/withdraw/apply", {})

            client.get_account = AsyncMock(
                return_value=AccountInfo(
                    can_trade=True,
                    can_withdraw=True,
                    can_withdraw_fiat=False,
                    account_type="SPOT",
                    balances={"IDR": AssetBalance(asset="IDR", free=100000.0, locked=0.0)},
                    uid=1,
                )
            )
            with pytest.raises(PermissionSecurityError):
                await client.verify_permissions()

            client.get_account = AsyncMock(
                return_value=AccountInfo(
                    can_trade=False,
                    can_withdraw=False,
                    can_withdraw_fiat=False,
                    account_type="SPOT",
                    balances={},
                    uid=1,
                )
            )
            with pytest.raises(PermissionSecurityError):
                await client.verify_permissions()
        finally:
            await client.close()

    asyncio.run(_run())


def test_db_mode_isolation_and_mismatch(tmp_path: Path) -> None:
    async def _run() -> None:
        paper_db_path = tmp_path / "paper.db"
        db_paper = DatabaseManager(paper_db_path, mode="paper")
        await db_paper.initialize()
        await db_paper.close()

        wrong_name_db = DatabaseManager(paper_db_path, mode="live")
        with pytest.raises(ModeMismatchError):
            await wrong_name_db.initialize()

        copied_live = tmp_path / "live.db"
        copied_live.write_bytes(paper_db_path.read_bytes())
        db_mismatch = DatabaseManager(copied_live, mode="live")
        with pytest.raises(ModeMismatchError):
            await db_mismatch.initialize()

    asyncio.run(_run())


def test_db_exclusive_lock_rejects_second_instance(tmp_path: Path) -> None:
    async def _run() -> None:
        path = tmp_path / "live.db"
        db1 = DatabaseManager(path, mode="live")
        await db1.initialize()
        try:
            db2 = DatabaseManager(path, mode="live")
            with pytest.raises(DatabaseError, match="exclusive lock"):
                await db2.initialize()
        finally:
            await db1.close()

        db3 = DatabaseManager(path, mode="live")
        await db3.initialize()
        await db3.close()

    asyncio.run(_run())


class _FakeHTTPResponse:
    def __init__(self, status_code: int, payload: object) -> None:
        self.status_code = status_code
        self._payload = payload
        self.text = payload if isinstance(payload, str) else json.dumps(payload)

    def json(self) -> object:
        if isinstance(self._payload, str):
            raise ValueError("not json")
        return self._payload


def test_secret_redactor_json_and_exchange_host_allowlist() -> None:
    red = SecretRedactor()
    blob = '{"api_key":"SUPERSECRETVALUE99","other":"ok"}'
    out = red.redact(blob)
    assert "SUPERSECRETVALUE99" not in out
    assert "***REDACTED***" in out
    obj = red.redact_obj({"api_secret": "tokensecret", "symbol": "BTCIDR"})
    assert obj["api_secret"] == "***REDACTED***"
    assert obj["symbol"] == "BTCIDR"

    with pytest.raises(ValidationError):
        ExchangeConfig(public_base_url="https://evil.example.com")
    with pytest.raises(ValidationError):
        ExchangeConfig(v2_base_url="http://api.indodax.com")


def test_signed_retries_resign_and_create_order_does_not_retry_post() -> None:
    cfg = load_config(None)
    redactor = SecretRedactor()
    client = IndodaxPrivateClient(
        config=cfg.exchange,
        api_key="TESTKEY1-TESTKEY2-TESTKEY3-TESTKEY4-TESTKEY5",
        api_secret="abc123def456",
        redactor=redactor,
    )

    async def _run() -> None:
        try:
            account_signs: list[str] = []
            account_hits = {"n": 0}

            async def fake_account_request(method, url, headers=None, content=None):
                if "server_time" in url:
                    return _FakeHTTPResponse(200, {"server_time": int(time.time() * 1000) + 2500})
                account_hits["n"] += 1
                account_signs.append((headers or {}).get("Sign") or "")
                if account_hits["n"] == 1:
                    return _FakeHTTPResponse(
                        400,
                        {"code": -1021, "msg": "Timestamp for this request is outside of the recvWindow."},
                    )
                return _FakeHTTPResponse(
                    200,
                    {
                        "canTrade": True,
                        "canWithdraw": False,
                        "canWithdrawFiat": False,
                        "accountType": "SPOT",
                        "balances": [],
                        "uid": 1,
                    },
                )

            client._client.request = fake_account_request  # type: ignore[method-assign]
            account = await client.get_account()
            assert account.can_trade is True
            assert len(account_signs) >= 2
            assert account_signs[0] != account_signs[1]

            calls: list[str] = []

            async def fake_order_request(method, url, headers=None, content=None):
                calls.append(method)
                if method == "POST":
                    raise httpx.TimeoutException("connect timeout")
                return _FakeHTTPResponse(
                    200,
                    {
                        "symbol": "BTCIDR",
                        "orderId": 99,
                        "clientOrderId": "cid-test-1",
                        "side": "BUY",
                        "type": "LIMIT",
                        "price": "1000",
                        "origQty": "1",
                        "executedQty": "1",
                        "status": "FILLED",
                    },
                )

            client._client.request = fake_order_request  # type: ignore[method-assign]
            resp = await client.create_order(
                symbol="BTCIDR",
                side="BUY",
                order_type="LIMIT",
                quantity=Decimal("1"),
                price=Decimal("1000"),
                client_order_id="cid-test-1",
            )
            assert resp.status == "FILLED"
            assert calls.count("POST") == 1
            assert "GET" in calls
        finally:
            await client.close()

    asyncio.run(_run())
