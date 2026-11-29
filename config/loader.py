from __future__ import annotations

import os
from pathlib import Path

import yaml
from dotenv import dotenv_values
from pydantic import ValidationError

from config.validator import (
    BotConfig,
    ConfigValidationError,
    Credentials,
    SecretRedactor,
    TradingMode,
)

REPO_ROOT = Path(__file__).resolve().parent.parent


def _is_within_directory(path: Path, parent: Path) -> bool:
    try:
        path.resolve().relative_to(parent.resolve())
        return True
    except ValueError:
        return False


def resolve_config_path(config_path: str | Path | None = None) -> Path:
    if config_path is not None:
        return Path(config_path).expanduser().resolve()
    local_yaml = REPO_ROOT / "config" / "config.yaml"
    if local_yaml.exists():
        return local_yaml
    return REPO_ROOT / "config" / "config.example.yaml"


def resolve_data_root(config: BotConfig) -> Path:
    raw = Path(config.data_dir)
    if raw.is_absolute():
        return raw.resolve()
    return (REPO_ROOT / raw).resolve()


def load_config(config_path: str | Path | None = None) -> BotConfig:
    resolved = resolve_config_path(config_path)
    if not resolved.exists():
        raise ConfigValidationError(f"config file not found: {resolved}")
    try:
        raw_text = resolved.read_text(encoding="utf-8")
        loaded = yaml.safe_load(raw_text)
    except (OSError, yaml.YAMLError) as exc:
        raise ConfigValidationError(f"failed to parse config YAML: {exc}") from exc
    if loaded is None:
        loaded = {}
    if not isinstance(loaded, dict):
        raise ConfigValidationError("config root must be a YAML mapping")
    if "mode" in loaded:
        raise ConfigValidationError(
            "mode cannot be set in config file; pass --mode paper|live via CLI"
        )
    try:
        return BotConfig.model_validate(loaded)
    except ValidationError as exc:
        raise ConfigValidationError(f"invalid configuration: {exc}") from exc


def resolve_external_env_path(env_file: str | Path | None = None) -> Path | None:
    if env_file is not None:
        candidate = Path(env_file).expanduser().resolve()
        if _is_within_directory(candidate, REPO_ROOT):
            raise ConfigValidationError(
                f"refusing to read .env inside repository ({candidate}); place .env outside {REPO_ROOT}"
            )
        if not candidate.exists():
            raise ConfigValidationError(f"env file not found: {candidate}")
        return candidate

    env_override = os.environ.get("INDODAX_ENV_FILE", "").strip()
    if env_override:
        candidate = Path(env_override).expanduser().resolve()
        if _is_within_directory(candidate, REPO_ROOT):
            raise ConfigValidationError(
                f"refusing to read INDODAX_ENV_FILE inside repository ({candidate})"
            )
        if not candidate.exists():
            raise ConfigValidationError(f"INDODAX_ENV_FILE not found: {candidate}")
        return candidate

    # Never fall back to {git_root}/.env — secrets must live outside the clone.
    default_env = Path.home() / ".config" / "indodax-scalper" / ".env"
    resolved = default_env.expanduser().resolve()
    if resolved.exists() and not _is_within_directory(resolved, REPO_ROOT):
        return resolved
    return None


def load_credentials(
    mode: TradingMode,
    env_file: str | Path | None = None,
    redactor: SecretRedactor | None = None,
) -> Credentials | None:
    if mode == "paper":
        return None

    for forbidden_env in (REPO_ROOT / ".env", REPO_ROOT / "config" / ".env"):
        if forbidden_env.exists():
            raise ConfigValidationError(
                f"security violation: found .env inside repository ({forbidden_env}); move it outside {REPO_ROOT}"
            )

    api_key = os.environ.get("INDODAX_API_KEY", "").strip()
    api_secret = os.environ.get("INDODAX_API_SECRET", "").strip()

    external_env = resolve_external_env_path(env_file)
    if external_env is not None:
        parsed = dotenv_values(external_env)
        if not api_key:
            api_key = str(parsed.get("INDODAX_API_KEY") or "").strip()
        if not api_secret:
            api_secret = str(parsed.get("INDODAX_API_SECRET") or "").strip()

    if not api_key or not api_secret:
        raise ConfigValidationError(
            "missing INDODAX_API_KEY or INDODAX_API_SECRET for live mode; set env vars or external .env via INDODAX_ENV_FILE / --env-file"
        )

    try:
        creds = Credentials(api_key=api_key, api_secret=api_secret)
    except ValidationError as exc:
        raise ConfigValidationError("invalid API credentials format") from exc

    if redactor is not None:
        creds.register_with(redactor)
    return creds
