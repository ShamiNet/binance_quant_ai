from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from dotenv import load_dotenv

BASE_DIR = Path(__file__).resolve().parent.parent
load_dotenv(dotenv_path=BASE_DIR / ".env")


def _parse_bool(value: str | None, default: bool = True) -> bool:
    if value is None:
        return default
    return value.strip().lower() in {"1", "true", "yes", "on"}


@dataclass(frozen=True)
class Settings:
    base_dir: Path
    logs_dir: Path
    binance_api_key: str
    binance_api_secret: str
    binance_testnet: bool
    default_timeframe: str
    min_quote_volume_usdt: float
    top_symbols_limit: int
    binance_ws_base_url: str
    telegram_bot_token: str
    telegram_chat_id: str
    log_level: str


def load_settings() -> Settings:
    logs_dir = BASE_DIR / "logs"
    logs_dir.mkdir(parents=True, exist_ok=True)

    return Settings(
        base_dir=BASE_DIR,
        logs_dir=logs_dir,
        binance_api_key=os.getenv("BINANCE_API_KEY", "").strip(),
        binance_api_secret=os.getenv("BINANCE_API_SECRET", "").strip(),
        binance_testnet=_parse_bool(os.getenv("BINANCE_TESTNET"), default=True),
        default_timeframe=os.getenv("DEFAULT_TIMEFRAME", "1h").strip(),
        min_quote_volume_usdt=float(os.getenv("MIN_QUOTE_VOLUME_USDT", "20000000")),
        top_symbols_limit=int(os.getenv("TOP_SYMBOLS_LIMIT", "10")),
        binance_ws_base_url=os.getenv(
            "BINANCE_WS_BASE_URL", "wss://stream.binance.com:9443"
        ).rstrip("/"),
        telegram_bot_token=os.getenv("TELEGRAM_BOT_TOKEN", "").strip(),
        telegram_chat_id=os.getenv("TELEGRAM_CHAT_ID", "").strip(),
        log_level=os.getenv("LOG_LEVEL", "INFO").upper(),
    )


settings = load_settings()