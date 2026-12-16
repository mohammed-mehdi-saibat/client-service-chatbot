import os
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import urlsplit


@dataclass(frozen=True)
class ChatConfig:
    url: str = "http://127.0.0.1:8000/v1"
    model: str = "support-qlora"
    temperature: float = 0
    max_tokens: int = 256
    timeout: float = 90
    history_turns: int = 3
    api_key: str = ""
    database: Path = Path("artifacts/chat/conversations.sqlite3")

    @classmethod
    def from_env(cls):
        config = cls(
            url=os.getenv("SUPPORT_API_URL", cls.url).rstrip("/"),
            model=os.getenv("SUPPORT_MODEL", cls.model),
            temperature=float(os.getenv("SUPPORT_TEMPERATURE", cls.temperature)),
            max_tokens=int(os.getenv("SUPPORT_MAX_TOKENS", cls.max_tokens)),
            timeout=float(os.getenv("SUPPORT_TIMEOUT", cls.timeout)),
            history_turns=int(os.getenv("SUPPORT_HISTORY_TURNS", cls.history_turns)),
            api_key=os.getenv("SUPPORT_API_KEY", ""),
            database=Path(os.getenv("SUPPORT_CHAT_DB", str(cls.database))),
        )
        parsed = urlsplit(config.url)
        if (parsed.scheme not in {"http", "https"} or not parsed.hostname
                or parsed.username or parsed.password or parsed.query or parsed.fragment
                or not config.model.strip() or not 0 <= config.temperature <= 2
                or config.max_tokens < 1 or not 0 < config.timeout <= 600 or config.history_turns < 0):
            raise ValueError("Invalid support chat settings. Check the SUPPORT_* environment variables.")
        return config
