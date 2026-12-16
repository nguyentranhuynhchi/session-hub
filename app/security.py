from __future__ import annotations

import hmac
import secrets
from pathlib import Path

from cryptography.fernet import Fernet, InvalidToken
from fastapi import HTTPException, Request, status

from app.config import Settings


class SecretBox:
    """Encrypts sensitive provider credentials (e.g., Kaggle API keys) at rest."""

    def __init__(self, settings: Settings) -> None:
        key_str = settings.encryption_key
        if not key_str:
            key_path: Path = settings.fernet_key_path
            if key_path.exists():
                key_str = key_path.read_text(encoding="utf-8").strip()
            else:
                key_str = Fernet.generate_key().decode("utf-8")
                key_path.write_text(key_str, encoding="utf-8")
                try:
                    key_path.chmod(0o600)
                except OSError:
                    pass
        self._fernet = Fernet(key_str.encode("utf-8"))

    def encrypt(self, plaintext: str) -> str:
        if not plaintext:
            return ""
        return self._fernet.encrypt(plaintext.encode("utf-8")).decode("utf-8")

    def decrypt(self, ciphertext: str) -> str:
        if not ciphertext:
            return ""
        try:
            return self._fernet.decrypt(ciphertext.encode("utf-8")).decode("utf-8")
        except InvalidToken as exc:
            raise ValueError(
                "Failed to decrypt credential. Check HUB_ENCRYPTION_KEY matches the key used to save it."
            ) from exc


def generate_worker_token() -> str:
    return f"cw_{secrets.token_urlsafe(24)}"


def extract_token_from_request(request: Request) -> str:
    auth_header = request.headers.get("authorization", "").strip()
    if auth_header.lower().startswith("bearer "):
        return auth_header[7:].strip()
    api_key_header = request.headers.get("x-hub-token", "").strip()
    if api_key_header:
        return api_key_header
    query_token = request.query_params.get("token", "").strip()
    if query_token:
        return query_token
    return ""


def extract_caller_user(request: Request) -> str:
    """Extract optional lightweight caller identity from header or query param (`&user=nguyen`)."""
    raw = (
        request.headers.get("x-hub-user", "").strip()
        or request.query_params.get("user", "").strip()
    )
    if not raw:
        return "anonymous"
    cleaned = "".join(ch for ch in raw if ch.isalnum() or ch in "._-@ ")[:48].strip()
    return cleaned or "anonymous"


def verify_hub_token(request: Request, settings: Settings) -> None:
    provided = extract_token_from_request(request)
    if not provided or not hmac.compare_digest(provided, settings.access_token):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Unauthorized: missing or invalid HUB_ACCESS_TOKEN.",
            headers={"WWW-Authenticate": "Bearer"},
        )
