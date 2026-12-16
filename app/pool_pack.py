from __future__ import annotations

import base64
import json
import os
from typing import Any

from cryptography.fernet import Fernet, InvalidToken
from cryptography.hazmat.primitives import hashes
from cryptography.hazmat.primitives.kdf.pbkdf2 import PBKDF2HMAC

from app.db import HubDatabase
from app.schemas import SessionCreate, SessionUpdate

PACK_FORMAT = "session-hub-pack-v1"
_PBKDF2_ITERATIONS = 390_000


def _derive_fernet(password: str, salt: bytes) -> Fernet:
    kdf = PBKDF2HMAC(
        algorithm=hashes.SHA256(),
        length=32,
        salt=salt,
        iterations=_PBKDF2_ITERATIONS,
    )
    key = base64.urlsafe_b64encode(kdf.derive(password.encode("utf-8")))
    return Fernet(key)


def export_pool_pack(db: HubDatabase, password: str) -> dict[str, Any]:
    """Export all non-demo accounts (with decrypted secrets re-encrypted under `password`)."""
    pwd = (password or "").strip()
    if len(pwd) < 4:
        raise ValueError("Password must be at least 4 characters.")

    accounts: list[dict[str, Any]] = []
    for s in db.list_sessions():
        if s.is_demo:
            continue
        rec = db.get_session_secret_record(s.name)
        if not rec:
            continue
        accounts.append(
            {
                "name": rec["name"],
                "provider": rec["provider"],
                "identity": rec["identity"],
                "api_key": rec.get("api_key") or None,
                "max_concurrent": int(rec.get("max_concurrent") or 2),
                "competition_slug": rec.get("competition_slug"),
                "description": rec.get("description") or "",
            }
        )

    salt = os.urandom(16)
    fernet = _derive_fernet(pwd, salt)
    plaintext = json.dumps({"accounts": accounts}).encode("utf-8")
    ciphertext = fernet.encrypt(plaintext).decode("utf-8")

    return {
        "format": PACK_FORMAT,
        "salt": base64.b64encode(salt).decode("ascii"),
        "count": len(accounts),
        "ciphertext": ciphertext,
    }


def import_pool_pack(
    db: HubDatabase, pack: dict[str, Any], password: str, overwrite: bool = False
) -> dict[str, Any]:
    """Decrypt a `.hubpack` payload with `password` and import accounts into local encrypted SQLite."""
    if not isinstance(pack, dict) or pack.get("format") != PACK_FORMAT:
        raise ValueError(f"Unsupported pack format (expected '{PACK_FORMAT}').")

    pwd = (password or "").strip()
    if not pwd:
        raise ValueError("Password is required.")

    try:
        salt = base64.b64decode(str(pack["salt"]))
        fernet = _derive_fernet(pwd, salt)
        raw = fernet.decrypt(str(pack["ciphertext"]).encode("utf-8"))
        data = json.loads(raw.decode("utf-8"))
    except (KeyError, ValueError, InvalidToken) as exc:
        raise ValueError("Invalid password or corrupted .hubpack file.") from exc

    accounts = data.get("accounts")
    if not isinstance(accounts, list):
        raise ValueError("Invalid pack payload: missing accounts list.")

    imported: list[str] = []
    updated: list[str] = []
    skipped: list[str] = []

    for item in accounts:
        name = str(item.get("name") or "").strip()
        provider = str(item.get("provider") or "").strip()
        identity = str(item.get("identity") or "").strip()
        api_key = item.get("api_key")
        if not name or provider not in ("kaggle", "colab") or not identity:
            continue

        existing = db.get_session(name)
        if existing:
            if overwrite:
                db.update_session(
                    name,
                    SessionUpdate(
                        api_key=api_key,
                        max_concurrent=int(item.get("max_concurrent") or 2),
                        competition_slug=item.get("competition_slug"),
                        description=item.get("description") or "",
                    ),
                )
                updated.append(name)
            else:
                skipped.append(name)
        else:
            db.create_session(
                SessionCreate(
                    name=name,
                    provider=provider,  # type: ignore[arg-type]
                    identity=identity,
                    api_key=api_key,
                    max_concurrent=int(item.get("max_concurrent") or 2),
                    competition_slug=item.get("competition_slug"),
                    description=item.get("description") or "",
                )
            )
            imported.append(name)

    return {"imported": imported, "updated": updated, "skipped": skipped}
