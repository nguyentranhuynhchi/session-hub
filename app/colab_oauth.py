from __future__ import annotations

import json
import threading
import time
import urllib.request
import uuid
from importlib import resources
from typing import Any

from google_auth_oauthlib.flow import InstalledAppFlow

from colab_cli.auth import PUBLIC_SCOPES, REMOTE_REDIRECT_URI

_FLOW_TTL_SECONDS = 600


def _load_colab_oauth_client_config() -> dict[str, Any]:
    config_resource = resources.files("colab_cli").joinpath("oauth_config.json")
    if not config_resource.is_file():
        raise RuntimeError("Bundled colab_cli/oauth_config.json not found.")
    return json.loads(config_resource.read_text(encoding="utf-8"))


def _fetch_google_email(access_token: str) -> str:
    if not access_token:
        return ""
    try:
        req = urllib.request.Request(
            "https://openidconnect.googleapis.com/v1/userinfo",
            headers={"Authorization": f"Bearer {access_token}"},
        )
        with urllib.request.urlopen(req, timeout=10) as resp:
            info = json.loads(resp.read().decode("utf-8"))
            return str(info.get("email") or "").strip()
    except Exception:
        return ""


class ColabOAuthManager:
    """In-memory manager for 1-click Web UI Google OAuth sign-in (no gcloud CLI needed)."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._flows: dict[str, tuple[InstalledAppFlow, float]] = {}

    def _cleanup_locked(self) -> None:
        now = time.time()
        expired = [k for k, (_, ts) in self._flows.items() if (now - ts) > _FLOW_TTL_SECONDS]
        for k in expired:
            self._flows.pop(k, None)

    def start_flow(self) -> tuple[str, str]:
        client_config = _load_colab_oauth_client_config()
        flow = InstalledAppFlow.from_client_config(client_config, PUBLIC_SCOPES)
        flow.redirect_uri = REMOTE_REDIRECT_URI
        auth_url, _ = flow.authorization_url(
            prompt="consent",
            access_type="offline",
            token_usage="remote",
        )
        flow_id = uuid.uuid4().hex
        with self._lock:
            self._cleanup_locked()
            self._flows[flow_id] = (flow, time.time())
        return flow_id, auth_url

    def finish_flow(self, flow_id: str, code: str) -> tuple[str, str]:
        """Exchange Google authorization code for a standard authorized_user ADC JSON and user email."""
        clean_code = (code or "").strip()
        if not clean_code:
            raise ValueError("Authorization code is required.")

        with self._lock:
            self._cleanup_locked()
            entry = self._flows.pop(flow_id, None)

        if entry is None:
            raise ValueError("Sign-in session expired or not found. Click 'Sign in with Google' again.")

        flow, _ = entry
        flow.oauth2session.scope = None
        token = flow.fetch_token(code=clean_code)
        flow.oauth2session.scope = token.get("scope")
        creds = flow.credentials

        if not creds.refresh_token:
            raise ValueError(
                "Google did not return a refresh_token. Please click 'Sign in with Google' again and grant consent."
            )

        email = _fetch_google_email(creds.token or "")
        adc_obj = {
            "type": "authorized_user",
            "client_id": creds.client_id,
            "client_secret": creds.client_secret,
            "refresh_token": creds.refresh_token,
            "scopes": list(creds.scopes) if creds.scopes else list(PUBLIC_SCOPES),
        }
        return json.dumps(adc_obj), email
