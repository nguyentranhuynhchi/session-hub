#!/usr/bin/env python3
"""
Optional local Stdio-to-HTTP MCP bridge for Session Hub.

Use this if an MCP client prefers local `command`/`args` stdio transport
instead of configuring Streamable HTTP headers directly.

Env vars:
  HUB_URL           - e.g. http://localhost:8000/mcp or https://ubuntu22.tailxxxx.ts.net/mcp
  HUB_ACCESS_TOKEN  - matching HUB_ACCESS_TOKEN from the Session Hub server .env
"""

from __future__ import annotations

import json
import os
import sys
import urllib.error
import urllib.request

HUB_URL = os.environ.get("HUB_URL", "http://localhost:8000/mcp").strip()
HUB_TOKEN = os.environ.get("HUB_ACCESS_TOKEN", "").strip()
HUB_USER = os.environ.get("HUB_USER", "").strip()


def forward(raw_line: str) -> str | None:
    headers = {
        "Content-Type": "application/json",
        "Authorization": f"Bearer {HUB_TOKEN}",
    }
    if HUB_USER:
        headers["X-Hub-User"] = HUB_USER
    req = urllib.request.Request(
        HUB_URL,
        data=raw_line.encode("utf-8"),
        headers=headers,
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=120) as resp:
            if resp.status == 202:
                return None
            return resp.read().decode("utf-8").strip() or None
    except urllib.error.HTTPError as exc:
        body = exc.read().decode("utf-8", errors="replace")
        try:
            parsed = json.loads(raw_line)
            req_id = parsed.get("id")
        except Exception:
            req_id = None
        return json.dumps(
            {
                "jsonrpc": "2.0",
                "id": req_id,
                "error": {"code": -32000, "message": f"HTTP {exc.code}: {body}"},
            }
        )
    except Exception as exc:
        try:
            parsed = json.loads(raw_line)
            req_id = parsed.get("id")
        except Exception:
            req_id = None
        return json.dumps(
            {
                "jsonrpc": "2.0",
                "id": req_id,
                "error": {"code": -32000, "message": f"Bridge error: {exc}"},
            }
        )


def main() -> None:
    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        out = forward(line)
        if out:
            sys.stdout.write(out + "\n")
            sys.stdout.flush()


if __name__ == "__main__":
    main()
