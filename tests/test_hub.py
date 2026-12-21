from __future__ import annotations

import json
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest
from cryptography.fernet import Fernet
from fastapi.testclient import TestClient

from app.config import Settings
from app.main import create_app


@pytest.fixture()
def client(tmp_path: Path) -> TestClient:
    settings = Settings(
        access_token="test-secret-token",
        encryption_key=Fernet.generate_key().decode("utf-8"),
        data_dir=tmp_path,
        poll_interval_seconds=60,
        queue_alert_minutes=15,
        colab_stale_seconds=60,
        public_url="http://hub.local:8000",
    )
    app = create_app(custom_settings=settings, enable_poller=False)
    with TestClient(app) as tc:
        yield tc


def auth_headers() -> dict[str, str]:
    return {"Authorization": "Bearer test-secret-token"}


def test_health_and_open_local_access(client: TestClient) -> None:
    r = client.get("/health")
    assert r.status_code == 200
    assert r.json()["ok"] is True

    # Local console & MCP are accessible directly without requiring a login token
    assert client.get("/api/overview").status_code == 200
    assert client.post("/mcp", json={"jsonrpc": "2.0", "id": 1, "method": "ping"}).status_code == 200


def test_kaggle_session_encryption_and_demo_execution(client: TestClient) -> None:
    # Create Kaggle demo session with an API key
    res = client.post(
        "/api/sessions",
        headers=auth_headers(),
        json={
            "name": "kaggle-01",
            "provider": "kaggle",
            "identity": "alice_kaggle",
            "api_key": "super_secret_kaggle_key_12345",
            "gpu_tier": "RtxPro6000",
            "quota_limit": 45.0,
            "is_demo": True,
        },
    )
    assert res.status_code == 201
    body = res.json()
    assert body["session"]["name"] == "kaggle-01"
    assert body["session"]["has_credentials"] is True
    # API key must never leak in API response
    assert "super_secret_kaggle_key_12345" not in json.dumps(body)

    # Submit a job via REST API
    job_res = client.post(
        "/api/jobs",
        headers=auth_headers(),
        json={
            "session_name": "kaggle-01",
            "title": "resnet-exp",
            "filename": "train.py",
            "code": "print('hello gpu')",
        },
    )
    assert job_res.status_code == 201
    job_data = job_res.json()
    assert job_data["ok"] is True
    assert job_data["job"]["status"] == "complete"
    assert "metrics.json" in job_data["job"]["output_files"]


def test_colab_heartbeat_job_dispatch_and_completion(client: TestClient) -> None:
    res = client.post(
        "/api/sessions",
        headers=auth_headers(),
        json={
            "name": "colab-01",
            "provider": "colab",
            "identity": "bob@example.com",
            "gpu_tier": "T4",
            "plan_tier": "Pro+",
            "quota_limit": 200.0,
        },
    )
    assert res.status_code == 201
    worker_token = res.json()["worker_token"]
    assert worker_token.startswith("cw_")
    assert "colab_agent.py" in res.json()["colab_snippet"]

    # Initially Colab session without heartbeat is stale
    s = client.get("/api/sessions/colab-01", headers=auth_headers()).json()
    assert s["status"] == "stale"

    # Worker sends heartbeat with wrong token -> 401
    bad_hb = client.post(
        "/api/colab/heartbeat",
        headers={"X-Worker-Token": "cw_invalid"},
        json={"session_name": "colab-01", "status": "free"},
    )
    assert bad_hb.status_code == 401

    # Worker sends valid heartbeat with VRAM metrics -> becomes free
    hb = client.post(
        "/api/colab/heartbeat",
        headers={"X-Worker-Token": worker_token},
        json={
            "session_name": "colab-01",
            "status": "free",
            "gpu_tier": "Tesla T4",
            "vram_used_mb": 1024,
            "vram_total_mb": 15360,
            "gpu_util_pct": 12,
            "cu_remaining": 195.5,
        },
    )
    assert hb.status_code == 200
    assert hb.json()["session"]["status"] == "free"
    assert hb.json()["session"]["vram_total_mb"] == 15360

    # Submit a job to colab-01
    sub = client.post(
        "/api/jobs",
        headers=auth_headers(),
        json={
            "session_name": "colab-01",
            "title": "colab-test",
            "filename": "run.py",
            "code": "print('training on colab')",
        },
    )
    assert sub.status_code == 201
    job_id = sub.json()["job"]["id"]
    assert sub.json()["job"]["status"] == "queued"

    # Colab worker polls and claims job
    polled = client.post(
        "/api/colab/poll",
        headers={"X-Worker-Token": worker_token},
        json={"session_name": "colab-01"},
    )
    assert polled.status_code == 200
    assert polled.json()["job"]["id"] == job_id

    # Worker streams logs and completes job with an output file
    assert (
        client.post(
            f"/api/colab/jobs/{job_id}/logs",
            headers={"X-Worker-Token": worker_token},
            json={"logs": "Epoch 1 loss=0.31\n"},
        ).status_code
        == 200
    )
    comp = client.post(
        f"/api/colab/jobs/{job_id}/complete",
        headers={"X-Worker-Token": worker_token},
        json={
            "status": "complete",
            "exit_code": 0,
            "outputs": {"metrics.json": '{"acc": 0.94}'},
        },
    )
    assert comp.status_code == 200
    assert comp.json()["job"]["status"] == "complete"
    assert "metrics.json" in comp.json()["job"]["output_files"]

    # Logs and outputs visible via API
    logs_res = client.get(f"/api/jobs/{job_id}/logs", headers=auth_headers()).json()
    assert "Epoch 1 loss=0.31" in logs_res["logs"]


def test_mcp_streamable_http_flow_and_queue_alert(client: TestClient) -> None:
    # Seed demo data (includes a queued Kaggle job > 15 min)
    assert client.post("/api/demo/seed", headers=auth_headers()).status_code == 200

    # 1. MCP initialize (also tests query ?token= auth compatibility)
    init = client.post(
        "/mcp?token=test-secret-token",
        json={
            "jsonrpc": "2.0",
            "id": 1,
            "method": "initialize",
            "params": {"protocolVersion": "2025-03-26", "capabilities": {}, "clientInfo": {"name": "test"}},
        },
    )
    assert init.status_code == 200
    assert "mcp-session-id" in init.headers
    assert init.json()["result"]["serverInfo"]["name"] == "session-hub"

    # 2. MCP notifications/initialized returns 202
    notif = client.post(
        "/mcp",
        headers=auth_headers(),
        json={"jsonrpc": "2.0", "method": "notifications/initialized"},
    )
    assert notif.status_code == 202

    # 3. MCP tools/list
    tools_res = client.post(
        "/mcp",
        headers=auth_headers(),
        json={"jsonrpc": "2.0", "id": 2, "method": "tools/list"},
    )
    assert tools_res.status_code == 200
    tool_names = {t["name"] for t in tools_res.json()["result"]["tools"]}
    assert {"list_sessions", "run_on_session", "get_job_logs", "download_job_outputs", "sync_accounts", "cancel_or_release_session"}.issubset(tool_names)
    assert "instructions" in init.json()["result"]
    assert "NvidiaRtxPro6000" in init.json()["result"]["instructions"]

    # 4. MCP tools/call -> list_sessions (verify red queue alert appears!)
    list_res = client.post(
        "/mcp",
        headers=auth_headers(),
        json={
            "jsonrpc": "2.0",
            "id": 3,
            "method": "tools/call",
            "params": {"name": "list_sessions", "arguments": {}},
        },
    )
    assert list_res.status_code == 200
    payload = json.loads(list_res.json()["result"]["content"][0]["text"])
    assert payload["count"] == 4
    assert any("Kaggle queue" in a for a in payload["alerts"])

    # 5. MCP tools/call -> run_on_session with &user=nguyen and explicit accelerator
    run_res = client.post(
        "/mcp?token=test-secret-token&user=nguyen",
        json={
            "jsonrpc": "2.0",
            "id": 4,
            "method": "tools/call",
            "params": {
                "name": "run_on_session",
                "arguments": {
                    "provider": "kaggle",
                    "title": "mcp-test-train",
                    "accelerator": "RTX Pro 6000",
                    "code": "print('trained via mcp')",
                },
            },
        },
    )
    assert run_res.status_code == 200
    run_payload = json.loads(run_res.json()["result"]["content"][0]["text"])
    assert run_payload["ok"] is True
    assert run_payload["job"]["submitted_by"] == "nguyen"
    assert run_payload["job"]["resource_type"] == "Kaggle RTX Pro 6000"
    from app.kaggle_runner import parse_kaggle_accelerator
    assert parse_kaggle_accelerator(True, "RtxPro6000") == ("NvidiaRtxPro6000", "Kaggle RTX Pro 6000", True, False)
    assert parse_kaggle_accelerator(True, "NvidiaRtxPro6000") == ("NvidiaRtxPro6000", "Kaggle RTX Pro 6000", True, False)
    assert parse_kaggle_accelerator(True, "L4x4") == ("NvidiaL4x4", "Kaggle L4 x4", True, False)
    assert parse_kaggle_accelerator(True, None) == ("NvidiaTeslaT4", "Kaggle T4 x2", True, False)
    assert parse_kaggle_accelerator(False, None) == (None, "Kaggle CPU", False, False)

    # 5b. MCP tools/call -> sync_accounts
    sync_res = client.post(
        "/mcp",
        headers=auth_headers(),
        json={
            "jsonrpc": "2.0",
            "id": 45,
            "method": "tools/call",
            "params": {"name": "sync_accounts", "arguments": {}},
        },
    )
    assert sync_res.status_code == 200
    sync_payload = json.loads(sync_res.json()["result"]["content"][0]["text"])
    assert sync_payload["ok"] is True
    assert sync_payload["synced"] == 4
    job_id = run_payload["job"]["id"]

    # 6. Verify /api/users/stats tracks per-user usage & resources
    stats_res = client.get("/api/users/stats", headers=auth_headers())
    assert stats_res.status_code == 200
    stats_by_user = {u["user"]: u for u in stats_res.json()}
    assert "nguyen" in stats_by_user
    assert stats_by_user["nguyen"]["total_sessions"] >= 1
    assert "Kaggle RTX Pro 6000" in stats_by_user["nguyen"]["resources_used"]

    # 7. MCP tools/call -> download_job_outputs
    out_res = client.post(
        "/mcp",
        headers=auth_headers(),
        json={
            "jsonrpc": "2.0",
            "id": 5,
            "method": "tools/call",
            "params": {"name": "download_job_outputs", "arguments": {"job_id": job_id}},
        },
    )
    assert out_res.status_code == 200
    out_payload = json.loads(out_res.json()["result"]["content"][0]["text"])
    assert out_payload["ok"] is True
    assert "metrics.json" in out_payload["files"]
    assert "val_loss" in out_payload["previews"]["metrics.json"]


def test_colab_adc_headless_account_validation_and_demo_run(client: TestClient) -> None:
    # Invalid ADC JSON must be rejected with 400
    bad = client.post(
        "/api/sessions",
        headers=auth_headers(),
        json={
            "name": "colab-bad",
            "provider": "colab",
            "identity": "bad@example.com",
            "api_key": "not-json",
        },
    )
    assert bad.status_code == 400

    # Valid ADC JSON creates an immediately 'free' headless Colab account (no browser heartbeat needed)
    adc_payload = json.dumps(
        {
            "type": "authorized_user",
            "client_id": "test-client",
            "client_secret": "test-secret",
            "refresh_token": "1//fake-refresh-token-xyz",
        }
    )
    res = client.post(
        "/api/sessions",
        headers=auth_headers(),
        json={
            "name": "colab-adc-1",
            "provider": "colab",
            "identity": "alice@gmail.com",
            "api_key": adc_payload,
            "is_demo": True,
        },
    )
    assert res.status_code == 201
    assert res.json()["session"]["status"] == "free"
    assert res.json()["session"]["account_code"] == "colab-01"
    assert "fake-refresh-token-xyz" not in json.dumps(res.json())

    # Lookup by immutable account_code must work identically to lookup by name
    by_code = client.get("/api/sessions/colab-01", headers=auth_headers())
    assert by_code.status_code == 200
    assert by_code.json()["name"] == "colab-adc-1"
    assert by_code.json()["account_code"] == "colab-01"

    # Dispatch headless Colab job with A100 via MCP
    run_res = client.post(
        "/mcp?token=test-secret-token&user=alice",
        json={
            "jsonrpc": "2.0",
            "id": 10,
            "method": "tools/call",
            "params": {
                "name": "run_on_session",
                "arguments": {
                    "session_name": "colab-adc-1",
                    "title": "colab-adc-exp",
                    "accelerator": "A100",
                    "code": "print('hello colab adc')",
                },
            },
        },
    )
    assert run_res.status_code == 200
    payload = json.loads(run_res.json()["result"]["content"][0]["text"])
    assert payload["ok"] is True
    assert payload["job"]["resource_type"] == "Colab A100"
    assert payload["job"]["submitted_by"] == "alice"
    assert payload["job"]["status"] == "complete"


def test_colab_oauth_start_endpoint(client: TestClient) -> None:
    res = client.post("/api/colab/oauth/start", headers=auth_headers())
    assert res.status_code == 200
    data = res.json()
    assert data["flow_id"]
    assert data["auth_url"].startswith("https://accounts.google.com/")
    assert "colaboratory" in data["auth_url"]


def test_encrypted_pool_export_import_and_mcp_config_merge(client: TestClient, tmp_path: Path) -> None:
    from app.cli import register_antigravity_mcp

    # Add a real (non-demo) Kaggle account and export encrypted .hubpack
    add = client.post(
        "/api/sessions",
        headers=auth_headers(),
        json={
            "name": "kaggle-export-1",
            "provider": "kaggle",
            "identity": "export_user",
            "api_key": "secret_export_key_999",
            "is_demo": False,
        },
    )
    assert add.status_code == 201

    exp = client.post(
        "/api/pool/export",
        headers=auth_headers(),
        json={"password": "team-secret-pass"},
    )
    assert exp.status_code == 200
    pack = exp.json()
    assert pack["format"] == "session-hub-pack-v1"
    assert pack["count"] == 1
    assert "secret_export_key_999" not in json.dumps(pack)

    # Wrong password must fail with 400
    bad_imp = client.post(
        "/api/pool/import",
        headers=auth_headers(),
        json={"password": "wrong-password", "pack": pack},
    )
    assert bad_imp.status_code == 400

    # Delete account then re-import with correct password
    assert client.delete("/api/sessions/kaggle-export-1", headers=auth_headers()).status_code == 200
    imp = client.post(
        "/api/pool/import",
        headers=auth_headers(),
        json={"password": "team-secret-pass", "pack": pack, "overwrite": True},
    )
    assert imp.status_code == 200
    assert "kaggle-export-1" in imp.json()["imported"]

    # Verify CLI MCP merger preserves existing MCP servers
    mcp_file = tmp_path / "mcp_config.json"
    mcp_file.write_text(json.dumps({"mcpServers": {"other-server": {"url": "http://example.com/mcp"}}}), encoding="utf-8")
    register_antigravity_mcp("http://127.0.0.1:8000/mcp?token=abc&user=quan", config_path=mcp_file)
    merged = json.loads(mcp_file.read_text(encoding="utf-8"))
    assert "other-server" in merged["mcpServers"]
    assert merged["mcpServers"]["session-hub"]["url"] == "http://127.0.0.1:8000/mcp?token=abc&user=quan"


def test_script_path_repo_bundling_and_cli_flags(client: TestClient, tmp_path: Path) -> None:
    import subprocess
    import sys
    from app.bundler import resolve_job_script
    from app.cli import build_parser

    # Build a tiny fake repo with both source files and excluded junk (.git, .pth)
    repo = tmp_path / "mini_repo"
    (repo / "pkg").mkdir(parents=True)
    (repo / ".git").mkdir()
    (repo / "checkpoints").mkdir()
    (repo / "pkg" / "helper.py").write_text("VALUE = 42\n", encoding="utf-8")
    (repo / ".git" / "config").write_text("secret", encoding="utf-8")
    (repo / "checkpoints" / "big.pth").write_bytes(b"0" * 1024)

    entry = tmp_path / "run_local.py"
    entry.write_text(
        "import os\n"
        "from pathlib import Path\n"
        "from pkg.helper import VALUE\n"
        "assert not Path('.git').exists()\n"
        "assert not Path('checkpoints').exists()\n"
        "print(f'BUNDLED_OK={VALUE} DIR={os.environ[\"SESSION_HUB_REPO_DIR\"]}')\n",
        encoding="utf-8",
    )

    bundled_code, fname = resolve_job_script(
        code="",
        script_path=str(entry),
        filename="train.py",
        repo_path=str(repo),
    )
    assert fname == "run_local.py"
    assert "_sh_extract_embedded_repo" in bundled_code

    # Execute the generated self-extracting script in a fresh working dir
    exec_dir = tmp_path / "exec_sandbox"
    exec_dir.mkdir()
    bundled_script = exec_dir / "bundled.py"
    bundled_script.write_text(bundled_code, encoding="utf-8")
    proc = subprocess.run([sys.executable, str(bundled_script)], cwd=str(exec_dir), capture_output=True, text=True, check=True)
    assert "BUNDLED_OK=42" in proc.stdout

    # Verify MCP run_on_session accepts script_path + repo_path without inline code
    assert client.post("/api/demo/seed", headers=auth_headers()).status_code == 200
    mcp_res = client.post(
        "/mcp",
        headers=auth_headers(),
        json={
            "jsonrpc": "2.0",
            "id": 99,
            "method": "tools/call",
            "params": {
                "name": "run_on_session",
                "arguments": {
                    "provider": "kaggle",
                    "title": "offline-repo-run",
                    "accelerator": "NvidiaRtxPro6000",
                    "enable_internet": False,
                    "dataset_sources": ["nguyntrnhunhch/myoseg-full-data"],
                    "script_path": str(entry),
                    "repo_path": str(repo),
                },
            },
        },
    )
    assert mcp_res.status_code == 200
    run_payload = json.loads(mcp_res.json()["result"]["content"][0]["text"])
    assert run_payload["ok"] is True
    assert run_payload["job"]["filename"] == "run_local.py"
    assert run_payload["job"]["resource_type"] == "Kaggle RTX Pro 6000"

    # Verify CLI parser supports --dataset, --no-internet, --repo
    parser = build_parser()
    parsed = parser.parse_args(
        [
            "run",
            str(entry),
            "--gpu",
            "NvidiaRtxPro6000",
            "--dataset",
            "nguyntrnhunhch/myoseg-full-data",
            "--dataset",
            "owner/other-ds",
            "--no-internet",
            "--repo",
            str(repo),
        ]
    )
    assert parsed.dataset == ["nguyntrnhunhch/myoseg-full-data", "owner/other-ds"]
    assert parsed.no_internet is True
    assert parsed.repo == str(repo)




