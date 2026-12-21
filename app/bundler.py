from __future__ import annotations

import base64
import fnmatch
import io
import os
import zipfile
from pathlib import Path
from typing import Iterable

DEFAULT_EXCLUDED_DIRS = {
    ".git",
    ".hg",
    ".svn",
    "__pycache__",
    ".pytest_cache",
    ".mypy_cache",
    ".ruff_cache",
    ".venv",
    "venv",
    "env",
    "node_modules",
    ".idea",
    ".vscode",
    "outputs",
    "runs",
    "wandb",
    "checkpoints",
    "weights",
    "data",
    "datasets",
    "mlruns",
    "lightning_logs",
}

DEFAULT_EXCLUDED_EXTS = {
    ".pt",
    ".pth",
    ".ckpt",
    ".safetensors",
    ".bin",
    ".onnx",
    ".engine",
    ".tflite",
    ".pb",
    ".h5",
    ".hdf5",
    ".zip",
    ".tar",
    ".gz",
    ".tgz",
    ".bz2",
    ".xz",
    ".7z",
    ".rar",
    ".npz",
    ".npy",
    ".nii",
    ".dcm",
    ".mp4",
    ".avi",
    ".mov",
    ".wav",
    ".flac",
    ".pyc",
    ".pyo",
    ".so",
    ".dll",
    ".exe",
}

MAX_SINGLE_FILE_BYTES = 2 * 1024 * 1024  # 2 MB per source file
MAX_BUNDLE_ZIP_BYTES = 5 * 1024 * 1024   # 5 MB compressed archive cap


def _matches_any(rel_posix: str, name: str, patterns: list[str]) -> bool:
    for pat in patterns:
        if fnmatch.fnmatch(rel_posix, pat) or fnmatch.fnmatch(name, pat):
            return True
    return False


def build_repo_zip_bytes(
    repo_path: str | Path,
    extra_excludes: Iterable[str] | None = None,
) -> tuple[bytes, int, list[str]]:
    """Zip a local repository into memory, excluding heavy artifacts/data/git metadata."""
    root = Path(repo_path).expanduser().resolve()
    if not root.exists() or not root.is_dir():
        raise ValueError(f"repo_path does not exist or is not a directory: {root}")

    patterns = [p.strip() for p in (extra_excludes or []) if p and p.strip()]
    buf = io.BytesIO()
    file_count = 0
    skipped: list[str] = []

    with zipfile.ZipFile(buf, mode="w", compression=zipfile.ZIP_DEFLATED, compresslevel=9) as zf:
        for dirpath, dirnames, filenames in os.walk(root):
            cur = Path(dirpath)
            rel_dir = cur.relative_to(root)

            # Prune excluded directories in-place
            kept_dirs: list[str] = []
            for d in sorted(dirnames):
                rel_d = (rel_dir / d).as_posix() if str(rel_dir) != "." else d
                if d in DEFAULT_EXCLUDED_DIRS or _matches_any(rel_d, d, patterns):
                    continue
                kept_dirs.append(d)
            dirnames[:] = kept_dirs

            for fname in sorted(filenames):
                fp = cur / fname
                if not fp.is_file():
                    continue
                rel_f = (rel_dir / fname).as_posix() if str(rel_dir) != "." else fname
                low_name = fname.lower()
                if (
                    fp.suffix.lower() in DEFAULT_EXCLUDED_EXTS
                    or low_name.endswith(".nii.gz")
                    or low_name.endswith(".tar.gz")
                    or _matches_any(rel_f, fname, patterns)
                ):
                    skipped.append(rel_f)
                    continue
                try:
                    size = fp.stat().st_size
                except OSError:
                    continue
                if size > MAX_SINGLE_FILE_BYTES:
                    skipped.append(f"{rel_f} (>{MAX_SINGLE_FILE_BYTES // (1024 * 1024)}MB)")
                    continue
                zf.write(fp, arcname=rel_f)
                file_count += 1

    raw_bytes = buf.getvalue()
    if len(raw_bytes) > MAX_BUNDLE_ZIP_BYTES:
        mb = len(raw_bytes) / (1024 * 1024)
        raise ValueError(
            f"Bundled repo archive is too large ({mb:.2f} MB > {MAX_BUNDLE_ZIP_BYTES // (1024 * 1024)} MB limit). "
            "Exclude large data/weights via repo_exclude or attach them as Kaggle dataset_sources."
        )
    return raw_bytes, file_count, skipped


def wrap_code_with_repo_bundle(
    code: str,
    repo_path: str | Path,
    extra_excludes: Iterable[str] | None = None,
) -> tuple[str, int, int]:
    """Embed a compressed repo snapshot into the top of a Python script so it extracts before running."""
    zip_bytes, file_count, _ = build_repo_zip_bytes(repo_path, extra_excludes=extra_excludes)
    b64 = base64.b64encode(zip_bytes).decode("ascii")
    kb = max(1, (len(zip_bytes) + 1023) // 1024)

    # Chunk base64 into clean 120-char lines so Kaggle/Colab editors & logs handle it cleanly
    chunks = [b64[i : i + 120] for i in range(0, len(b64), 120)]
    b64_literal = "\n".join(f'    "{c}"' for c in chunks)

    prelude = (
        "# === Session Hub Embedded Repo Bundle (auto-generated) ===\n"
        "def _sh_extract_embedded_repo():\n"
        "    import base64, io, os, sys, zipfile\n"
        "    from pathlib import Path\n"
        "    payload = (\n"
        f"{b64_literal}\n"
        "    )\n"
        "    if Path('/kaggle/working').exists():\n"
        "        target = Path('/kaggle/working/_repo')\n"
        "    elif Path('/content').exists():\n"
        "        target = Path('/content/_repo')\n"
        "    else:\n"
        "        target = Path.cwd() / '_repo'\n"
        "    target.mkdir(parents=True, exist_ok=True)\n"
        "    with zipfile.ZipFile(io.BytesIO(base64.b64decode(payload)), 'r') as zf:\n"
        "        zf.extractall(target)\n"
        "    repo_str = str(target.resolve())\n"
        "    os.environ['SESSION_HUB_REPO_DIR'] = repo_str\n"
        "    if repo_str not in sys.path:\n"
        "        sys.path.insert(0, repo_str)\n"
        "    os.chdir(repo_str)\n"
        f"    print(f'[session-hub bundle] Extracted {file_count} file(s) ({kb} KB) -> {{repo_str}}', flush=True)\n"
        "\n"
        "_sh_extract_embedded_repo()\n"
        "del _sh_extract_embedded_repo\n"
        "# === End Embedded Repo Bundle ===\n\n"
    )
    return prelude + code, file_count, len(zip_bytes)


def resolve_job_script(
    *,
    code: str | None,
    script_path: str | None,
    filename: str,
    repo_path: str | None = None,
    repo_exclude: Iterable[str] | None = None,
) -> tuple[str, str]:
    """Resolve final (code, filename) from inline code or local script_path, optionally embedding repo_path."""
    final_filename = filename or "train.py"
    final_code = code or ""

    if script_path and script_path.strip():
        sp = Path(script_path).expanduser().resolve()
        if not sp.exists() or not sp.is_file():
            raise ValueError(f"script_path not found: {sp}")
        final_code = sp.read_text(encoding="utf-8")
        if final_filename == "train.py":
            final_filename = sp.name

    if not final_code.strip():
        raise ValueError("Either 'code' or 'script_path' must be provided.")

    if repo_path and repo_path.strip():
        final_code, _, _ = wrap_code_with_repo_bundle(
            final_code, repo_path=repo_path, extra_excludes=repo_exclude
        )

    return final_code, final_filename
