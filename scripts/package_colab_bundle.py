"""Build a reproducible Google Colab deployment bundle."""

from __future__ import annotations

import hashlib
import json
import zipfile
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DIST_DIR = PROJECT_ROOT / "dist"
ARCHIVE_PATH = DIST_DIR / "mrna_vip_final_colab_bundle.zip"
EXCLUDED_NAMES = {
    ".git",
    ".venv",
    ".venv312",
    "venv",
    "__pycache__",
    ".pytest_cache",
    ".mypy_cache",
    ".ruff_cache",
    "dist",
    "chatbot_fix_handoff",
    "gemini_only_handoff",
    "gemini_only_handoff_fixed",
    "dashboard_cleanup_handoff",
}
EXCLUDED_SUFFIXES = {".pyc", ".pyo", ".zip", ".log"}


def should_exclude(path: Path) -> bool:
    relative = path.relative_to(PROJECT_ROOT)
    if any(part in EXCLUDED_NAMES for part in relative.parts):
        return True
    if path.name in {".env", ".env.local"} or path.name.startswith(".env."):
        if path.name != ".env.example":
            return True
    if path.suffix.lower() in EXCLUDED_SUFFIXES:
        return True
    return False


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def build() -> dict:
    DIST_DIR.mkdir(parents=True, exist_ok=True)
    if ARCHIVE_PATH.exists():
        ARCHIVE_PATH.unlink()

    files = [
        path
        for path in PROJECT_ROOT.rglob("*")
        if path.is_file() and not should_exclude(path)
    ]
    files = sorted(files, key=lambda path: path.relative_to(PROJECT_ROOT).as_posix())

    manifest = []
    with zipfile.ZipFile(ARCHIVE_PATH, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        for path in files:
            relative = path.relative_to(PROJECT_ROOT)
            archive.write(path, Path("mrna-vip") / relative)
            manifest.append({
                "path": relative.as_posix(),
                "size": path.stat().st_size,
                "sha256": sha256(path),
            })
        archive.writestr(
            "mrna-vip/MANIFEST.json",
            json.dumps(
                {
                    "archive": ARCHIVE_PATH.name,
                    "file_count": len(files),
                    "files": manifest,
                },
                indent=2,
            ),
        )

    manifest_path = DIST_DIR / "manifest.json"
    manifest_path.write_text(
        json.dumps(
            {
                "archive": ARCHIVE_PATH.name,
                "file_count": len(files),
                "files": manifest,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    with zipfile.ZipFile(ARCHIVE_PATH, "r") as archive:
        if archive.testzip() is not None:
            raise RuntimeError("Generated ZIP failed integrity verification.")
    return {
        "archive": str(ARCHIVE_PATH),
        "file_count": len(files),
        "byte_size": ARCHIVE_PATH.stat().st_size,
        "sha256": sha256(ARCHIVE_PATH),
    }


if __name__ == "__main__":
    print(json.dumps(build(), indent=2))
