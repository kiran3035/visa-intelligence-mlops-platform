"""Guard against known upstream identifiers returning to active files."""

from __future__ import annotations

from us_visa.constants import PROJECT_ROOT


def _joined(*parts: str) -> str:
    return "".join(parts)


# Stored in pieces so this test does not reintroduce the identifiers it rejects.
BANNED = (
    _joined("315865", "595366"),
    _joined("usvisa-", "model2024"),
    _joined("AK", "IA"),
)
SCAN_SUFFIXES = {".py", ".yml", ".yaml", ".md", ".html", ".css", ".toml", ".txt", ".example"}
SKIP_PARTS = {".git", ".venv", "venv", "notebooks", "artifact", "logs", ".pytest_cache"}


def test_working_tree_has_no_upstream_account_or_bucket() -> None:
    offenders: list[str] = []
    for path in PROJECT_ROOT.rglob("*"):
        if not path.is_file() or path.suffix not in SCAN_SUFFIXES:
            continue
        if SKIP_PARTS.intersection(path.parts):
            continue
        text = path.read_text(encoding="utf-8", errors="ignore")
        for token in BANNED:
            if token in text:
                offenders.append(f"{path.relative_to(PROJECT_ROOT)} contains {token}")
    assert offenders == []
