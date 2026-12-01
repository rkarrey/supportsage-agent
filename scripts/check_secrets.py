"""Check the repo for secrets before it is shared.

Run:  uv run python scripts/check_secrets.py [ROOT]
Prints `clean` and exits 0, or lists findings (path and line, never the secret value) and exits 1.

Checks: a tracked `.env` or `.env.*` file (except `.env.example`); an API-key variable assigned a real-looking
value; JWT-like tokens; `sk-` style key prefixes; and a `.env` file that was ever added in git history.
Only git-tracked files are scanned inside a git repo; every file otherwise.
"""

from __future__ import annotations

import re
import subprocess
import sys
from pathlib import Path

MAX_BYTES = 1_000_000
SKIP_DIRS = {".git", ".venv", "__pycache__", ".pytest_cache", ".chroma", "node_modules"}
SKIP_NAMES = {"uv.lock"}

JWT = re.compile(r"eyJ[A-Za-z0-9_-]{20,}\.")
SK_PREFIX = re.compile(r"(?<![A-Za-z0-9])sk-[A-Za-z0-9_-]{20,}")
KEY_ASSIGN = re.compile(r"(?P<name>[A-Za-z0-9_]*api[_-]?key)[\"']?\s*[:=]\s*[\"']?(?P<val>[^\s\"',;)]*)", re.IGNORECASE)
ENV_VALUE = re.compile(r"[A-Za-z0-9_\-+/=]{8,}")
CODE_VALUE = re.compile(r"[A-Za-z0-9_\-]{20,}")
PLACEHOLDER = re.compile(r"^(your|<|\{|\$|xxx|changeme|example|placeholder|todo|none|null|true|false|\.\.\.)", re.IGNORECASE)


def is_env_file(name: str) -> bool:
    return (name == ".env" or name.startswith(".env.")) and name != ".env.example"


def _git(root: Path, *args: str) -> str | None:
    try:
        out = subprocess.run(["git", *args], cwd=root, capture_output=True, text=True, check=True)
    except (OSError, subprocess.CalledProcessError):
        return None
    return out.stdout


def _in_git_repo(root: Path) -> bool:
    top = _git(root, "rev-parse", "--show-toplevel")
    return bool(top) and Path(top.strip()).resolve() == root.resolve()


def list_files(root: Path, use_git: bool) -> list[str]:
    if use_git:
        out = _git(root, "ls-files", "-z") or ""
        return [p for p in out.split("\0") if p]
    return [p.relative_to(root).as_posix() for p in sorted(root.rglob("*"))
            if p.is_file() and not SKIP_DIRS.intersection(p.relative_to(root).parts)]


def _value_is_secret(name: str, val: str) -> bool:
    if not val or PLACEHOLDER.match(val):
        return False
    has_digit = any(c.isdigit() for c in val)
    mixed_case = any(c.islower() for c in val) and any(c.isupper() for c in val)
    if name.isupper():  # env style: NEBIUS_API_KEY=value
        return bool(ENV_VALUE.fullmatch(val)) and (has_digit or mixed_case)
    return bool(CODE_VALUE.fullmatch(val)) and has_digit and any(c.isalpha() for c in val)  # api_key: <token>


def scan_text(text: str) -> list[tuple[int, str]]:
    """Return (line number, reason) pairs. The reason never contains the matched text."""
    found: list[tuple[int, str]] = []
    for number, line in enumerate(text.splitlines(), 1):
        if any(_value_is_secret(m["name"], m["val"]) for m in KEY_ASSIGN.finditer(line)):
            found.append((number, "API key variable assigned a value"))
        if JWT.search(line):
            found.append((number, "JWT-like token"))
        if SK_PREFIX.search(line):
            found.append((number, "key with an sk- prefix"))
    return found


def _history_env_files(root: Path) -> list[str]:
    out = _git(root, "log", "--all", "--diff-filter=A", "--name-only", "--pretty=format:") or ""
    return sorted({p for p in out.splitlines() if p and is_env_file(Path(p).name)})


def scan(root: Path) -> list[str]:
    root = Path(root)
    use_git = _in_git_repo(root)
    findings: list[str] = []
    for rel in list_files(root, use_git):
        path = root / rel
        if is_env_file(path.name):
            findings.append(f"{rel}: tracked env file")
            continue
        if path.name in SKIP_NAMES or not path.is_file() or path.stat().st_size > MAX_BYTES:
            continue
        try:
            text = path.read_bytes().decode("utf-8")
        except (OSError, UnicodeDecodeError):
            continue
        findings += [f"{rel}:{n}: {why}" for n, why in scan_text(text)]
    if use_git:
        findings += [f"git history: {p} was committed at some point" for p in _history_env_files(root)]
    return findings


def main(argv: list[str] | None = None) -> int:
    args = sys.argv[1:] if argv is None else argv
    root = Path(args[0]) if args else Path(__file__).resolve().parents[1]
    findings = scan(root)
    if not findings:
        print("clean")
        return 0
    print("Possible secrets found (values are not shown):")
    for finding in findings:
        print(f"  {finding}")
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
