"""Tests for scripts/check_secrets.py. Fake secrets are built at runtime so this file stays clean itself."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import check_secrets  # noqa: E402

KEY_NAME = "NEBIUS_API" + "_KEY"
FAKE_TOKEN = "abc123" + "DEF456" + "ghi789" + "JKL012"  # 24 chars, mixed case and digits
FAKE_JWT = "ey" + "J" + "hbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9" + "." + "payload"
FAKE_SK = "s" + "k-" + "proj" + "A1b2C3d4E5f6G7h8I9j0"


def git(root: Path, *args: str) -> None:
    subprocess.run(["git", "-c", "user.email=t@example.com", "-c", "user.name=t", *args], cwd=root, check=True,
                   capture_output=True)


def write(root: Path, rel: str, text: str) -> None:
    path = root / rel
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


@pytest.fixture
def repo(tmp_path: Path) -> Path:
    git(tmp_path, "init", "-q")
    return tmp_path


def track(root: Path, *paths: str) -> None:
    git(root, "add", "--", *paths)


def test_clean_tree_passes(repo):
    write(repo, "README.md", f"Set {KEY_NAME} in your .env file.\n")
    write(repo, ".env.example", f"{KEY_NAME}=\nCHAT_MODEL=\n")
    write(repo, "app.py", 'api_key = settings.api_key\nclient(api_key=self.settings.api_key, timeout=5)\n')
    track(repo, "README.md", ".env.example", "app.py")
    assert check_secrets.scan(repo) == []


def test_flags_tracked_env_file(repo):
    write(repo, ".env", "CHAT_MODEL=\n")
    write(repo, ".env.local", "X=\n")
    track(repo, ".env", ".env.local")
    findings = check_secrets.scan(repo)
    assert any(f.startswith(".env:") or f.startswith(".env ") for f in findings)
    assert any(".env.local" in f for f in findings)


def test_untracked_env_file_is_not_scanned(repo):
    write(repo, "README.md", "hello\n")
    write(repo, ".env", f"{KEY_NAME}={FAKE_TOKEN}\n")
    track(repo, "README.md")
    assert check_secrets.scan(repo) == []


def test_flags_key_assignment_env_style_with_path_and_line(repo):
    write(repo, "notes.txt", f"first\n{KEY_NAME}={FAKE_TOKEN}\n")
    track(repo, "notes.txt")
    findings = check_secrets.scan(repo)
    assert len(findings) == 1
    assert findings[0].startswith("notes.txt:2:")
    assert FAKE_TOKEN not in findings[0]


def test_flags_lowercase_yaml_style_key(repo):
    write(repo, "config.yml", f"api_key: {FAKE_TOKEN}\n")
    track(repo, "config.yml")
    assert [f.split(":")[0] for f in check_secrets.scan(repo)] == ["config.yml"]


def test_flags_quoted_api_key_in_code(repo):
    write(repo, "x.py", f'client = Client(api_key="{FAKE_TOKEN}")\n')
    track(repo, "x.py")
    assert len(check_secrets.scan(repo)) == 1


def test_flags_jwt_like_token(repo):
    write(repo, "doc.md", f"token was {FAKE_JWT} here\n")
    track(repo, "doc.md")
    findings = check_secrets.scan(repo)
    assert len(findings) == 1 and FAKE_JWT not in findings[0]


def test_flags_sk_prefix(repo):
    write(repo, "doc.md", f"key {FAKE_SK}\n")
    track(repo, "doc.md")
    findings = check_secrets.scan(repo)
    assert len(findings) == 1 and FAKE_SK not in findings[0]


def test_ignores_short_sk_words_and_empty_values(repo):
    write(repo, "doc.md", "the task-list and risk-averse plans, disk-backed\n")
    write(repo, ".env.example", f"{KEY_NAME}=\nAPI_KEY=\n")
    write(repo, "m.md", f"Put your key in {KEY_NAME}=your-key-here or {KEY_NAME}=<key>\n")
    track(repo, "doc.md", ".env.example", "m.md")
    assert check_secrets.scan(repo) == []


def test_flags_env_committed_in_history(repo):
    write(repo, ".env", "X=1\n")
    write(repo, "README.md", "hi\n")
    track(repo, ".env", "README.md")
    git(repo, "commit", "-q", "-m", "oops")
    git(repo, "rm", "-q", "--cached", ".env")
    git(repo, "commit", "-q", "-m", "remove")
    findings = check_secrets.scan(repo)
    assert any("history" in f and ".env" in f for f in findings)


def test_history_ignores_env_example(repo):
    write(repo, ".env.example", f"{KEY_NAME}=\n")
    track(repo, ".env.example")
    git(repo, "commit", "-q", "-m", "ok")
    assert check_secrets.scan(repo) == []


def test_non_git_directory_scans_all_files(tmp_path):
    write(tmp_path, "a/b.txt", f"{KEY_NAME}={FAKE_TOKEN}\n")
    write(tmp_path, ".git/ignored.txt", f"{KEY_NAME}={FAKE_TOKEN}\n")
    findings = check_secrets.scan(tmp_path)
    assert len(findings) == 1 and findings[0].replace("\\", "/").startswith("a/b.txt:1:")


def test_cli_prints_clean_and_exits_zero(repo, capsys):
    write(repo, "README.md", "hi\n")
    track(repo, "README.md")
    assert check_secrets.main([str(repo)]) == 0
    assert capsys.readouterr().out.strip() == "clean"


def test_cli_lists_findings_without_values_and_exits_one(repo, capsys):
    write(repo, "n.txt", f"{KEY_NAME}={FAKE_TOKEN}\n")
    track(repo, "n.txt")
    assert check_secrets.main([str(repo)]) == 1
    out = capsys.readouterr().out
    assert "n.txt:1:" in out and FAKE_TOKEN not in out
