"""Phase P0 checks: repository hygiene that later phases rely on."""

from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def test_gitignore_blocks_secrets_and_generated_data():
    text = (ROOT / ".gitignore").read_text(encoding="utf-8")
    for entry in [".env", "secrets/", "*secret*.toml", "data/sessions/*", "data/eval/*", "results/*"]:
        assert entry in text.splitlines(), entry


def test_pre_commit_runs_secret_scan():
    text = (ROOT / ".pre-commit-config.yaml").read_text(encoding="utf-8")
    assert "detect-secrets-hook" in text


def test_lock_file_present():
    assert (ROOT / "uv.lock").is_file()


def test_spec_present():
    assert (ROOT / "RECRUITBOT_BUILD_SPEC.md").is_file()
