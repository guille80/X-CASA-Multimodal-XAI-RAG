"""Tests de scripts/sdd_state_commit.py (HARNESS-002).

Todos los tests ejercitan el script contra repositorios Git temporales
(``tmp_path`` + ``git init`` + commits locales) mediante ``--repo``. Ninguno
ejecuta el script contra el repositorio real y ninguno crea commits en él.
"""

import re
import subprocess
import sys
from pathlib import Path

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "sdd_state_commit.py"
STATE_REL = ".sdd/execution-state.json"
JOURNAL_REL = "JOURNAL.md"
FIXED_MESSAGE = "chore(sdd): sync execution state and journal"


def _run(root, *args):
    return subprocess.run(
        ["git", *args],
        cwd=root,
        capture_output=True,
        text=True,
        check=False,
    )


def _run_script(root, *args):
    return subprocess.run(
        [sys.executable, str(SCRIPT), "--repo", str(root), *args],
        capture_output=True,
        text=True,
        check=False,
    )


def _init_repo(root):
    root.mkdir(parents=True, exist_ok=True)
    assert _run(root, "init", "-q").returncode == 0
    assert _run(root, "config", "user.email", "test@example.invalid").returncode == 0
    assert _run(root, "config", "user.name", "Test").returncode == 0
    assert _run(root, "config", "commit.gpgsign", "false").returncode == 0


def _write(path, text):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def _seed(root):
    """Repo temporal con estado, JOURNAL y un fichero ajeno, todo commiteado."""
    _write(
        root / STATE_REL,
        '{"schema_version": "1.0", "phase": "IN_PROGRESS"}\n',
    )
    _write(root / JOURNAL_REL, "# JOURNAL\n\n| fecha | resultado |\n|---|---|\n")
    _write(root / "notes.txt", "contenido ajeno\n")
    assert _run(root, "add", "-A").returncode == 0
    result = _run(root, "commit", "-q", "-m", "seed")
    assert result.returncode == 0, result.stderr


def _modify(path, extra):
    path.write_text(path.read_text(encoding="utf-8") + extra, encoding="utf-8")


def _head(root):
    result = _run(root, "rev-parse", "HEAD")
    assert result.returncode == 0, result.stderr
    return result.stdout.strip()


def _status(root):
    result = _run(root, "status", "--porcelain")
    assert result.returncode == 0, result.stderr
    return result.stdout


def _cached(root):
    result = _run(root, "diff", "--cached", "--name-only")
    assert result.returncode == 0, result.stderr
    return [line for line in result.stdout.splitlines() if line.strip()]


def _state_commit(root):
    result = _run(root, "log", "-1", "--format=%H", "--", STATE_REL)
    assert result.returncode == 0, result.stderr
    return result.stdout.strip()


def _make_repo_with_changes(tmp_path):
    root = tmp_path / "repo"
    _init_repo(root)
    _seed(root)
    _modify(root / STATE_REL, "\n")
    _modify(root / JOURNAL_REL, "- entrada de prueba\n")
    return root


def test_dry_run_writes_nothing(tmp_path):
    """--dry-run: exit 0 y git status --porcelain idéntico antes/después."""
    root = _make_repo_with_changes(tmp_path)
    state = root / STATE_REL
    journal = root / JOURNAL_REL
    status_before = _status(root)
    head_before = _head(root)
    state_before = state.read_bytes()
    journal_before = journal.read_bytes()

    result = _run_script(root, "--dry-run")

    assert result.returncode == 0, result.stderr
    assert "DRY RUN" in result.stderr
    assert result.stdout.strip() == ""
    assert _status(root) == status_before
    assert _head(root) == head_before
    assert state.read_bytes() == state_before
    assert journal.read_bytes() == journal_before
    assert _cached(root) == []


def test_preflight_shas_reported_before_any_write(tmp_path):
    """Criterio 1: head_sha y state_commit_sha se capturan antes de escribir."""
    root = _make_repo_with_changes(tmp_path)
    head = _head(root)
    state_commit = _state_commit(root)
    assert state_commit, "el seed debió tocar el estado"

    result = _run_script(root, "--dry-run")

    assert result.returncode == 0, result.stderr
    assert f"head_sha: {head}" in result.stderr
    assert f"state_commit_sha: {state_commit}" in result.stderr


def test_real_run_commits_only_the_two_allowed_files(tmp_path):
    """Stagea solo los dos paths permitidos; el fichero ajeno no se toca."""
    root = _make_repo_with_changes(tmp_path)
    notes = root / "notes.txt"
    _modify(notes, "cambio ajeno sin stagear\n")
    head_before = _head(root)

    result = _run_script(root)

    assert result.returncode == 0, result.stderr
    sha = result.stdout.strip()
    assert re.fullmatch(r"[0-9a-f]{40}", sha)
    assert sha == _head(root)
    assert sha != head_before
    assert head_before in result.stderr

    committed = set(
        _run(root, "show", "--name-only", "--format=", "HEAD").stdout.split()
    )
    assert committed == {STATE_REL, JOURNAL_REL}
    assert _cached(root) == []
    status = _status(root)
    assert "notes.txt" in status
    assert STATE_REL not in status
    assert JOURNAL_REL not in status


def test_commit_message_is_fixed(tmp_path):
    """El asunto del commit es literalmente el mensaje fijo del contrato."""
    root = _make_repo_with_changes(tmp_path)

    result = _run_script(root)

    assert result.returncode == 0, result.stderr
    subject = _run(root, "log", "-1", "--format=%s").stdout.strip()
    assert subject == FIXED_MESSAGE


def test_no_self_reference_sha_not_written_into_state(tmp_path):
    """No autorreferencia: el SHA solo sale por stdout, jamás en los ficheros."""
    root = _make_repo_with_changes(tmp_path)
    state = root / STATE_REL
    journal = root / JOURNAL_REL
    state_before = state.read_bytes()
    journal_before = journal.read_bytes()
    head_before = _head(root)

    result = _run_script(root)

    assert result.returncode == 0, result.stderr
    sha = result.stdout.strip()
    assert sha != head_before
    assert state.read_bytes() == state_before
    assert journal.read_bytes() == journal_before
    assert sha.encode() not in state_before
    assert sha.encode() not in journal_before
    assert head_before.encode() not in state_before


def test_foreign_staged_file_is_rejected(tmp_path):
    """Stage ajeno: exit != 0, sin commit y sin modificar el stage existente."""
    root = _make_repo_with_changes(tmp_path)
    assert _run(root, "add", "notes.txt").returncode == 0
    cached_before = _cached(root)
    assert cached_before == ["notes.txt"]
    head_before = _head(root)
    status_before = _status(root)

    result = _run_script(root)

    assert result.returncode != 0
    assert "notes.txt" in result.stderr
    assert "sin crear commit" in result.stderr
    assert result.stdout.strip() == ""
    assert _head(root) == head_before
    assert _cached(root) == cached_before
    assert _status(root) == status_before


def test_foreign_staged_file_is_rejected_in_dry_run(tmp_path):
    """El rechazo de stage ajeno también aplica en --dry-run."""
    root = _make_repo_with_changes(tmp_path)
    assert _run(root, "add", "notes.txt").returncode == 0
    head_before = _head(root)

    result = _run_script(root, "--dry-run")

    assert result.returncode != 0
    assert "notes.txt" in result.stderr
    assert result.stdout.strip() == ""
    assert _head(root) == head_before
    assert _cached(root) == ["notes.txt"]


def test_foreign_staged_file_is_rejected_without_local_changes(tmp_path):
    """El check de stage va antes que el de pendientes (falla por stage)."""
    root = _make_repo_with_changes(tmp_path)
    _run(root, "checkout", "--", STATE_REL, JOURNAL_REL)
    assert _cached(root) == []
    assert _run(root, "add", "notes.txt").returncode == 0
    head_before = _head(root)

    result = _run_script(root)

    assert result.returncode != 0
    assert "notes.txt" in result.stderr
    assert "Nada que commitear" not in result.stderr
    assert _head(root) == head_before
    assert _cached(root) == ["notes.txt"]


def test_missing_state_file_fails_without_commit(tmp_path):
    """Falta .sdd/execution-state.json: exit != 0, sin commit."""
    root = _make_repo_with_changes(tmp_path)
    (root / STATE_REL).unlink()
    head_before = _head(root)
    cached_before = _cached(root)

    result = _run_script(root)

    assert result.returncode != 0
    assert STATE_REL in result.stderr
    assert "falta" in result.stderr
    assert result.stdout.strip() == ""
    assert _head(root) == head_before
    assert _cached(root) == cached_before


def test_missing_journal_file_fails_without_commit(tmp_path):
    """Falta JOURNAL.md: exit != 0, sin commit."""
    root = _make_repo_with_changes(tmp_path)
    (root / JOURNAL_REL).unlink()
    head_before = _head(root)
    cached_before = _cached(root)

    result = _run_script(root)

    assert result.returncode != 0
    assert JOURNAL_REL in result.stderr
    assert "falta" in result.stderr
    assert result.stdout.strip() == ""
    assert _head(root) == head_before
    assert _cached(root) == cached_before


def test_nothing_to_commit_is_noop_exit_zero(tmp_path):
    """Idempotencia: sin cambios en los dos ficheros, exit 0 y sin commit."""
    root = tmp_path / "repo"
    _init_repo(root)
    _seed(root)
    status_before = _status(root)
    head_before = _head(root)

    result = _run_script(root)

    assert result.returncode == 0, result.stderr
    assert "Nada que commitear" in result.stderr
    assert result.stdout.strip() == ""
    assert _head(root) == head_before
    assert _status(root) == status_before
    assert _cached(root) == []


def test_script_source_has_no_file_writes_or_push(tmp_path):
    """Estático: el script no usa APIs de escritura ni invoca push."""
    source = SCRIPT.read_text(encoding="utf-8")
    assert ".write_text(" not in source
    assert ".write_bytes(" not in source
    assert "open(" not in source
    assert re.search(r"""["']push["']""", source) is None
