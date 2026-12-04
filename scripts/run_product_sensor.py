#!/usr/bin/env python3
"""Sensor de producto: ejecuta los sensores de software y self-tests documentados.

Implementa los 9 pasos de ``docs/operations/ai-evaluation-baseline.md`` SS3.3
que son ejecutables en el entorno soportado (sin LLM real ni corpus real).
"""

from __future__ import annotations

import argparse
import json
import platform
import re
import subprocess
import sys
import time
from datetime import UTC, datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUTPUT_DIR = ROOT / "evaluations" / "runs"
TRUNCATE_LIMIT = 4000
STEP_TIMEOUT = 600


def _utc_now() -> datetime:
    return datetime.now(UTC)


def _iso(dt: datetime) -> str:
    return dt.strftime("%Y-%m-%dT%H:%M:%SZ")


def _compact(dt: datetime) -> str:
    return dt.strftime("%Y%m%dT%H%M%SZ")


def _truncate(text: str) -> str:
    if text is None:
        return ""
    if len(text) <= TRUNCATE_LIMIT:
        return text
    return text[:TRUNCATE_LIMIT] + "\n...[truncated]"


def _run_command(cmd: list[str]) -> tuple[int, str, str, float]:
    start = time.monotonic()
    try:
        proc = subprocess.run(
            cmd,
            cwd=ROOT,
            capture_output=True,
            text=True,
            timeout=STEP_TIMEOUT,
            check=False,
        )
        rc = proc.returncode
        out = proc.stdout
        err = proc.stderr
    except subprocess.TimeoutExpired as exc:
        rc = 124
        out = exc.stdout or ""
        err = (exc.stderr or "") + f"\n[timeout after {STEP_TIMEOUT}s]"
    except FileNotFoundError as exc:
        rc = 127
        out = ""
        err = str(exc)
    except Exception as exc:  # noqa: BLE001 - registrar cualquier fallo
        rc = 1
        out = ""
        err = f"{type(exc).__name__}: {exc}"
    duration = time.monotonic() - start
    return rc, _truncate(out), _truncate(err), round(duration, 3)


def _parse_pytest_counts(stdout: str, stderr: str) -> dict:
    text = (stdout or "") + "\n" + (stderr or "")
    counts: dict = {}
    for key in ("passed", "failed", "error", "errors", "skipped", "xfailed", "xpassed"):
        pattern = rf"(\d+)\s+{re.escape(key)}\b"
        match = re.search(pattern, text)
        if match:
            counts[key] = int(match.group(1))
    sub = re.search(r"(\d+)\s+subtests?\s+passed", text)
    if sub:
        counts["subtests_passed"] = int(sub.group(1))
    if "subtests_passed" not in counts:
        sub2 = re.search(r"(\d+)\s+subtest", text)
        if sub2:
            counts["subtests"] = int(sub2.group(1))
    return counts


def _step(
    step_id: int,
    name: str,
    command_str: str,
    cmd: list[str],
    skip: bool,
) -> dict:
    if skip:
        return {
            "id": step_id,
            "name": name,
            "command": command_str,
            "status": "skipped",
            "mandatory": False,
            "exit_code": None,
            "duration_seconds": 0.0,
            "stdout": "",
            "stderr": "",
            "metrics": {},
            "notes": "Saltado por --skip-network (paso que puede descargar pesos/modelos).",
        }
    rc, out, err, duration = _run_command(cmd)
    metrics: dict = {}
    if name == "pytest":
        metrics = _parse_pytest_counts(out, err)
    return {
        "id": step_id,
        "name": name,
        "command": command_str,
        "status": "pass" if rc == 0 else "fail",
        "mandatory": True,
        "exit_code": rc,
        "duration_seconds": duration,
        "stdout": out,
        "stderr": err,
        "metrics": metrics,
        "notes": "",
    }


def _build_steps(skip_network: bool) -> list[dict]:
    skip_e2e = bool(skip_network)
    return [
        _step(1, "git-rev-parse-head", "git rev-parse HEAD",
              ["git", "rev-parse", "HEAD"], False),
        _step(2, "git-status-porcelain", "git status --porcelain",
              ["git", "status", "--porcelain"], False),
        _step(3, "validate-harness", "python scripts/validate_harness.py",
              [sys.executable, "scripts/validate_harness.py"], False),
        _step(4, "pytest", "python -m pytest -q --ignore=feature_extraction/Test_on_test.py",
              [sys.executable, "-m", "pytest", "-q", "--ignore=feature_extraction/Test_on_test.py"],
              False),
        _step(5, "ruff", "python -m ruff check .",
              [sys.executable, "-m", "ruff", "check", "."], False),
        _step(6, "xai-gradcam", "python xai/gradcam.py",
              [sys.executable, "xai/gradcam.py"], False),
        _step(7, "rag-simple-retriever", "python rag/simple_retriever.py",
              [sys.executable, "rag/simple_retriever.py"], False),
        _step(8, "e2e-simple", "python examples/classify_and_retrieve.py",
              [sys.executable, "examples/classify_and_retrieve.py"], skip_e2e),
        _step(9, "e2e-semantic",
              "python examples/classify_and_retrieve.py --retriever semantic",
              [sys.executable, "examples/classify_and_retrieve.py", "--retriever", "semantic"],
              skip_e2e),
    ]


def _working_tree_clean(steps: list[dict]) -> bool:
    for s in steps:
        if s["name"] == "git-status-porcelain":
            if s["exit_code"] != 0:
                return False
            return (s["stdout"] or "").strip() == ""
    return False


def _sha(steps: list[dict]) -> str | None:
    for s in steps:
        if s["name"] == "git-rev-parse-head" and s["exit_code"] == 0:
            return (s["stdout"] or "").strip() or None
    return None


def _suite_counts(steps: list[dict]) -> dict:
    for s in steps:
        if s["name"] == "pytest":
            return s.get("metrics", {}) or {}
    return {}


def _write_manifest(path: Path, manifest: dict) -> None:
    path.write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )


def _write_report(path: Path, manifest: dict) -> None:
    lines: list[str] = []
    lines.append(f"# Sensor de producto — {manifest['run_id']}")
    lines.append("")
    lines.append(f"- Timestamp UTC: {manifest['timestamp_utc']}")
    lines.append(f"- SHA evaluado: {manifest['sha']}")
    lines.append(f"- Árbol limpio: {manifest['working_tree_clean']}")
    lines.append(f"- Todos los pasos obligatorios pasan: {manifest['all_mandatory_passed']}")
    lines.append("")
    lines.append("## Entorno")
    lines.append("")
    for k, v in manifest["environment"].items():
        lines.append(f"- {k}: {v}")
    lines.append("")
    lines.append("## Pasos")
    lines.append("")
    lines.append("| # | Paso | Estado | Exit code | Duración (s) |")
    lines.append("|---|---|---|---|---|")
    for s in manifest["steps"]:
        ec = s["exit_code"] if s["exit_code"] is not None else "-"
        lines.append(
            f"| {s['id']} | {s['name']} | {s['status']} | {ec} | "
            f"{s['duration_seconds']} |"
        )
    lines.append("")
    counts = manifest.get("suite_counts") or {}
    if counts:
        lines.append("## Conteos de suite (parseados)")
        lines.append("")
        for k, v in counts.items():
            lines.append(f"- {k}: {v}")
        lines.append("")
    lines.append("## Notas")
    lines.append("")
    lines.append(
        "Los conteos se parsean del stdout de pytest cuando es posible; "
        "no se inventan métricas. Las omisiones por recursos ausentes se "
        "registran como E0 y no se presentan como éxito."
    )
    lines.append("")
    path.write_text("\n".join(lines), encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Sensor de producto (sensores de software y self-tests).",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help="Directorio de salida para manifiesto e informe (default: evaluations/runs).",
    )
    parser.add_argument(
        "--skip-network",
        action="store_true",
        help="Saltar pasos que pueden descargar pesos/modelos (E2E).",
    )
    args = parser.parse_args()

    output_dir = args.output_dir
    if not output_dir.is_absolute():
        output_dir = (Path.cwd() / output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    started = _utc_now()
    steps = _build_steps(args.skip_network)

    sha = _sha(steps)
    wtc = _working_tree_clean(steps)
    counts = _suite_counts(steps)

    all_mandatory = all(
        (s["exit_code"] == 0) for s in steps if s.get("mandatory")
    )

    manifest = {
        "run_id": _compact(started),
        "timestamp_utc": _iso(started),
        "sha": sha,
        "working_tree_clean": wtc,
        "environment": {
            "python": sys.version.split()[0],
            "platform": platform.platform(),
            "system": platform.system(),
            "machine": platform.machine(),
        },
        "skip_network": bool(args.skip_network),
        "steps": steps,
        "suite_counts": counts,
        "all_mandatory_passed": all_mandatory,
    }

    stamp = _compact(started)
    manifest_path = output_dir / f"{stamp}-manifest.json"
    report_path = output_dir / f"{stamp}-report.md"
    _write_manifest(manifest_path, manifest)
    _write_report(report_path, manifest)

    print(f"Manifiesto: {manifest_path}")
    print(f"Informe:    {report_path}")
    print(f"SHA: {sha}  árbol limpio: {wtc}  todos obligatorios: {all_mandatory}")
    for s in steps:
        print(f"  [{s['id']}] {s['name']}: {s['status']} (exit={s['exit_code']})")

    return 0 if all_mandatory else 1


if __name__ == "__main__":
    sys.exit(main())
