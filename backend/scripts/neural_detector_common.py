"""Shared utilities for isolated neural chord-detector command line runners.

The wrappers deliberately execute third-party projects in a child process.  The
ChordLab process therefore does not import either project's dependency stack.
"""

from __future__ import annotations

import json
import math
import os
import shlex
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Sequence


class NeuralDetectorError(RuntimeError):
    """An actionable, user-facing runner failure."""


@dataclass(frozen=True)
class CommandResult:
    command: tuple[str, ...]
    runtime_seconds: float
    stdout: str
    stderr: str


def absolute_path(path: Path) -> Path:
    """Return an absolute path without requiring the target to be resolvable."""

    return Path(os.path.abspath(os.fspath(path)))


def require_file(path: Path, description: str) -> Path:
    candidate = absolute_path(path)
    if not candidate.exists():
        raise NeuralDetectorError(f"{description} does not exist: {candidate}")
    if not candidate.is_file():
        raise NeuralDetectorError(f"{description} is not a file: {candidate}")
    return candidate


def require_directory(path: Path, description: str) -> Path:
    candidate = absolute_path(path)
    if not candidate.exists():
        raise NeuralDetectorError(f"{description} does not exist: {candidate}")
    if not candidate.is_dir():
        raise NeuralDetectorError(f"{description} is not a directory: {candidate}")
    return candidate


def require_entry_point(checkout: Path, relative_path: str) -> Path:
    checkout = require_directory(checkout, "model checkout")
    entry_point = checkout / Path(relative_path)
    return require_file(
        entry_point,
        f"official model entry point ({relative_path})",
    )


def validate_output_paths(
    lab_output: Path,
    json_output: Path,
    *,
    protected_inputs: Iterable[Path],
) -> tuple[Path, Path]:
    lab_destination = absolute_path(lab_output)
    json_destination = absolute_path(json_output)
    if lab_destination == json_destination:
        raise NeuralDetectorError("LAB and JSON outputs must use different paths")
    protected = {absolute_path(path) for path in protected_inputs}
    for description, destination in (
        ("LAB", lab_destination),
        ("JSON", json_destination),
    ):
        if destination in protected:
            raise NeuralDetectorError(
                f"{description} output would overwrite an input file: {destination}"
            )
        if destination.exists() and destination.is_dir():
            raise NeuralDetectorError(
                f"{description} output path is a directory: {destination}"
            )
    return lab_destination, json_destination


def format_command(command: Sequence[str]) -> str:
    """Render an argv sequence in the platform's normal copyable syntax."""

    if os.name == "nt":
        return subprocess.list2cmdline(list(command))
    return shlex.join(command)


def _bounded_output(value: str, limit: int = 4000) -> str:
    value = value.strip()
    if len(value) <= limit:
        return value
    return f"... [truncated to final {limit} characters]\n{value[-limit:]}"


def run_external_command(
    command: Sequence[os.PathLike[str] | str],
    *,
    cwd: Path,
    timeout_seconds: float | None = None,
) -> CommandResult:
    """Run a third-party entry point without a shell or environment dump."""

    argv = tuple(os.fspath(part) for part in command)
    if not argv:
        raise NeuralDetectorError("external model command is empty")
    rendered = format_command(argv)
    started = time.perf_counter()
    try:
        completed = subprocess.run(
            argv,
            cwd=os.fspath(cwd),
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            check=False,
            shell=False,
            timeout=timeout_seconds,
        )
    except subprocess.TimeoutExpired as error:
        elapsed = time.perf_counter() - started
        raise NeuralDetectorError(
            "external model command timed out after "
            f"{elapsed:.3f} seconds\ncommand: {rendered}"
        ) from error
    except OSError as error:
        raise NeuralDetectorError(
            f"could not start external model command: {error}\ncommand: {rendered}"
        ) from error

    elapsed = time.perf_counter() - started
    if completed.returncode != 0:
        details: list[str] = [
            f"external model command failed with exit code {completed.returncode}",
            f"command: {rendered}",
            f"runtime_seconds: {elapsed:.3f}",
        ]
        if completed.stderr.strip():
            details.append(f"stderr:\n{_bounded_output(completed.stderr)}")
        if completed.stdout.strip():
            details.append(f"stdout:\n{_bounded_output(completed.stdout)}")
        if not completed.stderr.strip() and not completed.stdout.strip():
            details.append("the external process produced no diagnostic output")
        raise NeuralDetectorError("\n".join(details))

    return CommandResult(
        command=argv,
        runtime_seconds=elapsed,
        stdout=completed.stdout,
        stderr=completed.stderr,
    )


def with_run_context(error: NeuralDetectorError, result: CommandResult) -> NeuralDetectorError:
    """Attach reproducibility details to a post-inference validation failure."""

    return NeuralDetectorError(
        f"{error}\nexternal command: {format_command(result.command)}\n"
        f"runtime_seconds: {result.runtime_seconds:.3f}"
    )


def parse_lab_text(text: str, *, source: str = "LAB output") -> list[dict[str, object]]:
    """Parse strict ``start end chord`` LAB rows and validate their timeline."""

    chords: list[dict[str, object]] = []
    previous_end: float | None = None
    for line_number, raw_line in enumerate(text.splitlines(), start=1):
        stripped = raw_line.strip()
        if not stripped:
            continue
        fields = stripped.split()
        if len(fields) != 3:
            raise NeuralDetectorError(
                f"malformed {source} row {line_number}: expected "
                f"'start end chord', got {raw_line!r}"
            )
        start_text, end_text, chord = fields
        try:
            start = float(start_text)
            end = float(end_text)
        except ValueError as error:
            raise NeuralDetectorError(
                f"malformed {source} row {line_number}: start and end must be numbers"
            ) from error

        if not math.isfinite(start) or not math.isfinite(end):
            raise NeuralDetectorError(
                f"malformed {source} row {line_number}: times must be finite"
            )
        if start < 0:
            raise NeuralDetectorError(
                f"invalid {source} row {line_number}: start must be non-negative"
            )
        if end <= start:
            raise NeuralDetectorError(
                f"invalid {source} row {line_number}: end ({end}) must be greater "
                f"than start ({start})"
            )
        if previous_end is not None and start < previous_end:
            raise NeuralDetectorError(
                f"invalid {source} row {line_number}: interval starts at {start}, "
                f"before the previous interval ends at {previous_end}"
            )

        chords.append({"start": start, "end": end, "chord": chord})
        previous_end = end

    if not chords:
        raise NeuralDetectorError(f"{source} contains no chord intervals")
    return chords


def parse_lab_file(path: Path, *, model_name: str) -> tuple[bytes, list[dict[str, object]]]:
    if not path.exists():
        raise NeuralDetectorError(
            f"{model_name} completed but did not create the expected LAB file: {path}"
        )
    if not path.is_file():
        raise NeuralDetectorError(
            f"{model_name} LAB output path is not a file: {path}"
        )
    try:
        raw = path.read_bytes()
        text = raw.decode("utf-8-sig")
    except UnicodeDecodeError as error:
        raise NeuralDetectorError(
            f"{model_name} LAB output is not valid UTF-8: {path}"
        ) from error
    except OSError as error:
        raise NeuralDetectorError(
            f"could not read {model_name} LAB output {path}: {error}"
        ) from error
    return raw, parse_lab_text(text, source=f"{model_name} LAB output")


def chordlab_result(detector: str, chords: Iterable[dict[str, object]]) -> dict[str, object]:
    return {
        "status": "done",
        "detector": detector,
        "chords": list(chords),
    }


def _write_output(destination: Path, payload: bytes) -> None:
    destination = absolute_path(destination)
    try:
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_bytes(payload)
    except OSError as error:
        raise NeuralDetectorError(f"could not write output {destination}: {error}") from error


def publish_outputs(
    *,
    raw_lab: bytes,
    chords: Sequence[dict[str, object]],
    detector: str,
    lab_output: Path,
    json_output: Path,
) -> tuple[Path, Path]:
    lab_destination = absolute_path(lab_output)
    json_destination = absolute_path(json_output)
    if lab_destination == json_destination:
        raise NeuralDetectorError("LAB and JSON outputs must use different paths")

    result = chordlab_result(detector, chords)
    json_payload = (
        json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    ).encode("utf-8")
    _write_output(lab_destination, raw_lab)
    _write_output(json_destination, json_payload)
    return lab_destination, json_destination


def emit_run_report(
    result: CommandResult,
    *,
    lab_output: Path,
    json_output: Path,
    segment_count: int,
) -> None:
    print(f"external command: {format_command(result.command)}")
    print(f"runtime_seconds: {result.runtime_seconds:.3f}")
    print(f"segments: {segment_count}")
    print(f"LAB output: {absolute_path(lab_output)}")
    print(f"JSON output: {absolute_path(json_output)}")


def fail_cli(error: BaseException) -> int:
    print(f"error: {error}", file=sys.stderr)
    return 2
