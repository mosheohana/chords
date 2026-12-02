"""Run the official ChordFormer single-file inference entry point."""

from __future__ import annotations

import argparse
import tempfile
from pathlib import Path
from typing import Sequence

try:
    from .neural_detector_common import (
        NeuralDetectorError,
        emit_run_report,
        fail_cli,
        parse_lab_file,
        publish_outputs,
        require_directory,
        require_entry_point,
        require_file,
        run_external_command,
        validate_output_paths,
        with_run_context,
    )
except ImportError:  # Supports ``python scripts/run_chordformer.py``.
    from neural_detector_common import (  # type: ignore[no-redef]
        NeuralDetectorError,
        emit_run_report,
        fail_cli,
        parse_lab_file,
        publish_outputs,
        require_directory,
        require_entry_point,
        require_file,
        run_external_command,
        validate_output_paths,
        with_run_context,
    )


DETECTOR_NAME = "chordformer"
ENTRY_POINT = "chord_recognition.py"
VOCABULARIES = ("full", "ismir2017", "submission", "extended")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Run a user-supplied ChordFormer checkout with its isolated Python "
            "environment, then validate and export LAB plus ChordLab JSON."
        )
    )
    parser.add_argument("audio", type=Path, help="single local audio file")
    parser.add_argument(
        "--python",
        required=True,
        type=Path,
        dest="python_executable",
        help="Python executable from the isolated ChordFormer environment",
    )
    parser.add_argument(
        "--repo",
        required=True,
        type=Path,
        help="path to the ChordFormer checkout",
    )
    parser.add_argument(
        "--vocabulary",
        choices=VOCABULARIES,
        help="optional official HMM chord vocabulary (upstream default if omitted)",
    )
    parser.add_argument("--lab-output", required=True, type=Path)
    parser.add_argument("--json-output", required=True, type=Path)
    parser.add_argument(
        "--timeout-seconds",
        type=float,
        default=None,
        help="optional positive subprocess timeout; omitted means no timeout",
    )
    return parser


def run(args: argparse.Namespace) -> int:
    audio = require_file(args.audio, "audio file")
    python_executable = require_file(args.python_executable, "isolated Python executable")
    repo = require_directory(args.repo, "ChordFormer checkout")
    entry_point = require_entry_point(repo, ENTRY_POINT)
    lab_output, json_output = validate_output_paths(
        args.lab_output,
        args.json_output,
        protected_inputs=(audio, python_executable, entry_point),
    )
    if args.timeout_seconds is not None and args.timeout_seconds <= 0:
        raise NeuralDetectorError("--timeout-seconds must be greater than zero")

    with tempfile.TemporaryDirectory(prefix="chordlab-chordformer-") as temporary:
        generated_lab = Path(temporary) / f"{audio.stem}.lab"
        command = [python_executable, entry_point, audio, generated_lab]
        if args.vocabulary:
            command.append(args.vocabulary)
        result = run_external_command(
            command,
            cwd=repo,
            timeout_seconds=args.timeout_seconds,
        )
        try:
            raw_lab, chords = parse_lab_file(generated_lab, model_name="ChordFormer")
            publish_outputs(
                raw_lab=raw_lab,
                chords=chords,
                detector=DETECTOR_NAME,
                lab_output=lab_output,
                json_output=json_output,
            )
        except NeuralDetectorError as error:
            raise with_run_context(error, result) from error

    emit_run_report(
        result,
        lab_output=lab_output,
        json_output=json_output,
        segment_count=len(chords),
    )
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    try:
        return run(parser.parse_args(argv))
    except (NeuralDetectorError, OSError) as error:
        return fail_cli(error)


if __name__ == "__main__":
    raise SystemExit(main())
