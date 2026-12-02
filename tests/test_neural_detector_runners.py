import json
import os
import subprocess
import sys
import tempfile
import textwrap
import unittest
from pathlib import Path
from unittest import mock


REPOSITORY_ROOT = Path(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
SCRIPTS_DIR = REPOSITORY_ROOT / "scripts"
if os.fspath(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, os.fspath(SCRIPTS_DIR))

import neural_detector_common as common  # noqa: E402


CHORDMINI_RUNNER = SCRIPTS_DIR / "run_chordmini.py"
CHORDFORMER_RUNNER = SCRIPTS_DIR / "run_chordformer.py"


CHORDMINI_FAKE = r"""
import argparse
import json
from pathlib import Path

parser = argparse.ArgumentParser()
parser.add_argument("--audio_dir", required=True)
parser.add_argument("--save_dir", required=True)
parser.add_argument("--config", required=True)
parser.add_argument("--model_type", required=True)
parser.add_argument("--checkpoint", required=True)
parser.add_argument("--smooth_logits", action="store_true")
parser.add_argument("--use_overlap", action="store_true")
parser.add_argument("--use_gaussian", action="store_true")
parser.add_argument("--kernel_size", required=True)
parser.add_argument("--vote_aggregation", required=True)
parser.add_argument("--min_segment_duration", required=True)
parser.add_argument("--smooth_predictions", action="store_true")
args = parser.parse_args()
Path("seen.json").write_text(json.dumps(vars(args)), encoding="utf-8")
output = Path(args.save_dir) / (Path(args.audio_dir).stem + ".lab")
output.write_text("0.000 1.250 C:maj\n1.250 2.500 G:7\n", encoding="utf-8")
"""


CHORDFORMER_FAKE = r"""
import json
import sys
from pathlib import Path

audio, output, *vocabulary = sys.argv[1:]
Path("seen.json").write_text(
    json.dumps({"audio": audio, "output": output, "vocabulary": vocabulary}),
    encoding="utf-8",
)
Path(output).write_text("0 0.75 N\n0.75 3.0 F#:min\n", encoding="utf-8")
"""


class NeuralRunnerTestCase(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.root = Path(self.temporary.name)
        self.audio = self.root / "song with spaces.wav"
        self.audio.write_bytes(b"fake audio")

    def tearDown(self):
        self.temporary.cleanup()

    def write_script(self, relative_path, source):
        destination = self.root / relative_path
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_text(textwrap.dedent(source).lstrip(), encoding="utf-8")
        return destination

    def run_cli(self, runner, *arguments):
        return subprocess.run(
            [sys.executable, os.fspath(runner), *map(os.fspath, arguments)],
            cwd=os.fspath(REPOSITORY_ROOT),
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            check=False,
        )


class LabValidationTests(unittest.TestCase):
    def test_valid_lab_is_converted_without_changing_labels(self):
        self.assertEqual(
            common.parse_lab_text("0 1 C:maj7\n1.25 2.5 N\n"),
            [
                {"start": 0.0, "end": 1.0, "chord": "C:maj7"},
                {"start": 1.25, "end": 2.5, "chord": "N"},
            ],
        )

    def test_malformed_row_is_rejected_with_line_number(self):
        with self.assertRaisesRegex(common.NeuralDetectorError, "row 2"):
            common.parse_lab_text("0 1 C\nnot-a-row\n")

    def test_overlap_is_rejected(self):
        with self.assertRaisesRegex(common.NeuralDetectorError, "previous interval ends"):
            common.parse_lab_text("0 1 C\n0.5 2 G\n")

    def test_non_positive_duration_is_rejected(self):
        with self.assertRaisesRegex(common.NeuralDetectorError, "must be greater"):
            common.parse_lab_text("1 1 C\n")

    def test_negative_and_non_finite_times_are_rejected(self):
        for value, message in (("-1 2 C", "non-negative"), ("0 nan C", "finite")):
            with self.subTest(value=value):
                with self.assertRaisesRegex(common.NeuralDetectorError, message):
                    common.parse_lab_text(value)

    @mock.patch("neural_detector_common.subprocess.run")
    def test_external_command_explicitly_disables_shell(self, subprocess_run):
        subprocess_run.return_value = subprocess.CompletedProcess(
            args=["python", "model.py"], returncode=0, stdout="", stderr=""
        )
        common.run_external_command(
            ["python", "model.py"], cwd=Path.cwd()
        )
        self.assertIs(subprocess_run.call_args.kwargs["shell"], False)


class ChordMiniRunnerTests(NeuralRunnerTestCase):
    def test_runs_official_btc_interface_and_writes_contract_outputs(self):
        repo = self.root / "ChordMini"
        self.write_script("ChordMini/src/evaluation/test.py", CHORDMINI_FAKE)
        checkpoint = repo / "checkpoints" / "btc_model_best.pth"
        checkpoint.parent.mkdir(parents=True)
        checkpoint.write_bytes(b"checkpoint")
        config = repo / "config" / "ChordMini.yaml"
        config.parent.mkdir(parents=True)
        config.write_text("model: fake\n", encoding="utf-8")
        lab_output = self.root / "results" / "mini.lab"
        json_output = self.root / "results" / "mini.json"

        completed = self.run_cli(
            CHORDMINI_RUNNER,
            self.audio,
            "--python",
            sys.executable,
            "--repo",
            repo,
            "--checkpoint",
            checkpoint,
            "--config",
            config,
            "--lab-output",
            lab_output,
            "--json-output",
            json_output,
        )

        self.assertEqual(completed.returncode, 0, completed.stderr)
        self.assertEqual(
            lab_output.read_text(encoding="utf-8"),
            "0.000 1.250 C:maj\n1.250 2.500 G:7\n",
        )
        result = json.loads(json_output.read_text(encoding="utf-8"))
        self.assertEqual(result["status"], "done")
        self.assertEqual(result["detector"], "chordmini-btc-cl")
        self.assertEqual(
            result["chords"],
            [
                {"start": 0.0, "end": 1.25, "chord": "C:maj"},
                {"start": 1.25, "end": 2.5, "chord": "G:7"},
            ],
        )
        self.assertEqual(set(result), {"status", "detector", "chords"})

        seen = json.loads((repo / "seen.json").read_text(encoding="utf-8"))
        self.assertEqual(seen["audio_dir"], os.fspath(self.audio))
        self.assertEqual(seen["model_type"], "BTC")
        self.assertEqual(seen["kernel_size"], "9")
        self.assertEqual(seen["vote_aggregation"], "logit")
        self.assertEqual(seen["min_segment_duration"], "0.5")
        for flag in (
            "smooth_logits",
            "use_overlap",
            "use_gaussian",
            "smooth_predictions",
        ):
            self.assertIs(seen[flag], True)
        self.assertIn("external command:", completed.stdout)
        self.assertIn("runtime_seconds:", completed.stdout)
        self.assertIn("segments: 2", completed.stdout)

    def test_missing_expected_lab_is_actionable_and_nonzero(self):
        repo = self.root / "ChordMini"
        self.write_script("ChordMini/src/evaluation/test.py", "pass\n")
        checkpoint = self.root / "checkpoint.pth"
        checkpoint.write_bytes(b"checkpoint")
        config = self.root / "config.yaml"
        config.write_text("fake: true\n", encoding="utf-8")
        lab_output = self.root / "out.lab"
        json_output = self.root / "out.json"

        completed = self.run_cli(
            CHORDMINI_RUNNER,
            self.audio,
            "--python",
            sys.executable,
            "--repo",
            repo,
            "--checkpoint",
            checkpoint,
            "--config",
            config,
            "--lab-output",
            lab_output,
            "--json-output",
            json_output,
        )

        self.assertNotEqual(completed.returncode, 0)
        self.assertIn("did not create the expected LAB file", completed.stderr)
        self.assertFalse(lab_output.exists())
        self.assertFalse(json_output.exists())


class ChordFormerRunnerTests(NeuralRunnerTestCase):
    def test_runs_positional_interface_with_optional_vocabulary(self):
        repo = self.root / "ChordFormer"
        self.write_script("ChordFormer/chord_recognition.py", CHORDFORMER_FAKE)
        lab_output = self.root / "results" / "former.lab"
        json_output = self.root / "results" / "former.json"

        completed = self.run_cli(
            CHORDFORMER_RUNNER,
            self.audio,
            "--python",
            sys.executable,
            "--repo",
            repo,
            "--vocabulary",
            "full",
            "--lab-output",
            lab_output,
            "--json-output",
            json_output,
        )

        self.assertEqual(completed.returncode, 0, completed.stderr)
        seen = json.loads((repo / "seen.json").read_text(encoding="utf-8"))
        self.assertEqual(seen["audio"], os.fspath(self.audio))
        self.assertEqual(seen["vocabulary"], ["full"])
        result = json.loads(json_output.read_text(encoding="utf-8"))
        self.assertEqual(result["status"], "done")
        self.assertEqual(result["detector"], "chordformer")
        self.assertEqual(result["chords"][0]["chord"], "N")
        self.assertEqual(result["chords"][1]["chord"], "F#:min")
        self.assertIn("external command:", completed.stdout)
        self.assertIn("runtime_seconds:", completed.stdout)

    def test_failed_external_process_reports_exit_command_and_stderr(self):
        repo = self.root / "ChordFormer"
        self.write_script(
            "ChordFormer/chord_recognition.py",
            "import sys\nprint('weights missing', file=sys.stderr)\nraise SystemExit(7)\n",
        )

        completed = self.run_cli(
            CHORDFORMER_RUNNER,
            self.audio,
            "--python",
            sys.executable,
            "--repo",
            repo,
            "--lab-output",
            self.root / "out.lab",
            "--json-output",
            self.root / "out.json",
        )

        self.assertNotEqual(completed.returncode, 0)
        self.assertIn("exit code 7", completed.stderr)
        self.assertIn("weights missing", completed.stderr)
        self.assertIn("command:", completed.stderr)

    def test_overlapping_model_output_is_rejected_before_publication(self):
        repo = self.root / "ChordFormer"
        self.write_script(
            "ChordFormer/chord_recognition.py",
            "import sys\nfrom pathlib import Path\n"
            "Path(sys.argv[2]).write_text('0 2 C\\n1 3 G\\n', encoding='utf-8')\n",
        )
        lab_output = self.root / "out.lab"
        json_output = self.root / "out.json"

        completed = self.run_cli(
            CHORDFORMER_RUNNER,
            self.audio,
            "--python",
            sys.executable,
            "--repo",
            repo,
            "--lab-output",
            lab_output,
            "--json-output",
            json_output,
        )

        self.assertNotEqual(completed.returncode, 0)
        self.assertIn("previous interval ends", completed.stderr)
        self.assertFalse(lab_output.exists())
        self.assertFalse(json_output.exists())

    def test_missing_checkout_fails_before_subprocess(self):
        completed = self.run_cli(
            CHORDFORMER_RUNNER,
            self.audio,
            "--python",
            sys.executable,
            "--repo",
            self.root / "missing",
            "--lab-output",
            self.root / "out.lab",
            "--json-output",
            self.root / "out.json",
        )
        self.assertNotEqual(completed.returncode, 0)
        self.assertIn("ChordFormer checkout does not exist", completed.stderr)


if __name__ == "__main__":
    unittest.main()
