# Local neural chord-detector runners

ChordLab provides two command-line wrappers for manually trying released neural
models on local audio. ChordFormer can also be enabled in the local studio. Each
third-party project stays in its own virtual environment; the wrappers invoke
that environment's Python executable as a child process and do not import its
packages into ChordLab.

The wrappers never download code or checkpoints. Clone and inspect each project
yourself, then pass explicit local paths.

## What each run produces

Both wrappers write:

- the model-generated `.lab` file, byte-for-byte;
- a UTF-8 JSON file compatible with
  `contracts/chord-analysis.schema.json`;
- the exact external command, wall-clock runtime, interval count, and output
  paths on standard output.

The JSON keeps upstream chord labels unchanged. It omits `confidence` and
`tempo` because neither official LAB entry point supplies them. Empty output,
malformed rows, negative/non-finite times, zero-length intervals, and overlaps
are rejected before public output files are written. Timeline gaps are retained
rather than invented or filled.

## Keep the environments separate

Do not install either model's requirements into ChordLab's existing `.venv`.
On this machine that environment is Python 3.9.2 and resolves into an older
external WinPython installation; it must not be reused for these runners. The
`py` launcher is not installed here, and bare `python` also resolves to the
broken/old WinPython setup, so the examples never rely on either command.

First install Python 3.11 if necessary, set `$Python311` to the **actual full
path** of that interpreter, and verify it. Replace the placeholder before
continuing:

```powershell
$Python311 = 'C:\path\to\your\Python311\python.exe'
if (-not (Test-Path -LiteralPath $Python311 -PathType Leaf)) { throw "Set `$Python311 to a real python.exe path" }
$PythonVersion = & $Python311 -c "import sys; print('.'.join(map(str, sys.version_info[:3])))"
if ($LASTEXITCODE -ne 0 -or $PythonVersion -notlike '3.11.*') { throw "Expected Python 3.11, found: $PythonVersion" }
Write-Host "Using Python $PythonVersion at $Python311"
```

Keep this PowerShell session open so `$Python311` remains assigned for the
commands below. The examples use `C:\models`, but any user-owned directory is
fine. If an upstream revision changes its supported Python versions, create a
separate environment with a compatible explicit interpreter instead of reusing
ChordLab's `.venv`.

### ChordMini BTC-CL

In PowerShell:

```powershell
git clone https://github.com/ptnghia-j/ChordMini.git C:\models\ChordMini
& $Python311 -m venv C:\models\ChordMini\.venv
& C:\models\ChordMini\.venv\Scripts\python.exe -m pip install -r C:\models\ChordMini\requirements.txt
```

Confirm these upstream files exist:

- `C:\models\ChordMini\src\evaluation\test.py`
- `C:\models\ChordMini\config\ChordMini.yaml`
- `C:\models\ChordMini\checkpoints\btc_model_best.pth`

From the ChordLab repository root, run:

```powershell
& $Python311 .\backend\scripts\run_chordmini.py "C:\audio\song.mp3" --python "C:\models\ChordMini\.venv\Scripts\python.exe" --repo "C:\models\ChordMini" --checkpoint "C:\models\ChordMini\checkpoints\btc_model_best.pth" --config "C:\models\ChordMini\config\ChordMini.yaml" --lab-output ".\outputs\neural\song-chordmini.lab" --json-output ".\outputs\neural\song-chordmini.json"
```

The wrapper calls the official `src/evaluation/test.py` BTC path with the
released recommended inference settings:

```text
--smooth_logits --use_overlap --use_gaussian --kernel_size 9
--vote_aggregation logit --min_segment_duration 0.5 --smooth_predictions
```

It expects that entry point to create `<audio-stem>.lab` under its temporary
`--save_dir`.

### ChordFormer

In PowerShell:

```powershell
git clone https://github.com/mwaseemrandhawa/ChordFormer.git C:\models\ChordFormer
git -C C:\models\ChordFormer switch --detach 3da11c078c802b3f5a2ff0f6f8ec184a41537844
& $Python311 -m venv C:\models\ChordFormer\.venv
& C:\models\ChordFormer\.venv\Scripts\python.exe -m pip install -r C:\models\ChordFormer\requirements.txt
```

The default branch removed `cache_data/` in commit `77bec51`. The five original
ensemble checkpoints are present in the authors' earlier revision
`3da11c078c802b3f5a2ff0f6f8ec184a41537844`. Keep all five under `cache_data/`
as expected by `chord_recognition.py`, and check the applicable usage terms
before distributing the model.

The upstream implementation is configured for CUDA and currently selects GPU 5
inside `confor_head16.py`. Before running, inspect its `set_specific_gpu()`
configuration and change the upstream checkout to a GPU available on your
machine. CPU use requires upstream changes and can be substantially slower; the
ChordLab wrapper does not rewrite the model's device selection.

From the ChordLab repository root, run:

```powershell
& $Python311 .\backend\scripts\run_chordformer.py "C:\audio\song.mp3" --python "C:\models\ChordFormer\.venv\Scripts\python.exe" --repo "C:\models\ChordFormer" --lab-output ".\outputs\neural\song-chordformer.lab" --json-output ".\outputs\neural\song-chordformer.json"
```

ChordFormer accepts an optional official HMM vocabulary:

```powershell
& $Python311 .\backend\scripts\run_chordformer.py "C:\audio\song.mp3" --python "C:\models\ChordFormer\.venv\Scripts\python.exe" --repo "C:\models\ChordFormer" --vocabulary full --lab-output ".\outputs\neural\song-chordformer-full.lab" --json-output ".\outputs\neural\song-chordformer-full.json"
```

Allowed values are `full`, `ismir2017`, `submission`, and `extended`. Omitting
the option omits the third positional argument and lets upstream use its
`submission` default.

### Enable ChordFormer in the local studio

Once inference succeeds from the command line, set the interpreter and model
paths and start the existing ChordLab server from the repository root:

```powershell
$env:CHORDLAB_CHORDFORMER_PYTHON = (Resolve-Path '.\tmp\CHORD-013-venv\Scripts\python.exe').Path
$env:CHORDLAB_CHORDFORMER_REPO = (Resolve-Path '.\tmp\CHORD-013-model').Path
& .\.venv\Scripts\python.exe server.py 8001
```

Replace these example paths if the model is installed elsewhere. When configured,
the server listens on loopback only. Open `http://127.0.0.1:8001/he/`, select
**ChordFormer** under analysis mode, and choose a song. The same upload job
returns chord intervals to the existing player and timeline. ChordFormer
processes one job at a time, with a nine-minute model timeout, and does not
return BPM. For the local CPU setup, use a CPU build of PyTorch that supports
restricted checkpoint loading and configure the external checkout to skip CUDA
selection when CUDA is unavailable. Keep the external environment out of Git.

## Timeouts and errors

Inference has no wrapper-imposed timeout by default. Add, for example,
`--timeout-seconds 1800` to stop a child process after 30 minutes.

On failure, the wrapper exits nonzero and reports the missing or invalid path,
the invalid LAB row, or the external exit code and bounded child diagnostics.
It does not print the parent process environment. Common issues are:

- **Entry point missing:** the supplied `--repo` is not the expected project or
  revision.
- **Checkpoint/config missing:** use paths from the same compatible ChordMini
  revision.
- **ChordFormer CUDA device error:** update upstream `set_specific_gpu()` for
  the machine before retrying.
- **Audio decoder error:** verify the upstream environment's FFmpeg/audio
  dependencies and try WAV input to separate codec problems from inference.
- **Expected LAB missing:** the upstream command returned success without
  writing the documented output; inspect that checkout's behavior and version.

## Licensing and privacy

These scripts run locally and do not upload audio. They do not grant a license
to third-party code, model weights, datasets, or outputs.

- ChordMini declares the repository source, configuration, and documentation as
  MIT-licensed, while warning that this does not grant rights to third-party
  datasets. Treat checkpoint rights as unresolved for production until the
  checkpoint's terms are verified with its publisher.
- The ChordFormer repository has no root license file at the time of this
  integration and derives from another research repository. Redistribution and
  commercial-use rights for both code and checkpoints are therefore not
  established. Obtain permission and legal review before production or
  commercial use.

Do not commit cloned projects, environments, checkpoints, test audio, or model
outputs to ChordLab.
