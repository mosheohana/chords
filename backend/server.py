"""
server.py  –  ChordLab backend (async job processing)

Endpoints
---------
GET  /api/health              Liveness probe
POST /api/analyze-audio       Upload audio → returns {jobId} immediately
GET  /api/job/<id>            Poll job status → pending / processing / done / error

Run locally
-----------
    python server.py            # http://localhost:8001
    python server.py 9000       # custom port
"""

import collections
import collections.abc

# madmom 0.16.1 uses removed aliases from collections (Python 3.10+)
for _name in (
    "Callable", "Iterable", "Iterator", "Generator",
    "Mapping", "MutableMapping", "MutableSequence", "MutableSet",
    "Sequence", "Set",
):
    if not hasattr(collections, _name):
        setattr(collections, _name, getattr(collections.abc, _name))

import cgi
import json
import mimetypes
import os
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import traceback
import urllib.parse
import uuid
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

BACKEND_ROOT = Path(__file__).resolve().parent
REPOSITORY_ROOT = BACKEND_ROOT.parent
FRONTEND_ROOT = REPOSITORY_ROOT / "frontend"
GENERATED_DIR = BACKEND_ROOT / "generated"
UPLOADS_DIR = GENERATED_DIR / "uploads"
DEFAULT_PORT = 8001
CHORDFORMER_TIMEOUT_SECONDS = 9 * 60
_chordformer_lock = threading.Lock()

# In-memory job store: {job_id: {status, chords, error, created_at}}
_jobs: dict = {}
_jobs_lock = threading.Lock()

JOB_TTL = 60 * 30  # clean up jobs older than 30 minutes


def _write_log_line(message: str, stream=None):
    """Write a log line without allowing console encoding failures to escape."""
    output = stream or sys.stdout
    try:
        print(message, file=output, flush=True)
        return
    except UnicodeEncodeError:
        encoding = getattr(output, "encoding", None) or "ascii"
        try:
            safe_message = message.encode(
                encoding, errors="backslashreplace"
            ).decode(encoding)
        except (LookupError, UnicodeError):
            safe_message = message.encode(
                "ascii", errors="backslashreplace"
            ).decode("ascii")
    except Exception:
        # Closed or detached logging streams must not affect request handling.
        return

    try:
        print(safe_message, file=output, flush=True)
    except Exception:
        # Logging must never abort an upload request or background job.
        return


def _log(message: str):
    _write_log_line(f"[server] {message}")


def _perf_now() -> float:
    return time.perf_counter()


def _cors_headers():
    return {
        "Access-Control-Allow-Origin": "*",
        "Access-Control-Allow-Methods": "POST, GET, OPTIONS",
        "Access-Control-Allow-Headers": "Content-Type",
    }


# ---------------------------------------------------------------------------
# Background worker
# ---------------------------------------------------------------------------

def _run_job(job_id: str, file_path: str, detector: str, beats_per_chord: int, min_duration: float):
    file_size_mb = Path(file_path).stat().st_size / (1024 * 1024)
    started_at = time.time()
    _log(
        f"job {job_id} started detector={detector} "
        f"beats_per_chord={beats_per_chord} min_duration={min_duration} "
        f"file={Path(file_path).name} size_mb={file_size_mb:.2f}"
    )
    with _jobs_lock:
        _jobs[job_id]["status"] = "processing"

    try:
        chords, tempo = _run_detector(file_path, detector, beats_per_chord, min_duration)
        import numpy as np
        tempo_val = float(np.asarray(tempo).mean()) if tempo is not None else None
        with _jobs_lock:
            _jobs[job_id].update({
                "status": "done",
                "chords": chords,
                "tempo": tempo_val,
                "detector": detector,
            })
        elapsed = time.time() - started_at
        _log(
            f"job {job_id} finished status=done detector={detector} "
            f"segments={len(chords)} tempo={tempo_val} elapsed_s={elapsed:.2f}"
        )
    except Exception as exc:
        elapsed = time.time() - started_at
        _log(
            f"job {job_id} failed detector={detector} "
            f"error={exc!r} elapsed_s={elapsed:.2f}\n{traceback.format_exc()}"
        )
        with _jobs_lock:
            _jobs[job_id].update({
                "status": "error",
                "error": str(exc),
            })


def _run_chordformer(file_path):
    python_value = os.environ.get("CHORDLAB_CHORDFORMER_PYTHON")
    repo_value = os.environ.get("CHORDLAB_CHORDFORMER_REPO")
    if not python_value or not repo_value:
        raise RuntimeError("ChordFormer is not configured on this server.")
    python = Path(python_value).resolve()
    repo = Path(repo_value).resolve()
    if not python.is_file() or not (repo / "chord_recognition.py").is_file():
        raise RuntimeError("The ChordFormer Python or model path is unavailable.")
    checkpoints = [
        repo / "cache_data" / f"chordformer_head16(1.0,1.0)_s{fold}.best.sdict"
        for fold in range(5)
    ]
    if not all(path.is_file() and path.stat().st_size > 0 for path in checkpoints):
        raise RuntimeError("ChordFormer requires all five pretrained checkpoint files.")

    if not _chordformer_lock.acquire(blocking=False):
        raise RuntimeError("ChordFormer is already analyzing a file. Try again when it finishes.")
    try:
        with tempfile.TemporaryDirectory(prefix="chordlab-chordformer-") as temp:
            result_path = Path(temp) / "analysis.json"
            env = os.environ.copy()
            env.setdefault("OMP_NUM_THREADS", "4")
            env.setdefault("MKL_NUM_THREADS", "4")
            command = [
                str(python), str(BACKEND_ROOT / "scripts" / "run_chordformer.py"),
                str(Path(file_path).resolve()), "--python", str(python),
                "--repo", str(repo), "--lab-output", str(Path(temp) / "analysis.lab"),
                "--json-output", str(result_path),
                "--timeout-seconds", str(CHORDFORMER_TIMEOUT_SECONDS),
            ]
            result = subprocess.run(
                command, cwd=BACKEND_ROOT, env=env, capture_output=True,
                encoding="utf-8", errors="replace",
            )
            if result.returncode != 0:
                _log(f"ChordFormer runner error: {result.stderr[-4000:]}")
                raise RuntimeError("ChordFormer could not analyze this file. Check the local server log.")
            return json.loads(result_path.read_text(encoding="utf-8"))["chords"], None
    finally:
        _chordformer_lock.release()


def _run_detector(file_path, detector, beats_per_chord, min_duration):
    started_at = _perf_now()
    _log(f"detector {detector} dispatch started file={Path(file_path).name}")
    if detector == "chordformer":
        return _run_chordformer(file_path)
    if detector in {"advanced", "advanced_simple"}:
        try:
            from .chord_detector_advanced import detect_chords_advanced
        except ImportError:  # Supports ``python backend/server.py``.
            from chord_detector_advanced import detect_chords_advanced
        chords, tempo = detect_chords_advanced(
            file_path,
            min_duration=min_duration,
            simple=detector == "advanced_simple",
            prefer_madmom=True,
        )
        result = chords, tempo
        _log(f"detector {detector} dispatch finished elapsed_s={_perf_now() - started_at:.2f}")
        return result

    if detector == "hmm":
        try:
            from .chord_detector_hmm import detect_chords_hmm, chords_to_dicts
        except ImportError:  # Supports ``python backend/server.py``.
            from chord_detector_hmm import detect_chords_hmm, chords_to_dicts
        chords, tempo = detect_chords_hmm(
            file_path,
            min_duration=min_duration,
            min_confidence=0.0,
            chroma_kind="cqt",
            prefer_madmom=True,
            include_inversions=False,
            compare_naive=False,
        )
        result = chords_to_dicts(chords), tempo
        _log(f"detector {detector} dispatch finished elapsed_s={_perf_now() - started_at:.2f}")
        return result

    if detector == "madmom":
        try:
            from .chord_detector_madmom import detect_chords, chords_to_dicts
        except ImportError:  # Supports ``python backend/server.py``.
            from chord_detector_madmom import detect_chords, chords_to_dicts
        chords = detect_chords(file_path, min_duration=min_duration)
        result = chords_to_dicts(chords), None
        _log(f"detector {detector} dispatch finished elapsed_s={_perf_now() - started_at:.2f}")
        return result

    if detector == "pro":
        try:
            from .chord_detector_pro import detect_with_madmom, chords_to_dicts
        except ImportError:  # Supports ``python backend/server.py``.
            from chord_detector_pro import detect_with_madmom, chords_to_dicts
        chords, tempo = detect_with_madmom(
            file_path, min_dur=min_duration, beats_per_chord=beats_per_chord
        )
        result = chords_to_dicts(chords), tempo
        _log(f"detector {detector} dispatch finished elapsed_s={_perf_now() - started_at:.2f}")
        return result

    if detector == "bp":
        try:
            from .chord_detector_bp import (
                get_notes_from_audio,
                detect_chords_by_beats,
                chords_to_dicts,
            )
        except ImportError:  # Supports ``python backend/server.py``.
            from chord_detector_bp import (
                get_notes_from_audio,
                detect_chords_by_beats,
                chords_to_dicts,
            )
        note_events = get_notes_from_audio(file_path)
        chords, tempo = detect_chords_by_beats(
            file_path, note_events, beats_per_chord=beats_per_chord
        )
        result = chords_to_dicts(chords), tempo
        _log(f"detector {detector} dispatch finished elapsed_s={_perf_now() - started_at:.2f}")
        return result

    # default: "basic"
    try:
        from .chord_detector_basic import detect_chords_by_beats, chords_to_dicts
    except ImportError:  # Supports ``python backend/server.py``.
        from chord_detector_basic import detect_chords_by_beats, chords_to_dicts
    chords, tempo = detect_chords_by_beats(file_path, beats_per_chord=beats_per_chord)
    result = chords_to_dicts(chords), tempo
    _log(f"detector {detector} dispatch finished elapsed_s={_perf_now() - started_at:.2f}")
    return result


def _cleanup_old_jobs():
    while True:
        time.sleep(300)  # every 5 minutes
        cutoff = time.time() - JOB_TTL
        with _jobs_lock:
            stale = [jid for jid, j in _jobs.items() if j.get("created_at", 0) < cutoff]
            for jid in stale:
                del _jobs[jid]


threading.Thread(target=_cleanup_old_jobs, daemon=True).start()


# ---------------------------------------------------------------------------
# Request handler
# ---------------------------------------------------------------------------

class ChordRequestHandler(SimpleHTTPRequestHandler):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, directory=str(FRONTEND_ROOT), **kwargs)

    def end_headers(self):
        for k, v in _cors_headers().items():
            self.send_header(k, v)
        super().end_headers()

    def do_OPTIONS(self):
        self.send_response(204)
        self.end_headers()

    def send_head(self):
        request_path = urllib.parse.urlsplit(self.path).path
        upload_prefix = "/generated/uploads/"
        if request_path.startswith(upload_prefix):
            return self.send_uploaded_file(request_path[len(upload_prefix):])
        return super().send_head()

    def send_uploaded_file(self, encoded_name):
        file_name = urllib.parse.unquote(encoded_name)
        if (
            not file_name
            or file_name in {".", ".."}
            or "/" in file_name
            or "\\" in file_name
        ):
            self.send_error(404)
            return None

        uploads_root = UPLOADS_DIR.resolve()
        candidate = (uploads_root / file_name).resolve()
        if candidate.parent != uploads_root or not candidate.is_file():
            self.send_error(404)
            return None

        try:
            source = candidate.open("rb")
        except OSError:
            self.send_error(404)
            return None

        stat = candidate.stat()
        self.send_response(200)
        self.send_header("Content-Type", self.guess_type(str(candidate)))
        self.send_header("Content-Length", str(stat.st_size))
        self.send_header("Last-Modified", self.date_time_string(stat.st_mtime))
        self.end_headers()
        return source

    def do_GET(self):
        path = self.path.split("?")[0]

        if path == "/api/health":
            self.send_json({"status": "ok", "version": "async-v1"})
            return

        if path.startswith("/api/job/"):
            job_id = path[len("/api/job/"):]
            self.handle_job_status(job_id)
            return

        super().do_GET()

    def do_POST(self):
        if self.path == "/api/analyze-audio":
            self.handle_analyze_audio()
            return
        self.send_json({"error": "Not found"}, status=404)

    # ------------------------------------------------------------------
    # Upload → start job
    # ------------------------------------------------------------------

    def handle_analyze_audio(self):
        content_type = self.headers.get("Content-Type", "")
        if not content_type.startswith("multipart/form-data"):
            self.send_json({"error": "Expected multipart/form-data"}, status=400)
            return

        form = cgi.FieldStorage(
            fp=self.rfile,
            headers=self.headers,
            environ={"REQUEST_METHOD": "POST", "CONTENT_TYPE": content_type},
        )

        file_item = form["audio"] if "audio" in form else None
        if file_item is None or not getattr(file_item, "filename", ""):
            self.send_json({"error": "Missing audio file"}, status=400)
            return

        detector       = (form.getfirst("detector", "madmom") or "madmom").strip().lower()
        origin = self.headers.get("Origin")
        host = self.headers.get("Host", "")
        if detector == "chordformer" and (
            self.client_address[0] != "127.0.0.1"
            or host.partition(":")[0].lower() not in {"localhost", "127.0.0.1"}
            or (origin is not None and origin != f"http://{host}")
        ):
            self.send_json({"error": "ChordFormer is available from the local studio only."}, status=403)
            return
        beats_per_chord = self.parse_int(form, "beatsPerChord", default=4, minimum=1)
        min_duration    = self.parse_float(form, "minDuration", default=0.5, minimum=0.1)

        upload_path = self.save_upload(file_item)
        file_size_mb = upload_path.stat().st_size / (1024 * 1024)
        job_id = uuid.uuid4().hex
        _log(
            f"received upload job={job_id} original_name={file_item.filename!r} "
            f"saved_name={upload_path.name} size_mb={file_size_mb:.2f} detector={detector}"
        )

        with _jobs_lock:
            _jobs[job_id] = {
                "status": "pending",
                "created_at": time.time(),
                "audioUrl": f"/generated/uploads/{upload_path.name}",
                "fileName": upload_path.name,
            }

        threading.Thread(
            target=_run_job,
            args=(job_id, str(upload_path), detector, beats_per_chord, min_duration),
            daemon=True,
        ).start()

        self.send_json({"jobId": job_id})

    # ------------------------------------------------------------------
    # Poll job status
    # ------------------------------------------------------------------

    def handle_job_status(self, job_id: str):
        with _jobs_lock:
            job = _jobs.get(job_id)

        if job is None:
            _log(f"job status requested but missing job={job_id}")
            self.send_json({"error": "Job not found"}, status=404)
            return

        self.send_json(job)

    # ------------------------------------------------------------------
    # Utilities
    # ------------------------------------------------------------------

    def save_upload(self, file_item):
        UPLOADS_DIR.mkdir(parents=True, exist_ok=True)
        suffix = Path(file_item.filename).suffix.lower() or ".audio"
        safe_name = f"{uuid.uuid4().hex}{suffix}"
        upload_path = UPLOADS_DIR / safe_name
        with upload_path.open("wb") as out:
            shutil.copyfileobj(file_item.file, out)
        return upload_path

    def parse_int(self, form, field, default, minimum):
        try:
            return max(minimum, int(form.getfirst(field, default)))
        except (TypeError, ValueError):
            return default

    def parse_float(self, form, field, default, minimum):
        try:
            return max(minimum, float(form.getfirst(field, default)))
        except (TypeError, ValueError):
            return default

    def send_json(self, payload, status=200):
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def guess_type(self, path):
        mime, _ = mimetypes.guess_type(path)
        return mime or super().guess_type(path)

    def log_message(self, fmt, *args):
        _write_log_line(f"[{self.address_string()}] {fmt % args}")


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def main():
    if len(sys.argv) > 1:
        port = int(sys.argv[1])
    else:
        port = int(os.environ.get("PORT", DEFAULT_PORT))
    host = "127.0.0.1" if os.environ.get("CHORDLAB_CHORDFORMER_REPO") else "0.0.0.0"
    server = ThreadingHTTPServer((host, port), ChordRequestHandler)
    _log(f"ChordLab API listening on port {port}")
    server.serve_forever()


if __name__ == "__main__":
    main()
