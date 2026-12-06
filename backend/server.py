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

from __future__ import annotations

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
import queue
import re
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

try:
    from .analysis_worker import AnalysisCancelled, AnalysisWorker
except ImportError:  # Supports ``python backend/server.py``.
    from analysis_worker import AnalysisCancelled, AnalysisWorker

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

# Cancellation and browser-session ordering are deliberately kept outside the
# public job dictionaries returned by GET /api/job/<id>.
_job_cancellations: dict[str, threading.Event] = {}
_session_latest: dict[str, tuple[int, str, float]] = {}
_jobs_in_flight: set[str] = set()

_job_queue: queue.Queue = queue.Queue()
_background_lock = threading.Lock()
_dispatcher_thread: threading.Thread | None = None
_cleanup_thread: threading.Thread | None = None
_cleanup_stop = threading.Event()
_analysis_worker: AnalysisWorker | None = None
_analysis_worker_lock = threading.Lock()

_SESSION_ID_RE = re.compile(r"^[0-9a-f]{32}$")
_REVISION_RE = re.compile(r"^[1-9][0-9]*$")
_MAX_SAFE_JS_INTEGER = 9_007_199_254_740_991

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

def _get_analysis_worker() -> AnalysisWorker:
    """Return the single reusable detector worker, creating it on first use."""
    global _analysis_worker
    with _analysis_worker_lock:
        if _analysis_worker is None:
            _analysis_worker = AnalysisWorker()
        return _analysis_worker


def _job_is_cancelled(job_id: str, cancelled: threading.Event) -> bool:
    if cancelled.is_set():
        return True
    with _jobs_lock:
        job = _jobs.get(job_id)
        return job is None or job.get("status") == "cancelled"


def _remove_cancelled_upload(job_id: str, file_path: str) -> None:
    """Delete only the exact upload belonging to a cancelled job."""
    with _jobs_lock:
        job = _jobs.get(job_id)
        should_remove = (
            job is not None
            and job.get("status") == "cancelled"
            and job.get("fileName") == Path(file_path).name
        )
    if not should_remove:
        return
    try:
        Path(file_path).unlink(missing_ok=True)
    except OSError as exc:
        _log(f"cancelled upload cleanup failed job={job_id} error={exc!r}")


def _run_job(job_id: str, file_path: str, detector: str, beats_per_chord: int, min_duration: float):
    started_at = time.time()
    with _jobs_lock:
        job = _jobs.get(job_id)
        cancelled = _job_cancellations.setdefault(job_id, threading.Event())
        if job is None or job.get("status") == "cancelled" or cancelled.is_set():
            if job is not None:
                job["status"] = "cancelled"
            skip_job = True
        else:
            job["status"] = "processing"
            _jobs_in_flight.add(job_id)
            skip_job = False

    if skip_job:
        _remove_cancelled_upload(job_id, file_path)
        return

    try:
        file_size_mb = Path(file_path).stat().st_size / (1024 * 1024)
        _log(
            f"job {job_id} started detector={detector} "
            f"beats_per_chord={beats_per_chord} min_duration={min_duration} "
            f"file={Path(file_path).name} size_mb={file_size_mb:.2f}"
        )
        chords, tempo = _get_analysis_worker().run(
            file_path,
            detector,
            beats_per_chord,
            min_duration,
            cancelled,
        )
        if _job_is_cancelled(job_id, cancelled):
            raise AnalysisCancelled("Analysis was replaced by a newer upload.")
        import numpy as np
        tempo_val = float(np.asarray(tempo).mean()) if tempo is not None else None
        with _jobs_lock:
            job = _jobs.get(job_id)
            if job is None or job.get("status") == "cancelled" or cancelled.is_set():
                was_cancelled = True
            else:
                job.update({
                    "status": "done",
                    "chords": chords,
                    "tempo": tempo_val,
                    "detector": detector,
                })
                was_cancelled = False
        if was_cancelled:
            _remove_cancelled_upload(job_id, file_path)
            return
        elapsed = time.time() - started_at
        _log(
            f"job {job_id} finished status=done detector={detector} "
            f"segments={len(chords)} tempo={tempo_val} elapsed_s={elapsed:.2f}"
        )
    except AnalysisCancelled:
        elapsed = time.time() - started_at
        with _jobs_lock:
            job = _jobs.get(job_id)
            if job is not None:
                job["status"] = "cancelled"
        _log(f"job {job_id} finished status=cancelled detector={detector} elapsed_s={elapsed:.2f}")
        _remove_cancelled_upload(job_id, file_path)
    except Exception as exc:
        elapsed = time.time() - started_at
        with _jobs_lock:
            job = _jobs.get(job_id)
            was_cancelled = (
                job is None
                or job.get("status") == "cancelled"
                or cancelled.is_set()
            )
            if job is not None and not was_cancelled:
                job.update({
                    "status": "error",
                    "error": str(exc),
                })
        if was_cancelled:
            _log(
                f"job {job_id} stopped after cancellation detector={detector} "
                f"elapsed_s={elapsed:.2f}"
            )
            _remove_cancelled_upload(job_id, file_path)
        else:
            _log(
                f"job {job_id} failed detector={detector} "
                f"error={exc!r} elapsed_s={elapsed:.2f}\n{traceback.format_exc()}"
            )
    finally:
        with _jobs_lock:
            _jobs_in_flight.discard(job_id)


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


def _dispatch_jobs():
    """Run queued jobs serially so Render never overlaps detector processes."""
    while True:
        item = _job_queue.get()
        try:
            if item is None:
                return
            job_id, file_path, detector, beats_per_chord, min_duration = item
            try:
                _run_job(job_id, file_path, detector, beats_per_chord, min_duration)
            except Exception as exc:
                # A bad upload or an orchestration bug must not kill the shared
                # dispatcher and strand every later request in pending.
                with _jobs_lock:
                    job = _jobs.get(job_id)
                    cancelled = _job_cancellations.get(job_id)
                    if (
                        job is not None
                        and job.get("status") != "cancelled"
                        and not (cancelled and cancelled.is_set())
                    ):
                        job.update({"status": "error", "error": str(exc)})
                _log(
                    f"job {job_id} orchestration failure error={exc!r}\n"
                    f"{traceback.format_exc()}"
                )
        finally:
            _job_queue.task_done()


def _cleanup_old_jobs_once(now: float | None = None):
    cutoff = (time.time() if now is None else now) - JOB_TTL
    terminal = {"done", "error", "cancelled"}
    with _jobs_lock:
        stale = [
            job_id
            for job_id, job in _jobs.items()
            if (
                job.get("status") in terminal
                and job_id not in _jobs_in_flight
                and job.get("created_at", 0) < cutoff
            )
        ]
        for job_id in stale:
            del _jobs[job_id]
            _job_cancellations.pop(job_id, None)

        stale_ids = set(stale)
        stale_sessions = [
            session_id
            for session_id, (_revision, job_id, updated_at) in _session_latest.items()
            if job_id in stale_ids or (job_id not in _jobs and updated_at < cutoff)
        ]
        for session_id in stale_sessions:
            _session_latest.pop(session_id, None)


def _cleanup_old_jobs():
    while not _cleanup_stop.wait(300):
        _cleanup_old_jobs_once()


def _ensure_background_threads():
    """Start server-only daemon threads without affecting worker-child imports."""
    global _dispatcher_thread, _cleanup_thread
    with _background_lock:
        if _dispatcher_thread is None or not _dispatcher_thread.is_alive():
            _dispatcher_thread = threading.Thread(
                target=_dispatch_jobs,
                name="chordlab-job-dispatcher",
                daemon=True,
            )
            _dispatcher_thread.start()
        if _cleanup_thread is None or not _cleanup_thread.is_alive():
            _cleanup_stop.clear()
            _cleanup_thread = threading.Thread(
                target=_cleanup_old_jobs,
                name="chordlab-job-cleanup",
                daemon=True,
            )
            _cleanup_thread.start()


def _shutdown_background_threads():
    """Stop active analysis before closing the reusable worker."""
    global _analysis_worker
    _cleanup_stop.set()
    with _jobs_lock:
        for job_id, job in _jobs.items():
            if job.get("status") in {"pending", "processing"}:
                job["status"] = "cancelled"
                _job_cancellations.setdefault(job_id, threading.Event()).set()
    if _dispatcher_thread is not None and _dispatcher_thread.is_alive():
        _job_queue.put(None)
        _dispatcher_thread.join(timeout=10)
    with _analysis_worker_lock:
        worker = _analysis_worker
        _analysis_worker = None
    if worker is not None:
        worker.close()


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
        try:
            analysis_session_id, analysis_revision = self.parse_analysis_ordering(form)
        except ValueError as exc:
            self.send_json({"error": str(exc)}, status=400)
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

        now = time.time()
        job_status = "pending"
        duplicate_job_id = None
        cancelled_pending_upload = None
        with _jobs_lock:
            if analysis_session_id is not None:
                latest = _session_latest.get(analysis_session_id)
                if latest is not None:
                    latest_revision, latest_job_id, _updated_at = latest
                    if analysis_revision == latest_revision and latest_job_id in _jobs:
                        # A network retry for the same browser selection is
                        # idempotent and must not cancel or duplicate its job.
                        duplicate_job_id = latest_job_id
                        _session_latest[analysis_session_id] = (
                            latest_revision,
                            latest_job_id,
                            now,
                        )
                    elif analysis_revision < latest_revision:
                        job_status = "cancelled"
                    else:
                        previous = _jobs.get(latest_job_id)
                        if previous is not None and previous.get("status") in {
                            "pending",
                            "processing",
                        }:
                            if previous.get("status") == "pending":
                                cancelled_pending_upload = (
                                    latest_job_id,
                                    str(UPLOADS_DIR / previous["fileName"]),
                                )
                            previous["status"] = "cancelled"
                            _job_cancellations.setdefault(
                                latest_job_id, threading.Event()
                            ).set()

                if duplicate_job_id is None and job_status == "pending":
                    _session_latest[analysis_session_id] = (
                        analysis_revision,
                        job_id,
                        now,
                    )

            if duplicate_job_id is None:
                _jobs[job_id] = {
                    "status": job_status,
                    "created_at": now,
                    "audioUrl": f"/generated/uploads/{upload_path.name}",
                    "fileName": upload_path.name,
                }
                cancelled = threading.Event()
                if job_status == "cancelled":
                    cancelled.set()
                _job_cancellations[job_id] = cancelled

        if cancelled_pending_upload is not None:
            _remove_cancelled_upload(*cancelled_pending_upload)

        if duplicate_job_id is not None:
            try:
                upload_path.unlink(missing_ok=True)
            except OSError as exc:
                _log(f"duplicate upload cleanup failed job={duplicate_job_id} error={exc!r}")
            self.send_json({"jobId": duplicate_job_id})
            return

        if job_status == "cancelled":
            _remove_cancelled_upload(job_id, str(upload_path))
        else:
            _ensure_background_threads()
            _job_queue.put(
                (job_id, str(upload_path), detector, beats_per_chord, min_duration)
            )

        self.send_json({"jobId": job_id})

    # ------------------------------------------------------------------
    # Poll job status
    # ------------------------------------------------------------------

    def handle_job_status(self, job_id: str):
        with _jobs_lock:
            job = _jobs.get(job_id)
            if job is not None:
                job = dict(job)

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

    def parse_analysis_ordering(self, form):
        session_id = form.getfirst("analysisSessionId")
        revision_text = form.getfirst("analysisRequestRevision")
        if session_id is None and revision_text is None:
            return None, None
        if session_id is None or revision_text is None:
            raise ValueError(
                "analysisSessionId and analysisRequestRevision must be provided together."
            )
        if not _SESSION_ID_RE.fullmatch(session_id):
            raise ValueError("analysisSessionId must be 32 lowercase hexadecimal characters.")
        if not _REVISION_RE.fullmatch(revision_text):
            raise ValueError("analysisRequestRevision must be a positive base-10 integer.")
        revision = int(revision_text)
        if revision > _MAX_SAFE_JS_INTEGER:
            raise ValueError("analysisRequestRevision exceeds the safe JavaScript integer range.")
        return session_id, revision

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
    _ensure_background_threads()
    try:
        server.serve_forever()
    finally:
        server.server_close()
        _shutdown_background_threads()


if __name__ == "__main__":
    main()
