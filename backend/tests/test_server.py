import http.client
import json
import sys
import tempfile
import threading
import time
import types
import unittest
from pathlib import Path
from unittest import mock

from backend import server


CONTRACTS_DIR = Path(__file__).resolve().parents[2] / "contracts"
ANALYSIS_CONTRACT_PATH = CONTRACTS_DIR / "chord-analysis.schema.json"
JOB_RESPONSE_CONTRACT_PATH = CONTRACTS_DIR / "job-response.schema.json"
JOB_STATUS_CONTRACT_PATH = CONTRACTS_DIR / "job-status.schema.json"


class _QuietChordRequestHandler(server.ChordRequestHandler):
    def log_message(self, format, *args):
        pass


def _multipart_body(fields, file_field=None):
    boundary = "----ChordLabTestBoundary"
    parts = []

    for name, value in fields.items():
        parts.extend(
            [
                f"--{boundary}\r\n".encode("ascii"),
                f'Content-Disposition: form-data; name="{name}"\r\n\r\n'.encode("ascii"),
                str(value).encode("utf-8"),
                b"\r\n",
            ]
        )

    if file_field is not None:
        name, filename, content_type, content = file_field
        parts.extend(
            [
                f"--{boundary}\r\n".encode("ascii"),
                (
                    f'Content-Disposition: form-data; name="{name}"; '
                    f'filename="{filename}"\r\n'
                ).encode("utf-8"),
                f"Content-Type: {content_type}\r\n\r\n".encode("ascii"),
                content,
                b"\r\n",
            ]
        )

    parts.append(f"--{boundary}--\r\n".encode("ascii"))
    return b"".join(parts), f"multipart/form-data; boundary={boundary}"


def _assert_json_schema(test_case, value, schema, location="$"):
    """Validate the JSON Schema keywords used by the checked-in contract."""
    if "const" in schema:
        test_case.assertEqual(value, schema["const"], f"{location} violates const")

    expected_type = schema.get("type")
    if expected_type is not None:
        expected_types = expected_type if isinstance(expected_type, list) else [expected_type]
        type_checks = {
            "object": lambda item: isinstance(item, dict),
            "array": lambda item: isinstance(item, list),
            "string": lambda item: isinstance(item, str),
            "number": lambda item: isinstance(item, (int, float)) and not isinstance(item, bool),
            "null": lambda item: item is None,
        }
        test_case.assertTrue(
            any(type_checks[name](value) for name in expected_types),
            f"{location} must have type {expected_type!r}; got {type(value).__name__}",
        )

    if isinstance(value, dict):
        required = schema.get("required", [])
        for key in required:
            test_case.assertIn(key, value, f"{location} is missing required property {key!r}")

        properties = schema.get("properties", {})
        if schema.get("additionalProperties") is False:
            test_case.assertEqual(
                set(value) - set(properties),
                set(),
                f"{location} has additional properties",
            )
        for key, child_schema in properties.items():
            if key in value:
                _assert_json_schema(test_case, value[key], child_schema, f"{location}.{key}")

    if isinstance(value, list) and "items" in schema:
        for index, item in enumerate(value):
            _assert_json_schema(test_case, item, schema["items"], f"{location}[{index}]")

    if isinstance(value, str) and "minLength" in schema:
        test_case.assertGreaterEqual(len(value), schema["minLength"], f"{location} is too short")

    if isinstance(value, (int, float)) and not isinstance(value, bool):
        if "minimum" in schema:
            test_case.assertGreaterEqual(value, schema["minimum"], f"{location} is too small")
        if "exclusiveMinimum" in schema:
            test_case.assertGreater(value, schema["exclusiveMinimum"], f"{location} is too small")
        if "maximum" in schema:
            test_case.assertLessEqual(value, schema["maximum"], f"{location} is too large")


class ChordServerApiTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.http_server = server.ThreadingHTTPServer(
            ("127.0.0.1", 0), _QuietChordRequestHandler
        )
        cls.port = cls.http_server.server_address[1]
        cls.server_thread = threading.Thread(
            target=cls.http_server.serve_forever,
            name="chordlab-test-http-server",
            daemon=True,
        )
        cls.server_thread.start()

    @classmethod
    def tearDownClass(cls):
        cls.http_server.shutdown()
        cls.http_server.server_close()
        cls.server_thread.join(timeout=2)

    def setUp(self):
        server._job_queue.join()
        with server._jobs_lock:
            server._jobs.clear()
            server._job_cancellations.clear()
            server._session_latest.clear()
            server._jobs_in_flight.clear()

    def tearDown(self):
        server._job_queue.join()
        with server._jobs_lock:
            server._jobs.clear()
            server._job_cancellations.clear()
            server._session_latest.clear()
            server._jobs_in_flight.clear()

    def request(self, method, path, body=None, headers=None):
        connection = http.client.HTTPConnection("127.0.0.1", self.port, timeout=2)
        try:
            connection.request(method, path, body=body, headers=headers or {})
            response = connection.getresponse()
            payload = json.loads(response.read().decode("utf-8"))
            return response.status, response.getheaders(), payload
        finally:
            connection.close()

    def request_bytes(self, method, path, body=None, headers=None):
        connection = http.client.HTTPConnection("127.0.0.1", self.port, timeout=2)
        try:
            connection.request(method, path, body=body, headers=headers or {})
            response = connection.getresponse()
            return response.status, response.getheaders(), response.read()
        finally:
            connection.close()

    def get_job(self, job_id):
        status, _, payload = self.request("GET", f"/api/job/{job_id}")
        self.assertEqual(status, 200)
        return payload

    def upload(self, fields, filename="fixture.wav", content=b"not-real-audio"):
        body, content_type = _multipart_body(
            fields,
            file_field=("audio", filename, "audio/wav", content),
        )
        return self.request(
            "POST",
            "/api/analyze-audio",
            body=body,
            headers={"Content-Type": content_type},
        )

    def wait_for_status(self, job_id, expected, timeout=1.0):
        deadline = time.monotonic() + timeout
        last_payload = None
        while time.monotonic() < deadline:
            last_payload = self.get_job(job_id)
            if last_payload.get("status") == expected:
                return last_payload
            time.sleep(0.01)
        self.fail(
            f"job {job_id} did not reach {expected!r}; last payload was {last_payload!r}"
        )

    def test_health_response(self):
        status, headers, payload = self.request("GET", "/api/health")

        self.assertEqual(status, 200)
        self.assertEqual(payload, {"status": "ok", "version": "async-v1"})
        self.assertIn("application/json", dict(headers)["Content-Type"])

    def test_analyze_rejects_non_multipart_content_type(self):
        status, _, payload = self.request(
            "POST",
            "/api/analyze-audio",
            body=b"{}",
            headers={"Content-Type": "application/json"},
        )

        self.assertEqual(status, 400)
        self.assertEqual(payload, {"error": "Expected multipart/form-data"})

    def test_analyze_rejects_multipart_without_audio(self):
        body, content_type = _multipart_body({"detector": "madmom"})

        status, _, payload = self.request(
            "POST",
            "/api/analyze-audio",
            body=body,
            headers={"Content-Type": content_type},
        )

        self.assertEqual(status, 400)
        self.assertEqual(payload, {"error": "Missing audio file"})

    def test_hebrew_filename_survives_cp1252_logging(self):
        class Cp1252LogStream:
            encoding = "cp1252"

            def __init__(self):
                self.parts = []

            def write(self, text):
                text.encode(self.encoding)
                self.parts.append(text)

            def flush(self):
                pass

            def getvalue(self):
                return "".join(self.parts)

        log_stream = Cp1252LogStream()
        worker_finished = threading.Event()

        def finish_without_detector(*_args):
            worker_finished.set()

        with tempfile.TemporaryDirectory() as upload_directory:
            with mock.patch.object(server, "UPLOADS_DIR", Path(upload_directory)):
                with mock.patch.object(server, "_run_job", side_effect=finish_without_detector):
                    with mock.patch.object(server.sys, "stdout", log_stream):
                        body, content_type = _multipart_body(
                            {"detector": "basic"},
                            file_field=(
                                "audio",
                                "שיר לבדיקה.mp3",
                                "audio/mpeg",
                                b"not-real-audio",
                            ),
                        )
                        status, _, created = self.request(
                            "POST",
                            "/api/analyze-audio",
                            body=body,
                            headers={"Content-Type": content_type},
                        )

        self.assertEqual(status, 200)
        self.assertRegex(created["jobId"], r"^[0-9a-f]{32}$")
        self.assertTrue(worker_finished.wait(timeout=1))
        self.assertIn(r"\u05e9\u05d9\u05e8", log_stream.getvalue())

    def test_frontend_and_uploaded_audio_use_separate_constrained_roots(self):
        with tempfile.TemporaryDirectory() as frontend_directory:
            with tempfile.TemporaryDirectory() as upload_directory:
                frontend_root = Path(frontend_directory)
                uploads_root = Path(upload_directory)
                (frontend_root / "index.html").write_bytes(b"frontend-home")
                (uploads_root / "sample.mp3").write_bytes(b"uploaded-audio")

                with mock.patch.object(server, "FRONTEND_ROOT", frontend_root):
                    with mock.patch.object(server, "UPLOADS_DIR", uploads_root):
                        home_status, _, home = self.request_bytes("GET", "/")
                        audio_status, _, audio = self.request_bytes(
                            "GET", "/generated/uploads/sample.mp3"
                        )
                        traversal_status, _, _ = self.request_bytes(
                            "GET", "/generated/uploads/../server.py"
                        )

        self.assertEqual(home_status, 200)
        self.assertEqual(home, b"frontend-home")
        self.assertEqual(audio_status, 200)
        self.assertEqual(audio, b"uploaded-audio")
        self.assertEqual(traversal_status, 404)

    def test_upload_and_successful_pending_processing_done_lifecycle(self):
        original_run_job = server._run_job
        upload_worker_started = threading.Event()
        release_upload_worker = threading.Event()
        upload_worker_finished = threading.Event()

        def hold_uploaded_job(*_args):
            upload_worker_started.set()
            release_upload_worker.wait(timeout=1)
            upload_worker_finished.set()

        with tempfile.TemporaryDirectory() as upload_directory:
            with mock.patch.object(server, "UPLOADS_DIR", Path(upload_directory)):
                with mock.patch.object(server, "_run_job", side_effect=hold_uploaded_job):
                    body, content_type = _multipart_body(
                        {
                            "detector": "basic",
                            "beatsPerChord": "2",
                            "minDuration": "0.25",
                        },
                        file_field=("audio", "fixture.wav", "audio/wav", b"not-real-audio"),
                    )
                    status, _, created = self.request(
                        "POST",
                        "/api/analyze-audio",
                        body=body,
                        headers={"Content-Type": content_type},
                    )

                    self.assertEqual(status, 200)
                    self.assertRegex(created["jobId"], r"^[0-9a-f]{32}$")
                    self.assertTrue(upload_worker_started.wait(timeout=1))
                    job_id = created["jobId"]
                    pending = self.get_job(job_id)
                    self.assertEqual(pending["status"], "pending")
                    self.assertTrue((Path(upload_directory) / pending["fileName"]).is_file())

                    release_upload_worker.set()
                    self.assertTrue(upload_worker_finished.wait(timeout=1))

                detector_started = threading.Event()
                release_detector = threading.Event()
                chords = [
                    {"start": 0.0, "end": 1.25, "chord": "C", "confidence": 0.93},
                    {"start": 1.25, "end": 2.5, "chord": "G", "confidence": 0.88},
                ]

                def controlled_detector(*_args):
                    detector_started.set()
                    release_detector.wait(timeout=1)
                    return chords, 120.0

                fake_numpy = types.SimpleNamespace(
                    asarray=lambda value: types.SimpleNamespace(mean=lambda: value)
                )
                uploaded_path = Path(upload_directory) / pending["fileName"]
                detector_worker = mock.Mock()
                detector_worker.run.side_effect = controlled_detector
                with mock.patch.object(
                    server, "_get_analysis_worker", return_value=detector_worker
                ):
                    with mock.patch.dict(sys.modules, {"numpy": fake_numpy}):
                        worker = threading.Thread(
                            target=original_run_job,
                            args=(job_id, str(uploaded_path), "basic", 2, 0.25),
                            daemon=True,
                        )
                        worker.start()
                        self.assertTrue(detector_started.wait(timeout=1))

                        processing = self.wait_for_status(job_id, "processing")
                        self.assertNotIn("chords", processing)

                        release_detector.set()
                        worker.join(timeout=1)
                        self.assertFalse(worker.is_alive())

                done = self.wait_for_status(job_id, "done")
                self.assertEqual(done["detector"], "basic")
                self.assertEqual(done["tempo"], 120.0)
                self.assertEqual(done["chords"], chords)

                with ANALYSIS_CONTRACT_PATH.open("r", encoding="utf-8") as contract_file:
                    analysis_contract = json.load(contract_file)
                analysis_result = {
                    key: done[key]
                    for key in analysis_contract["properties"]
                    if key in done
                }
                _assert_json_schema(self, analysis_result, analysis_contract)

                with JOB_RESPONSE_CONTRACT_PATH.open("r", encoding="utf-8") as contract_file:
                    job_response_contract = json.load(contract_file)
                _assert_json_schema(self, done, job_response_contract)

    def test_newer_same_session_upload_cancels_running_job(self):
        first_started = threading.Event()
        first_cancelled = threading.Event()
        worker = mock.Mock()
        call_count = 0

        def controlled_run(_path, _detector, _beats, _duration, cancelled):
            nonlocal call_count
            call_count += 1
            if call_count == 1:
                first_started.set()
                self.assertTrue(cancelled.wait(timeout=1))
                first_cancelled.set()
                raise server.AnalysisCancelled("replaced")
            return ([{"start": 0.0, "end": 1.0, "chord": "G"}], 100.0)

        worker.run.side_effect = controlled_run
        session_id = "a" * 32
        with tempfile.TemporaryDirectory() as upload_directory:
            with mock.patch.object(server, "UPLOADS_DIR", Path(upload_directory)):
                with mock.patch.object(server, "_get_analysis_worker", return_value=worker):
                    status, _, first = self.upload(
                        {
                            "detector": "basic",
                            "analysisSessionId": session_id,
                            "analysisRequestRevision": "100",
                        }
                    )
                    self.assertEqual(status, 200)
                    self.assertTrue(first_started.wait(timeout=1))
                    first_job = self.wait_for_status(first["jobId"], "processing")
                    first_path = Path(upload_directory) / first_job["fileName"]

                    status, _, second = self.upload(
                        {
                            "detector": "basic",
                            "analysisSessionId": session_id,
                            "analysisRequestRevision": "200",
                        }
                    )
                    self.assertEqual(status, 200)
                    cancelled_job = self.wait_for_status(first["jobId"], "cancelled")
                    self.assertTrue(first_cancelled.wait(timeout=1))
                    self.wait_for_status(second["jobId"], "done")

            self.assertFalse(first_path.exists())

        with JOB_STATUS_CONTRACT_PATH.open("r", encoding="utf-8") as contract_file:
            job_status_contract = json.load(contract_file)
        cancelled_contract = next(
            branch
            for branch in job_status_contract["oneOf"]
            if branch.get("properties", {}).get("status", {}).get("const") == "cancelled"
        )
        _assert_json_schema(self, cancelled_job, cancelled_contract)

    def test_newer_same_session_upload_cancels_queued_job(self):
        blocker_started = threading.Event()
        release_blocker = threading.Event()
        called_paths = []
        worker = mock.Mock()

        def controlled_run(path, _detector, _beats, _duration, _cancelled):
            called_paths.append(Path(path).name)
            if len(called_paths) == 1:
                blocker_started.set()
                self.assertTrue(release_blocker.wait(timeout=1))
            return ([{"start": 0.0, "end": 1.0, "chord": "C"}], 120.0)

        worker.run.side_effect = controlled_run
        with tempfile.TemporaryDirectory() as upload_directory:
            with mock.patch.object(server, "UPLOADS_DIR", Path(upload_directory)):
                with mock.patch.object(server, "_get_analysis_worker", return_value=worker):
                    _, _, blocker = self.upload(
                        {
                            "detector": "basic",
                            "analysisSessionId": "b" * 32,
                            "analysisRequestRevision": "1",
                        }
                    )
                    self.assertTrue(blocker_started.wait(timeout=1))

                    _, _, old = self.upload(
                        {
                            "detector": "basic",
                            "analysisSessionId": "c" * 32,
                            "analysisRequestRevision": "10",
                        }
                    )
                    old_job = self.wait_for_status(old["jobId"], "pending")
                    old_path = Path(upload_directory) / old_job["fileName"]
                    _, _, latest = self.upload(
                        {
                            "detector": "basic",
                            "analysisSessionId": "c" * 32,
                            "analysisRequestRevision": "20",
                        }
                    )
                    self.wait_for_status(old["jobId"], "cancelled")
                    self.assertFalse(old_path.exists())
                    self.assertEqual(self.get_job(blocker["jobId"])["status"], "processing")

                    release_blocker.set()
                    self.wait_for_status(blocker["jobId"], "done")
                    latest_job = self.wait_for_status(latest["jobId"], "done")

        self.assertEqual(len(called_paths), 2)
        self.assertNotIn(old_job["fileName"], called_paths)
        self.assertIn(latest_job["fileName"], called_paths)

    def test_different_sessions_do_not_cancel_each_other(self):
        first_started = threading.Event()
        release_first = threading.Event()
        first_cancel_event = None
        worker = mock.Mock()

        def controlled_run(_path, _detector, _beats, _duration, cancelled):
            nonlocal first_cancel_event
            if first_cancel_event is None:
                first_cancel_event = cancelled
                first_started.set()
                self.assertTrue(release_first.wait(timeout=1))
            return ([{"start": 0.0, "end": 1.0, "chord": "Dm"}], 90.0)

        worker.run.side_effect = controlled_run
        with tempfile.TemporaryDirectory() as upload_directory:
            with mock.patch.object(server, "UPLOADS_DIR", Path(upload_directory)):
                with mock.patch.object(server, "_get_analysis_worker", return_value=worker):
                    _, _, first = self.upload(
                        {
                            "detector": "basic",
                            "analysisSessionId": "d" * 32,
                            "analysisRequestRevision": "10",
                        }
                    )
                    self.assertTrue(first_started.wait(timeout=1))
                    _, _, second = self.upload(
                        {
                            "detector": "basic",
                            "analysisSessionId": "e" * 32,
                            "analysisRequestRevision": "20",
                        }
                    )

                    self.assertEqual(self.get_job(first["jobId"])["status"], "processing")
                    self.assertEqual(self.get_job(second["jobId"])["status"], "pending")
                    self.assertFalse(first_cancel_event.is_set())
                    release_first.set()
                    self.wait_for_status(first["jobId"], "done")
                    self.wait_for_status(second["jobId"], "done")

    def test_older_out_of_order_upload_is_cancelled_without_interrupting_latest(self):
        latest_started = threading.Event()
        release_latest = threading.Event()
        latest_cancel_event = None
        worker = mock.Mock()

        def controlled_run(_path, _detector, _beats, _duration, cancelled):
            nonlocal latest_cancel_event
            latest_cancel_event = cancelled
            latest_started.set()
            self.assertTrue(release_latest.wait(timeout=1))
            return ([{"start": 0.0, "end": 1.0, "chord": "Am"}], 80.0)

        worker.run.side_effect = controlled_run
        with tempfile.TemporaryDirectory() as upload_directory:
            with mock.patch.object(server, "UPLOADS_DIR", Path(upload_directory)):
                with mock.patch.object(server, "_get_analysis_worker", return_value=worker):
                    _, _, latest = self.upload(
                        {
                            "detector": "basic",
                            "analysisSessionId": "f" * 32,
                            "analysisRequestRevision": "200",
                        }
                    )
                    self.assertTrue(latest_started.wait(timeout=1))
                    _, _, older = self.upload(
                        {
                            "detector": "basic",
                            "analysisSessionId": "f" * 32,
                            "analysisRequestRevision": "100",
                        }
                    )

                    older_job = self.wait_for_status(older["jobId"], "cancelled")
                    self.assertEqual(self.get_job(latest["jobId"])["status"], "processing")
                    self.assertFalse(latest_cancel_event.is_set())
                    self.assertFalse(
                        (Path(upload_directory) / older_job["fileName"]).exists()
                    )
                    release_latest.set()
                    self.wait_for_status(latest["jobId"], "done")

        self.assertEqual(worker.run.call_count, 1)

    def test_equal_revision_is_idempotent_retry(self):
        started = threading.Event()
        release = threading.Event()
        active_cancel_event = None
        worker = mock.Mock()

        def controlled_run(_path, _detector, _beats, _duration, cancelled):
            nonlocal active_cancel_event
            active_cancel_event = cancelled
            started.set()
            self.assertTrue(release.wait(timeout=1))
            return ([{"start": 0.0, "end": 1.0, "chord": "F"}], 110.0)

        worker.run.side_effect = controlled_run
        fields = {
            "detector": "basic",
            "analysisSessionId": "1" * 32,
            "analysisRequestRevision": "123456",
        }
        with tempfile.TemporaryDirectory() as upload_directory:
            with mock.patch.object(server, "UPLOADS_DIR", Path(upload_directory)):
                with mock.patch.object(server, "_get_analysis_worker", return_value=worker):
                    _, _, first = self.upload(fields)
                    self.assertTrue(started.wait(timeout=1))
                    _, _, retry = self.upload(fields)
                    self.assertEqual(retry["jobId"], first["jobId"])
                    self.assertFalse(active_cancel_event.is_set())
                    release.set()
                    self.wait_for_status(first["jobId"], "done")

        self.assertEqual(worker.run.call_count, 1)

    def test_detector_failure_becomes_safe_observable_error(self):
        job_id = "failing-job"
        with tempfile.TemporaryDirectory() as upload_directory:
            uploaded_path = Path(upload_directory) / "fixture.wav"
            uploaded_path.write_bytes(b"not-real-audio")
            with server._jobs_lock:
                server._jobs[job_id] = {
                    "status": "pending",
                    "created_at": time.time(),
                    "audioUrl": "/generated/uploads/fixture.wav",
                    "fileName": "fixture.wav",
                }

            detector_worker = mock.Mock()
            detector_worker.run.side_effect = RuntimeError("synthetic detector failure")
            with mock.patch.object(
                server, "_get_analysis_worker", return_value=detector_worker
            ):
                server._run_job(job_id, str(uploaded_path), "basic", 4, 0.5)

        failed = self.get_job(job_id)
        self.assertEqual(failed["status"], "error")
        self.assertEqual(failed["error"], "synthetic detector failure")
        self.assertNotIn("Traceback", failed["error"])
        self.assertNotIn("chords", failed)

    def test_unknown_job_is_not_found(self):
        status, _, payload = self.request("GET", "/api/job/does-not-exist")

        self.assertEqual(status, 404)
        self.assertEqual(payload, {"error": "Job not found"})


if __name__ == "__main__":
    unittest.main()
