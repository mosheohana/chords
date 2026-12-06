import multiprocessing
import os
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from backend.analysis_worker import AnalysisCancelled, AnalysisWorker


def _test_detector(file_path, detector, beats_per_chord, min_duration):
    if detector == "blocking":
        # Exercise subprocess termination too, as local ChordFormer starts a runner.
        with subprocess.Popen([sys.executable, "-c", "import time; time.sleep(20)"]) as child:
            marker = Path(file_path)
            scratch = Path(tempfile.gettempdir())
            (scratch / "partial-analysis.wav").touch()
            temporary_marker = marker.with_suffix(".tmp")
            temporary_marker.write_text(f"{os.getpid()} {child.pid}\n{scratch}", encoding="utf-8")
            temporary_marker.replace(marker)
            child.wait()
    if detector == "error":
        raise ValueError("Could not decode the sample")
    return [], os.getpid()


class AnalysisWorkerTests(unittest.TestCase):
    def test_reuses_worker_after_success_and_detector_error(self):
        worker = AnalysisWorker(_test_detector)
        self.addCleanup(worker.close)
        cancelled = threading.Event()

        first = worker.run("sample.wav", "test", 4, 0.5, cancelled)
        with self.assertRaisesRegex(RuntimeError, "Could not decode the sample"):
            worker.run("sample.wav", "error", 4, 0.5, cancelled)
        self.assertEqual(worker.run("sample.wav", "test", 4, 0.5, cancelled), first)

    def test_cancels_running_analysis_and_starts_a_replacement_worker(self):
        worker = AnalysisWorker(_test_detector)
        self.addCleanup(worker.close)
        cancelled = threading.Event()

        with tempfile.TemporaryDirectory() as folder, ThreadPoolExecutor(1) as dispatcher:
            started = Path(folder) / "started"
            result = dispatcher.submit(worker.run, started, "blocking", 4, 0.5, cancelled)
            try:
                deadline = time.monotonic() + 8
                while not started.exists() and time.monotonic() < deadline:
                    if result.done():
                        result.result()
                    time.sleep(0.02)
                process_ids, scratch_path = started.read_text(encoding="utf-8").splitlines()
                old_pid, child_pid = map(int, process_ids.split())
                self.assertTrue((Path(scratch_path) / "partial-analysis.wav").exists())
                if os.name == "nt":
                    assert_child_exits = self._watch_windows_process(child_pid)
            finally:
                cancelled.set()

            with self.assertRaises(AnalysisCancelled):
                result.result(timeout=10)
            self.assertNotIn(old_pid, {child.pid for child in multiprocessing.active_children()})
            if os.name == "nt":
                assert_child_exits()
            self.assertFalse(Path(scratch_path).exists())

        _, replacement_pid = worker.run("sample.wav", "test", 4, 0.5, threading.Event())
        self.assertNotEqual(old_pid, replacement_pid)

    def _watch_windows_process(self, pid):
        import ctypes
        from ctypes import wintypes

        kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
        kernel32.OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
        kernel32.OpenProcess.restype = wintypes.HANDLE
        kernel32.WaitForSingleObject.argtypes = [wintypes.HANDLE, wintypes.DWORD]
        kernel32.WaitForSingleObject.restype = wintypes.DWORD
        kernel32.CloseHandle.argtypes = [wintypes.HANDLE]

        handle = kernel32.OpenProcess(0x00100000, False, pid)  # SYNCHRONIZE
        self.assertTrue(handle, "test detector's subprocess did not start")
        self.addCleanup(kernel32.CloseHandle, handle)
        return lambda: self.assertEqual(kernel32.WaitForSingleObject(handle, 3000), 0)
