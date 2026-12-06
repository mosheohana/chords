"""Run one detector at a time in a reusable, independently cancellable process."""

import multiprocessing
import os
import signal
import subprocess
import tempfile
import traceback
from pathlib import Path


class AnalysisCancelled(Exception):
    """The browser replaced this job."""


def _worker_main(channel, detect, scratch):
    # Establish the process group before accepting work that can start subprocesses.
    if os.name == "posix":
        os.setsid()

    # The server owns this directory and can clean up after a force-stopped detector.
    tempfile.tempdir = scratch
    os.environ.update(TMPDIR=scratch, TEMP=scratch, TMP=scratch)

    if detect is None:
        if __package__:
            from .server import _run_detector as detect
        else:
            from server import _run_detector as detect

    with channel:
        channel.send(None)  # Ready only after the process group has been set.
        while True:
            try:
                request = channel.recv()
            except EOFError:
                return

            try:
                result = detect(*request)
            except Exception as error:
                traceback.print_exc()
                channel.send((False, str(error) or type(error).__name__))
            else:
                channel.send((True, result))


def _stop_process_tree(process):
    if os.name == "posix":
        try:
            if os.getpgid(process.pid) == process.pid:
                os.killpg(process.pid, signal.SIGKILL)
                return
        except ProcessLookupError:
            return
    elif os.name == "nt":
        # ChordFormer and some audio readers can start child processes.
        try:
            taskkill = Path(os.environ["SystemRoot"]) / "System32" / "taskkill.exe"
            result = subprocess.run(
                [str(taskkill), "/PID", str(process.pid), "/T", "/F"],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                creationflags=subprocess.CREATE_NO_WINDOW,
                timeout=3,
                check=False,
            )
            if result.returncode == 0:
                return
        except (KeyError, OSError, subprocess.TimeoutExpired):
            pass

    # This also covers cancellation during startup, before the POSIX group exists.
    process.kill()


class AnalysisWorker:
    """A warm detector process owned by a single serial dispatcher."""

    def __init__(self, detect=None):
        self._context = multiprocessing.get_context("spawn")
        self._detect = detect
        self._process = None
        self._channel = None
        self._scratch = None

    def _start(self):
        scratch = tempfile.TemporaryDirectory(prefix="chordlab-analysis-")
        parent_channel, child_channel = self._context.Pipe()
        process = self._context.Process(
            target=_worker_main,
            args=(child_channel, self._detect, scratch.name),
            name="chordlab-analysis",
            daemon=True,
        )
        try:
            process.start()
        except BaseException:
            parent_channel.close()
            scratch.cleanup()
            raise
        finally:
            child_channel.close()
        self._process = process
        self._channel = parent_channel
        self._scratch = scratch

    def _receive(self, cancelled):
        while not cancelled.is_set():
            if self._channel.poll(0.05):
                return self._channel.recv()
        self.close()
        raise AnalysisCancelled

    def run(self, file_path, detector, beats_per_chord, min_duration, cancelled):
        if cancelled.is_set():
            raise AnalysisCancelled

        try:
            if self._process is None or not self._process.is_alive():
                self.close()
                self._start()
                self._receive(cancelled)

            if cancelled.is_set():
                raise AnalysisCancelled

            self._channel.send((file_path, detector, beats_per_chord, min_duration))
            ok, value = self._receive(cancelled)
        except (EOFError, OSError) as error:
            self.close()
            if cancelled.is_set():
                raise AnalysisCancelled from None
            raise RuntimeError("The analysis worker exited unexpectedly.") from error

        if cancelled.is_set():
            raise AnalysisCancelled
        if not ok:
            raise RuntimeError(value)
        return value

    def close(self):
        if self._process is None:
            return

        if self._process.is_alive():
            _stop_process_tree(self._process)
        self._process.join(timeout=5)
        if self._process.is_alive():
            raise RuntimeError("The analysis worker did not terminate.")

        self._channel.close()
        self._process.close()
        self._channel = None
        self._process = None
        scratch, self._scratch = self._scratch, None
        scratch.cleanup()
