# SPDX-FileCopyrightText: 2026 Bark & Bake contributors
# SPDX-License-Identifier: GPL-3.0-only
"""Shared subprocess lifecycle for generation adapters."""

import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
from time import monotonic
from uuid import uuid4

from bark_and_bake.models import BackendError, Cancelled
from hy3dpaint.host_memory import ResourceLimit, current_cgroup
from hy3dpaint.residency import reservation, status


def read_record(path: Path, limit: int) -> dict | list:
    with path.open("rb") as stream:
        data = stream.read(limit + 1)
    if len(data) > limit:
        raise ValueError(f"Backend message exceeds its limit: {path.name}.")
    return json.loads(data)


def supervised(reason, folder, worker):
    scope = os.environ.get("BARK_WORKER_SCOPE")
    if not scope or scope != current_cgroup().name:
        raise BackendError("Launch Bark & Bake in its systemd user scope before starting backend work.")
    return [sys.executable, "-u", "-m", "scripts.watchdog", "--wait", "--reason", reason,
            "--frontend-scope", scope, "--lifecycle", str(folder / "lifecycle.json"),
            "--", "nice", "-n", "5", *worker]


class GuardedJobs:
    def __init__(self, storage, queue_root):
        self.storage = storage
        self.queue_root = queue_root
        self.queue_root.mkdir(mode=0o700, exist_ok=True)
        self._abandoned: tuple[Path, ...] = ()

    def _discard(self, folder):
        record = folder / "outputs.json"
        if not record.exists():
            return
        paths = read_record(record, 128 * 1024)
        if not isinstance(paths, list):
            raise ValueError("Invalid backend ownership manifest.")
        for item in paths:
            path = Path(item)
            if not path.is_absolute() or not path.is_relative_to(self.storage.root) or path == self.storage.root:
                raise ValueError("The backend reported a job output outside the save root.")
            if path.is_dir() and path.resolve() == path:
                shutil.rmtree(path)

    def recover(self, *, startup=True):
        if startup:
            self._abandoned = tuple(path for path in self.queue_root.iterdir()
                                    if path.is_dir() and not path.is_symlink())
        if not self._abandoned:
            return None
        try:
            with reservation("Bark & Bake frontend recovery"):
                for path in self._abandoned:
                    if path.is_dir():
                        self._discard(path)
                        shutil.rmtree(path)
                self._abandoned = ()
        except (OSError, ValueError, ResourceLimit) as error:
            return f"Previous request recovery pending: {error}"
        return None

    @staticmethod
    def _tail(path, limit=3000):
        with path.open("rb") as stream:
            stream.seek(max(0, path.stat().st_size - limit))
            return stream.read(limit).decode(errors="replace").strip()

    @staticmethod
    def _wait(child, lifecycle, updates, cancelled, progress):
        previous = None
        signalled_at = None
        while child.poll() is None:
            if cancelled.is_set() and lifecycle.exists() and signalled_at is None:
                child.send_signal(signal.SIGTERM)
                signalled_at = monotonic()
            if signalled_at is not None and monotonic() - signalled_at > 30:
                raise BackendError("The worker supervisor did not settle after cancellation.", settled=False)
            raw = read_record(updates, 8 * 1024) if updates.exists() else {
                "fraction": 0, "description": f"Waiting for worker admission · {status()}",
            }
            update = (min(1., max(0., float(raw["fraction"]))), str(raw["description"])[:850])
            if update != previous:
                progress(*update)
                previous = update
            try:
                child.wait(timeout=.3)
            except subprocess.TimeoutExpired:
                continue

    @staticmethod
    def _settle(child, lifecycle):
        if child.poll() is None:
            child.terminate()
            try:
                child.wait(timeout=30)
            except subprocess.TimeoutExpired:
                # The scope remains bound to the frontend. Keep its ledger.
                child.kill()
                child.wait()
        if not lifecycle.exists():
            return True  # No launch is legal before the first receipt.
        state = read_record(lifecycle, 1024)
        return state.get("version") == 1 and state.get("settled") is True

    def run(self, cancelled, progress, prepare, finish):
        if warning := self.recover(startup=False):
            raise BackendError(warning)
        folder = self.queue_root / uuid4().hex
        folder.mkdir(mode=0o700)
        settled = True
        try:
            command, env = prepare(folder)
            if cancelled.is_set():
                raise Cancelled("Cancelled before launching a worker.")
            log_path = folder / "worker.log"
            with log_path.open("wb") as log:
                child = subprocess.Popen(command, cwd=Path(__file__).resolve().parents[1],
                                         env=env, stdout=log, stderr=subprocess.STDOUT)
            settled = False
            lifecycle, updates = folder / "lifecycle.json", folder / "progress.json"
            try:
                self._wait(child, lifecycle, updates, cancelled, progress)
            finally:
                settled = self._settle(child, lifecycle)
            if not settled:
                raise BackendError("Backend resource reclamation was not verified.", settled=False)
            if cancelled.is_set():
                raise Cancelled("Cancelled. The worker has released its resources.")
            response_file = folder / "response.json"
            response = read_record(response_file, 2 * 1024**2) if response_file.exists() else {}
            if child.returncode or "error" in response:
                raise BackendError(response.get("error") or self._tail(log_path) or f"Worker exit {child.returncode}.")
            if not isinstance(response.get("result"), list):
                raise BackendError("The backend did not return a valid result.")
            return finish(folder, response["result"])
        except BackendError:
            raise
        except (OSError, ValueError, KeyError, IndexError, TypeError) as error:
            raise BackendError(f"Backend request failed: {error}", settled=settled) from error
        finally:
            if settled:
                try:
                    self._discard(folder)
                    shutil.rmtree(folder)
                except (OSError, ValueError) as error:
                    raise BackendError(f"Backend output cleanup could not be verified: {error}", settled=False) from error
