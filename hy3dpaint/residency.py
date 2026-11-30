# SPDX-FileCopyrightText: 2026 Bark & Bake contributors
# SPDX-License-Identifier: GPL-3.0-only
"""User-wide heavyweight lease and resource-reclamation evidence."""

from contextlib import contextmanager
import fcntl
import json
import os
from pathlib import Path
from time import monotonic, sleep, time

from hy3dpaint.host_memory import CGROUP_ROOT, MIB, ResourceLimit


def runtime_directory():
    return Path(os.environ.get("XDG_RUNTIME_DIR") or f"/run/user/{os.getuid()}")


def write_json(path, data):
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    temporary.write_text(json.dumps(data) + "\n")
    temporary.replace(path)


def read_json(path):
    try:
        return json.loads(path.read_text())
    except (FileNotFoundError, ValueError):
        return None


def read_marker(path):
    try:
        data = json.loads(path.read_text())
    except FileNotFoundError:
        return None
    except ValueError as error:
        raise ResourceLimit("The worker's reclamation record is unreadable.") from error
    if not isinstance(data, dict) or set(data) != {"boot", "scope", "vram"}:
        raise ResourceLimit("The worker's reclamation record is incomplete.")
    if (not isinstance(data["boot"], str) or not isinstance(data["scope"], str)
            or not data["scope"].endswith(".scope") or Path(data["scope"]).name != data["scope"]
            or not isinstance(data["vram"], dict)
            or any(not isinstance(value, int) or value < 0 for value in data["vram"].values())):
        raise ResourceLimit("The worker's reclamation record contains invalid scope telemetry.")
    return data


def counters():
    return {str(path.resolve()): int(path.read_text()) for path in
            Path("/sys/class/drm").glob("card*/device/mem_info_vram_used")}


def boot_id():
    return Path("/proc/sys/kernel/random/boot_id").read_text().strip()


def reclaimed(marker):
    if marker["boot"] != boot_id():
        return True
    for scope in CGROUP_ROOT.glob(f"**/{marker['scope']}"):
        try:
            events = dict(line.split() for line in (scope / "cgroup.events").read_text().splitlines())
        except FileNotFoundError:
            continue
        if events.get("populated") != "0":
            return False
        try:
            stats = dict(line.split() for line in (scope / "memory.stat").read_text().splitlines())
        except FileNotFoundError:
            continue
        if int(stats.get("anon", 0)) + int(stats.get("shmem", 0)) > 64 * MIB:
            return False
    latest = counters()
    # The same PCI counter includes compositor buffers. Permit a small shift
    # only after the worker cgroup itself has no processes or resident tensors.
    return all(path in latest and latest[path] <= value + 768 * MIB for path, value in marker["vram"].items())


def status():
    root = runtime_directory()
    with (root / "bark-inference.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_SH | fcntl.LOCK_NB)
        except BlockingIOError:
            owner = read_json(root / "bark-inference-owner.json")
            if owner:
                return f"Heavyweight worker: **{owner['reason']}** (PID {owner['pid']})."
            return "Heavyweight worker: another protected inference job is running."
        try:
            pending = read_marker(root / "bark-inference-reclamation.json")
            if pending and not reclaimed(pending):
                return "Heavyweight worker: waiting for the previous worker's RAM or VRAM reclamation."
        except (OSError, ResourceLimit):
            return "Heavyweight worker: reclamation could not be verified; new jobs are blocked."
        return "Heavyweight worker: **idle** — available for the next job."


@contextmanager
def reservation(reason, *, wait=False, cancelled=None):
    root = runtime_directory()
    owner = root / "bark-inference-owner.json"
    marker = root / "bark-inference-reclamation.json"
    with (root / "bark-inference.lock").open("a") as lock:
        while True:
            if cancelled is not None and cancelled.is_set():
                raise InterruptedError("Cancelled while waiting for the heavyweight lease.")
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | (0 if wait and cancelled is None else fcntl.LOCK_NB))
                break
            except BlockingIOError as error:
                if not wait:
                    raise ResourceLimit("Another Bark & Bake supervisor or specialist already owns the heavyweight lock.") from error
                cancelled.wait(.2)
        pending = read_marker(marker)
        if pending and not reclaimed(pending):
            if not wait:
                raise ResourceLimit("The previous heavyweight worker has not reclaimed its RAM and VRAM.")
            verify_reclamation(marker)
        marker.unlink(missing_ok=True)
        write_json(owner, {"pid": os.getpid(), "reason": reason, "started_at": time()})
        try:
            yield marker
        finally:
            owner.unlink(missing_ok=True)


def start_reclamation(marker, scope):
    write_json(marker, {"boot": boot_id(), "scope": scope, "vram": counters()})


def verify_reclamation(marker, timeout=10):
    pending = read_marker(marker)
    if pending is None:
        return
    deadline = monotonic() + timeout
    while not reclaimed(pending):
        if monotonic() >= deadline:
            raise ResourceLimit("Heavyweight scope did not reclaim RAM and PCI VRAM; the next worker is blocked.")
        sleep(.2)
    marker.unlink()
    print("Heavyweight worker exited; cgroup RAM and PCI VRAM reclamation verified.", flush=True)
