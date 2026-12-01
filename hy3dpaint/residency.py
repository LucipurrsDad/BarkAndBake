# SPDX-FileCopyrightText: 2026 Bark & Bake contributors
# SPDX-License-Identifier: GPL-3.0-only
"""User-wide heavyweight lease and resource-reclamation evidence."""

from contextlib import contextmanager
import fcntl
import json
import os
from pathlib import Path
from time import monotonic, sleep, time

from hy3dpaint.host_memory import CGROUP_ROOT, GIB, MIB, ResourceLimit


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


def reclamation_issue(marker):
    if marker["boot"] != boot_id():
        return None
    scope_present = False
    for scope in CGROUP_ROOT.glob(f"**/{marker['scope']}"):
        try:
            events = dict(line.split() for line in (scope / "cgroup.events").read_text().splitlines())
        except FileNotFoundError:
            continue
        scope_present = True
        if events.get("populated") != "0":
            return "The previous worker scope still contains processes."
        try:
            stats = dict(line.split() for line in (scope / "memory.stat").read_text().splitlines())
        except FileNotFoundError:
            continue
        if int(stats.get("anon", 0)) + int(stats.get("shmem", 0)) > 64 * MIB:
            return "The previous worker scope still holds system RAM."
    latest = counters()
    # PCI counters include desktop allocations. Allow a larger drift only after
    # the scope is gone; admission still checks free VRAM using the new reading.
    allowance = 768 * MIB if scope_present else GIB
    for path, before in marker["vram"].items():
        if path not in latest:
            return "The previous GPU's PCI VRAM counter is unavailable."
        increase = latest[path] - before
        if increase > allowance:
            above = (increase + MIB - 1) // MIB
            return (f"Shared GPU usage is {above:,} MiB above its pre-job reading "
                    f"({allowance // MIB:,} MiB allowed for desktop changes).")
    return None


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
            if pending and (issue := reclamation_issue(pending)):
                return f"Heavyweight worker: waiting for cleanup. {issue}"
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
        if pending and (issue := reclamation_issue(pending)):
            if not wait:
                raise ResourceLimit(f"Previous worker cleanup is still pending. {issue}")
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
    while issue := reclamation_issue(pending):
        if monotonic() >= deadline:
            raise ResourceLimit(f"Could not verify worker cleanup; the next job is blocked. {issue}")
        sleep(.2)
    marker.unlink()
    print("Heavyweight worker exited; cgroup RAM and PCI VRAM reclamation verified.", flush=True)
