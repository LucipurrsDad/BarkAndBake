# SPDX-FileCopyrightText: 2026 Bark & Bake contributors
# SPDX-License-Identifier: GPL-3.0-only
"""Linux host memory accounting and admission for a bounded inference worker."""

from dataclasses import dataclass
import logging
import os
from pathlib import Path
from time import monotonic, sleep


MIB = 1024 ** 2
GIB = 1024 * MIB
MAX_PAINT_FACES = 160_000
MIN_GPU_ALLOCATOR_BYTES = 8 * GIB
GPU_DRIVER_MARGIN_BYTES = 1536 * MIB
CGROUP_ROOT = Path("/sys/fs/cgroup")
log = logging.getLogger(__name__)


class ResourceLimit(RuntimeError):
    pass


def gpu_limits():
    reserve = int(os.environ.get("HUNYUAN_VRAM_RESERVE_MIB", "2048")) * MIB
    cap = int(os.environ.get("HUNYUAN_GPU_CAP_MIB", "0")) * MIB
    if min(reserve, cap) < 0:
        raise ResourceLimit("GPU resource limits must be nonnegative MiB values.")
    return reserve, cap


def gpu_allocator_budget(free, reserve, manual_cap):
    budget = max(0, free - reserve - GPU_DRIVER_MARGIN_BYTES)
    return min(budget, manual_cap) if manual_cap else budget


@dataclass(frozen=True)
class HostSample:
    total: int
    available: int
    swap_used: int
    swap_in: int
    swap_out: int
    psi_some: float
    psi_full: float
    psi_full_us: int
    zram_original: int
    zram_compressed: int
    zram_physical: int
    at: float


def host_sample():
    info = dict(line.split(":", 1) for line in Path("/proc/meminfo").read_text().splitlines())
    total, available, swap_total, swap_free = (
        int(info[key].split()[0]) * 1024 for key in ("MemTotal", "MemAvailable", "SwapTotal", "SwapFree")
    )
    vmstat = dict(line.split() for line in Path("/proc/vmstat").read_text().splitlines())
    page = os.sysconf("SC_PAGE_SIZE")
    pressure = {}
    try:
        for line in Path("/proc/pressure/memory").read_text().splitlines():
            label, *fields = line.split()
            pressure[label] = dict(field.split("=", 1) for field in fields)
    except FileNotFoundError:
        pass
    zram = [0, 0, 0]
    for device in Path("/sys/block").glob("zram*"):
        try:
            counters = [int(field) for field in (device / "mm_stat").read_text().split()[:3]]
        except FileNotFoundError:  # The swap device can be disabled while reading it.
            continue
        zram = [a + b for a, b in zip(zram, counters)]
    return HostSample(
        total, available, swap_total - swap_free,
        int(vmstat["pswpin"]) * page, int(vmstat["pswpout"]) * page,
        float(pressure.get("some", {}).get("avg10", 0)), float(pressure.get("full", {}).get("avg10", 0)),
        int(pressure.get("full", {}).get("total", 0)), *zram, monotonic(),
    )


def desktop_reserve(total):
    configured = int(os.environ.get("HUNYUAN_RAM_RESERVE_MIB", "0")) * MIB
    return max(configured, 4 * GIB, (total * 15 + 99) // 100)


def swap_out_rate(previous, current):
    return max(0, current.swap_out - previous.swap_out) / max(0.001, current.at - previous.at)


def launch_limits(sample):
    reserve = desktop_reserve(sample.total)
    requested = int(os.environ.get("HUNYUAN_WORKER_RAM_CAP_MIB", "0")) * MIB
    if requested < 0:
        raise ResourceLimit("HUNYUAN_WORKER_RAM_CAP_MIB must be nonnegative.")
    # Do not credit configured swap or reclaimable application pages twice.
    maximum = min(sample.total - reserve, sample.available - reserve)
    if requested:
        maximum = min(maximum, requested)
    maximum = maximum // MIB * MIB
    if maximum < 4 * GIB:
        raise ResourceLimit(
            f"Only {sample.available // MIB:,} MiB system RAM is available; "
            f"reserving {reserve // MIB:,} MiB leaves less than 4 GiB for the worker."
        )
    return max(maximum * 90 // 100, maximum - 2 * GIB), maximum, min(512 * MIB, maximum // 32)


def current_cgroup():
    for entry in Path("/proc/self/cgroup").read_text().splitlines():
        if entry.startswith("0::/"):
            return CGROUP_ROOT / entry.removeprefix("0::/")
    raise ResourceLimit("Linux cgroups v2 are required. Start Bark & Bake with scripts/launch.sh.")


def required_worker_scope():
    """Verify the kernel's actual limits, rather than trusting launcher flags."""
    scope = current_cgroup()
    expected = os.environ.get("BARK_WORKER_SCOPE")
    control = os.environ.get("BARK_WORKER_CONTROL_DIR")
    try:
        high, maximum, swap = (int((scope / name).read_text())
                               for name in ("memory.high", "memory.max", "memory.swap.max"))
        total = host_sample().total
        if (not expected or scope.name != expected or not scope.name.startswith("bark-inference-")
                or not control or not Path(control).is_dir()
                or not 0 < high < maximum <= total - desktop_reserve(total)
                or not 0 <= swap <= min(512 * MIB, maximum // 32)
                or (scope / "memory.oom.group").read_text().strip() != "1"):
            raise ValueError("limits or worker scope do not match")
    except (OSError, ValueError) as error:
        raise ResourceLimit(
            "A verified kernel memory ceiling is required. Start Bark & Bake with scripts/launch.sh "
            "in a systemd user session with the cgroups v2 memory controller."
        ) from error
    return scope, Path(control), high, maximum, swap


def estimate_stages(octree, faces=0, resolution=4096, views=8, reconstruct=False):
    """Conservative resident-worker estimates, in bytes; never include swap."""
    # 256-octree shape and 4K paint baselines are anchored to observed RSS.
    # The extra lattice terms allow for dense grids, copies, and surface extraction.
    lattice = max(0, (octree + 1) ** 3 - 257 ** 3)
    strategy = {"geometry": 19 * GIB + lattice * 48}
    if faces:
        atlas = resolution * resolution
        strategy["unwrap and view preparation"] = 5 * GIB + faces * 32768
        # The follow-up paint pass can retain staged atlases and enhanced views in RAM.
        strategy["paint and export"] = 20 * GIB + faces * 7168 + atlas * 96 + views * 32 * MIB + 768 * MIB
    if reconstruct:
        strategy["material reconstruction"] = 9 * GIB + resolution * resolution * 320
    return strategy


def safe_settings(cap, octree=256, resolution=4096, views=8, reconstruct=False):
    max_octree = max((size for size in range(16, 513)
                      if estimate_stages(size)["geometry"] <= cap), default=0)
    if not max_octree:
        return 0, 0
    safe_octree = min(octree, max_octree)
    return safe_octree, paint_face_ceiling(cap, safe_octree, resolution, views, reconstruct)


def paint_face_ceiling(cap, octree, resolution=4096, views=8, reconstruct=False):
    return max((faces for faces in range(MAX_PAINT_FACES, 999, -1000)
                if max(estimate_stages(octree, faces, resolution, views, reconstruct).values()) <= cap),
               default=0)


def affected_by_pressure(sample, reserve, pageout):
    return sample.available < reserve or (
        sample.available < reserve + 4 * GIB and (sample.psi_full >= 5 or pageout >= 64 * MIB)
    ) or (sample.available < reserve + 8 * GIB and sample.psi_full >= 20)


class HostBudget:
    """Per-job memory guard; the supervisor can abort or stop its whole scope."""

    def __init__(self):
        self.scope, self.control, self.high, self.maximum, self.swap_cap = required_worker_scope()
        self.last = host_sample()
        self.reserve = desktop_reserve(self.last.total)
        self.state = "normal"
        self.recovering_at = None
        self.owned = False
        self.notes = []
        self.estimated = {}

    def start(self):
        try:
            (self.control / "active").touch(exist_ok=False)
        except FileExistsError as error:
            raise ResourceLimit("Another memory-intensive Bark & Bake job is active.") from error
        self.owned = True

    def close(self):
        if self.owned:
            (self.control / "active").unlink(missing_ok=True)

    def usage(self):
        return int((self.scope / "memory.current").read_text())

    def resident(self):
        stats = dict(line.split() for line in (self.scope / "memory.stat").read_text().splitlines())
        return sum(int(stats.get(name, 0)) for name in ("anon", "shmem", "kernel"))

    def record_idle_baseline(self):
        (self.control / "idle-ram").write_text(str(self.resident()))

    def retained_ram(self, resident):
        baseline = self.control / "idle-ram"
        if not baseline.is_file():
            return 0
        # Give normal UI and library warm-up a little slack. Do not let
        # buffers retained by a previous job fund a second full workload.
        return max(0, resident - int(baseline.read_text()) - GIB)

    def safe_budget(self, sample):
        if sample.available < self.reserve:
            return 0
        resident = self.resident()
        cap = min(self.maximum, resident + sample.available - self.reserve)
        return max(0, cap - self.retained_ram(resident))

    def admit(self, octree=256, faces=0, resolution=4096, views=8, reconstruct=False, *, operation="generate"):
        if octree < 16 or octree > 512 or faces < 0 or resolution < 1 or not 1 <= views <= 8:
            raise ResourceLimit("Invalid mesh resolution, triangle budget, texture size, or view count.")
        if operation == "generate":
            stages = estimate_stages(octree, faces, resolution, views, reconstruct)
        elif operation == "reconstruct":
            stages = {"material reconstruction": 9 * GIB + resolution * resolution * 320 + faces * 8192}
        else:
            stages = {"export conversion": 5 * GIB + faces * 16384}
        self.estimated = {key: round(value / MIB) for key, value in stages.items()}
        sample = host_sample()
        cap = self.safe_budget(sample)
        retained = self.retained_ram(self.resident())
        stage = max(stages, key=stages.get)
        if faces <= MAX_PAINT_FACES and stages[stage] <= cap and sample.available >= self.reserve:
            return
        if operation == "generate":
            size, limit = safe_settings(cap, octree, resolution, views, reconstruct)
            if not size or (faces and not limit):
                alternative = "No safe configuration is estimated with the current headroom."
            elif faces:
                alternative = f"Estimated safe settings: octree {size}, up to {limit:,} painted triangles."
            else:
                alternative = f"Estimated safe octree: up to {size}."
        else:
            alternative = f"Use a smaller input or an export target no higher than {MAX_PAINT_FACES:,} triangles."
        if retained:
            alternative += (f" The worker is retaining {retained / GIB:.1f} GiB above its idle baseline. "
                            "Restart the guarded launcher to release retained native allocations.")
        raise ResourceLimit(
            f"Request exceeds the safe memory budget: estimated {stages[stage] / GIB:.1f} GiB for {stage}, "
            f"{max(0, cap) / GIB:.1f} GiB available to this worker after reserving {self.reserve / GIB:.1f} GiB "
            f"for the desktop. Policy cap: {MAX_PAINT_FACES:,} triangles. {alternative} "
            "Change the settings and submit again to accept them."
        )

    def check(self, cancelled, reclaim, tell):
        if cancelled() or (self.control / "abort").exists():
            raise ResourceLimit("Cancelled at a safe work boundary; no further memory-intensive work was started.")
        sample = host_sample()
        rate = swap_out_rate(self.last, sample)
        self.last = sample
        if affected_by_pressure(sample, self.reserve, rate):
            self._mode("paused", "High system memory pressure; pausing before the next stage.", tell)
            reclaim()
            deadline = monotonic() + 3
            while monotonic() < deadline:
                if cancelled() or (self.control / "abort").exists():
                    raise ResourceLimit("Cancelled while waiting for system memory pressure to subside.")
                sleep(0.25)
                sample = host_sample()
                rate = swap_out_rate(self.last, sample)
                self.last = sample
                if sample.available >= self.reserve + GIB and not affected_by_pressure(sample, self.reserve, rate):
                    break
            else:
                raise ResourceLimit(
                    f"Sustained system memory pressure: {sample.available // MIB:,} MiB available, "
                    f"{self.reserve // MIB:,} MiB desktop reserve, {sample.psi_full:.1f}% full stalls, "
                    f"{rate / MIB:.1f} MiB/s swap-out. Cancelled without reducing asset quality."
                )
        usage = self.usage()
        if sample.available < self.reserve + 4 * GIB or usage >= self.high:
            self.recovering_at = None
            if self.state == "normal":
                reclaim()
            self._mode("reduced", "Memory headroom is low. Using smaller projection batches; asset settings unchanged.", tell)
        elif self.state != "normal":
            if self.state == "paused":
                self._mode("reduced", "Memory pressure recovered. Resuming with smaller projection batches.", tell)
            if sample.available >= self.reserve + 6 * GIB and usage + GIB < self.high:
                if self.recovering_at is None:
                    self.recovering_at = monotonic()
                elif monotonic() - self.recovering_at >= 2:
                    self._mode("normal", "Memory headroom recovered; resuming normal batches.", tell)
            else:
                self.recovering_at = None

    @property
    def projection_rows(self):
        return 262144 if self.state == "normal" else 65536

    def request_cancel(self):
        if self.owned:
            (self.control / "abort").touch()

    def _mode(self, state, message, tell):
        if self.state != state:
            self.state = state
            self.notes.append(message)
            log.info(message)
            tell(message)
