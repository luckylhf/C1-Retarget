"""Joint CPU and memory admission for one host's Retarget Pro workers."""
from contextlib import contextmanager
from dataclasses import dataclass
import math

from .resources import GIB, MIB
from .robot_profile import POSE_SIZE

BASE = 3 * GIB
DANGER, RECOVER, START = 8 * GIB, 10 * GIB, 12 * GIB
INITIAL_PLANNING_PEAK = 3840 * MIB
FRAME_WORKSPACE = 32 * 1024
AUDIT_WORKSPACE = 96 * MIB
CANDIDATE_WORKSPACE = 256 * MIB
TRAJECTORY_COPY_BYTES_PER_FRAME = 4 * (POSE_SIZE + 4) * 8
# Cold compile estimate from the shared-pool measurements in Dex-RetargetPro.
COMPILE_BASE = math.ceil(2.57 * GIB)
COMPILE_BYTES_PER_FRAME = math.ceil(13.4 * 1024)
COMPILE_MARGIN = 256 * MIB


@dataclass
class Lease:
    grant: int = BASE
    resident: int = 0
    cpu: int | None = None
    borrowed_cpus: tuple[int, ...] = ()
    phase_grant: int | None = None
    remaining_peak: int = 0

    @property
    def unused(self):
        return max(0, self.grant - self.resident)

    def growth_to(self, target):
        return max(0, target - max(self.grant, self.resident))

    def return_unused(self, floor=BASE):
        before = self.grant
        self.grant = min(before, max(floor, self.resident))
        return before - self.grant

    def borrow(self, cpus, workspace_bytes):
        self.phase_grant = self.grant
        self.grant = max(self.grant, self.resident) + workspace_bytes
        self.borrowed_cpus = cpus

    def return_workspace(self):
        unused_before = self.unused
        self.grant = self.phase_grant
        self.phase_grant = None
        self.borrowed_cpus = ()
        return unused_before - self.unused


class Pool:
    def __init__(self, watermarks=(DANGER, RECOVER, START)):
        self.danger, self.recover, self.start = watermarks
        self.frozen = False
        self.recovery_samples = 0

    @staticmethod
    def remaining(snapshot, leases):
        committed = sum(lease.unused for lease in leases)
        return snapshot['available'] - committed, snapshot['cgroup_headroom'] - committed

    def update(self, snapshot, leases, pressure=False):
        host, group = self.remaining(snapshot, leases)
        if pressure or host < self.danger or group < 256 * MIB:
            self.frozen = True
            self.recovery_samples = 0
        elif self.frozen:
            self.recovery_samples = self.recovery_samples + 1 if host >= self.recover and group >= 768 * MIB else 0
            if self.recovery_samples >= 3:
                self.frozen = False
                self.recovery_samples = 0
        return host, group

    def headroom(self, snapshot, leases, *, start=False):
        host, group = self.remaining(snapshot, leases)
        host_floor = self.start if start else self.danger
        group_floor = GIB if start else 256 * MIB
        return host - host_floor, group - group_floor

    def allows(self, snapshot, leases, amount, *, start=False):
        return not self.frozen and min(self.headroom(snapshot, leases, start=start)) >= amount

    def safe_after(self, snapshot, leases, lease, grant, *, start=False):
        """Check the proposed permit and an order in which every worker can finish."""
        host_floor = self.start if start else self.danger
        group_floor = GIB if start else 256 * MIB
        available = min(snapshot['available'] - host_floor, snapshot['cgroup_headroom'] - group_floor)
        workers = list(leases)
        if not any(worker is lease for worker in workers):
            workers.append(lease)
        forecast = []
        for worker in workers:
            granted = grant if worker is lease else worker.grant
            available -= max(0, granted - worker.resident)
            growth = max(0, worker.remaining_peak - max(granted, worker.resident))
            forecast.append((growth, granted))
        if available < 0:
            return False
        # After completing the smallest growth request, its released permit
        # leaves at least as much room for every later completion.
        for growth, returned in sorted(forecast):
            if growth > available:
                return False
            available += returned
        return True


class JointPool(Pool):
    def __init__(self, cpu_groups, watermarks=(DANGER, RECOVER, START)):
        super().__init__(watermarks)
        self.cpu_groups = cpu_groups

    def free_cpus(self, leases, limit, *, physical_only=False):
        occupied = {lease.cpu for lease in leases if lease.cpu is not None}
        occupied.update(cpu for lease in leases for cpu in lease.borrowed_cpus)
        free = [core[0] for core in self.cpu_groups if occupied.isdisjoint(core)]
        if not physical_only:
            placed = occupied | set(free)
            free.extend(cpu for core in self.cpu_groups for cpu in core if cpu not in placed)
        return free[:max(0, limit - len(occupied))]

    def startup_cpu(self, snapshot, leases, limit):
        lease = Lease(grant=0, remaining_peak=INITIAL_PLANNING_PEAK)
        if (self.allows(snapshot, leases, BASE, start=True)
                and self.safe_after(snapshot, leases, lease, BASE, start=True)):
            return next(iter(self.free_cpus(leases, limit)), None)
        return None

    def workspace_cpus(self, snapshot, leases, limit, lease, *, cores, workspace_bytes, cgroup_headroom):
        # Optional work uses the stricter startup reserve and only whole idle physical cores.
        if (lease.borrowed_cpus or cores < 1 or workspace_bytes <= 0
                or cgroup_headroom - lease.unused - workspace_bytes < GIB
                or not self.allows(snapshot, leases, workspace_bytes, start=True)
                or not self.safe_after(snapshot, leases, lease,
                                       max(lease.grant, lease.resident) + workspace_bytes, start=True)):
            return ()
        free = self.free_cpus(leases, limit, physical_only=True)
        return tuple(free[:cores]) if len(free) >= cores else ()


_workspace_gate = None


def set_workspace_gate(gate):
    global _workspace_gate
    _workspace_gate = gate


@contextmanager
def operator_workspace(cores, workspace_bytes):
    """Get CPU IDs for helpers or an empty tuple for the serial path.

    Call from the worker's main thread at a safe boundary. Keep helpers in
    its process group, bind where supported, and join before leaving this scope.
    """
    gate = _workspace_gate
    cpus = gate(cores, workspace_bytes) if gate is not None else ()
    try:
        yield cpus
    finally:
        if cpus:
            gate()


def fast_warm_grant(resident, frames):
    """Total permit for an already loaded Fast process to begin its next input."""
    if resident <= 0:
        return BASE
    # Reuse the initial scheduler's allowance for parsing and target buffers.
    # The cached models and runtime are already resident.
    return resident + 256 * MIB + frames * FRAME_WORKSPACE


def compile_peak(frames, resident):
    estimate = COMPILE_BASE + frames * COMPILE_BYTES_PER_FRAME + COMPILE_MARGIN
    rounded = ((estimate + MIB - 1) // MIB) * MIB
    return max(INITIAL_PLANNING_PEAK, resident + 512 * MIB, rounded)


def candidate_workspace(frames, window_frames):
    return (CANDIDATE_WORKSPACE + window_frames * FRAME_WORKSPACE
            + frames * TRAJECTORY_COPY_BYTES_PER_FRAME)


def remaining_peak(event, requested, resident, frames):
    frames = event.get('refine_motion_frames', frames)
    if 'refine_remaining_candidate_frames' in event:
        window = event['refine_remaining_candidate_frames']
        candidate = candidate_workspace(frames, window) if window else 0
        return max(requested, resident + max(AUDIT_WORKSPACE + frames * FRAME_WORKSPACE, candidate))
    if event.get('final_audit'):
        return max(requested, resident + AUDIT_WORKSPACE + frames * FRAME_WORKSPACE)
    if event['phase'] == 'export':
        return max(requested, resident)
    return requested


def requested_total(event, frames, *, profile='refine', warm=False, source=None, resident=None):
    frames = event.get('refine_motion_frames', frames)
    reported = event['pss_bytes']
    resident = max(reported, resident or 0)
    if event.get('required_peak_bytes') is not None:
        # The worker reports its own PSS plus the block's XLA workspace and
        # result buffers. Preserve that increment if a child adds resident pages.
        required = resident + max(0, event['required_peak_bytes'] - reported)
        if profile == 'fast' and resident > 0 and not event.get('first_block'):
            return required
        return max(BASE, required)
    phase = event['phase']
    if phase == 'loading':
        if profile == 'fast' and warm:
            return fast_warm_grant(resident, frames)
        return BASE
    if phase == 'waiting_compile' and event.get('compile_possible'):
        return compile_peak(frames, resident)
    if 'refine_candidate_frames' in event:
        return max(BASE, resident + candidate_workspace(frames, event['refine_candidate_frames']))
    if profile == 'fast':
        total = fast_warm_grant(resident, frames)
        if phase == 'preprocessing' and source == 'smplx':
            # The external SMPL-X preparation process runs before the next gate.
            return max(BASE, total)
        if phase in ('preprocessing', 'initial', 'waiting_compile', 'export'):
            return total
        # Full-geometry passes also construct native collision and floor state.
        # Reserve an additional 256 MiB of working space for these phases.
        total += 256 * MIB
        if phase in ('fast_refinement', 'local_repair', 'audit', 'export_check'):
            return total
        # A new or opaque stage keeps at least the original conservative floor.
        return max(BASE, total)
    # These checkpoints precede native calls with no workspace query. The
    # allowance is for the upcoming phase, and is dropped at the next gate.
    workspace = AUDIT_WORKSPACE
    if phase in ('preprocessing', 'initial', 'export_check', 'local_repair', 'audit'):
        workspace += frames * FRAME_WORKSPACE
    return max(BASE, resident + workspace)
