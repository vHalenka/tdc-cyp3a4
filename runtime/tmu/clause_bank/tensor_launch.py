"""Calculated CUDA layouts. Planning never times kernels or touches model state."""
from dataclasses import asdict, dataclass
import math

from tmu.clause_bank.tensor_graph import CooperativeKernel, DriverError, GraphUnavailable


@dataclass(frozen=True)
class LaunchPlan:
    threads: int
    blocks: int
    reason: str
    cooperative: bool = False
    resident_per_sm: int = 0


class LaunchPolicy:
    """Context-owned compiled-resource and workload cache, excluded from pickles."""
    def __init__(self, runtime, binary, kernel_factory=CooperativeKernel):
        self.runtime, self.binary, self.factory = runtime, binary, kernel_factory
        self.resources, self.occupancy, self.plans, self.selected = {}, {}, {}, {}
        self._selected_plans = {}
        self._unknown_occupancy = set()
        self.bindings = {}

    def bind(self, name, function, binary):
        """Associate a separately compiled export with its actual binary."""
        self.bindings[name, id(function)] = binary

    def _resource(self, name, function):
        binary = self.bindings.get((name, id(function)), self.binary)
        key = name, id(function), id(binary)
        if key not in self.resources:
            kernel, supported, reason = None, False, "calculated from compiled resources"
            try:
                if binary is None:
                    raise GraphUnavailable("Compiled binary is unavailable")
                kernel = self.factory(binary, name, "")
                values = kernel.resource_usage()
                supported = kernel.supported()
            except (GraphUnavailable, DriverError):
                # Ordinary launches can still use PyCUDA's compiled limits.
                from tmu.clause_bank.clause_bank_tensor_core import cuda
                attribute = getattr(getattr(cuda, "function_attribute", None), "MAX_THREADS_PER_BLOCK", None)
                maximum = (int(function.get_attribute(attribute))
                           if attribute is not None and hasattr(function, "get_attribute")
                           else min(128, self.runtime.max_threads_per_block))
                values = dict(max_threads=maximum, registers=getattr(function, "num_regs", 0),
                              local_bytes=getattr(function, "local_size_bytes", 0),
                              shared_bytes=getattr(function, "shared_size_bytes", 0))
                reason = "compiled limit; driver occupancy query unavailable"
                kernel = None
            values = dict(values)
            values["max_threads"] = min(values["max_threads"], self.runtime.max_threads_per_block)
            # Retain the function so Python cannot recycle its cache identity.
            self.resources[key] = function, kernel, values, supported, reason
        return key, self.resources[key]

    def _resident(self, key, resource, threads, shared_bytes):
        probe = key, int(threads), int(shared_bytes)
        if probe not in self.occupancy:
            kernel = resource[1]
            try:
                if kernel is not None:
                    if shared_bytes:
                        kernel.set_max_dynamic_shared_bytes(shared_bytes)
                    count = int(kernel.active_blocks(threads, shared_bytes))
                else:
                    count = 1  # conservative ordinary-launch fallback only
            except (GraphUnavailable, DriverError):
                self._unknown_occupancy.add(key)
                count = 1  # compiled limits still permit an ordinary block
            self.occupancy[probe] = count
        return self.occupancy[probe]

    def _widths(self, key, resource, preferred, allowed, shared_bytes, minimum=32):
        if shared_bytes + resource[2].get("shared_bytes", 0) > self.runtime.shared_memory_per_block:
            raise ValueError("Launch exceeds kernel/device shared-memory capacity")
        widths = sorted(set(allowed if allowed is not None else (32, 64, 128, 256, 512, 1024, preferred)))
        result = []
        for threads in widths:
            if (threads < minimum or threads % 32 or threads > preferred
                    or threads > resource[2]["max_threads"]):
                continue
            occupancy = self._resident(key, resource, threads, shared_bytes)
            if occupancy > 0:
                result.append((threads, occupancy))
        if not result:
            raise ValueError("No legal resident thread width for this kernel contract")
        return result

    def _record(self, name, resource, plan, shared_bytes):
        if self._selected_plans.get(name) is plan:
            return plan
        self._selected_plans[name] = plan
        self.selected[name] = dict(asdict(plan), compiled_max_threads=resource[2]["max_threads"],
                                   registers=resource[2].get("registers", 0),
                                   local_bytes=resource[2].get("local_bytes", 0),
                                   dynamic_shared_bytes=int(shared_bytes),
                                   cooperative_supported=resource[3])
        return plan

    def independent(self, name, function, items, preferred=256, unit=1,
                    per_unit=1, outer=1, allowed=None, shared_bytes=0, reason=None):
        """One item per thread/warp; independent blocks cover the entire tail."""
        items, unit, per_unit, outer = map(int, (items, unit, per_unit, outer))
        if min(items, unit, per_unit, outer) < 1:
            raise ValueError("Launch work geometry must be positive")
        key, resource = self._resource(name, function)
        cache = ("independent", key, items, preferred, unit, per_unit, outer,
                 tuple(allowed) if allowed is not None else None, shared_bytes, reason)
        if cache not in self.plans:
            widths = self._widths(key, resource, preferred, allowed, shared_bytes)
            threads, occupancy = widths[-1]
            # Smaller blocks can expose otherwise idle SMs. Once enough useful
            # blocks exist, retain the stage's established work granularity.
            for candidate, resident in reversed(widths):
                coverage = (candidate // unit) * per_unit
                if coverage < 1:
                    continue
                threads, occupancy = candidate, resident
                if math.ceil(items / coverage) * outer >= self.runtime.multiprocessor_count:
                    break
            coverage = (threads // unit) * per_unit
            if coverage < 1:
                raise ValueError("Thread width is too small for the ownership unit")
            self.plans[cache] = LaunchPlan(threads, (items + coverage - 1) // coverage,
                                           reason or resource[4], resident_per_sm=occupancy)
        return self._record(name, resource, self.plans[cache], shared_bytes)

    def clause_blocks(self, name, function, clauses, preferred=128, shared_bytes=0, allowed=None):
        """A whole clause belongs to one block; threads divide its literal words."""
        if int(clauses) < 1:
            raise ValueError("Clause count must be positive")
        key, resource = self._resource(name, function)
        cache = "clause", key, int(clauses), preferred, shared_bytes, tuple(allowed) if allowed else None
        if cache not in self.plans:
            threads, occupancy = self._widths(key, resource, preferred, allowed, shared_bytes)[-1]
            self.plans[cache] = LaunchPlan(threads, int(clauses),
                "one block per clause; calculated literal-word width", resident_per_sm=occupancy)
        return self._record(name, resource, self.plans[cache], shared_bytes)

    def shared(self, name, function, clauses, threads=None, blocks=None):
        """Ordered decisions: only a resident cooperative grid may cross blocks."""
        clauses = int(clauses)
        if clauses < 1:
            raise ValueError("Clause count must be positive")
        key, resource = self._resource(name, function)
        cache = "shared", key, clauses, threads, blocks
        if cache not in self.plans:
            if threads is not None and (int(threads) < 64 or int(threads) % 32):
                raise ValueError("Shared thread width must be a multiple of32 from64")
            wanted = min(1024, max(64, 1 << (clauses - 1).bit_length()))
            widths = self._widths(key, resource, int(threads) if threads is not None else wanted,
                                  (int(threads),) if threads is not None else None, 0, minimum=64)
            candidates = []
            for width, occupancy in widths:
                capacity = (occupancy * self.runtime.multiprocessor_count
                            if resource[3] and key not in self._unknown_occupancy else 1)
                if blocks is not None:
                    count = int(blocks)
                    if count < 1 or count > capacity:
                        continue
                    counts = (count,)
                else:
                    useful = min(capacity, (clauses + width - 1) // width)
                    counts = sorted({1, max(1, useful)})
                for count in counts:
                    # Each extra grid-wide barrier communicates across blocks.
                    # Prefer local barriers when the extra parallelism saves
                    # fewer than two clause passes per inter-block tree level.
                    cost = math.ceil(clauses / (count * width)) + (2 * math.ceil(math.log2(count)) if count > 1 else 0)
                    candidates.append((cost, count, -width, occupancy))
            if not candidates:
                raise ValueError("No legal shared thread width satisfies cooperative residency")
            _, count, negative_width, occupancy = min(candidates)
            reason = ("single block: occupancy query unavailable" if key in self._unknown_occupancy else
                      "calculated ordered reductions and resident grid" if resource[3]
                      else "single block: driver does not report cooperative support")
            self.plans[cache] = LaunchPlan(-negative_width, count, reason, count > 1, occupancy)
        return self._record(name, resource, self.plans[cache], 0)

    def fixed(self, name, function, blocks, threads, reason, cooperative=False):
        """Validate an intrinsic tile/serial-RNG layout without changing it."""
        key, resource = self._resource(name, function)
        cache = "fixed", key, int(blocks), int(threads), reason, cooperative
        if cache not in self.plans:
            if min(int(blocks), int(threads)) < 1 or threads > resource[2]["max_threads"]:
                raise ValueError("Fixed kernel contract exceeds its legal thread/block limits")
            occupancy = self._resident(key, resource, int(threads), 0)
            if occupancy < 1:
                raise ValueError("Fixed kernel contract has zero occupancy")
            if cooperative and (not resource[3] or key in self._unknown_occupancy
                                or blocks > occupancy * self.runtime.multiprocessor_count):
                raise ValueError("Fixed cooperative grid exceeds supported residency")
            self.plans[cache] = LaunchPlan(int(threads), int(blocks), reason,
                                           cooperative=cooperative, resident_per_sm=occupancy)
        return self._record(name, resource, self.plans[cache], 0)

    def snapshot(self):
        return {name: dict(values) for name, values in self.selected.items()}
