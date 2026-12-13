"""Small CUDA-driver bridge for graph replay and cooperative launches.

PyCUDA still owns the context, allocations, and ordinary kernel calls. The
driver bridge supplies operations that are missing from some PyCUDA builds.
"""

import ctypes as ct
import ctypes.util
from functools import lru_cache
import gc
import hashlib
import os


class GraphUnavailable(RuntimeError):
    pass


class DriverError(RuntimeError):
    def __init__(self, operation, code):
        self.code = int(code)
        super().__init__(f"{operation} failed with CUDA error {code}")


def kernel_parameters(signature, values):
    """Keep scalar argument storage alive until the driver copies it."""
    if len(signature) != len(values):
        raise ValueError("CUDA argument count does not match the prepared signature")
    types = {"P": ct.c_void_p, "i": ct.c_int32, "I": ct.c_uint32, "f": ct.c_float, "d": ct.c_double}
    owners = [types[kind](float(value) if kind in "fd" else int(value or 0))
              for kind, value in zip(signature, values)]
    pointers = (ct.c_void_p * len(owners))(*(ct.addressof(value) for value in owners))
    return owners, pointers


class _Driver:
    def __init__(self):
        try:
            if os.name == "nt":
                self.library = ct.WinDLL("nvcuda.dll")
            else:
                self.library = ct.CDLL(ctypes.util.find_library("cuda") or "libcuda.so.1")
        except OSError as error:
            raise GraphUnavailable(f"CUDA driver library is unavailable: {error}") from error
        self.functions = {}
        self.modules = {}

    def call(self, name, types, *arguments):
        function = self.functions.get(name)
        if function is None:
            try:
                function = getattr(self.library, name)
            except AttributeError as error:
                raise GraphUnavailable(f"CUDA driver does not provide {name}") from error
            function.argtypes = types
            function.restype = ct.c_int
            self.functions[name] = function
        result = function(*arguments)
        if result:
            raise DriverError(name, result)

    def order_streams(self, source, destination):
        """Order CUDA streams on the device without waiting on the host.

        CUDA defers event destruction until pending records/waits complete.
        The timing-disabled event therefore needs no Python lifetime owner.
        """
        event = ct.c_void_p()
        self.call("cuEventCreate", [ct.POINTER(ct.c_void_p), ct.c_uint],
                  ct.byref(event), 2)
        try:
            self.call("cuEventRecord", [ct.c_void_p, ct.c_void_p],
                      event.value, source)
            self.call("cuStreamWaitEvent", [ct.c_void_p, ct.c_void_p, ct.c_uint],
                      destination, event.value, 0)
        finally:
            self.call("cuEventDestroy_v2", [ct.c_void_p], event.value)

    def begin_capture(self, stream):
        # Thread-local capture catches unsupported operations on this stream.
        name = "cuStreamBeginCapture_v2" if hasattr(self.library, "cuStreamBeginCapture_v2") else "cuStreamBeginCapture"
        self.call(name, [ct.c_void_p, ct.c_int], stream, 1)

    def end_capture(self, stream):
        graph = ct.c_void_p()
        self.call("cuStreamEndCapture", [ct.c_void_p, ct.POINTER(ct.c_void_p)], stream, ct.byref(graph))
        return graph.value

    def instantiate(self, graph):
        executable = ct.c_void_p()
        if hasattr(self.library, "cuGraphInstantiateWithFlags"):
            self.call("cuGraphInstantiateWithFlags", [ct.POINTER(ct.c_void_p), ct.c_void_p, ct.c_ulonglong],
                      ct.byref(executable), graph, 0)
        else:
            self.call("cuGraphInstantiate_v2",
                      [ct.POINTER(ct.c_void_p), ct.c_void_p, ct.POINTER(ct.c_void_p), ct.c_void_p, ct.c_size_t],
                      ct.byref(executable), graph, None, None, 0)
        return executable.value

    def destroy_graph(self, graph):
        self.call("cuGraphDestroy", [ct.c_void_p], graph)

    def destroy_exec(self, executable):
        self.call("cuGraphExecDestroy", [ct.c_void_p], executable)

    def launch_graph(self, executable, stream):
        self.call("cuGraphLaunch", [ct.c_void_p, ct.c_void_p], executable, stream)

    def load_kernel(self, binary, name):
        context = ct.c_void_p()
        self.call("cuCtxGetCurrent", [ct.POINTER(ct.c_void_p)], ct.byref(context))
        key = (context.value, hashlib.sha256(binary).digest())
        if key not in self.modules:
            module = ct.c_void_p()
            buffer = ct.create_string_buffer(binary)
            self.call("cuModuleLoadData", [ct.POINTER(ct.c_void_p), ct.c_void_p], ct.byref(module), buffer)
            self.modules[key] = module.value
        function = ct.c_void_p()
        self.call("cuModuleGetFunction", [ct.POINTER(ct.c_void_p), ct.c_void_p, ct.c_char_p],
                  ct.byref(function), self.modules[key], name.encode("ascii"))
        return function.value

    def active_blocks(self, function, threads, shared_bytes=0):
        blocks = ct.c_int()
        self.call("cuOccupancyMaxActiveBlocksPerMultiprocessor",
                  [ct.POINTER(ct.c_int), ct.c_void_p, ct.c_int, ct.c_size_t],
                  ct.byref(blocks), function, threads, shared_bytes)
        return int(blocks.value)

    def cooperative_supported(self):
        device = ct.c_int()
        self.call("cuCtxGetDevice", [ct.POINTER(ct.c_int)], ct.byref(device))
        supported = ct.c_int()
        # CU_DEVICE_ATTRIBUTE_COOPERATIVE_LAUNCH; older PyCUDA releases do not
        # expose this CUDA-driver enum even when their driver supports it.
        self.call("cuDeviceGetAttribute", [ct.POINTER(ct.c_int), ct.c_int, ct.c_int],
                  ct.byref(supported), 95, device.value)
        return bool(supported.value)

    def set_max_dynamic_shared_bytes(self, function, shared_bytes):
        # CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES. Cooperative kernels
        # live in this bridge's module, independently of PyCUDA's CUfunction.
        current = ct.c_int()
        self.call("cuFuncGetAttribute", [ct.POINTER(ct.c_int), ct.c_int, ct.c_void_p],
                  ct.byref(current), 8, function)
        if int(shared_bytes) > current.value:
            self.call("cuFuncSetAttribute", [ct.c_void_p, ct.c_int, ct.c_int],
                      function, 8, int(shared_bytes))

    def cooperative_launch_supported(self):
        return self.cooperative_supported()

    def cooperative_launch(self, function, grid, block, pointers, shared_bytes=0):
        self.call("cuLaunchCooperativeKernel", [ct.c_void_p] + [ct.c_uint] * 7 + [ct.c_void_p, ct.POINTER(ct.c_void_p)],
                  function, *grid, *block, shared_bytes, None, pointers)


@lru_cache(maxsize=1)
def driver():
    return _Driver()


class CudaGraph:
    def __init__(self, api, executable, stream):
        self._api = api
        self._executable = executable
        self._stream = stream

    @classmethod
    def capture(cls, stream, operation, api=None):
        api = driver() if api is None else api
        handle = int(stream.handle)
        gc_was_enabled = gc.isenabled()
        gc.disable()
        try:
            api.begin_capture(handle)
            try:
                operation()
            except BaseException:
                # End invalidated captures too, leaving the stream usable.
                try:
                    definition = api.end_capture(handle)
                    if definition:
                        api.destroy_graph(definition)
                except (DriverError, GraphUnavailable):
                    pass
                raise
            definition = api.end_capture(handle)
        finally:
            if gc_was_enabled:
                gc.enable()
            else:
                gc.disable()
        try:
            executable = api.instantiate(definition)
        finally:
            api.destroy_graph(definition)
        return cls(api, executable, stream)

    def launch(self):
        if self._executable is None:
            raise RuntimeError("CUDA graph has been closed")
        self._api.launch_graph(self._executable, int(self._stream.handle))

    def close(self):
        if self._executable is not None:
            executable, self._executable = self._executable, None
            self._api.destroy_exec(executable)

    def __del__(self):
        try:
            self.close()
        except Exception:
            # The owning CUDA context may already have shut down.
            pass


class CooperativeKernel:
    def __init__(self, binary, name, signature):
        self.name = name
        self._api = driver()
        self._function = self._api.load_kernel(binary, name)
        self._signature = signature

    def supported(self):
        return self._api.cooperative_supported()

    def set_max_dynamic_shared_bytes(self, shared_bytes):
        self._api.set_max_dynamic_shared_bytes(self._function, shared_bytes)

    def active_blocks(self, threads, shared_bytes=0):
        if shared_bytes:
            return self._api.active_blocks(self._function, threads, shared_bytes)
        return self._api.active_blocks(self._function, threads)

    def resource_usage(self):
        """Compiler resource requirements used by cooperative launch policies."""
        result={}
        for name,attribute in [('max_threads',0),('shared_bytes',1),('local_bytes',3),('registers',4)]:
            value=ct.c_int()
            self._api.call('cuFuncGetAttribute',[ct.POINTER(ct.c_int),ct.c_int,ct.c_void_p],
                ct.byref(value),attribute,self._function)
            result[name]=value.value
        return result

    def launch(self, grid, block, arguments, shared_bytes=0):
        owners, pointers = kernel_parameters(self._signature, arguments)
        if shared_bytes:
            self._api.cooperative_launch(self._function, grid, block, pointers,
                                         shared_bytes=shared_bytes)
        else:
            self._api.cooperative_launch(self._function, grid, block, pointers)

    def prepare(self, grid, block, arguments, shared_bytes=0):
        """Retain immutable argument storage for repeated cooperative launches."""
        return PreparedCooperativeLaunch(self, grid, block, arguments, shared_bytes)


class PreparedCooperativeLaunch:
    """Typed argument storage reusable by any cooperative Tensor/model schedule.

    Values and allocation references are copied once. Prepare another launch
    when pointers or scalar values change; buffer contents may change freely.
    """
    def __init__(self, kernel, grid, block, arguments, shared_bytes=0):
        self.kernel, self.grid, self.block = kernel, tuple(grid), tuple(block)
        self.shared_bytes = shared_bytes
        self._arguments = tuple(arguments)
        self._owners, self._pointers = kernel_parameters(kernel._signature, self._arguments)

    def launch(self):
        kernel = self.kernel
        if self.shared_bytes:
            kernel._api.cooperative_launch(kernel._function, self.grid, self.block,
                self._pointers, shared_bytes=self.shared_bytes)
        else:
            kernel._api.cooperative_launch(kernel._function, self.grid, self.block, self._pointers)
