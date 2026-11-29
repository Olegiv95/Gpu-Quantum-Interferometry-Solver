"""OpenCL backend: runs the generated GQIS CUDA kernel on any OpenCL device (GPU or CPU).

The CUDA kernel source is translated to OpenCL C (macros for the few CUDA-specific names, address-space
qualifiers, thread indices), so both backends run the same generated code. Needs ``pyopencl``.
"""

import math
import re
import warnings

import numpy as np

KERNEL_NAME = "time_evolution_kernel"
WORK_GROUP = (16, 8)  # (ParY, ParX), same as the CUDA block
MEMORY_FRACTION = 0.9  # share of the device memory the buffers of one launch may use

_PRELUDE = """// Translated automatically from the GQIS CUDA kernel.
#define __device__
#define __forceinline__ static inline __attribute__((always_inline))
#define __noinline__ static __attribute__((noinline))
#define __restrict__ restrict
#define make_float2(a, b) ((float2)((a), (b)))
#define make_double2(a, b) ((double2)((a), (b)))
#define make_int2(a, b) ((int2)((a), (b)))
#define __int_as_float(x) as_float(x)
#define fmaf fma
#define sqrtf sqrt
#define sinf sin
#define cosf cos
#define tanf tan
#define expf exp
#define logf log
#define powf pow
#define fabsf fabs
#define fminf fmin
#define fmaxf fmax
// pow(float, int) is ambiguous in OpenCL C; GQIS code calls it with float or double arguments.
static inline __attribute__((overloadable)) float gqis_pow(float a, float b) { return pow(a, b); }
"""
_PRELUDE_FP64 = ("static inline __attribute__((overloadable)) double gqis_pow(double a, double b) "
                 "{ return pow(a, b); }\n")

_QUEUES = {}  # pyopencl device -> (context, profiling queue)


def cuda_to_opencl(cuda_code):
    """Return the OpenCL C source of a GQIS CUDA kernel and its kernel argument names in order."""
    head, found, tail = cuda_code.partition('extern "C" {')
    body, brace, rest = tail.rpartition("}")
    if not found or not brace:
        raise ValueError('The kernel has no extern "C" block.')
    code = head + body + rest
    code = re.sub(r"__global__\s+KERNEL_LAUNCH_BOUNDS\s+void\s+" + KERNEL_NAME, "__kernel void " + KERNEL_NAME,
                  code)
    # Const_arr is a device buffer, also passed to the helper functions.
    code = re.sub(r"\bconst (float|double)\* __restrict__ Const_arr", r"__global const \1* __restrict__ Const_arr",
                  code)
    start = code.index(KERNEL_NAME + "(") + len(KERNEL_NAME) + 1
    end = code.index(")", start)
    lines, names = [], []
    for line in code[start:end].split("\n"):
        decl = line.split("//")[0].strip().rstrip(",").strip()
        if decl:
            if "*" in decl and "__global" not in decl:
                line = line.replace(decl, "__global " + decl, 1)
            names.append(re.findall(r"\w+", decl)[-1])
        lines.append(line)
    code = code[:start] + "\n".join(lines) + code[end:]
    code = re.sub(r"blockIdx\.y\s*\*\s*blockDim\.y\s*\+\s*threadIdx\.y", "get_global_id(1)", code)
    code = re.sub(r"blockIdx\.x\s*\*\s*blockDim\.x\s*\+\s*threadIdx\.x", "get_global_id(0)", code)
    if re.search(r"blockIdx|threadIdx|blockDim|__global__", code):
        raise ValueError("A CUDA construct is left after the OpenCL translation.")
    prelude = _PRELUDE
    if re.search(r"\bdouble\b", code):
        prelude = "#pragma OPENCL EXTENSION cl_khr_fp64 : enable\n" + prelude + _PRELUDE_FP64
    return prelude + "#define pow gqis_pow\n" + code, names


def _import_pyopencl():
    try:
        import pyopencl
    except ImportError as exc:
        raise ImportError("The OpenCL backend needs pyopencl: pip install gqis[opencl].") from exc
    return pyopencl


def list_devices():
    """Return all OpenCL devices, platform by platform (the order used by an integer ``device``)."""
    cl = _import_pyopencl()
    try:
        platforms = cl.get_platforms()
    except cl.Error:  # no OpenCL driver installed
        return []
    return [device for platform in platforms for device in platform.get_devices()]


def device_name(device):
    return " ".join(device.name.split())


def estimated_throughput(device):
    """Rough FP32 lanes x clock, used only to rank devices (the ranking matches measurements on an
    NVIDIA GPU, a Ryzen CPU and an AMD iGPU). Some CPU drivers report a zero clock: 3 GHz is assumed."""
    cl = _import_pyopencl()
    clock = device.max_clock_frequency or 3000
    if device.type & cl.device_type.CPU:
        lanes = max(1, device.native_vector_width_float)
    else:
        vendor = device.vendor.lower()
        lanes = 128 if ("nvidia" in vendor or "advanced micro" in vendor or "amd" in vendor) else 8 if (
            "intel" in vendor) else 64
    return device.max_compute_units * clock * lanes


def select_device(device=None):
    """Return the OpenCL device: ``None`` the fastest by ``estimated_throughput``, ``"GPU"`` / ``"CPU"``
    the fastest of that type, an int its index in ``list_devices()``, another string a case-insensitive
    part of "platform device" names."""
    devices = list_devices()
    if not devices:
        raise RuntimeError("No OpenCL device found.")
    if device is None:
        return max(devices, key=estimated_throughput)
    if isinstance(device, str) and device.upper() in ("GPU", "CPU"):
        cl = _import_pyopencl()
        kind = cl.device_type.GPU if device.upper() == "GPU" else cl.device_type.CPU
        typed = [d for d in devices if d.type & kind]
        if not typed:
            names = ", ".join(repr(device_name(d)) for d in devices)
            raise ValueError(f"No OpenCL {device.upper()} found. Available: {names}.")
        return max(typed, key=estimated_throughput)
    if isinstance(device, (int, np.integer)):
        if not 0 <= device < len(devices):
            raise ValueError(f"OpenCL device index {device} is out of range 0..{len(devices) - 1}.")
        return devices[device]
    matches = [d for d in devices if str(device).lower() in f"{d.platform.name} {d.name}".lower()]
    if not matches:
        names = ", ".join(repr(device_name(d)) for d in devices)
        raise ValueError(f"No OpenCL device matches {device!r}. Available: {names}.")
    return matches[0]


def context_and_queue(device):
    """Shared pyopencl context and profiling queue of a device (also usable by user code)."""
    if device not in _QUEUES:
        cl = _import_pyopencl()
        context = cl.Context([device])
        _QUEUES[device] = (context, cl.CommandQueue(context,
                                                    properties=cl.command_queue_properties.PROFILING_ENABLE))
    return _QUEUES[device]


class OpenCLKernel:
    """A GQIS kernel compiled for one OpenCL device."""

    def __init__(self, cuda_code, device):
        cl = _import_pyopencl()
        self.device = device
        self.context, self.queue = context_and_queue(device)
        self.source, self.arg_names = cuda_to_opencl(cuda_code)
        try:
            with warnings.catch_warnings():  # compiler remarks are not errors
                warnings.simplefilter("ignore", cl.CompilerWarning)
                program = cl.Program(self.context, self.source).build()
        except cl.RuntimeError as exc:
            if re.search(r"\bdouble\b", self.source) and not device.double_fp_config:
                raise RuntimeError(f"{device_name(device)} has no FP64 support; use fp64=False (and for "
                                   "tsit5a adaptive_options fp64_time=False).") from exc
            raise
        self.kernel = cl.Kernel(program, KERNEL_NAME)
        self._finite_kernels = {}

    def rows_per_launch(self, num_X, row_arrays, shared_bytes):
        """ParX rows per launch: each buffer within the device's single-buffer limit (NVIDIA: 1/4 of
        the memory) and all buffers of one launch within MEMORY_FRACTION of the device memory."""
        row_bytes = [a.nbytes // a.shape[0] for a in row_arrays]
        usable = int(self.device.global_mem_size * MEMORY_FRACTION) - shared_bytes
        rows = min([self.device.max_mem_alloc_size // b for b in row_bytes] + [usable // sum(row_bytes)])
        if rows >= num_X:
            return num_X
        if rows < WORK_GROUP[1]:
            raise MemoryError(f"{WORK_GROUP[1]} rows of the sweep do not fit in the memory of "
                              f"{device_name(self.device)}.")
        return rows // WORK_GROUP[1] * WORK_GROUP[1]

    def launch(self, num_X, num_Y, scalars, shared, row_inputs, row_outputs):
        """Run the kernel over the num_X x num_Y sweep and return the device time in seconds.

        scalars: argument name -> NumPy scalar; shared: name -> array used by every point (ParY_list,
        Const_arr); row_inputs / row_outputs: name -> array whose first axis is ParX (ParX_list, Rho0_arr /
        results, traces), NumPy or contiguous ``pyopencl.array.Array`` (kept on the device). Outputs are
        filled in place. Without enough memory the rows are split over several launches.
        """
        cl = _import_pyopencl()
        from pyopencl.array import Array as DeviceArray
        flags = cl.mem_flags

        def upload(array):
            return cl.Buffer(self.context, flags.READ_ONLY | flags.COPY_HOST_PTR,
                             hostbuf=np.ascontiguousarray(array))

        def block_buffer(array, start, rows, output):
            """Buffer of rows start..start+rows; True if it is a temporary to release (and copy back)."""
            if isinstance(array, DeviceArray):
                if rows == array.shape[0]:
                    return array.data, False  # the whole array in one launch: use it directly
                row_bytes = array.nbytes // array.shape[0]
                buffer = cl.Buffer(self.context, flags.READ_WRITE, rows * row_bytes)
                if not output:
                    cl.enqueue_copy(self.queue, buffer, array.data, byte_count=rows * row_bytes,
                                    src_offset=start * row_bytes)
                return buffer, True
            if output:
                return cl.Buffer(self.context, flags.WRITE_ONLY, array[start:start + rows].nbytes), True
            return upload(array[start:start + rows]), True

        shared_buffers = {name: upload(a) for name, a in shared.items()}
        shared_bytes = sum(a.nbytes for a in shared.values())
        step = self.rows_per_launch(num_X, [*row_inputs.values(), *row_outputs.values()], shared_bytes)
        seconds = 0.0
        for start in range(0, num_X, step):
            rows = min(step, num_X - start)
            blocks = {name: block_buffer(a, start, rows, False) for name, a in row_inputs.items()}
            blocks.update({name: block_buffer(a, start, rows, True) for name, a in row_outputs.items()})
            buffers = {name: buffer for name, (buffer, _) in blocks.items()}
            values = {**scalars, **shared_buffers, **buffers,
                      "num_ParX": np.int32(rows), "num_ParY": np.int32(num_Y)}
            missing = [name for name in self.arg_names if name not in values]
            if missing:
                raise ValueError(f"No value for the OpenCL kernel argument(s) {missing}.")
            self.kernel.set_args(*(values[name] for name in self.arg_names))
            global_size = (math.ceil(num_Y / WORK_GROUP[0]) * WORK_GROUP[0],
                           math.ceil(rows / WORK_GROUP[1]) * WORK_GROUP[1])
            event = cl.enqueue_nd_range_kernel(self.queue, self.kernel, global_size, WORK_GROUP)
            event.wait()
            if event.command_execution_status != cl.command_execution_status.COMPLETE:
                raise RuntimeError(f"The OpenCL launch on {device_name(self.device)} did not complete; "
                                   "the device was probably reset by the driver.")
            seconds += (event.profile.end - event.profile.start) * 1e-9
            for name, array in row_outputs.items():  # C-contiguous, so a row block is contiguous too
                buffer, temporary = blocks[name]
                if not temporary:
                    continue
                if isinstance(array, DeviceArray):
                    row_bytes = array.nbytes // array.shape[0]
                    cl.enqueue_copy(self.queue, array.data, buffer, byte_count=rows * row_bytes,
                                    dst_offset=start * row_bytes)
                else:
                    cl.enqueue_copy(self.queue, array[start:start + rows], buffer)
            self.queue.finish()
            for buffer, temporary in blocks.values():
                if temporary:
                    buffer.release()  # free before the next row block is allocated
        return seconds

    def count_non_finite(self, array):
        """Number of NaN/Inf values of a device array (float, double or their complex pairs)."""
        from pyopencl.reduction import ReductionKernel

        scalar = np.float64 if array.dtype in (np.float64, np.complex128) else np.float32
        if scalar not in self._finite_kernels:
            ctype = "double" if scalar == np.float64 else "float"
            self._finite_kernels[scalar] = ReductionKernel(
                self.context, np.int64, neutral="0", reduce_expr="a+b", map_expr="isfinite(x[i]) ? 0 : 1",
                arguments=f"__global const {ctype}* x",
                preamble="#pragma OPENCL EXTENSION cl_khr_fp64 : enable" if ctype == "double" else "")
        values = array.view(scalar) if array.dtype != scalar else array
        return int(self._finite_kernels[scalar](values.reshape(-1), queue=self.queue).get())
