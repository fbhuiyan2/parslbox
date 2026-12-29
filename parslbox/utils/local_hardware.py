"""Hardware visible to a workstation process, independent of Parsl or job launch."""

import ctypes as ct
from ctypes.util import find_library
from dataclasses import asdict, dataclass
import json
import os
from pathlib import Path
import platform
import subprocess
import sys


@dataclass(frozen=True)
class GPUDevice:
    # Stable within the runtime, not necessarily a ready-to-use visibility selector.
    identity: str
    name: str


@dataclass(frozen=True)
class GPUProbe:
    backend: str
    status: str
    devices: tuple[GPUDevice, ...] = ()
    detail: str | None = None

    @property
    def binding_supported(self) -> bool:
        return bool(self.devices) and self.backend in {"cuda", "level-zero", "rocm"}


@dataclass(frozen=True)
class LocalHardware:
    platform: str
    logical_cpus: int
    gpu_probes: tuple[GPUProbe, ...]

    @property
    def gpu_backends(self) -> tuple[GPUProbe, ...]:
        return tuple(probe for probe in self.gpu_probes if probe.devices)

    def to_dict(self) -> dict:
        return {
            "platform": self.platform,
            "logical_cpus": self.logical_cpus,
            "gpu_probes": [dict(asdict(probe), binding_supported=probe.binding_supported)
                           for probe in self.gpu_probes],
        }


def local_platform() -> str:
    system = platform.system()
    if system == "Darwin":
        return "macos"
    if system == "Linux":
        release = platform.release().lower()
        return "wsl" if "microsoft" in release or "wsl" in release else "linux"
    raise ValueError(f"The local profile supports Linux, WSL and macOS, not {system or 'this OS'}.")


def detect_local_hardware() -> LocalHardware:
    system = local_platform()
    if system in {"linux", "wsl"}:
        cpus = len(os.sched_getaffinity(0))
        backends = ("cuda", "level-zero", "rocm")
    else:
        cpus = os.cpu_count()
        backends = ("metal",)
    if not cpus:
        raise ValueError("Could not determine the local logical CPU count.")
    return LocalHardware(system, cpus, tuple(_probe_gpu(backend) for backend in backends))


def _probe_gpu(backend: str, env: dict[str, str] | None = None) -> GPUProbe:
    # Runtime initialization can hang, crash or cache masks for the lifetime of a process.
    options = {} if env is None else {"env": env}
    try:
        result = subprocess.run(
            [sys.executable, "-B", str(Path(__file__).resolve()), backend],
            capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=10, check=True, **options,
        )
        reply = json.loads(result.stdout.splitlines()[-1])
        devices = tuple(GPUDevice(**device) for device in reply["devices"])
        return GPUProbe(backend, reply["status"], devices, reply.get("detail"))
    except subprocess.TimeoutExpired:
        return GPUProbe(backend, "failed", detail="probe timed out")
    except subprocess.CalledProcessError as exc:
        return GPUProbe(backend, "failed", detail=f"probe exited with status {exc.returncode}")
    except (OSError, IndexError, TypeError, ValueError, KeyError):
        return GPUProbe(backend, "failed", detail="could not read the probe result")


class _RuntimeUnavailable(Exception):
    pass


def _library(name: str, *fallbacks: str) -> ct.CDLL:
    for path in filter(None, (find_library(name), *fallbacks)):
        try:
            return ct.CDLL(path)
        except OSError:
            continue
    raise _RuntimeUnavailable(f"{name} library unavailable")


def _function(lib, name, restype, *argtypes):
    function = getattr(lib, name)
    function.restype = restype
    function.argtypes = argtypes
    return function


def _checked(function, *args):
    result = function(*args)
    if result != 0:
        raise ValueError(f"{function.__name__} returned {result:#x}")


class _UUID(ct.Structure):
    _fields_ = [("data", ct.c_ubyte * 16)]

    def hex(self) -> str:
        return bytes(self.data).hex()


def _cuda() -> list[GPUDevice]:
    lib = _library("cuda", "libcuda.so.1")
    init = _function(lib, "cuInit", ct.c_int, ct.c_uint)
    count = _function(lib, "cuDeviceGetCount", ct.c_int, ct.POINTER(ct.c_int))
    status = init(0)
    if status == 100:  # CUDA_ERROR_NO_DEVICE
        return []
    if status:
        raise ValueError(f"cuInit returned {status}")
    n = ct.c_int()
    _checked(count, ct.byref(n))
    if not n.value:
        return []
    get_device = _function(lib, "cuDeviceGet", ct.c_int, ct.POINTER(ct.c_int), ct.c_int)
    get_name = _function(lib, "cuDeviceGetName", ct.c_int, ct.c_char_p, ct.c_int, ct.c_int)
    uuid_symbol = "cuDeviceGetUuid_v2" if hasattr(lib, "cuDeviceGetUuid_v2") else "cuDeviceGetUuid"
    get_uuid = _function(lib, uuid_symbol, ct.c_int, ct.POINTER(_UUID), ct.c_int)
    retain = _function(lib, "cuDevicePrimaryCtxRetain", ct.c_int, ct.POINTER(ct.c_void_p), ct.c_int)
    release_symbol = "cuDevicePrimaryCtxRelease_v2" if hasattr(lib, "cuDevicePrimaryCtxRelease_v2") else "cuDevicePrimaryCtxRelease"
    release = _function(lib, release_symbol, ct.c_int, ct.c_int)
    devices = []
    for index in range(n.value):
        device, uuid, context = ct.c_int(), _UUID(), ct.c_void_p()
        name = ct.create_string_buffer(256)
        _checked(get_device, ct.byref(device), index)
        _checked(get_uuid, ct.byref(uuid), device)
        _checked(get_name, name, len(name), device)
        _checked(retain, ct.byref(context), device)
        _checked(release, device)
        devices.append(GPUDevice(uuid.hex(), name.value.decode(errors="replace")))
    return devices


def _rocm() -> list[GPUDevice]:
    lib = _library("amdhip64", "libamdhip64.so", "libamdhip64.so.7", "libamdhip64.so.6")
    count = _function(lib, "hipGetDeviceCount", ct.c_int, ct.POINTER(ct.c_int))
    n = ct.c_int()
    status = count(ct.byref(n))
    if status == 100:  # hipErrorNoDevice
        return []
    if status:
        raise ValueError(f"hipGetDeviceCount returned {status}")
    if not n.value:
        return []
    get_name = _function(lib, "hipDeviceGetName", ct.c_int, ct.c_char_p, ct.c_int, ct.c_int)
    get_uuid = _function(lib, "hipDeviceGetUuid", ct.c_int, ct.POINTER(_UUID), ct.c_int)
    devices = []
    for device in range(n.value):
        name, uuid = ct.create_string_buffer(256), _UUID()
        _checked(get_uuid, ct.byref(uuid), device)
        _checked(get_name, name, len(name), device)
        devices.append(GPUDevice(uuid.hex(), name.value.decode(errors="replace")))
    return devices


class _ZEDeviceProperties(ct.Structure):
    # ze_device_properties_t (Level Zero Core API).
    _fields_ = [
        ("stype", ct.c_uint32), ("pNext", ct.c_void_p), ("type", ct.c_uint32),
        ("vendorId", ct.c_uint32), ("deviceId", ct.c_uint32), ("flags", ct.c_uint32),
        ("subdeviceId", ct.c_uint32), ("coreClockRate", ct.c_uint32),
        ("maxMemAllocSize", ct.c_uint64), ("maxHardwareContexts", ct.c_uint32),
        ("maxCommandQueuePriority", ct.c_uint32), ("numThreadsPerEU", ct.c_uint32),
        ("physicalEUSimdWidth", ct.c_uint32), ("numEUsPerSubslice", ct.c_uint32),
        ("numSubslicesPerSlice", ct.c_uint32), ("numSlices", ct.c_uint32),
        ("timerResolution", ct.c_uint64), ("timestampValidBits", ct.c_uint32),
        ("kernelTimestampValidBits", ct.c_uint32), ("uuid", _UUID), ("name", ct.c_char * 256),
    ]


def _ze_handles(function, *prefix):
    count = ct.c_uint32()
    _checked(function, *prefix, ct.byref(count), None)
    if not count.value:
        return ()
    handles = (ct.c_void_p * count.value)()
    _checked(function, *prefix, ct.byref(count), handles)
    return handles[:count.value]


def _level_zero() -> list[GPUDevice]:
    lib = _library("ze_loader", "libze_loader.so.1")
    init = _function(lib, "zeInit", ct.c_uint32, ct.c_uint32)
    status = init(1)  # ZE_INIT_FLAG_GPU_ONLY; use the API available on older loaders too.
    if status == 0x78000001:  # ZE_RESULT_ERROR_UNINITIALIZED: the loader found no driver.
        raise _RuntimeUnavailable("Level Zero GPU driver unavailable")
    if status:
        raise ValueError(f"zeInit returned {status:#x}")
    handles = (ct.POINTER(ct.c_uint32), ct.POINTER(ct.c_void_p))
    drivers = _function(lib, "zeDriverGet", ct.c_uint32, *handles)
    get_devices = _function(lib, "zeDeviceGet", ct.c_uint32, ct.c_void_p, *handles)
    get_properties = _function(lib, "zeDeviceGetProperties", ct.c_uint32, ct.c_void_p,
                               ct.POINTER(_ZEDeviceProperties))
    devices = []
    for driver in _ze_handles(drivers):
        for device in _ze_handles(get_devices, driver):
            properties = _ZEDeviceProperties(stype=3)  # ZE_STRUCTURE_TYPE_DEVICE_PROPERTIES
            _checked(get_properties, device, ct.byref(properties))
            if properties.type == 1:  # ZE_DEVICE_TYPE_GPU
                devices.append(GPUDevice(properties.uuid.hex(), properties.name.decode(errors="replace")))
    return devices


def _metal() -> list[GPUDevice]:
    metal = _library("Metal", "/System/Library/Frameworks/Metal.framework/Metal")
    _library("Foundation", "/System/Library/Frameworks/Foundation.framework/Foundation")
    objc = _library("objc", "/usr/lib/libobjc.A.dylib")
    copy_devices = _function(metal, "MTLCopyAllDevices", ct.c_void_p)
    get_class = _function(objc, "objc_getClass", ct.c_void_p, ct.c_char_p)
    selector = _function(objc, "sel_registerName", ct.c_void_p, ct.c_char_p)

    def send(receiver, name, result, argtypes=(), args=()):
        method = ct.CFUNCTYPE(result, ct.c_void_p, ct.c_void_p, *argtypes)(("objc_msgSend", objc))
        return method(receiver, selector(name), *args)

    pool = send(get_class(b"NSAutoreleasePool"), b"new", ct.c_void_p)
    array = None
    try:
        array = copy_devices()
        devices = []
        for index in range(send(array, b"count", ct.c_size_t) if array else 0):
            device = send(array, b"objectAtIndex:", ct.c_void_p, (ct.c_size_t,), (index,))
            registry_id = send(device, b"registryID", ct.c_uint64)
            name = send(device, b"name", ct.c_void_p)
            label = send(name, b"UTF8String", ct.c_char_p) or b"Metal GPU"
            devices.append(GPUDevice(f"{registry_id:x}", label.decode(errors="replace")))
        return devices
    finally:
        if array:
            send(array, b"release", None)
        if pool:
            send(pool, b"drain", None)


def _probe_in_child(backend: str) -> GPUProbe:
    detect = {"cuda": _cuda, "rocm": _rocm, "level-zero": _level_zero, "metal": _metal}[backend]
    try:
        devices = tuple(detect())
        return GPUProbe(backend, "available" if devices else "no-device", devices)
    except _RuntimeUnavailable as exc:
        return GPUProbe(backend, "unavailable", detail=str(exc))
    except (OSError, AttributeError, ValueError) as exc:
        return GPUProbe(backend, "failed", detail=str(exc))


if __name__ == "__main__":
    print(json.dumps(asdict(_probe_in_child(sys.argv[1]))))
