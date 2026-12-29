import json
import subprocess
from types import SimpleNamespace

import pytest

from parslbox.utils import local_hardware as hw


@pytest.mark.parametrize("system,release,expected", [
    ("Linux", "6.14-generic", "linux"),
    ("Linux", "6.6.87.2-microsoft-standard-WSL2", "wsl"),
    ("Darwin", "25.2.0", "macos"),
])
def test_uses_process_capacity_and_platform_backends(monkeypatch, system, release, expected):
    monkeypatch.setattr(hw.platform, "system", lambda: system)
    monkeypatch.setattr(hw.platform, "release", lambda: release)
    monkeypatch.setattr(hw.os, "sched_getaffinity", lambda pid: {1, 4, 7}, raising=False)
    monkeypatch.setattr(hw.os, "cpu_count", lambda: 12)
    monkeypatch.setattr(hw, "_probe_gpu", lambda backend: hw.GPUProbe(backend, "unavailable"))
    inventory = hw.detect_local_hardware()
    assert inventory.platform == expected
    assert inventory.logical_cpus == (12 if expected == "macos" else 3)
    assert tuple(p.backend for p in inventory.gpu_probes) == (
        ("metal",) if expected == "macos" else ("cuda", "level-zero", "rocm"))
    assert inventory.gpu_backends == ()


def test_rejects_an_unknown_platform(monkeypatch):
    monkeypatch.setattr(hw.platform, "system", lambda: "Windows")
    with pytest.raises(ValueError, match="Linux, WSL and macOS"):
        hw.detect_local_hardware()


@pytest.mark.parametrize("backend", ["cuda", "level-zero", "rocm", "metal"])
def test_probe_preserves_device_ids_and_masks(monkeypatch, backend):
    mask_name = {"cuda": "CUDA_VISIBLE_DEVICES", "level-zero": "ZE_AFFINITY_MASK",
                 "rocm": "ROCR_VISIBLE_DEVICES", "metal": None}[backend]
    if mask_name:
        monkeypatch.setenv(mask_name, "2,0")

    def probe(argv, **kwargs):
        assert argv[-1] == backend
        assert "env" not in kwargs
        assert kwargs["timeout"] > 0
        return SimpleNamespace(stdout=json.dumps({
            "status": "available",
            "devices": [{"identity": "device-id-2", "name": "Second"},
                        {"identity": "device-id-0", "name": "First"}],
        }))

    monkeypatch.setattr(hw.subprocess, "run", probe)
    result = hw._probe_gpu(backend)
    assert [d.identity for d in result.devices] == ["device-id-2", "device-id-0"]
    assert result.binding_supported == (backend != "metal")


@pytest.mark.parametrize("error", [
    subprocess.TimeoutExpired(["probe"], 10),
    subprocess.CalledProcessError(-11, ["probe"]),
    OSError("cannot spawn"),
])
def test_child_errors_do_not_escape(monkeypatch, error):
    def probe(*args, **kwargs):
        raise error

    monkeypatch.setattr(hw.subprocess, "run", probe)
    assert hw._probe_gpu("cuda").status == "failed"


@pytest.mark.parametrize("backend,attribute", [
    ("cuda", "_cuda"), ("level-zero", "_level_zero"), ("rocm", "_rocm"), ("metal", "_metal"),
])
def test_no_device_and_unavailable_are_distinct(monkeypatch, backend, attribute):
    monkeypatch.setattr(hw, attribute, lambda: [])
    assert hw._probe_in_child(backend).status == "no-device"

    def unavailable():
        raise hw._RuntimeUnavailable("driver missing")

    monkeypatch.setattr(hw, attribute, unavailable)
    result = hw._probe_in_child(backend)
    assert result.status == "unavailable"
    assert result.detail == "driver missing"


def test_rocm_queries_runtime_devices_not_raw_pci_ordinals(monkeypatch):
    import ctypes as ct

    def get_count(out):
        ct.cast(out, ct.POINTER(ct.c_int))[0] = 2
        return 0

    def get_name(out, length, ordinal):
        out.value = f"AMD {ordinal}".encode()
        return 0

    def get_uuid(out, ordinal):
        uuid = ct.cast(out, ct.POINTER(hw._UUID)).contents
        uuid.data[0] = (91, 42)[ordinal]
        return 0

    lib = SimpleNamespace(hipGetDeviceCount=get_count, hipDeviceGetName=get_name,
                          hipDeviceGetUuid=get_uuid)
    monkeypatch.setattr(hw, "_library", lambda name, *fallbacks: lib)
    devices = hw._rocm()
    assert [d.name for d in devices] == ["AMD 0", "AMD 1"]
    assert [d.identity[:2] for d in devices] == ["5b", "2a"]


def test_level_zero_keeps_visible_gpu_identity_and_ignores_other_devices(monkeypatch):
    import ctypes as ct

    def fill(out, handles, values):
        ct.cast(out, ct.POINTER(ct.c_uint32))[0] = len(values)
        if handles is not None:
            for i, value in enumerate(values):
                handles[i] = value
        return 0

    def get_drivers(out, handles):
        return fill(out, handles, (11, 12))

    def get_devices(driver, out, handles):
        return fill(out, handles, {11: (21, 22), 12: ()}[driver])

    def get_properties(handle, out):
        properties = ct.cast(out, ct.POINTER(hw._ZEDeviceProperties)).contents
        assert properties.stype == 3
        properties.type = 1 if handle == 22 else 5
        properties.uuid.data[0] = handle
        properties.name = b"Intel GPU" if handle == 22 else b"Not a GPU"
        return 0

    lib = SimpleNamespace(zeInit=lambda flags: 0, zeDriverGet=get_drivers,
                          zeDeviceGet=get_devices, zeDeviceGetProperties=get_properties)
    monkeypatch.setattr(hw, "_library", lambda name, *fallbacks: lib)
    device, = hw._level_zero()
    assert device.name == "Intel GPU" and device.identity.startswith("16")


def test_metal_enumerates_device_registry_ids_and_releases_objects(monkeypatch):
    calls = []
    libraries = {
        "Metal": SimpleNamespace(MTLCopyAllDevices=lambda: 10),
        "Foundation": SimpleNamespace(),
        "objc": SimpleNamespace(objc_getClass=lambda name: 30, sel_registerName=lambda name: name),
    }
    replies = {(30, b"new", ()): 31, (10, b"count", ()): 2,
               (10, b"objectAtIndex:", (0,)): 11, (10, b"objectAtIndex:", (1,)): 12,
               (11, b"registryID", ()): 0x101, (12, b"registryID", ()): 0x202,
               (11, b"name", ()): 21, (12, b"name", ()): 22,
               (21, b"UTF8String", ()): b"GPU A", (22, b"UTF8String", ()): b"GPU B",
               (10, b"release", ()): None, (31, b"drain", ()): None}

    def method(receiver, selector, *args):
        calls.append((receiver, selector, args))
        return replies[calls[-1]]

    monkeypatch.setattr(hw, "_library", lambda name, *fallbacks: libraries[name])
    monkeypatch.setattr(hw.ct, "CFUNCTYPE", lambda *types: lambda symbol: method)
    assert hw._metal() == [hw.GPUDevice("101", "GPU A"), hw.GPUDevice("202", "GPU B")]
    assert calls[-2:] == [(10, b"release", ()), (31, b"drain", ())]
