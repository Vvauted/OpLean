"""Minimal HIP module loader/launcher shared by the re-validation scripts.

Runs under the Windows PyTorch-ROCm environment on the GPU host. Kernels are
emitted ELF code objects (.co); arguments are packed by the caller.
"""
import ctypes
import torch

_HIP_DLLS = [
    r"D:\Doc\ComfyUI\.venv\Lib\site-packages\_rocm_sdk_core\bin\amdhip64_7.dll",
    "amdhip64_7.dll",
    "amdhip64_6.dll",
    "amdhip64.dll",
]


class Hip:
    def __init__(self):
        # Let torch create the HIP context on device 0 first.
        _ = torch.zeros(1, device="cuda")
        torch.cuda.synchronize()
        self.hip = None
        for c in _HIP_DLLS:
            try:
                self.hip = ctypes.WinDLL(c)
                break
            except OSError:
                pass
        if self.hip is None:
            raise RuntimeError("failed to load amdhip64 DLL")
        h = self.hip
        h.hipModuleLoad.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_char_p]
        h.hipModuleLoad.restype = ctypes.c_int
        h.hipModuleGetFunction.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_void_p, ctypes.c_char_p]
        h.hipModuleGetFunction.restype = ctypes.c_int
        h.hipModuleLaunchKernel.argtypes = [
            ctypes.c_void_p,
            ctypes.c_uint, ctypes.c_uint, ctypes.c_uint,
            ctypes.c_uint, ctypes.c_uint, ctypes.c_uint,
            ctypes.c_uint, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_void_p),
        ]
        h.hipModuleLaunchKernel.restype = ctypes.c_int
        h.hipDeviceSynchronize.argtypes = []
        h.hipDeviceSynchronize.restype = ctypes.c_int
        self._mods = []

    def load(self, co_path, symbol):
        mod = ctypes.c_void_p()
        rc = self.hip.hipModuleLoad(ctypes.byref(mod), co_path.encode("utf-8"))
        if rc != 0:
            raise RuntimeError(f"hipModuleLoad failed for {co_path}: rc={rc}")
        fn = ctypes.c_void_p()
        rc = self.hip.hipModuleGetFunction(ctypes.byref(fn), mod, symbol.encode("utf-8"))
        if rc != 0:
            raise RuntimeError(f"hipModuleGetFunction failed for {symbol}: rc={rc}")
        self._mods.append(mod)
        return fn

    def launch(self, fn, grid, block, arg_bytes):
        n = len(arg_bytes)
        buf = (ctypes.c_ubyte * n).from_buffer_copy(arg_bytes)
        sz = ctypes.c_size_t(n)
        cfg = (ctypes.c_void_p * 5)(
            ctypes.c_void_p(1),
            ctypes.c_void_p(ctypes.addressof(buf)),
            ctypes.c_void_p(2),
            ctypes.c_void_p(ctypes.addressof(sz)),
            ctypes.c_void_p(3),
        )
        rc = self.hip.hipModuleLaunchKernel(
            fn, grid[0], grid[1], grid[2], block[0], block[1], block[2],
            0, None, None, cfg,
        )
        if rc != 0:
            raise RuntimeError(f"hipModuleLaunchKernel failed: rc={rc}")

    def sync(self):
        rc = self.hip.hipDeviceSynchronize()
        if rc != 0:
            raise RuntimeError(f"hipDeviceSynchronize failed: rc={rc}")
