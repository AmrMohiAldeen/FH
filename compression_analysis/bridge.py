"""Build and call the unmodified C BDI/FPC estimators."""

from __future__ import annotations

import ctypes
import os
import platform
import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path

import numpy as np


PACKAGE_DIR = Path(__file__).resolve().parent
WORKSPACE_ROOT = PACKAGE_DIR.parent
SOURCE_C = WORKSPACE_ROOT / "BDICompression" / "compression.c"
BRIDGE_C = PACKAGE_DIR / "c_bridge" / "compression_bridge.c"
COMPAT_H = PACKAGE_DIR / "c_bridge" / "vg_compat.h"
BUILD_DIR = PACKAGE_DIR / "build"

BDI_MODE_NAMES = (
    "raw",
    "zero",
    "repeat_8byte",
    "base8_delta1",
    "base8_delta2",
    "base8_delta4",
    "repeat_4byte",
    "base4_delta1",
    "base4_delta2",
    "base2_delta1",
)
FPC_PATTERN_NAMES = ("000", "001", "010", "011", "100", "101", "110", "111")


@dataclass(frozen=True)
class BlockResults:
    block_size: int
    valid_bytes: int
    padded_bytes: int
    padding_bytes: int
    bdi_sizes: np.ndarray
    fpc_sizes: np.ndarray
    best_sizes: np.ndarray
    bdi_modes: np.ndarray
    fpc_pattern_counts: np.ndarray


def _library_path() -> Path:
    if os.name == "nt":
        return BUILD_DIR / "compression_bridge.dll"
    if platform.system() == "Darwin":
        return BUILD_DIR / "libcompression_bridge.dylib"
    return BUILD_DIR / "libcompression_bridge.so"


def build_library(force: bool = False, compiler: str | None = None) -> Path:
    """Compile compression.c and the bridge, rebuilding only when inputs changed."""
    library = _library_path()
    sources = (SOURCE_C, BRIDGE_C, COMPAT_H)
    if not SOURCE_C.exists():
        raise FileNotFoundError(f"Missing original compression source: {SOURCE_C}")
    if library.exists() and not force:
        newest_source = max(path.stat().st_mtime_ns for path in sources)
        if library.stat().st_mtime_ns >= newest_source:
            return library

    compiler_path = compiler or shutil.which("gcc") or shutil.which("clang")
    if not compiler_path:
        raise RuntimeError("A C compiler (gcc or clang) is required to build the compression bridge")
    BUILD_DIR.mkdir(parents=True, exist_ok=True)

    command = [compiler_path, "-O3", "-std=c11", "-shared"]
    if os.name != "nt":
        command.append("-fPIC")
    command.extend([
        "-include", str(COMPAT_H),
        str(SOURCE_C),
        str(BRIDGE_C),
        "-o", str(library),
    ])
    completed = subprocess.run(command, capture_output=True, text=True, check=False)
    if completed.returncode:
        raise RuntimeError(
            "Failed to build compression bridge:\n"
            + " ".join(command)
            + "\n"
            + completed.stdout
            + completed.stderr
        )
    return library


class CompressionBridge:
    def __init__(self, library_path: Path | None = None) -> None:
        path = library_path or build_library()
        self.library_path = Path(path)
        self.lib = ctypes.CDLL(str(path))
        u8p = ctypes.POINTER(ctypes.c_uint8)
        u16p = ctypes.POINTER(ctypes.c_uint16)
        self.lib.ca_compress_blocks.argtypes = [
            u8p, ctypes.c_size_t, ctypes.c_uint,
            u8p, u8p, u8p, u8p, u16p,
        ]
        self.lib.ca_compress_blocks.restype = ctypes.c_int
        self.lib.ca_direct_one.argtypes = [u8p, ctypes.c_uint, ctypes.c_uint]
        self.lib.ca_direct_one.restype = ctypes.c_int

    def compress(self, data: bytes | bytearray | memoryview | np.ndarray, block_size: int) -> BlockResults:
        if block_size not in (32, 64, 128):
            raise ValueError("block_size must be one of 32, 64, or 128 bytes")
        array = np.frombuffer(data, dtype=np.uint8).copy() if not isinstance(data, np.ndarray) else np.asarray(data, dtype=np.uint8).reshape(-1)
        valid = int(array.size)
        padding = (-valid) % block_size
        if padding:
            array = np.pad(array, (0, padding), constant_values=0)
        if array.size == 0:
            empty = np.empty(0, dtype=np.uint8)
            return BlockResults(block_size, 0, 0, 0, empty, empty.copy(), empty.copy(), empty.copy(), np.empty((0, 8), dtype=np.uint16))

        blocks = array.size // block_size
        bdi = np.empty(blocks, dtype=np.uint8)
        fpc = np.empty(blocks, dtype=np.uint8)
        best = np.empty(blocks, dtype=np.uint8)
        modes = np.empty(blocks, dtype=np.uint8)
        patterns = np.empty((blocks, 8), dtype=np.uint16)
        result = self.lib.ca_compress_blocks(
            array.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            blocks,
            block_size,
            bdi.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            fpc.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            best.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            modes.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            patterns.ctypes.data_as(ctypes.POINTER(ctypes.c_uint16)),
        )
        if result == -2:
            raise RuntimeError("BDI instrumentation disagreed with the original BDICompress result")
        if result:
            raise RuntimeError(f"C bridge failed with status {result}")
        return BlockResults(block_size, valid, int(array.size), padding, bdi, fpc, best, modes, patterns)

    def direct_one(self, block: bytes | np.ndarray, block_size: int, codec: int) -> int:
        array = np.frombuffer(block, dtype=np.uint8).copy() if not isinstance(block, np.ndarray) else np.asarray(block, dtype=np.uint8).reshape(-1)
        if array.size != block_size:
            raise ValueError(f"Expected exactly {block_size} bytes")
        return int(self.lib.ca_direct_one(
            array.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)), block_size, codec
        ))
