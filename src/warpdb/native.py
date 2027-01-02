"""Thin ctypes + Arrow C Data Interface bridge to native C++23 `libwarpdb`."""

from __future__ import annotations

import ctypes
import json
import os
import platform
import subprocess
import threading
from pathlib import Path
from typing import Any, List, Optional, Tuple

import numpy as np
import pyarrow as pa


class _ArrowSchema(ctypes.Structure):
    _fields_ = [
        ("format", ctypes.c_char_p),
        ("name", ctypes.c_char_p),
        ("metadata", ctypes.c_char_p),
        ("flags", ctypes.c_int64),
        ("n_children", ctypes.c_int64),
        ("children", ctypes.c_void_p),
        ("dictionary", ctypes.c_void_p),
        ("release", ctypes.c_void_p),
        ("private_data", ctypes.c_void_p),
    ]


class _ArrowArray(ctypes.Structure):
    _fields_ = [
        ("length", ctypes.c_int64),
        ("null_count", ctypes.c_int64),
        ("offset", ctypes.c_int64),
        ("n_buffers", ctypes.c_int64),
        ("n_children", ctypes.c_int64),
        ("buffers", ctypes.c_void_p),
        ("children", ctypes.c_void_p),
        ("dictionary", ctypes.c_void_p),
        ("release", ctypes.c_void_p),
        ("private_data", ctypes.c_void_p),
    ]


_LIB: Optional[ctypes.CDLL] = None
_LIB_LOCK = threading.Lock()
_RELEASE_SCHEMA_FN = ctypes.CFUNCTYPE(None, ctypes.POINTER(_ArrowSchema))
_RELEASE_ARRAY_FN = ctypes.CFUNCTYPE(None, ctypes.POINTER(_ArrowArray))


def _release_arrow_pair(schema: _ArrowSchema, array: _ArrowArray) -> None:
    if array.release:
        _RELEASE_ARRAY_FN(array.release)(ctypes.byref(array))
    if schema.release:
        _RELEASE_SCHEMA_FN(schema.release)(ctypes.byref(schema))


def repo_root() -> Path:
    return Path(__file__).resolve().parent.parent.parent


def _bundled_bin_dir() -> Path:
    return Path(__file__).resolve().parent / "_bin"


def native_lib_path() -> Path:
    env_p = os.environ.get("WARPDB_LIB_PATH")
    if env_p:
        p = Path(env_p)
        if p.is_file():
            return p
    ext = "dylib" if platform.system() == "Darwin" else "so"
    bundled = _bundled_bin_dir() / f"libwarpdb.{ext}"
    if bundled.is_file():
        return bundled
    return repo_root() / "build" / f"libwarpdb.{ext}"


def native_adbc_lib_path() -> Path:
    env_p = os.environ.get("WARPDB_ADBC_LIB_PATH")
    if env_p:
        p = Path(env_p)
        if p.is_file():
            return p
    ext = "dylib" if platform.system() == "Darwin" else "so"
    bundled = _bundled_bin_dir() / f"libwarpdb_adbc.{ext}"
    if bundled.is_file():
        return bundled
    return repo_root() / "build" / f"libwarpdb_adbc.{ext}"


def native_cli_path() -> Path:
    env_p = os.environ.get("WARPDB_CLI_PATH")
    if env_p:
        p = Path(env_p)
        if p.is_file():
            return p
    bundled = _bundled_bin_dir() / "warpdb"
    if bundled.is_file():
        return bundled
    return repo_root() / "build" / "warpdb"


def get_lib() -> ctypes.CDLL:
    global _LIB
    if _LIB is not None:
        return _LIB

    with _LIB_LOCK:
        if _LIB is not None:
            return _LIB
        lib_p = native_lib_path()
        if not lib_p.is_file() and (repo_root() / "Makefile").is_file():
            subprocess.run(["make", "lib"], cwd=str(repo_root()), check=True)
        if not lib_p.is_file():
            raise FileNotFoundError(f"Native libwarpdb not found at {lib_p}")

        lib = ctypes.CDLL(str(lib_p))
        _bind_lib_signatures(lib)
        _LIB = lib
        return lib


def _bind_lib_signatures(lib: ctypes.CDLL) -> None:

    if hasattr(lib, "warpdb_abi_version"):
        lib.warpdb_abi_version.argtypes = []
        lib.warpdb_abi_version.restype = ctypes.c_uint32
    if hasattr(lib, "warpdb_capabilities"):
        lib.warpdb_capabilities.argtypes = []
        lib.warpdb_capabilities.restype = ctypes.c_uint64
    if hasattr(lib, "warpdb_set_warpcc_paths"):
        lib.warpdb_set_warpcc_paths.argtypes = [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_char_p]
        lib.warpdb_set_warpcc_paths.restype = ctypes.c_int32
    if hasattr(lib, "warpdb_set_gpu_mode"):
        lib.warpdb_set_gpu_mode.argtypes = [ctypes.c_void_p, ctypes.c_char_p]
        lib.warpdb_set_gpu_mode.restype = ctypes.c_int32
    if hasattr(lib, "warpdb_set_gpu_memory_limit"):
        lib.warpdb_set_gpu_memory_limit.argtypes = [ctypes.c_void_p, ctypes.c_uint64]
        lib.warpdb_set_gpu_memory_limit.restype = ctypes.c_int32
    if hasattr(lib, "warpdb_set_warpcc_cuda_paths"):
        lib.warpdb_set_warpcc_cuda_paths.argtypes = [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_char_p]
        lib.warpdb_set_warpcc_cuda_paths.restype = ctypes.c_int32
    if hasattr(lib, "warpdb_set_warpcc_ptx_socket"):
        lib.warpdb_set_warpcc_ptx_socket.argtypes = [ctypes.c_void_p, ctypes.c_char_p]
        lib.warpdb_set_warpcc_ptx_socket.restype = ctypes.c_int32
    if hasattr(lib, "warpdb_set_ann_nprobe"):
        lib.warpdb_set_ann_nprobe.argtypes = [ctypes.c_void_p, ctypes.c_int32]
        lib.warpdb_set_ann_nprobe.restype = ctypes.c_int32
    if hasattr(lib, "warpdb_set_ann_rerank_k"):
        lib.warpdb_set_ann_rerank_k.argtypes = [ctypes.c_void_p, ctypes.c_int32]
        lib.warpdb_set_ann_rerank_k.restype = ctypes.c_int32
    if hasattr(lib, "warpdb_get_ann_rerank_k"):
        lib.warpdb_get_ann_rerank_k.argtypes = [ctypes.c_void_p]
        lib.warpdb_get_ann_rerank_k.restype = ctypes.c_int32

    lib.warpdb_open.argtypes = [ctypes.c_char_p, ctypes.c_char_p, ctypes.c_char_p, ctypes.c_int32, ctypes.c_int32]
    lib.warpdb_open.restype = ctypes.c_void_p

    lib.warpdb_close.argtypes = [ctypes.c_void_p]
    lib.warpdb_close.restype = None

    lib.warpdb_cancel.argtypes = [ctypes.c_void_p]
    lib.warpdb_cancel.restype = ctypes.c_int32

    lib.warpdb_set_udf_policy.argtypes = [ctypes.c_void_p, ctypes.c_char_p]
    lib.warpdb_set_udf_policy.restype = ctypes.c_int32

    lib.warpdb_set_allow_local_io.argtypes = [ctypes.c_void_p, ctypes.c_int32]
    lib.warpdb_set_allow_local_io.restype = ctypes.c_int32

    lib.warpdb_get_allow_local_io.argtypes = [ctypes.c_void_p]
    lib.warpdb_get_allow_local_io.restype = ctypes.c_int32

    if hasattr(lib, "warpdb_set_memory_limit"):
        lib.warpdb_set_memory_limit.argtypes = [ctypes.c_void_p, ctypes.c_uint64]
        lib.warpdb_set_memory_limit.restype = ctypes.c_int32

    if hasattr(lib, "warpdb_set_temp_dir"):
        lib.warpdb_set_temp_dir.argtypes = [ctypes.c_void_p, ctypes.c_char_p]
        lib.warpdb_set_temp_dir.restype = ctypes.c_int32

    lib.warpdb_default_backend.argtypes = [ctypes.c_void_p]
    lib.warpdb_default_backend.restype = ctypes.c_char_p

    lib.warpdb_register_table.argtypes = [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_char_p]
    lib.warpdb_register_table.restype = ctypes.c_int32

    lib.warpdb_register_arrow.argtypes = [
        ctypes.c_void_p,
        ctypes.c_char_p,
        ctypes.POINTER(_ArrowSchema),
        ctypes.POINTER(_ArrowArray),
    ]
    lib.warpdb_register_arrow.restype = ctypes.c_int32

    if hasattr(lib, "warpdb_unregister_table"):
        lib.warpdb_unregister_table.argtypes = [ctypes.c_void_p, ctypes.c_char_p]
        lib.warpdb_unregister_table.restype = ctypes.c_int32

    if hasattr(lib, "warpdb_export_parquet"):
        lib.warpdb_export_parquet.argtypes = [
            ctypes.c_void_p,
            ctypes.c_char_p,
            ctypes.c_char_p,
            ctypes.POINTER(ctypes.c_int64),
        ]
        lib.warpdb_export_parquet.restype = ctypes.c_int32

    if hasattr(lib, "warpdb_set_allow_remote_io"):
        lib.warpdb_set_allow_remote_io.argtypes = [ctypes.c_void_p, ctypes.c_int32]
        lib.warpdb_set_allow_remote_io.restype = ctypes.c_int32

    if hasattr(lib, "warpdb_get_allow_remote_io"):
        lib.warpdb_get_allow_remote_io.argtypes = [ctypes.c_void_p]
        lib.warpdb_get_allow_remote_io.restype = ctypes.c_int32

    if hasattr(lib, "warpdb_set_secret"):
        lib.warpdb_set_secret.argtypes = [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_char_p, ctypes.c_char_p]
        lib.warpdb_set_secret.restype = ctypes.c_int32

    if hasattr(lib, "warpdb_drop_secret"):
        lib.warpdb_drop_secret.argtypes = [ctypes.c_void_p, ctypes.c_char_p]
        lib.warpdb_drop_secret.restype = ctypes.c_int32

    if hasattr(lib, "warpdb_export_iceberg"):
        lib.warpdb_export_iceberg.argtypes = [
            ctypes.c_void_p,
            ctypes.c_char_p,
            ctypes.c_char_p,
            ctypes.POINTER(ctypes.c_int64),
        ]
        lib.warpdb_export_iceberg.restype = ctypes.c_int32

    lib.warpdb_register_udf.argtypes = [
        ctypes.c_void_p,
        ctypes.c_char_p,
        ctypes.c_char_p,
        ctypes.c_char_p,
        ctypes.c_char_p,
        ctypes.c_char_p,
    ]
    lib.warpdb_register_udf.restype = ctypes.c_int32

    lib.warpdb_register_udaf.argtypes = [
        ctypes.c_void_p,
        ctypes.c_char_p,
        ctypes.c_char_p,
        ctypes.c_char_p,
        ctypes.c_char_p,
        ctypes.c_char_p,
    ]
    lib.warpdb_register_udaf.restype = ctypes.c_int32

    lib.warpdb_execute.argtypes = [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_char_p]
    lib.warpdb_execute.restype = ctypes.c_void_p

    lib.warpdb_result_export_arrow.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(_ArrowSchema),
        ctypes.POINTER(_ArrowArray),
    ]
    lib.warpdb_result_export_arrow.restype = ctypes.c_int32

    lib.warpdb_result_stats_json.argtypes = [ctypes.c_void_p]
    lib.warpdb_result_stats_json.restype = ctypes.c_char_p

    lib.warpdb_result_num_rows.argtypes = [ctypes.c_void_p]
    lib.warpdb_result_num_rows.restype = ctypes.c_int64

    lib.warpdb_result_free.argtypes = [ctypes.c_void_p]
    lib.warpdb_result_free.restype = None

    lib.warpdb_compile_standalone.argtypes = [
        ctypes.c_void_p,
        ctypes.c_char_p,
        ctypes.c_char_p,
        ctypes.c_char_p,
        ctypes.c_int32,
    ]
    lib.warpdb_compile_standalone.restype = ctypes.c_int64

    lib.warpdb_generate_cpp.argtypes = [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_int32]
    lib.warpdb_generate_cpp.restype = ctypes.c_void_p

    lib.warpdb_diff_opt.argtypes = [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_char_p, ctypes.POINTER(ctypes.c_void_p)]
    lib.warpdb_diff_opt.restype = ctypes.c_int32

    lib.warpdb_write_german_col.argtypes = [
        ctypes.c_int64,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_char_p,
        ctypes.c_char_p,
        ctypes.c_int64,
        ctypes.POINTER(ctypes.c_void_p),
    ]
    lib.warpdb_write_german_col.restype = ctypes.c_int32

    lib.warpdb_write_german_col64.argtypes = [
        ctypes.c_int64,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_char_p,
        ctypes.c_char_p,
        ctypes.c_int64,
        ctypes.POINTER(ctypes.c_void_p),
    ]
    lib.warpdb_write_german_col64.restype = ctypes.c_int32

    lib.warpdb_write_str_lz4_col.argtypes = [
        ctypes.c_int64,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_char_p,
        ctypes.c_int64,
        ctypes.POINTER(ctypes.c_void_p),
    ]
    lib.warpdb_write_str_lz4_col.restype = ctypes.c_int32

    lib.warpdb_write_str_lz4_col64.argtypes = [
        ctypes.c_int64,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_char_p,
        ctypes.c_int64,
        ctypes.POINTER(ctypes.c_void_p),
    ]
    lib.warpdb_write_str_lz4_col64.restype = ctypes.c_int32

    lib.warpdb_read_str_lz4_col.argtypes = [
        ctypes.c_char_p,
        ctypes.c_int64,
        ctypes.c_int64,
        ctypes.POINTER(ctypes.c_void_p),
        ctypes.POINTER(ctypes.c_void_p),
        ctypes.POINTER(ctypes.c_int64),
    ]
    lib.warpdb_read_str_lz4_col.restype = ctypes.c_int32

    if hasattr(lib, "warpdb_write_str_fsst_col"):
        lib.warpdb_write_str_fsst_col.argtypes = [
            ctypes.c_int64,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_char_p,
            ctypes.c_int64,
            ctypes.c_uint64,
            ctypes.POINTER(ctypes.c_void_p),
        ]
        lib.warpdb_write_str_fsst_col.restype = ctypes.c_int32

        lib.warpdb_write_str_fsst_col64.argtypes = [
            ctypes.c_int64,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_char_p,
            ctypes.c_int64,
            ctypes.c_uint64,
            ctypes.POINTER(ctypes.c_void_p),
        ]
        lib.warpdb_write_str_fsst_col64.restype = ctypes.c_int32

        lib.warpdb_read_str_fsst_col.argtypes = [
            ctypes.c_char_p,
            ctypes.c_int64,
            ctypes.c_int64,
            ctypes.POINTER(ctypes.c_void_p),
            ctypes.POINTER(ctypes.c_void_p),
            ctypes.POINTER(ctypes.c_int64),
        ]
        lib.warpdb_read_str_fsst_col.restype = ctypes.c_int32

        lib.warpdb_write_alp_f64_col.argtypes = [
            ctypes.c_int64,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_char_p,
            ctypes.c_double,
            ctypes.c_uint64,
        ]
        lib.warpdb_write_alp_f64_col.restype = ctypes.c_int32

        lib.warpdb_write_alp_f32_col.argtypes = [
            ctypes.c_int64,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_char_p,
            ctypes.c_double,
            ctypes.c_uint64,
        ]
        lib.warpdb_write_alp_f32_col.restype = ctypes.c_int32

        lib.warpdb_read_alp_f64_col.argtypes = [
            ctypes.c_char_p,
            ctypes.c_int64,
            ctypes.POINTER(ctypes.c_void_p),
        ]
        lib.warpdb_read_alp_f64_col.restype = ctypes.c_int32

        lib.warpdb_read_alp_f32_col.argtypes = [
            ctypes.c_char_p,
            ctypes.c_int64,
            ctypes.POINTER(ctypes.c_void_p),
        ]
        lib.warpdb_read_alp_f32_col.restype = ctypes.c_int32

    lib.warpdb_free_buf.argtypes = [ctypes.c_void_p]
    lib.warpdb_free_buf.restype = None

    lib.warpdb_last_error.argtypes = []
    lib.warpdb_last_error.restype = ctypes.c_char_p

    lib.warpdb_last_diagnostics_json.argtypes = []
    lib.warpdb_last_diagnostics_json.restype = ctypes.c_char_p

    lib.warpdb_free_string.argtypes = [ctypes.c_void_p]
    lib.warpdb_free_string.restype = None


def last_error(lib: ctypes.CDLL) -> Tuple[str, List[Any]]:
    msg = (lib.warpdb_last_error() or b"Unknown native WarpDB error").decode("utf-8", errors="replace")
    diag_raw = (lib.warpdb_last_diagnostics_json() or b"[]").decode("utf-8", errors="replace")
    try:
        diags = json.loads(diag_raw)
    except Exception:
        diags = []
    return msg, diags if isinstance(diags, list) else []


def export_result_to_arrow(lib: ctypes.CDLL, res_ptr: int) -> pa.Table:
    schema = _ArrowSchema()
    array = _ArrowArray()
    rc = lib.warpdb_result_export_arrow(res_ptr, ctypes.byref(schema), ctypes.byref(array))
    if rc != 0:
        _release_arrow_pair(schema, array)
        msg, _ = last_error(lib)
        raise RuntimeError(f"Arrow C export failed: {msg}")
    try:
        batch = pa.RecordBatch._import_from_c(ctypes.addressof(array), ctypes.addressof(schema))
    except Exception:
        _release_arrow_pair(schema, array)
        raise
    return pa.Table.from_batches([batch])


def register_arrow_native(lib: ctypes.CDLL, sess_ptr: int, name: str, table: pa.Table) -> None:
    """Import a PyArrow Table into WarpDB zero-disk POSIX SHM via Arrow C Data Interface."""
    cols: List[pa.Array] = []
    fields: List[pa.Field] = []
    for idx, field in enumerate(table.schema):
        arr = table.column(idx).combine_chunks()
        if pa.types.is_string_view(arr.type) or pa.types.is_dictionary(arr.type):
            arr = arr.cast(pa.string())
        cols.append(arr)
        fields.append(pa.field(field.name, arr.type, nullable=field.nullable, metadata=field.metadata))
    batch = pa.RecordBatch.from_arrays(cols, schema=pa.schema(fields, metadata=table.schema.metadata))
    schema = _ArrowSchema()
    array = _ArrowArray()
    batch._export_to_c(ctypes.addressof(array), ctypes.addressof(schema))
    try:
        rc = lib.warpdb_register_arrow(sess_ptr, name.encode("utf-8"), ctypes.byref(schema), ctypes.byref(array))
    except Exception:
        _release_arrow_pair(schema, array)
        raise
    if rc != 0:
        _release_arrow_pair(schema, array)
        msg, _ = last_error(lib)
        raise RuntimeError(f"Native Arrow SHM registration failed for {name!r}: {msg}")


def write_german_col_native(
    arr: pa.Array,
    valid_np: Optional[np.ndarray],
    data_path: Path,
    blob_path: Path,
    row_group_size: int,
) -> List[List[Any]]:
    """Encode an Arrow string/large_string array into Umbra 16-byte German strings via native C++23."""
    lib = get_lib()
    if pa.types.is_string_view(arr.type) or pa.types.is_dictionary(arr.type):
        arr = arr.cast(pa.string())
    if arr.offset != 0:
        arr = pa.array(arr.to_pylist(), type=arr.type)
    n = len(arr)
    is_large = pa.types.is_large_string(arr.type)
    bufs = arr.buffers()
    off_buf = bufs[1]
    data_buf = bufs[2]
    off_ptr = off_buf.address if off_buf is not None else 0
    bytes_ptr = data_buf.address if data_buf is not None else 0
    valid_contig: Optional[np.ndarray] = None
    if valid_np is not None:
        valid_contig = np.ascontiguousarray(valid_np, dtype=np.uint8)
        if valid_contig.ndim != 1 or valid_contig.shape[0] < n:
            raise ValueError(f"valid_np must be 1-D with length >= {n}, got shape {valid_contig.shape}")
    valid_c = valid_contig.ctypes.data if valid_contig is not None else 0

    zones_ptr = ctypes.c_void_p()
    fn = lib.warpdb_write_german_col64 if is_large else lib.warpdb_write_german_col
    rc = fn(
        n,
        off_ptr,
        bytes_ptr,
        valid_c,
        str(data_path).encode("utf-8"),
        str(blob_path).encode("utf-8"),
        row_group_size,
        ctypes.byref(zones_ptr),
    )
    if rc != 0:
        msg, _ = last_error(lib)
        raise RuntimeError(f"Native German string write failed: {msg}")
    try:
        z_str = ctypes.cast(zones_ptr, ctypes.c_char_p).value.decode("utf-8") if zones_ptr.value else "[]"
        return json.loads(z_str)
    finally:
        if zones_ptr.value:
            lib.warpdb_free_string(zones_ptr)


def write_str_lz4_col_native(
    arr: pa.Array,
    valid_np: Optional[np.ndarray],
    data_path: Path,
    row_group_size: int,
) -> List[List[Any]]:
    """Encode an Arrow string/large_string array into parallel per-RG LZ4 blocks via native C++23."""
    lib = get_lib()
    if pa.types.is_string_view(arr.type) or pa.types.is_dictionary(arr.type):
        arr = arr.cast(pa.string())
    if arr.offset != 0:
        arr = pa.array(arr.to_pylist(), type=arr.type)
    n = len(arr)
    is_large = pa.types.is_large_string(arr.type)
    bufs = arr.buffers()
    off_buf = bufs[1]
    data_buf = bufs[2]
    off_ptr = off_buf.address if off_buf is not None else 0
    bytes_ptr = data_buf.address if data_buf is not None else 0
    valid_contig: Optional[np.ndarray] = None
    if valid_np is not None:
        valid_contig = np.ascontiguousarray(valid_np, dtype=np.uint8)
        if valid_contig.ndim != 1 or valid_contig.shape[0] < n:
            raise ValueError(f"valid_np must be 1-D with length >= {n}, got shape {valid_contig.shape}")
    valid_c = valid_contig.ctypes.data if valid_contig is not None else 0

    zones_ptr = ctypes.c_void_p()
    fn = lib.warpdb_write_str_lz4_col64 if is_large else lib.warpdb_write_str_lz4_col
    rc = fn(
        n,
        off_ptr,
        bytes_ptr,
        valid_c,
        str(data_path).encode("utf-8"),
        row_group_size,
        ctypes.byref(zones_ptr),
    )
    if rc != 0:
        msg, _ = last_error(lib)
        raise RuntimeError(f"Native STR_LZ4 write failed: {msg}")
    try:
        z_str = ctypes.cast(zones_ptr, ctypes.c_char_p).value.decode("utf-8") if zones_ptr.value else "[]"
        return json.loads(z_str)
    finally:
        if zones_ptr.value:
            lib.warpdb_free_string(zones_ptr)


def read_str_lz4_col_native(
    data_path: Path,
    n_rows: int,
    row_group_size: int,
    valid_np: Optional[np.ndarray] = None,
) -> pa.Array:
    """Decode a `.warpdb` v3 STR_LZ4 column into a PyArrow string array via native C++23."""
    if n_rows == 0:
        return pa.array([], type=pa.string())
    lib = get_lib()
    offs_ptr = ctypes.c_void_p()
    bytes_ptr = ctypes.c_void_p()
    nbytes = ctypes.c_int64(0)
    rc = lib.warpdb_read_str_lz4_col(
        str(data_path).encode("utf-8"),
        n_rows,
        row_group_size,
        ctypes.byref(offs_ptr),
        ctypes.byref(bytes_ptr),
        ctypes.byref(nbytes),
    )
    if rc != 0:
        msg, _ = last_error(lib)
        raise RuntimeError(f"Native STR_LZ4 read failed: {msg}")
    try:
        nb = int(nbytes.value)
        off_bytes = ctypes.string_at(offs_ptr.value, (n_rows + 1) * 8)
        chr_bytes = ctypes.string_at(bytes_ptr.value, nb) if nb > 0 else b""
        null_buf = None
        null_count = 0
        if valid_np is not None:
            valid_contig = np.ascontiguousarray(valid_np, dtype=np.uint8)
            null_count = int(n_rows - int(np.count_nonzero(valid_contig[:n_rows])))
            if null_count > 0:
                packed = np.packbits(valid_contig[:n_rows], bitorder="little")
                null_buf = pa.py_buffer(packed.tobytes())
        larr = pa.Array.from_buffers(
            pa.large_string(),
            n_rows,
            [null_buf, pa.py_buffer(off_bytes), pa.py_buffer(chr_bytes)],
            null_count=null_count,
        )
        return larr.cast(pa.string()) if nb < (1 << 30) else larr
    finally:
        if offs_ptr.value:
            lib.warpdb_free_buf(offs_ptr)
        if bytes_ptr.value:
            lib.warpdb_free_buf(bytes_ptr)


def write_str_fsst_col_native(
    arr: pa.Array,
    valid_np: Optional[np.ndarray],
    data_path: Path,
    row_group_size: int,
    max_allowed_bytes: int = 0,
) -> Optional[List[List[Any]]]:
    """Encode an Arrow string array into `.warpdb` v3 STR_FSST. Returns None if ratio declined."""
    lib = get_lib()
    if not hasattr(lib, "warpdb_write_str_fsst_col"):
        return None
    if pa.types.is_string_view(arr.type) or pa.types.is_dictionary(arr.type):
        arr = arr.cast(pa.string())
    if arr.offset != 0:
        arr = pa.array(arr.to_pylist(), type=arr.type)
    n = len(arr)
    is_large = pa.types.is_large_string(arr.type)
    bufs = arr.buffers()
    off_buf = bufs[1]
    data_buf = bufs[2]
    off_ptr = off_buf.address if off_buf is not None else 0
    bytes_ptr = data_buf.address if data_buf is not None else 0
    valid_contig: Optional[np.ndarray] = None
    if valid_np is not None:
        valid_contig = np.ascontiguousarray(valid_np, dtype=np.uint8)
        if valid_contig.ndim != 1 or valid_contig.shape[0] < n:
            raise ValueError(f"valid_np must be 1-D with length >= {n}, got shape {valid_contig.shape}")
    valid_c = valid_contig.ctypes.data if valid_contig is not None else 0

    zones_ptr = ctypes.c_void_p()
    fn = lib.warpdb_write_str_fsst_col64 if is_large else lib.warpdb_write_str_fsst_col
    rc = fn(
        n,
        off_ptr,
        bytes_ptr,
        valid_c,
        str(data_path).encode("utf-8"),
        row_group_size,
        int(max_allowed_bytes),
        ctypes.byref(zones_ptr),
    )
    if rc == 1:
        if zones_ptr.value:
            lib.warpdb_free_string(zones_ptr)
        return None
    if rc != 0:
        msg, _ = last_error(lib)
        raise RuntimeError(f"Native STR_FSST write failed: {msg}")
    try:
        z_str = ctypes.cast(zones_ptr, ctypes.c_char_p).value.decode("utf-8") if zones_ptr.value else "[]"
        return json.loads(z_str)
    finally:
        if zones_ptr.value:
            lib.warpdb_free_string(zones_ptr)


def read_str_fsst_col_native(
    data_path: Path,
    n_rows: int,
    row_group_size: int,
    valid_np: Optional[np.ndarray] = None,
) -> pa.Array:
    """Decode a `.warpdb` v3 STR_FSST column into a PyArrow string array via native C++23."""
    if n_rows == 0:
        return pa.array([], type=pa.string())
    lib = get_lib()
    offs_ptr = ctypes.c_void_p()
    bytes_ptr = ctypes.c_void_p()
    nbytes = ctypes.c_int64(0)
    rc = lib.warpdb_read_str_fsst_col(
        str(data_path).encode("utf-8"),
        n_rows,
        row_group_size,
        ctypes.byref(offs_ptr),
        ctypes.byref(bytes_ptr),
        ctypes.byref(nbytes),
    )
    if rc != 0:
        msg, _ = last_error(lib)
        raise RuntimeError(f"Native STR_FSST read failed: {msg}")
    try:
        nb = int(nbytes.value)
        off_bytes = ctypes.string_at(offs_ptr.value, (n_rows + 1) * 8)
        chr_bytes = ctypes.string_at(bytes_ptr.value, nb) if nb > 0 else b""
        null_buf = None
        null_count = 0
        if valid_np is not None:
            valid_contig = np.ascontiguousarray(valid_np, dtype=np.uint8)
            null_count = int(n_rows - int(np.count_nonzero(valid_contig[:n_rows])))
            if null_count > 0:
                packed = np.packbits(valid_contig[:n_rows], bitorder="little")
                null_buf = pa.py_buffer(packed.tobytes())
        larr = pa.Array.from_buffers(
            pa.large_string(),
            n_rows,
            [null_buf, pa.py_buffer(off_bytes), pa.py_buffer(chr_bytes)],
            null_count=null_count,
        )
        return larr.cast(pa.string()) if nb < (1 << 30) else larr
    finally:
        if offs_ptr.value:
            lib.warpdb_free_buf(offs_ptr)
        if bytes_ptr.value:
            lib.warpdb_free_buf(bytes_ptr)


def write_alp_col_native(
    data_np: np.ndarray,
    valid_np: Optional[np.ndarray],
    data_path: Path,
    is_f64: bool,
    min_ratio: float = 1.25,
    baseline_bytes: int = 0,
) -> bool:
    """Encode a FLOAT64/FLOAT32 NumPy array into WALP0001. Returns True iff written."""
    lib = get_lib()
    if not hasattr(lib, "warpdb_write_alp_f64_col"):
        return False
    arr_c = np.ascontiguousarray(data_np, dtype=np.float64 if is_f64 else np.float32)
    n = int(arr_c.shape[0])
    valid_contig: Optional[np.ndarray] = None
    if valid_np is not None:
        valid_contig = np.ascontiguousarray(valid_np, dtype=np.uint8)
    valid_c = valid_contig.ctypes.data if valid_contig is not None else 0
    fn = lib.warpdb_write_alp_f64_col if is_f64 else lib.warpdb_write_alp_f32_col
    rc = fn(n, arr_c.ctypes.data, valid_c, str(data_path).encode("utf-8"), float(min_ratio), int(baseline_bytes))
    if rc == 1:
        return False
    if rc != 0:
        msg, _ = last_error(lib)
        raise RuntimeError(f"Native ALP write failed: {msg}")
    return True


def read_alp_col_native(data_path: Path, n_rows: int, is_f64: bool) -> np.ndarray:
    """Decode a `.warpdb` v3 ALP_F64/ALP_F32 column into a NumPy float array."""
    dt = np.float64 if is_f64 else np.float32
    if n_rows == 0:
        return np.empty(0, dtype=dt)
    lib = get_lib()
    ptr = ctypes.c_void_p()
    fn = lib.warpdb_read_alp_f64_col if is_f64 else lib.warpdb_read_alp_f32_col
    rc = fn(str(data_path).encode("utf-8"), n_rows, ctypes.byref(ptr))
    if rc != 0:
        msg, _ = last_error(lib)
        raise RuntimeError(f"Native ALP read failed: {msg}")
    try:
        item_sz = 8 if is_f64 else 4
        raw = ctypes.string_at(ptr.value, n_rows * item_sz)
        return np.frombuffer(raw, dtype=dt).copy()
    finally:
        if ptr.value:
            lib.warpdb_free_buf(ptr)
