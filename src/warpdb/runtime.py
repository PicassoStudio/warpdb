"""Thin Python runtime client over native C++23 `libwarpdb` + Arrow C Data Interface."""

from __future__ import annotations

import ctypes
import datetime
import decimal
import inspect
import json
import math
import re
import tempfile
import threading
import uuid
import weakref
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple, Union

import pyarrow as pa

from .compiler import CompileArtifact, CompileError
from .dbapi import Cursor
from .native import export_result_to_arrow, get_lib, last_error, register_arrow_native
from .relation import WarpRelation, _quote_ident
from .storage import TableHandle, ingest_object, open_table
from .types import WarpType

_SQL_FROM_JOIN_RE = re.compile(r"\b(?:FROM|JOIN)\s+([A-Za-z_][A-Za-z0-9_]*)\b", re.IGNORECASE)
_SQL_CTE_RE = re.compile(r"\b(?:WITH(?:\s+RECURSIVE)?|,)\s*([A-Za-z_][A-Za-z0-9_]*)\s*(?:\([^)]*\))?\s+AS\s*\(", re.IGNORECASE)
_SQL_KW_SKIP = frozenset({
    "select", "where", "group", "order", "having", "limit", "offset", "union", "intersect",
    "except", "inner", "left", "right", "full", "outer", "cross", "semi", "anti", "asof",
    "on", "as", "lateral", "values", "unnest", "read_parquet", "read_csv", "read_csv_auto",
})


def _validate_table_name(name: str) -> str:
    if not name or len(name) > 128:
        raise ValueError("Invalid table name: must be 1..128 characters")
    if name in (".", "..") or name.startswith(".") or "/" in name or "\\" in name or ".." in name or "\x00" in name:
        raise ValueError(f"Invalid table name (path traversal rejected): {name!r}")
    return name


def _try_dollar_tag(sql: str, pos: int) -> Optional[str]:
    """Return PostgreSQL dollar-quote tag (`$$` or `$tag$`) starting at sql[pos]=='$', else None."""
    n = len(sql)
    if pos >= n or sql[pos] != "$":
        return None
    if pos + 1 < n and sql[pos + 1] == "$":
        return "$$"
    if pos + 1 < n and (sql[pos + 1].isalpha() or sql[pos + 1] == "_"):
        j = pos + 2
        while j < n and (sql[j].isalnum() or sql[j] == "_"):
            j += 1
        if j < n and sql[j] == "$":
            return sql[pos : j + 1]
    return None


def _strip_sql_literals_and_comments(sql: str) -> str:
    """Single-pass scanner replacing SQL string literals, dollar-strings, and comments with spaces."""
    out: List[str] = []
    i = 0
    n = len(sql)
    while i < n:
        ch = sql[i]
        if ch == "-" and i + 1 < n and sql[i + 1] == "-":
            j = sql.find("\n", i + 2)
            out.append(" ")
            i = n if j == -1 else (j + 1)
            continue
        if ch == "/" and i + 1 < n and sql[i + 1] == "*":
            depth = 1
            i += 2
            while i < n and depth > 0:
                if sql[i] == "/" and i + 1 < n and sql[i + 1] == "*":
                    depth += 1
                    i += 2
                elif sql[i] == "*" and i + 1 < n and sql[i + 1] == "/":
                    depth -= 1
                    i += 2
                else:
                    i += 1
            out.append(" ")
            continue
        if ch == "$":
            tag = _try_dollar_tag(sql, i)
            if tag is not None:
                j = sql.find(tag, i + len(tag))
                out.append(" ")
                i = n if j == -1 else (j + len(tag))
                continue
        if ch == "'":
            i += 1
            while i < n:
                if sql[i] == "'":
                    if i + 1 < n and sql[i + 1] == "'":
                        i += 2
                        continue
                    i += 1
                    break
                i += 1
            out.append("''")
            continue
        if ch == '"':
            i += 1
            while i < n:
                if sql[i] == '"':
                    if i + 1 < n and sql[i + 1] == '"':
                        i += 2
                        continue
                    i += 1
                    break
                i += 1
            out.append('""')
            continue
        out.append(ch)
        i += 1
    return "".join(out)


def _arrow_immutable_cache_entry(obj: Any, tbl: pa.Table) -> Optional[Tuple[Any, Tuple[Any, ...]]]:
    """Return a (weakref, buffer_fingerprint) cache entry ONLY for immutable Arrow Table/RecordBatch."""
    if not isinstance(obj, (pa.Table, pa.RecordBatch)):
        return None
    try:
        ref = weakref.ref(obj)
    except TypeError:
        return None
    buf_sig = tuple(
        (b.address, b.size)
        for col in tbl.columns
        for chunk in col.chunks
        for b in chunk.buffers()
        if b is not None
    )
    return (ref, (int(tbl.num_rows), tbl.schema, buf_sig))


def _to_arrow_for_shm(obj: Any) -> Optional[pa.Table]:
    if isinstance(obj, pa.Table):
        return obj
    if isinstance(obj, pa.RecordBatch):
        return pa.Table.from_batches([obj])
    if hasattr(obj, "to_arrow") and callable(obj.to_arrow):
        t = obj.to_arrow()
        if isinstance(t, pa.Table):
            return t
    cls_mod = type(obj).__module__
    cls_name = type(obj).__name__
    if cls_name == "DataFrame" and cls_mod.startswith("pandas"):
        return pa.Table.from_pandas(obj, preserve_index=False)
    if isinstance(obj, Mapping) and obj:
        vals = list(obj.values())
        if all(isinstance(k, str) for k in obj.keys()) and all(
            isinstance(v, (pa.Array, pa.ChunkedArray))
            or (type(v).__module__ == "numpy" and type(v).__name__ == "ndarray")
            for v in vals
        ):
            return pa.table(dict(obj))
    return None


@dataclass
class PlanSummary:
    """Lightweight plan metadata populated by native C++23 `libwarpdb`."""

    use_radix_agg: bool = False
    sql: str = ""
    _con: Any = None


@dataclass
class ExecutionStats:
    backend: str
    compile_ms: float
    exec_ms: float
    wall_exec_ms: float
    cold_total_ms: float
    cache_hit: bool
    binary_bytes: int
    rows_returned: int
    row_groups_total: int
    row_groups_scanned: int
    row_groups_pruned: int
    facts: Optional[Dict[str, Any]] = None
    parse_plan_codegen_ms: float = 0.0
    num_stages: int = 1
    num_compiles: int = 1
    temp_dirs_used: int = 0
    spilled_bytes: int = 0
    spill_files: int = 0
    http_requests: int = 0
    http_bytes_read: int = 0


class QueryResult:
    """Ergonomic result wrapper supporting `.arrow()`, `.df()`, `.pl()`, `.fetchall()`, and `.stats`."""

    def __init__(self, table: pa.Table, stats: ExecutionStats, plan: Optional[PlanSummary] = None) -> None:
        self._table = table
        self.stats = stats
        self.plan = plan

    def arrow(self) -> pa.Table:
        return self._table

    def to_arrow(self) -> pa.Table:
        return self._table

    def df(self) -> Any:
        return self._table.to_pandas()

    def pl(self) -> Any:
        import polars as pl

        return pl.from_arrow(self._table)

    def fetchall(self) -> List[Tuple[Any, ...]]:
        if self._table.num_rows == 0:
            return []
        cols = [self._table.column(i).to_pylist() for i in range(self._table.num_columns)]
        return list(zip(*cols))

    def fetchone(self) -> Optional[Tuple[Any, ...]]:
        rows = self.fetchall()
        return rows[0] if rows else None

    @property
    def num_rows(self) -> int:
        return int(self._table.num_rows)

    def __repr__(self) -> str:
        return (
            f"QueryResult(rows={self.num_rows}, cols={self._table.column_names}, "
            f"backend={self.stats.backend!r}, compile_ms={self.stats.compile_ms:.2f}, "
            f"exec_ms={self.stats.exec_ms:.2f})"
        )


class _TableRegistry(dict):
    """Dict proxy syncing `con.tables[name] = handle` directly into native `libwarpdb`."""

    def __init__(self, con: "Connection") -> None:
        super().__init__()
        self._con = con

    def __setitem__(self, key: str, value: TableHandle) -> None:
        k = key.lower()
        super().__setitem__(k, value)
        self._con._register_native_table(k, value.path)


class Connection:
    """DuckDB-ergonomic WarpDB session backed by native C++23 `libwarpdb` + Arrow C Data Interface."""

    def __init__(
        self,
        db_dir: Optional[Union[str, Path]] = None,
        *,
        backend: Optional[str] = None,
        cache_dir: Optional[Union[str, Path]] = None,
        threads: Optional[int] = None,
        persistent_workers: bool = True,
        max_workers: int = 8,
        udf_policy: Optional[str] = None,
        allow_local_io: bool = True,
        allow_replacement_scans: bool = True,
    ) -> None:
        self._lib = get_lib()
        self._lock = threading.RLock()
        self._cancel_lock = threading.Lock()
        self._sess: Optional[int] = None
        self._tmp_ctx: Optional[tempfile.TemporaryDirectory[str]] = None
        self._allow_local_io: bool = bool(allow_local_io)
        self.allow_replacement_scans: bool = bool(allow_replacement_scans)
        if db_dir is None:
            self._tmp_ctx = tempfile.TemporaryDirectory(prefix="warpdb_")
            self.db_dir = Path(self._tmp_ctx.name)
        else:
            self.db_dir = Path(db_dir)
            self.db_dir.mkdir(parents=True, exist_ok=True)

        self.cache_dir = Path(cache_dir) if cache_dir is not None else (self.db_dir / "_cache")
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.threads = threads
        self.persistent_workers = persistent_workers
        self.max_workers = max(1, int(max_workers))

        try:
            self._sess = self._lib.warpdb_open(
                str(self.db_dir).encode("utf-8"),
                (backend or "").encode("utf-8"),
                str(self.cache_dir).encode("utf-8"),
                int(threads or 0),
                1 if persistent_workers else 0,
            )
            if not self._sess:
                msg, _ = last_error(self._lib)
                raise RuntimeError(f"Failed to open WarpDB session: {msg}")

            self.backend = (self._lib.warpdb_default_backend(self._sess) or b"ftlc").decode("utf-8")
            if udf_policy is not None:
                rc_pol = self._lib.warpdb_set_udf_policy(self._sess, str(udf_policy).encode("utf-8"))
                if rc_pol != 0:
                    msg, _ = last_error(self._lib)
                    raise ValueError(f"Failed to set udf_policy={udf_policy!r}: {msg}")
            rc_io = self._lib.warpdb_set_allow_local_io(self._sess, 1 if allow_local_io else 0)
            if rc_io != 0:
                msg, _ = last_error(self._lib)
                raise RuntimeError(f"Failed to set allow_local_io={allow_local_io!r}: {msg}")
        except Exception:
            self.close()
            raise

        self.udf_policy = udf_policy or "unrestricted"
        self.tables: Dict[str, TableHandle] = _TableRegistry(self)
        self._shm_registry: Dict[str, Tuple[Any, Tuple[Any, ...]]] = {}
        self._rel_seq: int = 0
        self.udfs: Dict[str, Any] = {}

        # Populate Python table handles for persisted directories
        for child in self.db_dir.iterdir():
            if child.is_dir() and not child.name.startswith("_") and (child / "table.meta.json").exists():
                h = open_table(child)
                dict.__setitem__(self.tables, h.name.lower(), h)

    def _check_open(self) -> int:
        if not self._sess:
            raise RuntimeError("WarpDB Connection is closed")
        return self._sess

    def set_allow_local_io(self, allow: bool) -> None:
        """Enable or disable local filesystem I/O (read_parquet/read_csv/COPY TO) on this connection."""
        with self._lock:
            sess = self._check_open()
            rc = self._lib.warpdb_set_allow_local_io(sess, 1 if allow else 0)
            if rc != 0:
                msg, _ = last_error(self._lib)
                raise RuntimeError(f"Failed to set allow_local_io: {msg}")
            self._allow_local_io = bool(allow)

    @property
    def allow_local_io(self) -> bool:
        """Whether local filesystem I/O is permitted on this connection."""
        with self._lock:
            if not self._sess:
                return self._allow_local_io
            rc = self._lib.warpdb_get_allow_local_io(self._sess)
            if rc < 0:
                return self._allow_local_io
            return bool(rc != 0)

    @allow_local_io.setter
    def allow_local_io(self, allow: bool) -> None:
        self.set_allow_local_io(allow)

    def _register_native_table(self, name: str, path: Path) -> None:
        with self._lock:
            sess = self._check_open()
            rc = self._lib.warpdb_register_table(sess, name.encode("utf-8"), str(path).encode("utf-8"))
            if rc != 0:
                msg, _ = last_error(self._lib)
                raise RuntimeError(f"Failed to register table {name!r}: {msg}")

    def cursor(self) -> Cursor:
        """Create a PEP 249 DB-API 2.0 Cursor bound to this connection."""
        return Cursor(self)

    def execute(
        self,
        query: str,
        parameters: Optional[Union[Sequence[Any], Mapping[int, Any]]] = None,
    ) -> Cursor:
        """Execute a SQL statement with optional DB-API parameters and return a Cursor."""
        cur = self.cursor()
        return cur.execute(query, parameters)

    def begin(self) -> None:
        """Begin an explicit multi-statement, multi-table transaction."""
        self.sql("BEGIN")

    def commit(self) -> None:
        """Commit the active transaction (safe no-op if no transaction is active)."""
        self.sql("COMMIT")

    def rollback(self) -> None:
        """Roll back the active transaction (safe no-op if no transaction is active)."""
        self.sql("ROLLBACK")

    def table(self, name: str) -> WarpRelation:
        """Return a lazy `WarpRelation` scanning a registered catalog table or view."""
        return WarpRelation(self, f"SELECT * FROM {_quote_ident(name)}")

    def from_query(self, query: str) -> WarpRelation:
        """Wrap an arbitrary SQL query in a composable lazy `WarpRelation`."""
        return WarpRelation(self, query)

    def from_parquet(self, path: Union[str, Path]) -> WarpRelation:
        """Return a lazy `WarpRelation` over one or more local/remote Parquet files."""
        p_esc = str(path).replace("'", "''")
        return WarpRelation(self, f"SELECT * FROM read_parquet('{p_esc}')")

    def from_csv(self, path: Union[str, Path]) -> WarpRelation:
        """Return a lazy `WarpRelation` over a local/remote CSV file."""
        p_esc = str(path).replace("'", "''")
        return WarpRelation(self, f"SELECT * FROM read_csv('{p_esc}')")

    def from_json(self, path: Union[str, Path]) -> WarpRelation:
        """Return a lazy `WarpRelation` over one or more local/remote JSON/NDJSON files."""
        p_esc = str(path).replace("'", "''")
        return WarpRelation(self, f"SELECT * FROM read_json('{p_esc}')")

    def from_delta(self, path: Union[str, Path], *, version: Optional[int] = None) -> WarpRelation:
        """Return a lazy `WarpRelation` over a local or remote Delta Lake table."""
        p_esc = str(path).replace("'", "''")
        if version is not None:
            return WarpRelation(self, f"SELECT * FROM delta_scan('{p_esc}', version => {int(version)})")
        return WarpRelation(self, f"SELECT * FROM delta_scan('{p_esc}')")

    def from_iceberg(self, path: Union[str, Path], *, snapshot_id: Optional[int] = None) -> WarpRelation:
        """Return a lazy `WarpRelation` over a local or remote Apache Iceberg table."""
        p_esc = str(path).replace("'", "''")
        if snapshot_id is not None:
            return WarpRelation(self, f"SELECT * FROM iceberg_scan('{p_esc}', snapshot_id => {int(snapshot_id)})")
        return WarpRelation(self, f"SELECT * FROM iceberg_scan('{p_esc}')")

    def from_arrow(self, obj: Any, name: Optional[str] = None) -> WarpRelation:
        """Register an Arrow/Polars/Pandas/NumPy object zero-disk via SHM and return a lazy `WarpRelation`."""
        with self._lock:
            if name is None:
                self._rel_seq += 1
                tname = f"_rel_arrow_{self._rel_seq}"
            else:
                tname = _validate_table_name(name)
            self.register_arrow(tname, obj)
            return WarpRelation(self, f"SELECT * FROM {_quote_ident(tname)}")

    def cancel(self) -> None:
        """Cooperatively cancel any in-flight query on this connection (thread-safe, non-blocking)."""
        with self._cancel_lock:
            sess = self._sess
            if sess:
                self._lib.warpdb_cancel(sess)

    def close(self) -> None:
        with self._lock:
            with self._cancel_lock:
                sess = self._sess
                self._sess = None
            if sess:
                self._lib.warpdb_close(sess)
            if self._tmp_ctx is not None:
                self._tmp_ctx.cleanup()
                self._tmp_ctx = None

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass

    def __enter__(self) -> "Connection":
        return self

    def __exit__(self, *_: Any) -> None:
        self.close()

    def register(self, name: str, obj: Any, *, string_mode: str = "auto", compress: bool = True) -> TableHandle:
        with self._lock:
            sess = self._check_open()
            _validate_table_name(name)
            # Check if object has Arrow nested columns (LIST / STRUCT / MAP) and persist cleanly as .warpdb v5 via native engine
            tbl = _to_arrow_for_shm(obj)
            if tbl is None and isinstance(obj, Mapping) and not all(
                type(v).__module__ == "numpy" and type(v).__name__ == "ndarray" for v in obj.values()
            ):
                try:
                    tbl = pa.table(dict(obj))
                except Exception:
                    tbl = None
            if tbl is not None and any(
                pa.types.is_nested(f.type)
                or pa.types.is_fixed_size_list(f.type)
                or (f.metadata is not None and b"ARROW:extension:name" in f.metadata)
                for f in tbl.schema
            ):
                tmp_shm = f"__reg_nested_{name.lower()}"
                register_arrow_native(self._lib, sess, tmp_shm, tbl)
                try:
                    self.sql(f"CREATE OR REPLACE TABLE {_quote_ident(name)} AS SELECT * FROM {_quote_ident(tmp_shm)}")
                finally:
                    try:
                        self.sql(f"DROP TABLE IF EXISTS {_quote_ident(tmp_shm)}")
                    except Exception:
                        pass
                self._shm_registry.pop(name.lower(), None)
                dest = self.db_dir / name.lower()
                if (dest / "table.meta.json").exists():
                    handle = open_table(dest, name=name)
                    dict.__setitem__(self.tables, name.lower(), handle)
                    return handle
                # Fallback to SHM registration if persisted directory is managed in v4 segments
                self.register_arrow(name, tbl)
                return TableHandle(
                    name=name,
                    path=dest,
                    num_rows=int(tbl.num_rows),
                    row_group_size=65536,
                    columns=[],
                    _col_by_name={},
                    format_version=5,
                )
            dest = self.db_dir / name.lower()
            handle = ingest_object(obj, dest, name, string_mode=string_mode, compress=compress)
            self._shm_registry.pop(name.lower(), None)
            self.tables[name.lower()] = handle
            return handle

    def register_arrow(self, name: str, obj: Any) -> None:
        """Register an Arrow Table, Polars DataFrame, Pandas DataFrame, or NumPy dict zero-disk via POSIX SHM."""
        with self._lock:
            sess = self._check_open()
            _validate_table_name(name)
            tbl = _to_arrow_for_shm(obj)
            if tbl is None and isinstance(obj, Mapping):
                tbl = pa.table(dict(obj))
            if tbl is None:
                raise TypeError(f"Unsupported object for register_arrow: {type(obj)!r}")
            register_arrow_native(self._lib, sess, name, tbl)
            low = name.lower()
            entry = _arrow_immutable_cache_entry(obj, tbl)
            if entry is not None:
                self._shm_registry[low] = entry
            else:
                self._shm_registry.pop(low, None)

    def _resolve_replacement_scans(self, query: str, caller_frame: Any) -> None:
        if not self.allow_replacement_scans or caller_frame is None:
            return
        cleaned = _strip_sql_literals_and_comments(query)
        ctes = {m.group(1).lower() for m in _SQL_CTE_RE.finditer(cleaned)}
        cands = [m.group(1) for m in _SQL_FROM_JOIN_RE.finditer(cleaned)]
        if not cands:
            return
        f_locals = caller_frame.f_locals or {}
        f_globals = caller_frame.f_globals or {}
        seen: set[str] = set()
        for raw_ident in cands:
            low = raw_ident.lower()
            if low in seen or low in _SQL_KW_SKIP or low in ctes or low in self.tables:
                continue
            seen.add(low)
            obj = f_locals.get(raw_ident)
            if obj is None:
                obj = f_globals.get(raw_ident)
            if obj is None:
                for ns in (f_locals, f_globals):
                    for k, v in ns.items():
                        if k.lower() == low:
                            obj = v
                            break
                    if obj is not None:
                        break
            if obj is None:
                continue
            tbl = _to_arrow_for_shm(obj)
            if tbl is None:
                continue
            # Only cache immutable Arrow Tables/RecordBatches with a live weakref + buffer fingerprint;
            # mutable dicts/NumPy/Pandas/Polars objects always re-register so in-place mutations are never stale.
            entry = _arrow_immutable_cache_entry(obj, tbl)
            if entry is not None:
                cached = self._shm_registry.get(low)
                if cached is not None and cached[0]() is obj and cached[1] == entry[1]:
                    continue
                register_arrow_native(self._lib, self._sess, raw_ident, tbl)
                self._shm_registry[low] = entry
            else:
                register_arrow_native(self._lib, self._sess, raw_ident, tbl)
                self._shm_registry.pop(low, None)

    def register_cpp_udf(
        self,
        name: str,
        args: Sequence[Tuple[str, Union[str, WarpType]]],
        ret_type: Union[str, WarpType],
        body: str,
        *,
        helpers: str = "",
    ) -> None:
        with self._lock:
            sess = self._check_open()
            args_list = [[an, (at.value if isinstance(at, WarpType) else str(at))] for an, at in args]
            rt = ret_type.value if isinstance(ret_type, WarpType) else str(ret_type)
            rc = self._lib.warpdb_register_udf(
                sess,
                name.encode("utf-8"),
                json.dumps(args_list).encode("utf-8"),
                rt.encode("utf-8"),
                body.encode("utf-8"),
                helpers.encode("utf-8"),
            )
            if rc != 0:
                msg, _ = last_error(self._lib)
                raise RuntimeError(f"Failed to register C++ UDF {name!r}: {msg}")
            self.udfs[name.lower()] = {"name": name, "args": args_list, "ret_type": rt}

    def register_cpp_udaf(
        self,
        name: str,
        args: Sequence[Tuple[str, Union[str, WarpType]]],
        ret_type: Union[str, WarpType],
        body: str,
        *,
        helpers: str = "",
    ) -> None:
        with self._lock:
            sess = self._check_open()
            args_list = [[an, (at.value if isinstance(at, WarpType) else str(at))] for an, at in args]
            rt = ret_type.value if isinstance(ret_type, WarpType) else str(ret_type)
            rc = self._lib.warpdb_register_udaf(
                sess,
                name.encode("utf-8"),
                json.dumps(args_list).encode("utf-8"),
                rt.encode("utf-8"),
                body.encode("utf-8"),
                helpers.encode("utf-8"),
            )
            if rc != 0:
                msg, _ = last_error(self._lib)
                raise RuntimeError(f"Failed to register C++ UDAF {name!r}: {msg}")
            self.udfs[name.lower()] = {"name": name, "args": args_list, "ret_type": rt, "is_aggregate": True}

    def _normalize_params(self, params: Optional[Union[Sequence[Any], Mapping[int, Any]]]) -> Dict[str, Any]:
        if params is None:
            return {}
        raw = {int(k): v for k, v in params.items()} if isinstance(params, Mapping) else {i + 1: v for i, v in enumerate(params)}
        out: Dict[str, Any] = {}
        for k, v in raw.items():
            sk = str(k)
            if v is None or isinstance(v, (bool, str)):
                out[sk] = v
            elif isinstance(v, int):
                if -(1 << 63) <= v <= (1 << 63) - 1:
                    out[sk] = v
                else:
                    out[sk] = {"__warp_type__": "decimal", "v": str(v)}
            elif isinstance(v, float):
                if math.isnan(v):
                    out[sk] = {"__warp_type__": "float64", "v": "nan"}
                elif math.isinf(v):
                    out[sk] = {"__warp_type__": "float64", "v": "inf" if v > 0 else "-inf"}
                else:
                    out[sk] = v
            elif isinstance(v, decimal.Decimal):
                if v.is_nan():
                    out[sk] = {"__warp_type__": "float64", "v": "nan"}
                elif v.is_infinite():
                    out[sk] = {"__warp_type__": "float64", "v": "-inf" if v.is_signed() else "inf"}
                else:
                    out[sk] = {"__warp_type__": "decimal", "v": format(v, "f")}
            elif isinstance(v, uuid.UUID):
                out[sk] = {"__warp_type__": "uuid", "v": str(v)}
            elif isinstance(v, (bytes, bytearray, memoryview)):
                out[sk] = {"__warp_type__": "bytes", "hex": bytes(v).hex()}
            elif isinstance(v, datetime.datetime):
                tname = "timestamptz" if v.tzinfo is not None else "timestamp"
                out[sk] = {"__warp_type__": tname, "v": v.isoformat()}
            elif isinstance(v, datetime.date):
                out[sk] = {"__warp_type__": "date32", "v": v.isoformat()}
            elif isinstance(v, datetime.time):
                out[sk] = {"__warp_type__": "time", "v": v.isoformat()}
            elif isinstance(v, datetime.timedelta):
                out[sk] = {
                    "__warp_type__": "interval",
                    "months": 0,
                    "days": int(v.days),
                    "micros": int(v.seconds) * 1_000_000 + int(v.microseconds),
                }
            elif isinstance(v, pa.MonthDayNano):
                out[sk] = {
                    "__warp_type__": "interval",
                    "months": int(v.months),
                    "days": int(v.days),
                    "micros": int(v.nanoseconds // 1000),
                }
            else:
                out[sk] = v
        return out

    def sql(
        self,
        query: str,
        *,
        params: Optional[Union[Sequence[Any], Mapping[int, Any]]] = None,
        backend: Optional[str] = None,
        use_cache: bool = True,
        emit_facts: bool = False,
        threads: Optional[int] = None,
        use_worker: Optional[bool] = None,
        _caller_frame: Any = None,
    ) -> QueryResult:
        """Execute SQL via native C++23 `libwarpdb` and import results zero-copy via Arrow C Data Interface."""
        frame = None
        caller = _caller_frame
        if caller is None and self.allow_replacement_scans:
            frame = inspect.currentframe()
            caller = frame.f_back if frame is not None else None
        try:
            with self._lock:
                sess = self._check_open()
                if caller is not None:
                    self._resolve_replacement_scans(query, caller)
                opts: Dict[str, Any] = {
                    "backend": backend or "",
                    "use_cache": bool(use_cache),
                    "emit_facts": bool(emit_facts),
                    "threads": int(threads if threads is not None else (self.threads or 0)),
                    "use_worker": -1 if use_worker is None else (1 if use_worker else 0),
                    "params": self._normalize_params(params),
                }
                res_ptr = self._lib.warpdb_execute(
                    sess,
                    query.encode("utf-8"),
                    json.dumps(opts, allow_nan=False).encode("utf-8"),
                )
                if not res_ptr:
                    msg, diags = last_error(self._lib)
                    if "compilation failed" in msg.lower():
                        raise CompileError(msg, diagnostics=diags)
                    raise RuntimeError(msg)

                try:
                    tbl = export_result_to_arrow(self._lib, res_ptr)
                    st_raw = (self._lib.warpdb_result_stats_json(res_ptr) or b"{}").decode("utf-8")
                    st_d = json.loads(st_raw)
                finally:
                    self._lib.warpdb_result_free(res_ptr)
        finally:
            del caller
            del frame

        stats = ExecutionStats(
            backend=str(st_d.get("backend", self.backend)),
            compile_ms=float(st_d.get("compile_ms", 0.0)),
            exec_ms=float(st_d.get("exec_ms", 0.0)),
            wall_exec_ms=float(st_d.get("wall_exec_ms", 0.0)),
            cold_total_ms=float(st_d.get("cold_total_ms", 0.0)),
            cache_hit=bool(st_d.get("cache_hit", False)),
            binary_bytes=int(st_d.get("binary_bytes", 0)),
            rows_returned=int(st_d.get("rows_returned", tbl.num_rows)),
            row_groups_total=int(st_d.get("row_groups_total", 0)),
            row_groups_scanned=int(st_d.get("row_groups_scanned", 0)),
            row_groups_pruned=int(st_d.get("row_groups_pruned", 0)),
            facts=st_d.get("facts"),
            parse_plan_codegen_ms=float(st_d.get("parse_plan_codegen_ms", 0.0)),
            num_stages=int(st_d.get("num_stages", 1)),
            num_compiles=int(st_d.get("num_compiles", 1)),
            temp_dirs_used=int(st_d.get("temp_dirs_used", 0)),
            spilled_bytes=int(st_d.get("spilled_bytes", 0)),
            spill_files=int(st_d.get("spill_files", 0)),
            http_requests=int(st_d.get("http_requests", 0)),
            http_bytes_read=int(st_d.get("http_bytes_read", 0)),
        )
        plan = PlanSummary(use_radix_agg=bool(st_d.get("use_radix_agg", False)), sql=query, _con=self)
        return QueryResult(tbl, stats, plan)

    def _prepare_plan(
        self,
        sql: str,
        p_map: Optional[Dict[int, Any]] = None,
        *,
        backend: Optional[str] = None,
        use_cache: bool = True,
        threads: Optional[int] = None,
    ) -> Tuple[PlanSummary, float]:
        """Compatibility shim returning a PlanSummary bound to native C++23 codegen."""
        del p_map, backend, use_cache, threads
        return PlanSummary(sql=sql, _con=self), 0.0

    def generate_cpp(self, query: str, *, bake_table_paths: bool = True) -> str:
        with self._lock:
            sess = self._check_open()
            ptr = self._lib.warpdb_generate_cpp(sess, query.encode("utf-8"), 1 if bake_table_paths else 0)
            if not ptr:
                msg, _ = last_error(self._lib)
                raise RuntimeError(msg)
            try:
                return ctypes.cast(ptr, ctypes.c_char_p).value.decode("utf-8")
            finally:
                self._lib.warpdb_free_string(ptr)

    def compile_standalone(
        self,
        query: str,
        output_path: Union[str, Path],
        *,
        backend: Optional[str] = None,
        bake_table_paths: bool = True,
    ) -> Tuple[CompileArtifact, PlanSummary]:
        with self._lock:
            sess = self._check_open()
            out_p = Path(output_path)
            out_p.parent.mkdir(parents=True, exist_ok=True)
            b = backend or self.backend
            nbytes = self._lib.warpdb_compile_standalone(
                sess,
                query.encode("utf-8"),
                str(out_p).encode("utf-8"),
                b.encode("utf-8"),
                1 if bake_table_paths else 0,
            )
            if nbytes < 0:
                msg, diags = last_error(self._lib)
                if "compilation failed" in msg.lower():
                    raise CompileError(msg, diagnostics=diags)
                raise RuntimeError(msg)
            art = CompileArtifact(
                binary_path=out_p,
                source_path=out_p.with_suffix(".cpp"),
                backend=b,
                compile_ms=0.0,
                cache_hit=False,
                binary_bytes=int(nbytes),
            )
            return art, PlanSummary(sql=query, _con=self)


def connect(
    db_dir: Optional[Union[str, Path]] = None,
    *,
    backend: Optional[str] = None,
    cache_dir: Optional[Union[str, Path]] = None,
    threads: Optional[int] = None,
    persistent_workers: bool = True,
    udf_policy: Optional[str] = None,
    allow_local_io: bool = True,
    allow_replacement_scans: bool = True,
) -> Connection:
    return Connection(
        db_dir,
        backend=backend,
        cache_dir=cache_dir,
        threads=threads,
        persistent_workers=persistent_workers,
        udf_policy=udf_policy,
        allow_local_io=allow_local_io,
        allow_replacement_scans=allow_replacement_scans,
    )


_THREAD_LOCAL_CON = threading.local()


def _get_default_con() -> Connection:
    con: Optional[Connection] = getattr(_THREAD_LOCAL_CON, "con", None)
    if con is None or con._sess is None:
        con = Connection()
        _THREAD_LOCAL_CON.con = con
    return con


def sql(
    query: str,
    *,
    params: Optional[Union[Sequence[Any], Mapping[int, Any]]] = None,
    backend: Optional[str] = None,
    use_cache: bool = True,
    emit_facts: bool = False,
    threads: Optional[int] = None,
    use_worker: Optional[bool] = None,
) -> QueryResult:
    """Execute SQL directly against Python Arrow/Polars/Pandas variables in caller scope (zero disk)."""
    con = _get_default_con()
    frame = inspect.currentframe()
    try:
        caller = frame.f_back if frame is not None else None
        return con.sql(
            query,
            params=params,
            backend=backend,
            use_cache=use_cache,
            emit_facts=emit_facts,
            threads=threads,
            use_worker=use_worker,
            _caller_frame=caller,
        )
    finally:
        del frame


def read_parquet(path: Union[str, Path], **kwargs: Any) -> QueryResult:
    """Read one or more Parquet files (supports globs and Hive partitions) into a QueryResult."""
    con = _get_default_con()
    p_esc = str(path).replace("'", "''")
    return con.sql(f"SELECT * FROM read_parquet('{p_esc}')", **kwargs)


def read_csv(path: Union[str, Path], **kwargs: Any) -> QueryResult:
    """Read a CSV file into a QueryResult."""
    con = _get_default_con()
    p_esc = str(path).replace("'", "''")
    return con.sql(f"SELECT * FROM read_csv('{p_esc}')", **kwargs)


def read_json(path: Union[str, Path], **kwargs: Any) -> QueryResult:
    """Read one or more JSON/NDJSON files (supports globs) into a QueryResult."""
    con = _get_default_con()
    p_esc = str(path).replace("'", "''")
    return con.sql(f"SELECT * FROM read_json('{p_esc}')", **kwargs)


def from_parquet(path: Union[str, Path]) -> WarpRelation:
    """Return a lazy `WarpRelation` over one or more Parquet files using the default session."""
    return _get_default_con().from_parquet(path)


def from_csv(path: Union[str, Path]) -> WarpRelation:
    """Return a lazy `WarpRelation` over a CSV file using the default session."""
    return _get_default_con().from_csv(path)


def from_json(path: Union[str, Path]) -> WarpRelation:
    """Return a lazy `WarpRelation` over one or more JSON/NDJSON files using the default session."""
    return _get_default_con().from_json(path)


def from_arrow(obj: Any, name: Optional[str] = None) -> WarpRelation:
    """Return a lazy `WarpRelation` over an in-memory Arrow/Polars/Pandas object."""
    return _get_default_con().from_arrow(obj, name=name)


def table(name: str) -> WarpRelation:
    """Return a lazy `WarpRelation` over a table in the default session."""
    return _get_default_con().table(name)


def format_explain(plan: Any, stats: Optional[ExecutionStats] = None) -> str:
    del stats
    if isinstance(plan, PlanSummary) and plan._con is not None:
        return str(plan._con.sql(f"EXPLAIN {plan.sql}").fetchone()[0])
    return ""
