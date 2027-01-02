"""Milestone 9 (v1.0.0) tests: pgwire/httpfs security hardening, multi-table transactions,
PEP 249 DB-API 2.0, composable lazy WarpRelation, and concurrent MVCC stress.
"""

from __future__ import annotations

import datetime
import importlib.util
import os
import socket
import struct
import subprocess
import threading
import time
from pathlib import Path
from typing import Any, List, Tuple

import duckdb
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

import warpdb

REPO_ROOT = Path(__file__).resolve().parent.parent
CLI_BIN = REPO_ROOT / "build" / "warpdb"


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _wait_tcp(port: int, timeout_s: float = 10.0) -> None:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        try:
            with socket.create_connection(("127.0.0.1", port), timeout=0.2):
                return
        except OSError:
            time.sleep(0.05)
    raise TimeoutError(f"Server on 127.0.0.1:{port} did not become ready within {timeout_s}s")


@pytest.fixture()
def locked_pgwire_server(tmp_path: Path):
    """Default warpbd serve instance (WITHOUT --allow-cpp-udf)."""
    port = _free_port()
    db_dir = tmp_path / "pg_locked"
    proc = subprocess.Popen(
        [str(CLI_BIN), "serve", str(db_dir), "--host", "127.0.0.1", "--port", str(port), "--threads", "4"],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    try:
        _wait_tcp(port, timeout_s=10.0)
        yield port, db_dir, proc
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=5.0)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait(timeout=2.0)


def _pg_startup_packet(user: str = "warpdb", database: str = "warpdb") -> bytes:
    body = struct.pack("!I", 196608) + f"user\x00{user}\x00database\x00{database}\x00\x00".encode("utf-8")
    return struct.pack("!I", len(body) + 4) + body


def _recv_pg_msg(sock: socket.socket) -> Tuple[str, bytes]:
    hdr = b""
    while len(hdr) < 5:
        chunk = sock.recv(5 - len(hdr))
        if not chunk:
            return "", b""
        hdr += chunk
    mtype = chr(hdr[0])
    mlen = struct.unpack("!I", hdr[1:5])[0]
    body = b""
    need = max(0, mlen - 4)
    while len(body) < need:
        chunk = sock.recv(need - len(body))
        if not chunk:
            break
        body += chunk
    return mtype, body


def _handshake_and_get_backend_key(port: int) -> Tuple[socket.socket, int, int]:
    s = socket.create_connection(("127.0.0.1", port), timeout=5.0)
    s.settimeout(5.0)
    s.sendall(_pg_startup_packet())
    pid = 0
    secret_key = 0
    while True:
        mtype, body = _recv_pg_msg(s)
        assert mtype, "Unexpected EOF during pgwire startup"
        if mtype == "K" and len(body) == 8:
            pid, secret_key = struct.unpack("!ii", body)
        if mtype == "Z":
            break
    return s, pid, secret_key


# =========================================================================
# 1. Security Hardening (pgwire bounds, CSPRNG, default UDF block, httpfs)
# =========================================================================


def test_pgwire_rejects_cpp_udf_and_udaf_by_default(locked_pgwire_server) -> None:
    psycopg = pytest.importorskip("psycopg")
    port, _, _ = locked_pgwire_server
    with psycopg.connect(host="127.0.0.1", port=port, user="warpdb", dbname="warpdb", autocommit=True) as conn:
        with conn.cursor() as cur:
            with pytest.raises(psycopg.errors.InsufficientPrivilege):
                cur.execute(
                    "CREATE FUNCTION evil(x BIGINT) RETURNS BIGINT LANGUAGE CPP AS $$ return x + 1; $$"
                )
            with pytest.raises(psycopg.errors.InsufficientPrivilege):
                cur.execute(
                    "CREATE AGGREGATE evil_agg(x DOUBLE) RETURNS DOUBLE LANGUAGE CPP AS $$ "
                    "struct State { double s = 0.0; }; "
                    "static inline void update(State& st, double v) { st.s += v; } "
                    "static inline void merge(State& a, const State& b) { a.s += b.s; } "
                    "static inline double finalize(const State& st) { return st.s; } $$"
                )
            # Normal SQL continues working cleanly after rejection
            cur.execute("SELECT 20 + 22 AS answer")
            assert cur.fetchone() == (42,)


def test_pgwire_malformed_and_oversized_frames_never_crash(locked_pgwire_server) -> None:
    psycopg = pytest.importorskip("psycopg")
    port, _, proc = locked_pgwire_server

    # 1. Unterminated StartupMessage (no NUL terminators)
    with socket.create_connection(("127.0.0.1", port), timeout=3.0) as s:
        s.settimeout(3.0)
        raw_body = struct.pack("!I", 196608) + b"user_without_any_nul_byte_whatsoever"
        s.sendall(struct.pack("!I", len(raw_body) + 4) + raw_body)
        assert s.recv(64) == b""

    # 2. Oversized frame (> 16 MB limit) must disconnect immediately
    s, pid1, key1 = _handshake_and_get_backend_key(port)
    try:
        s.sendall(b"Q" + struct.pack("!I", 32 * 1024 * 1024))
        assert s.recv(64) == b""
    finally:
        s.close()

    # 3. Tiny invalid frame length (mlen = 1 < 4) must disconnect cleanly
    s, pid2, key2 = _handshake_and_get_backend_key(port)
    try:
        s.sendall(b"Q" + struct.pack("!I", 1))
        assert s.recv(64) == b""
    finally:
        s.close()

    # Verify CSPRNG BackendKeyData is NOT the old deterministic hash
    old_formula_1 = ((pid1 * 2654435761) & 0xFFFFFFFF) ^ 0x5A17BEEF
    if old_formula_1 >= 0x80000000:
        old_formula_1 -= 0x100000000
    old_formula_2 = ((pid2 * 2654435761) & 0xFFFFFFFF) ^ 0x5A17BEEF
    if old_formula_2 >= 0x80000000:
        old_formula_2 -= 0x100000000
    assert (key1 != old_formula_1) or (key2 != old_formula_2)
    assert key1 != key2

    # 4. Hostile Parse / Bind / Describe / Execute / Close payloads with missing NULs and inflated counts
    hostile_frames = [
        # Unterminated Parse (no NUL)
        b"P" + struct.pack("!I", 4 + 12) + b"stmt_nonul!!",
        # Parse with truncated param OIDs (claims 500 OIDs, provides 0 bytes)
        b"P" + struct.pack("!I", 4 + 10) + b"s1\x00SELECT 1\x00"[:8] + struct.pack("!H", 500),
        # Bind with missing NULs
        b"B" + struct.pack("!I", 4 + 8) + b"nonulbnd",
        # Bind with inflated n_pf = 1000 on 2 remaining bytes
        b"B" + struct.pack("!I", 4 + 6) + b"\x00s0\x00" + struct.pack("!H", 1000),
        # Bind with inflated n_pv = 100 and truncated vlen
        b"B" + struct.pack("!I", 4 + 8) + b"\x00s0\x00" + struct.pack("!HH", 0, 100),
        # Bind with huge vlen = 999999 exceeding body_len
        b"B" + struct.pack("!I", 4 + 12) + b"\x00s0\x00" + struct.pack("!HHi", 0, 1, 999999),
        # Bind with negative invalid vlen = -5
        b"B" + struct.pack("!I", 4 + 12) + b"\x00s0\x00" + struct.pack("!HHi", 0, 1, -5),
        # Unterminated Describe
        b"D" + struct.pack("!I", 4 + 5) + b"Pabcd",
        # Invalid Describe kind 'Z'
        b"D" + struct.pack("!I", 4 + 3) + b"Zp\x00",
        # Truncated Execute (missing 4-byte max_rows)
        b"E" + struct.pack("!I", 4 + 2) + b"p\x00",
        # Unterminated Close
        b"C" + struct.pack("!I", 4 + 4) + b"Sabc",
    ]
    s, _, _ = _handshake_and_get_backend_key(port)
    try:
        # First parse valid statement "s0" so Bind reaches parameter parsing
        valid_p = b"s0\x00SELECT $1\x00" + struct.pack("!H", 0)
        s.sendall(b"P" + struct.pack("!I", 4 + len(valid_p)) + valid_p)
        t, _ = _recv_pg_msg(s)
        assert t == "1"

        for frame in hostile_frames:
            s.sendall(frame + b"S" + struct.pack("!I", 4))
            saw_err = False
            while True:
                mt, _ = _recv_pg_msg(s)
                assert mt, "Server disconnected unexpectedly on hostile frame"
                if mt == "E":
                    saw_err = True
                if mt == "Z":
                    break
            assert saw_err, f"Expected ErrorResponse for hostile frame {frame!r}"
    finally:
        s.close()

    assert proc.poll() is None, "pgwire server crashed during hostile frame test"
    # Fresh legitimate psycopg client still succeeds cleanly
    with psycopg.connect(host="127.0.0.1", port=port, user="warpdb", dbname="warpdb", autocommit=True) as conn:
        with conn.cursor() as cur:
            cur.execute("SELECT 7 * 6")
            assert cur.fetchone() == (42,)


def test_httpfs_crlf_injection_and_secret_redaction(tmp_path: Path) -> None:
    con = warpdb.connect(db_dir=tmp_path / "http_sec")
    try:
        # CR/LF in URL rejected before socket connect
        with pytest.raises(RuntimeError, match="control or newline"):
            con.sql("SELECT * FROM read_parquet('http://127.0.0.1:9/a.parquet\r\nX-Evil: 1')")

        # CR/LF in CREATE SECRET fields rejected
        with pytest.raises(RuntimeError, match="control or newline"):
            con.sql(
                "CREATE SECRET bad1 (TYPE S3, KEY_ID 'AKIA123', SECRET 'my\r\nsecret', "
                "REGION 'us-east-1', ENDPOINT '127.0.0.1:9', USE_SSL false)"
            )
        with pytest.raises(RuntimeError, match="control or newline"):
            con.sql(
                "CREATE SECRET bad2 (TYPE S3, KEY_ID 'AKIA123', SECRET 'oksecret', "
                "REGION 'us-east-1', ENDPOINT '127.0.0.1:9\nEvil: x', USE_SSL false)"
            )
        with pytest.raises(RuntimeError, match="control or newline"):
            con.sql("SET http_ca_bundle = '/tmp/ca\r\n.pem'")

        # Valid secret never leaks in PRAGMA secrets or failed request error messages
        secret_tok = "TOP_SECRET_NEVER_LEAK_998877"
        key_tok = "AKIA_KEY_NEVER_LEAK_112233"
        con.sql(
            f"CREATE SECRET sec_ok (TYPE S3, KEY_ID '{key_tok}', SECRET '{secret_tok}', "
            "REGION 'us-east-1', ENDPOINT '127.0.0.1:1', URL_STYLE 'path', USE_SSL false)"
        )
        sec_rows = con.sql("PRAGMA secrets").fetchall()
        sec_dump = repr(sec_rows)
        assert secret_tok not in sec_dump
        assert key_tok not in sec_dump

        with pytest.raises(RuntimeError) as ei:
            con.sql("SELECT * FROM read_parquet('s3://mybucket/file.parquet')")
        assert secret_tok not in str(ei.value)
        assert key_tok not in str(ei.value)
    finally:
        con.close()


# =========================================================================
# 2. Real Multi-Statement & Multi-Table Transactions (Embedded + pgwire)
# =========================================================================


def test_multitable_transactions_commit_rollback_ddl_wal_and_vacuum(tmp_path: Path) -> None:
    db_dir = tmp_path / "tx_db"
    con = warpdb.connect(db_dir=db_dir)
    try:
        con.sql("CREATE TABLE acct (id INT, bal BIGINT)")
        con.sql("CREATE TABLE ledger (seq INT, note VARCHAR)")
        con.sql("CREATE TABLE archive (k INT)")
        # Small WAL inserts before BEGIN (tests pre-tx WAL preservation across checkpoint + rollback)
        con.sql("INSERT INTO acct VALUES (1, 100), (2, 200)")
        con.sql("INSERT INTO ledger VALUES (1, 'init')")
        con.sql("INSERT INTO archive VALUES (10), (20)")

        # 1. Multi-table rollback across INSERT, UPDATE, DELETE, CREATE TABLE, DROP TABLE, ALTER TABLE
        con.sql("BEGIN")
        con.sql("UPDATE acct SET bal = bal - 50 WHERE id = 1")
        con.sql("UPDATE acct SET bal = bal + 50 WHERE id = 2")
        con.sql("INSERT INTO ledger VALUES (2, 'transfer_50')")
        con.sql("DELETE FROM archive WHERE k = 10")
        con.sql("CREATE TABLE tx_temp (x INT)")
        con.sql("INSERT INTO tx_temp VALUES (999)")
        con.sql("ALTER TABLE ledger ADD COLUMN extra INT DEFAULT 7")
        # VACUUM must be rejected inside active transaction
        with pytest.raises(RuntimeError, match="VACUUM cannot run inside a transaction block"):
            con.sql("VACUUM acct")
        # Changes visible inside transaction before rollback
        assert con.sql("SELECT id, bal FROM acct ORDER BY id").fetchall() == [(1, 50), (2, 250)]
        assert con.sql("SELECT COUNT(*) FROM tx_temp").fetchone() == (1,)

        con.sql("ROLLBACK")

        # All tables & schemas reverted cleanly
        assert con.sql("SELECT id, bal FROM acct ORDER BY id").fetchall() == [(1, 100), (2, 200)]
        assert con.sql("SELECT seq, note FROM ledger ORDER BY seq").fetchall() == [(1, "init")]
        assert [r[1] for r in con.sql("PRAGMA table_info('ledger')").fetchall()] == ["seq", "note"]
        assert con.sql("SELECT k FROM archive ORDER BY k").fetchall() == [(10,), (20,)]
        with pytest.raises(RuntimeError):
            con.sql("SELECT * FROM tx_temp")

        # 2. DROP TABLE + RENAME TABLE rollback
        con.sql("BEGIN")
        con.sql("DROP TABLE archive")
        con.sql("ALTER TABLE ledger RENAME TO ledger_renamed")
        con.sql("INSERT INTO ledger_renamed VALUES (9, 'temp_after_rename')")
        con.sql("ROLLBACK")
        assert con.sql("SELECT k FROM archive ORDER BY k").fetchall() == [(10,), (20,)]
        assert con.sql("SELECT seq, note FROM ledger ORDER BY seq").fetchall() == [(1, "init")]
        with pytest.raises(RuntimeError):
            con.sql("SELECT * FROM ledger_renamed")

        # 3. Multi-table COMMIT persists across reopen
        con.sql("BEGIN")
        con.sql("UPDATE acct SET bal = 75 WHERE id = 1")
        con.sql("UPDATE acct SET bal = 225 WHERE id = 2")
        con.sql("INSERT INTO ledger VALUES (2, 'committed_25')")
        con.sql("COMMIT")
    finally:
        con.close()

    # Reopen from disk and confirm committed state + test uncommitted auto-rollback on close()
    con2 = warpdb.connect(db_dir=db_dir)
    try:
        assert con2.sql("SELECT id, bal FROM acct ORDER BY id").fetchall() == [(1, 75), (2, 225)]
        assert con2.sql("SELECT seq, note FROM ledger ORDER BY seq").fetchall() == [(1, "init"), (2, "committed_25")]
        con2.sql("BEGIN")
        con2.sql("INSERT INTO acct VALUES (3, 9999)")
        # Close WITHOUT commit -> must auto-rollback!
    finally:
        con2.close()

    con3 = warpdb.connect(db_dir=db_dir)
    try:
        assert con3.sql("SELECT id, bal FROM acct ORDER BY id").fetchall() == [(1, 75), (2, 225)]
    finally:
        con3.close()


def test_pgwire_real_transactions_and_exact_rowcount(locked_pgwire_server) -> None:
    psycopg = pytest.importorskip("psycopg")
    port, _, _ = locked_pgwire_server

    with psycopg.connect(host="127.0.0.1", port=port, user="warpdb", dbname="warpdb", autocommit=True) as conn:
        with conn.cursor() as cur:
            cur.execute("CREATE TABLE bank_a (id INT, bal BIGINT)")
            cur.execute("CREATE TABLE bank_b (id INT, bal BIGINT)")
            cur.execute("INSERT INTO bank_a VALUES (1, 500), (2, 300)")
            assert cur.rowcount == 2
            cur.execute("INSERT INTO bank_b VALUES (1, 100)")
            assert cur.rowcount == 1

    # Explicit rollback via psycopg autocommit=False
    with psycopg.connect(host="127.0.0.1", port=port, user="warpdb", dbname="warpdb", autocommit=False) as conn:
        with conn.cursor() as cur:
            cur.execute("UPDATE bank_a SET bal = 0 WHERE id = 1")
            assert cur.rowcount == 1
            cur.execute("UPDATE bank_b SET bal = 600 WHERE id = 1")
            assert cur.rowcount == 1
        conn.rollback()

    with psycopg.connect(host="127.0.0.1", port=port, user="warpdb", dbname="warpdb", autocommit=False) as conn:
        with conn.cursor() as cur:
            cur.execute("SELECT id, bal FROM bank_a ORDER BY id")
            assert cur.fetchall() == [(1, 500), (2, 300)]
            cur.execute("SELECT id, bal FROM bank_b ORDER BY id")
            assert cur.fetchall() == [(1, 100)]
            # Now commit a transfer
            cur.execute("UPDATE bank_a SET bal = 400 WHERE id = 1")
            cur.execute("UPDATE bank_b SET bal = 200 WHERE id = 1")
        conn.commit()

    with psycopg.connect(host="127.0.0.1", port=port, user="warpdb", dbname="warpdb", autocommit=True) as conn:
        with conn.cursor() as cur:
            cur.execute("SELECT bal FROM bank_a WHERE id = 1")
            assert cur.fetchone() == (400,)
            cur.execute("SELECT bal FROM bank_b WHERE id = 1")
            assert cur.fetchone() == (200,)
            cur.execute("DELETE FROM bank_a WHERE id = 2")
            assert cur.rowcount == 1


# =========================================================================
# 3. PEP 249 Python DB-API 2.0
# =========================================================================


def test_pep249_dbapi_compliance(tmp_path: Path) -> None:
    assert warpdb.apilevel == "2.0"
    assert warpdb.threadsafety == 1
    assert warpdb.paramstyle == "qmark"

    # Exception hierarchy
    assert issubclass(warpdb.InterfaceError, warpdb.Error)
    assert issubclass(warpdb.DatabaseError, warpdb.Error)
    assert issubclass(warpdb.DataError, warpdb.DatabaseError)
    assert issubclass(warpdb.OperationalError, warpdb.DatabaseError)
    assert issubclass(warpdb.IntegrityError, warpdb.DatabaseError)
    assert issubclass(warpdb.InternalError, warpdb.DatabaseError)
    assert issubclass(warpdb.ProgrammingError, warpdb.DatabaseError)
    assert issubclass(warpdb.NotSupportedError, warpdb.DatabaseError)

    # Type constructors
    assert warpdb.Date(2026, 6, 15) == datetime.date(2026, 6, 15)
    assert warpdb.Time(12, 30, 45) == datetime.time(12, 30, 45)
    assert warpdb.Timestamp(2026, 6, 15, 12, 30, 45) == datetime.datetime(2026, 6, 15, 12, 30, 45)
    assert warpdb.Binary("abc") == b"abc"

    con = warpdb.connect(db_dir=tmp_path / "dbapi_db")
    try:
        cur = con.cursor()
        cur.execute("CREATE TABLE users (id INT NOT NULL, name VARCHAR, score DOUBLE)")
        assert cur.description is None
        assert cur.rowcount == -1

        # INSERT + executemany with qmark `?` and literal `?` inside quotes
        cur.execute("INSERT INTO users VALUES (1, 'alice?', 10.5), (2, 'bob', 20.0), (3, 'carol', 30.5)")
        assert cur.rowcount == 3

        # Parameterized query with `?`, `%s`, and `$1`
        cur.execute("SELECT id, name, score FROM users WHERE id >= ? AND name <> 'nobody?' ORDER BY id", [2])
        assert cur.rowcount == 2
        assert cur.description is not None
        assert [d[0] for d in cur.description] == ["id", "name", "score"]
        assert cur.description[0][1] == warpdb.NUMBER
        assert cur.description[1][1] == warpdb.STRING
        assert cur.fetchone() == (2, "bob", 20.0)
        cur.arraysize = 5
        assert cur.fetchmany() == [(3, "carol", 30.5)]
        assert cur.fetchone() is None

        # %s placeholder and iteration
        cur.execute("SELECT id, name FROM users WHERE score > %s ORDER BY id", (15.0,))
        assert list(cur) == [(2, "bob"), (3, "carol")]

        # con.execute() convenience + executemany on parameterized SELECT
        res_cur = con.execute("SELECT name FROM users WHERE id = $1", [1])
        assert res_cur.fetchall() == [("alice?",)]

        # DB-API transaction helpers commit() / rollback() (including safe no-op outside tx)
        con.commit()
        con.rollback()
        con.begin()
        cur.execute("DELETE FROM users WHERE id = 1")
        assert cur.rowcount == 1
        con.rollback()
        assert con.execute("SELECT COUNT(*) FROM users").fetchone() == (3,)

        # IntegrityError on NOT NULL violation & ProgrammingError on bad SQL
        with pytest.raises(warpdb.IntegrityError):
            cur.execute("INSERT INTO users VALUES (NULL, 'bad', 0.0)")
        with pytest.raises(warpdb.ProgrammingError):
            cur.execute("SELECT * FROM nonexistent_table_xyz")

        cur.close()
        with pytest.raises(warpdb.InterfaceError):
            cur.execute("SELECT 1")
    finally:
        con.close()


# =========================================================================
# 4. Composable Lazy WarpRelation
# =========================================================================


def test_lazy_warp_relation_end_to_end(tmp_path: Path) -> None:
    pq_path = tmp_path / "orders.parquet"
    csv_path = tmp_path / "customers.csv"
    tbl_orders = pa.table(
        {
            "oid": pa.array([1, 2, 3, 4, 5, 6], type=pa.int64()),
            "cid": pa.array([10, 20, 10, 30, 20, 10], type=pa.int64()),
            "amt": pa.array([100.0, 50.0, 200.0, 75.0, 150.0, 25.0], type=pa.float64()),
        }
    )
    pq.write_table(tbl_orders, pq_path)
    csv_path.write_text("cid,tier\n10,gold\n20,silver\n30,bronze\n", encoding="utf-8")

    con = warpdb.connect(db_dir=tmp_path / "rel_db")
    try:
        # Laziness check: constructing an invalid filter does NOT execute or throw until materialized
        bad_rel = con.from_parquet(pq_path).filter("nonexistent_col > 10")
        assert "nonexistent_col" in bad_rel.sql_query()
        with pytest.raises(RuntimeError):
            bad_rel.fetchall()

        orders = con.from_parquet(pq_path).alias("o")
        custs = con.from_csv(csv_path).alias("c")

        joined = (
            orders.filter("amt >= 50.0")
            .alias("o")
            .join(custs, "o.cid = c.cid", how="inner")
            .project("tier", "amt")
            .aggregate("tier, COUNT(*) AS cnt, SUM(amt) AS total", "tier")
            .order("total DESC")
            .limit(2)
        )
        assert "GROUP BY" in joined.sql_query()
        plan_txt = joined.explain()
        assert len(plan_txt) > 0
        assert joined.count() == 2

        rows = joined.fetchall()
        assert rows == [("gold", 2, 300.0), ("silver", 2, 200.0)]
        assert joined.fetchone() == ("gold", 2, 300.0)
        assert joined.arrow().num_rows == 2
        assert joined.pl().height == 2
        if importlib.util.find_spec("pandas") is not None:
            assert len(joined.df()) == 2

        # from_arrow + distinct + create + table()
        arr_rel = con.from_arrow({"x": [3, 1, 2, 1, 3]})
        assert arr_rel.distinct().order("x ASC").fetchall() == [(1,), (2,), (3,)]
        arr_rel.distinct().create("uniq_x")
        assert con.table("uniq_x").order("x DESC").fetchall() == [(3,), (2,), (1,)]

        # to_parquet round-trip
        out_pq = tmp_path / "rel_out.parquet"
        joined.to_parquet(out_pq)
        assert con.from_parquet(out_pq).order("total DESC").fetchall() == rows
    finally:
        con.close()


# =========================================================================
# 5. Concurrent Multi-Session MVCC Stress Test
# =========================================================================


def test_concurrent_mvcc_writer_and_readers_stress(tmp_path: Path) -> None:
    db_dir = tmp_path / "mvcc_stress"
    setup_con = warpdb.connect(db_dir=db_dir)
    try:
        setup_con.sql("CREATE TABLE events (id BIGINT, bucket INT, val DOUBLE)")
        vals = ",".join(f"({i}, {i % 8}, {float(i) * 1.5})" for i in range(1, 201))
        setup_con.sql(f"INSERT INTO events VALUES {vals}")
        setup_con.sql("CHECKPOINT")
    finally:
        setup_con.close()

    errors: List[Exception] = []
    reader_obs: List[int] = []
    obs_lock = threading.Lock()
    stop_evt = threading.Event()

    def writer_fn() -> None:
        con = warpdb.connect(db_dir=db_dir)
        try:
            next_id = 1000
            for step in range(15):
                # Committed transaction: insert 2 rows
                con.sql("BEGIN")
                con.sql(f"INSERT INTO events VALUES ({next_id}, {step % 8}, 10.0), ({next_id + 1}, {step % 8}, 20.0)")
                con.sql("COMMIT")
                next_id += 2
                # Rolled-back transaction: insert bogus rows that must never survive
                con.sql("BEGIN")
                con.sql(f"INSERT INTO events VALUES ({next_id + 50000}, 99, -9999.0)")
                con.sql("ROLLBACK")
                if step % 5 == 4:
                    con.sql("CHECKPOINT")
        except Exception as exc:
            errors.append(exc)
        finally:
            con.close()
            stop_evt.set()

    def reader_fn() -> None:
        con = warpdb.connect(db_dir=db_dir)
        try:
            local_ok = 0
            for _ in range(25):
                cnt = con.sql("SELECT COUNT(*) FROM events").fetchone()[0]
                assert 200 <= cnt <= 230 and (cnt - 200) % 2 == 0, f"Non-atomic row count snapshot: {cnt}"
                grp_rows = con.sql("SELECT bucket, SUM(val) FROM events GROUP BY bucket ORDER BY bucket").fetchall()
                buckets = [r[0] for r in grp_rows]
                assert buckets == list(range(8)), f"Unexpected buckets (rolled-back tx leaked?): {buckets}"
                assert all(r[1] > 0.0 for r in grp_rows), f"Corrupt bucket sum: {grp_rows}"
                local_ok += 1
                if stop_evt.is_set() and local_ok >= 10:
                    break
            with obs_lock:
                reader_obs.append(local_ok)
        except Exception as exc:
            errors.append(exc)
        finally:
            con.close()

    w_th = threading.Thread(target=writer_fn)
    r_ths = [threading.Thread(target=reader_fn) for _ in range(4)]
    w_th.start()
    for t in r_ths:
        t.start()
    w_th.join(timeout=60.0)
    for t in r_ths:
        t.join(timeout=60.0)

    assert not w_th.is_alive(), "Writer thread deadlocked"
    for t in r_ths:
        assert not t.is_alive(), "Reader thread deadlocked"
    assert not errors, f"Concurrent MVCC errors: {errors}"
    assert len(reader_obs) == 4 and all(n >= 10 for n in reader_obs)

    # Verify exact final committed state (200 initial + 15 * 2 = 230; 0 rolled-back bucket=99 rows)
    verify_con = warpdb.connect(db_dir=db_dir)
    try:
        assert verify_con.sql("SELECT COUNT(*) FROM events").fetchone() == (230,)
        assert verify_con.sql("SELECT COUNT(*) FROM events WHERE bucket = 99").fetchone() == (0,)
        exp_by_bucket = {b: 0.0 for b in range(8)}
        for i in range(1, 201):
            exp_by_bucket[i % 8] += float(i) * 1.5
        for step in range(15):
            exp_by_bucket[step % 8] += 30.0
        got_by_bucket = verify_con.sql("SELECT bucket, SUM(val) FROM events GROUP BY bucket ORDER BY bucket").fetchall()
        assert len(got_by_bucket) == 8
        for b, s in got_by_bucket:
            assert abs(s - exp_by_bucket[b]) < 1e-6, f"Bucket {b} sum mismatch: {s} vs {exp_by_bucket[b]}"
    finally:
        verify_con.close()


def test_version_1_0_0_consistency(tmp_path: Path) -> None:
    ver = warpdb.__version__
    assert ver == "2.11.0"
    con = warpdb.connect(db_dir=tmp_path / "ver_db")
    try:
        assert con.sql("PRAGMA version").fetchall() == [(ver,)]
    finally:
        con.close()
    p = subprocess.run([str(CLI_BIN), "--version"], capture_output=True, text=True, check=True)
    assert ver in p.stdout
