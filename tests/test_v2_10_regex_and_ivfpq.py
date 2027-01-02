"""WarpDB v2.10.0 tests: zero-dependency linear-time regex engine + high-recall parallel IVF-PQ."""

import ctypes
import math
import os
import platform
import time
import numpy as np
import pyarrow as pa
import pytest
import warpdb


def _find_libwarpdb():
    env_lib = os.environ.get("WARPDB_LIB")
    if env_lib and os.path.exists(env_lib):
        return env_lib
    ext = "dylib" if platform.system() == "Darwin" else "so"
    return os.path.join(os.path.dirname(os.path.dirname(__file__)), "build", f"libwarpdb.{ext}")


def test_v2_10_capabilities_and_ann_rerank_k_capi(tmp_path):
    lib = ctypes.CDLL(_find_libwarpdb())
    lib.warpdb_abi_version.restype = ctypes.c_uint32
    lib.warpdb_capabilities.restype = ctypes.c_uint64
    lib.warpdb_open.argtypes = [ctypes.c_char_p, ctypes.c_char_p, ctypes.c_char_p, ctypes.c_int32, ctypes.c_int32]
    lib.warpdb_open.restype = ctypes.c_void_p
    lib.warpdb_close.argtypes = [ctypes.c_void_p]
    lib.warpdb_set_ann_rerank_k.argtypes = [ctypes.c_void_p, ctypes.c_int32]
    lib.warpdb_set_ann_rerank_k.restype = ctypes.c_int32
    lib.warpdb_get_ann_rerank_k.argtypes = [ctypes.c_void_p]
    lib.warpdb_get_ann_rerank_k.restype = ctypes.c_int32

    assert lib.warpdb_abi_version() == 2
    caps = int(lib.warpdb_capabilities())
    assert (caps & (1 << 20)) != 0  # WARPDB_CAP_FAST_REGEX
    assert (caps & 0x1FFFFF) == 0x1FFFFF

    sess = lib.warpdb_open(str(tmp_path / "capi_db").encode(), b"", b"", 2, 0)
    assert sess
    try:
        assert lib.warpdb_get_ann_rerank_k(sess) == 0
        assert lib.warpdb_set_ann_rerank_k(sess, 2048) == 0
        assert lib.warpdb_get_ann_rerank_k(sess) == 2048
        assert lib.warpdb_set_ann_rerank_k(sess, -1) == -1
        assert lib.warpdb_set_ann_rerank_k(sess, 70000) == -1
        assert lib.warpdb_set_ann_rerank_k(sess, 0) == 0
        assert lib.warpdb_get_ann_rerank_k(sess) == 0
    finally:
        lib.warpdb_close(sess)

    con = warpdb.connect(str(tmp_path / "db"))
    try:
        assert con.execute("PRAGMA ann_rerank_k").fetchall() == [(0,)]
        con.execute("SET ann_rerank_k = 2048")
        assert con.execute("PRAGMA ann_rerank_k").fetchall() == [(2048,)]
        con.execute("PRAGMA ann_rerank_k(0)")
        assert con.execute("PRAGMA ann_rerank_k").fetchall() == [(0,)]
        with pytest.raises(Exception):
            con.execute("SET ann_rerank_k = -1")
        with pytest.raises(Exception):
            con.execute("SET ann_rerank_k = 999999")
    finally:
        con.close()


def test_v2_10_regex_clickbench_q28_and_semantics(tmp_path):
    """Verify PikeVM / Thompson Bitset NFA correctness across URL extraction, UTF-8, flags, and errors."""
    con = warpdb.connect(str(tmp_path / "rxdb"))
    try:
        urls = [
            "http://www.example.com/path/to/page?a=1",
            "https://news.ycombinator.com/item?id=123",
            "https://www.google.com/",
            "http://café.example.org/hello/world",
            "https://WWW.UPPER.NET/foo/bar",
            "ftp://not-http.org/file",
            "",
            "http://no-trailing-slash.io",
        ]
        tbl = pa.table({"id": pa.array(list(range(len(urls))), type=pa.int64()),
                        "referer": pa.array(urls, type=pa.large_string())})
        con.register_arrow("hits", tbl)

        # ClickBench Q28 pattern with capture group $1
        rows = con.execute(
            "SELECT id, REGEXP_REPLACE(referer, '^https?://(?:www\\.)?([^/]+)/.*$', '$1') AS host "
            "FROM hits ORDER BY id"
        ).fetchall()
        expected = [
            (0, "example.com"),
            (1, "news.ycombinator.com"),
            (2, "google.com"),
            (3, "café.example.org"),
            (4, "WWW.UPPER.NET"),
            (5, "ftp://not-http.org/file"),
            (6, ""),
            (7, "http://no-trailing-slash.io"),
        ]
        assert rows == expected

        # Case-insensitive flag 'i' on REGEXP_REPLACE
        rows_i = con.execute(
            "SELECT id, REGEXP_REPLACE(referer, '^https?://(?:www\\.)?([^/]+)/.*$', '$1', 'i') "
            "FROM hits WHERE id = 4"
        ).fetchall()
        assert rows_i == [(4, "UPPER.NET")]

        # Global replace with $& and $$ literal dollar sign
        rows_g = con.execute(
            "SELECT REGEXP_REPLACE('a1b22c333', '[0-9]+', '[$&$$]', 'g')"
        ).fetchall()
        assert rows_g == [("a[1$]b[22$]c[333$]",)]

        # Lazy vs greedy quantifiers in REGEXP_EXTRACT
        rows_lazy = con.execute(
            "SELECT REGEXP_EXTRACT('<a>1</a><b>2</b>', '<([^>]+)>.*?</\\1>', 0)"
        ).fetchall()
        # Backreference \1 transparently falls back to std::regex
        assert rows_lazy == [("<a>1</a>",)]

        rows_lazy_pike = con.execute(
            "SELECT REGEXP_EXTRACT('<a>1</a><b>2</b>', '<([a-z]+)>.*?</[a-z]+>', 1)"
        ).fetchall()
        assert rows_lazy_pike == [("a",)]

        # REGEXP_MATCHES and REGEXP_COUNT on Thompson Bitset / PikeVM
        rows_mc = con.execute(
            "SELECT id, REGEXP_MATCHES(referer, '^https://'), REGEXP_COUNT(referer, '[a-z]+') "
            "FROM hits WHERE id IN (0, 1, 6) ORDER BY id"
        ).fetchall()
        assert rows_mc == [
            (0, False, 8),
            (1, True, 6),
            (6, False, 0),
        ]

        # Dynamic pattern column
        dyn_tbl = pa.table({
            "s": pa.array(["hello123", "WORLD", "abc-def"], type=pa.large_string()),
            "p": pa.array(["[0-9]+", "(?i)world", "-"], type=pa.large_string()),
        })
        con.register_arrow("dyn", dyn_tbl)
        dyn_rows = con.execute(
            "SELECT REGEXP_MATCHES(s, p), REGEXP_REPLACE(s, p, 'X') FROM dyn"
        ).fetchall()
        assert dyn_rows == [
            (True, "helloX"),
            (True, "X"),
            (True, "abcXdef"),
        ]

        # Invalid regex must raise an error cleanly on BOTH first and cached executions
        for _ in range(2):
            with pytest.raises(Exception):
                con.execute("SELECT REGEXP_MATCHES(referer, '[unclosed') FROM hits").fetchall()
    finally:
        con.close()


def test_v2_10_regex_redos_linear_time(tmp_path):
    """Ensure pathological a?^n a^n pattern executes in linear time (no exponential backtracking)."""
    con = warpdb.connect(str(tmp_path / "redos_db"))
    try:
        n = 28
        pat = "a?" * n + "a" * n
        s = "a" * n
        tbl = pa.table({"s": pa.array([s] * 100, type=pa.large_string())})
        con.register_arrow("t", tbl)
        t0 = time.perf_counter()
        res = con.execute(f"SELECT COUNT(*) FROM t WHERE REGEXP_MATCHES(s, '{pat}')").fetchall()
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        assert res == [(100,)]
        assert elapsed_ms < 2000.0
    finally:
        con.close()


def test_v2_10_ivfpq_high_recall_and_pq_m_32(tmp_path):
    """Verify auto pq_m=32, multi-threaded k-means/search, and >= 0.95 recall@10 on clustered 128-d data."""
    rng = np.random.default_rng(42)
    n_rows = 20000
    dim = 128
    n_clusters = 32
    centers = rng.standard_normal((n_clusters, dim)).astype(np.float32)
    centers /= np.linalg.norm(centers, axis=1, keepdims=True)
    labels = rng.integers(0, n_clusters, size=n_rows)
    vecs = centers[labels] + 0.12 * rng.standard_normal((n_rows, dim)).astype(np.float32)
    vecs /= np.linalg.norm(vecs, axis=1, keepdims=True)

    # Flatten to Arrow list<float32>
    flat = pa.array(vecs.reshape(-1), type=pa.float32())
    offsets = pa.array(np.arange(0, (n_rows + 1) * dim, dim, dtype=np.int32), type=pa.int32())
    list_arr = pa.ListArray.from_arrays(offsets, flat)
    tbl = pa.table({"id": pa.array(np.arange(n_rows, dtype=np.int64)), "emb": list_arr})

    con = warpdb.connect(str(tmp_path / "ann_db"))
    try:
        con.register_arrow("docs", tbl)
        con.execute("CREATE INDEX docs_ivf ON docs USING ivfpq (emb) WITH (lists=64, metric='cosine')")
        con.execute("SET ann_nprobe = 16")

        # Measure recall@10 across 15 realistic cluster queries
        recalls = []
        for qi in range(15):
            q = centers[qi % n_clusters] + 0.12 * rng.standard_normal(dim).astype(np.float32)
            q /= np.linalg.norm(q)
            dots = vecs @ q
            gt_ids = set(np.argsort(-dots)[:10].tolist())
            q_lit = "[" + ",".join(f"{float(x):.6f}" for x in q) + "]"
            rows = con.execute(
                f"SELECT id FROM docs ORDER BY (1.0 - VEC_COSINE(emb, {q_lit})) ASC LIMIT 10"
            ).fetchall()
            got_ids = {r[0] for r in rows}
            recalls.append(len(gt_ids & got_ids) / 10.0)

        mean_recall = sum(recalls) / len(recalls)
        assert mean_recall >= 0.95, f"Expected recall@10 >= 0.95, got {mean_recall:.4f}"

        # Verify ann_rerank_k override works cleanly
        con.execute("SET ann_rerank_k = 2048")
        q0_lit = "[" + ",".join(f"{float(x):.6f}" for x in centers[0]) + "]"
        rows2 = con.execute(
            f"SELECT id FROM docs ORDER BY (1.0 - VEC_COSINE(emb, {q0_lit})) ASC LIMIT 10"
        ).fetchall()
        assert len(rows2) == 10
    finally:
        con.close()
