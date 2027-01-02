"""WarpDB v2.11.0 tests: FIXED_VEC quantized vectors, native UPSERT, WFTS0001 BM25F, retrieval TVFs, and adaptive fusion."""

import base64
import ctypes
import json
import math
from pathlib import Path

import numpy as np
import pyarrow as pa
import pytest

import warpdb
from warpdb.native import native_lib_path


def test_v2_11_capabilities_and_abi_v2() -> None:
    lib = ctypes.CDLL(str(native_lib_path()))
    lib.warpdb_abi_version.restype = ctypes.c_uint32
    lib.warpdb_capabilities.restype = ctypes.c_uint64
    assert int(lib.warpdb_abi_version()) == 2
    caps = int(lib.warpdb_capabilities())
    assert (caps & (1 << 21)) != 0  # WARPDB_CAP_UPSERT
    assert (caps & (1 << 22)) != 0  # WARPDB_CAP_FTS_BM25
    assert (caps & (1 << 23)) != 0  # WARPDB_CAP_VEC_QUANT
    assert (caps & (1 << 24)) != 0  # WARPDB_CAP_HYBRID_RRF
    assert (caps & 0x1FFFFFF) == 0x1FFFFFF


def test_fixed_vec_types_wal_v2_and_options_json_params(tmp_path: Path) -> None:
    db = tmp_path / "vec_db"
    with warpdb.connect(str(db)) as con:
        con.sql(
            "CREATE TABLE emb ("
            "  id INT, "
            "  v32 VECTOR(16), "
            "  v16 VECTOR_F16(16), "
            "  vq8 VECTOR_Q8(16), "
            "  vb1 VECTOR_B1(16)"
            ")"
        )

        rng = np.random.default_rng(42)
        vecs = rng.normal(size=(8, 16)).astype(np.float32)
        vecs /= np.linalg.norm(vecs, axis=1, keepdims=True)

        # Row 0..3 via raw options_json JSON float array param + compact base64 F32 param
        for i in range(4):
            vlist = [float(x) for x in vecs[i]]
            b64_f32 = base64.b64encode(vecs[i].tobytes()).decode()
            opts_json = json.dumps({
                "params": {
                    "1": i,
                    "2": vlist,
                    "3": {"__warp_type__": "vec_f32_b64", "b64": b64_f32},
                }
            }).encode()
            r = con._lib.warpdb_execute(con._sess, b"INSERT INTO emb VALUES ($1, $2, $3, $2, $3)", opts_json)
            assert r, "options_json vector INSERT failed"
            con._lib.warpdb_result_free(r)

        # Checkpoint to test WAL v2 -> segment persistence, then add rows 4..7 into live WAL v2
        con.sql("CHECKPOINT")
        for i in range(4, 8):
            vlist = [float(x) for x in vecs[i]]
            opts_json = json.dumps({"params": {"1": i, "2": vlist}}).encode()
            r = con._lib.warpdb_execute(con._sess, b"INSERT INTO emb VALUES ($1, $2, $2, $2, $2)", opts_json)
            assert r, "WAL v2 vector INSERT failed"
            con._lib.warpdb_result_free(r)

        # Query using vec_search across F32, F16, Q8_0, and B1 against vecs[6] (lives in WAL v2!)
        q = [float(x) for x in vecs[6]]
        for col in ("v32", "v16", "vq8", "vb1"):
            rows = con.sql(
                f"SELECT id, vec_score FROM vec_search(emb, $1, 3, col => '{col}', metric => 'cosine')",
                params={1: q},
            ).fetchall()
            assert len(rows) == 3
            assert rows[0][0] == 6, f"col={col} expected id=6, got {rows[0][0]}"
            assert rows[0][1] > 0.90, f"col={col} expected high cosine, got {rows[0][1]}"


def test_arrow_b1_128_192_precedence_no_uuid_inet_collision(tmp_path: Path) -> None:
    """Verify w:16 B1 (128-bit) and w:32 B1 (192-bit) with warpdb.vec_b1 metadata never collide with UUID/INET."""
    db = tmp_path / "arrow_b1"
    with warpdb.connect(str(db)) as con:
        con.sql("CREATE TABLE b1_tbl (id INT, b128 VECTOR_B1(128), b192 VECTOR_B1(192))")
        v128 = [1.0 if (i % 2 == 0) else -1.0 for i in range(128)]
        v192 = [1.0 if (i % 3 == 0) else -1.0 for i in range(192)]
        con.sql(f"INSERT INTO b1_tbl VALUES (1, {v128}, {v192})")
        con.sql("CHECKPOINT")

        # Export through Arrow C Data Interface and verify extension metadata is preserved
        tbl = con.sql("SELECT id, b128, b192 FROM b1_tbl").arrow()
        assert tbl.num_rows == 1
        f128 = tbl.schema.field("b128")
        f192 = tbl.schema.field("b192")
        assert pa.types.is_fixed_size_binary(f128.type)
        assert f128.type.byte_width == 16
        assert f128.metadata.get(b"ARROW:extension:name") == b"warpdb.vec_b1"
        assert pa.types.is_fixed_size_binary(f192.type)
        assert f192.type.byte_width == 32  # align2(ceil(192/64)=3) = 4 u64 words = 32 bytes (16B aligned)
        assert f192.metadata.get(b"ARROW:extension:name") == b"warpdb.vec_b1"

        # Re-ingest Arrow table back into WarpDB and verify vec_search still scores bit-exact 1.0!
        con.register("b1_roundtrip", tbl)
        rows = con.sql(f"SELECT id, vec_score FROM vec_search(b1_roundtrip, {v128}, 1, col => 'b128')").fetchall()
        assert len(rows) == 1
        assert rows[0][0] == 1
        assert abs(rows[0][1] - 1.0) < 1e-6


def test_upsert_do_nothing_do_update_where_and_rollback(tmp_path: Path) -> None:
    db = tmp_path / "upsert_db"
    with warpdb.connect(str(db)) as con:
        con.sql("CREATE TABLE kv (k VARCHAR, v INT, tag VARCHAR, emb VECTOR_Q8(8))")
        v0 = [1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
        v1 = [0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
        con.sql(f"INSERT INTO kv VALUES ('a', 10, 'init', {v0}), ('b', 20, 'init', {v0})")
        con.sql("CHECKPOINT")

        # 1. DO NOTHING: skips 'a', inserts 'c', keeps first intra-batch dup 'd', allows NULL keys
        con.sql(
            f"INSERT INTO kv VALUES "
            f"('a', 99, 'dup', {v1}), "
            f"('c', 30, 'new', {v1}), "
            f"('d', 40, 'first', {v1}), "
            f"('d', 41, 'second', {v1}), "
            f"(NULL, 50, 'n1', {v0}), "
            f"(NULL, 51, 'n2', {v0}) "
            f"ON CONFLICT (k) DO NOTHING"
        )
        rows = con.sql("SELECT k, v, tag FROM kv ORDER BY v").fetchall()
        assert rows == [
            ("a", 10, "init"),
            ("b", 20, "init"),
            ("c", 30, "new"),
            ("d", 40, "first"),
            (None, 50, "n1"),
            (None, 51, "n2"),
        ]

        # 2. DO UPDATE with target + EXCLUDED + WHERE guard + FIXED_VEC overwrite
        con.sql(
            f"INSERT INTO kv VALUES "
            f"('a', 5, 'bumped', {v1}), "
            f"('b', 1, 'skip_me', {v1}), "
            f"('e', 60, 'fresh', {v1}) "
            f"ON CONFLICT (k) DO UPDATE SET "
            f"  v = kv.v + EXCLUDED.v, "
            f"  tag = EXCLUDED.tag, "
            f"  emb = EXCLUDED.emb "
            f"WHERE EXCLUDED.v >= 5"
        )
        rows2 = con.sql("SELECT k, v, tag FROM kv WHERE k IS NOT NULL ORDER BY k").fetchall()
        assert rows2 == [
            ("a", 15, "bumped"),
            ("b", 20, "init"),      # skipped by WHERE EXCLUDED.v >= 5
            ("c", 30, "new"),
            ("d", 40, "first"),
            ("e", 60, "fresh"),
        ]
        # Verify 'a' vector was overwritten to v1
        top_v1 = con.sql(f"SELECT k FROM vec_search(kv, {v1}, 5, col => 'emb') WHERE k = 'a'").fetchall()
        assert top_v1 == [("a",)]

        # 3. Intra-batch duplicate on DO UPDATE must raise PostgreSQL error
        with pytest.raises(Exception, match="cannot affect row a second time"):
            con.sql(
                f"INSERT INTO kv VALUES ('z', 1, 'x', {v0}), ('z', 2, 'y', {v1}) "
                f"ON CONFLICT (k) DO UPDATE SET v = EXCLUDED.v"
            )

        # 4. Keyed point UPDATE fast path (both segment and WAL rows, including FIXED_VEC)
        con.sql(f"UPDATE kv SET v = 777, emb = {v0} WHERE k = 'e'")
        assert con.sql("SELECT v FROM kv WHERE k = 'e'").fetchall() == [(777,)]

        # 5. Transactional ROLLBACK restores exact state before UPSERT
        con.sql("BEGIN")
        con.sql(
            f"INSERT INTO kv VALUES ('a', 999, 'rolled_back', {v0}) "
            f"ON CONFLICT (k) DO UPDATE SET v = EXCLUDED.v, tag = EXCLUDED.tag"
        )
        assert con.sql("SELECT v, tag FROM kv WHERE k = 'a'").fetchall() == [(999, "rolled_back")]
        con.sql("ROLLBACK")
        assert con.sql("SELECT v, tag FROM kv WHERE k = 'a'").fetchall() == [(15, "bumped")]


def test_wfts0001_bm25f_tech_code_wal_merge_and_reindex(tmp_path: Path) -> None:
    db = tmp_path / "fts_db"
    with warpdb.connect(str(db)) as con:
        con.sql(
            "CREATE TABLE docs ("
            "  id INT, "
            "  collection VARCHAR, "
            "  title VARCHAR, "
            "  symbols VARCHAR, "
            "  body VARCHAR, "
            "  path_penalty DOUBLE"
            ")"
        )
        con.sql(
            "INSERT INTO docs VALUES "
            "(1, 'code', 'FSST String Codec', 'fsst_decode_single_from_mem WFST0001', "
            "'Zero-copy single-row FSST decoding from mmap without row-group decompression.', 1.0), "
            "(2, 'code', 'NVFP4 Tensor Quantization', 'nvfp4 q1.15 sl2z CamelCaseKernel', "
            "'Blackwell sm_121 NVFP4 q1.15 micro-kernel benchmark notes and latency report.', 1.0), "
            "(3, 'archive', 'Old Archive FSST Notes', 'fsst_decode_single_from_mem', "
            "'Deprecated archive copy of FSST decoding notes from an older release.', 0.3), "
            "(4, 'notes', 'Exact Phrase Proximity Check', 'block_max_wand', "
            "'The block max wand algorithm skips inverted blocks quickly during bm25f ranking.', 1.0)"
        )
        con.sql(
            "CREATE INDEX idx_docs_fts ON docs USING fts (title, symbols, body) "
            "WITH (tokenizer='tech_code', weights='4.0,3.5,1.0', k1=1.2, b=0.65, stemmer='light', positions=true)"
        )

        # 1. Dual-channel tech_code exact compound + camelCase/snake_case sub-tokens
        r1 = con.sql(
            "SELECT id, bm25_score, bm25_margin, snippet "
            "FROM fts_search(docs, 'fsst_decode_single_from_mem', 5, snippet_col => 'body', snippet_chars => 90) "
            "ORDER BY bm25_score * path_penalty DESC"
        ).fetchall()
        assert len(r1) == 2
        assert r1[0][0] == 1  # active doc beats archive doc (0.3 penalty)
        assert "FSST" in r1[0][3] or "fsst" in r1[0][3].lower()

        # Technical compound token q1.15 + camelCase split 'camel' / 'kernel'
        r2 = con.sql("SELECT id FROM fts_search(docs, 'q1.15 nvfp4', 5)").fetchall()
        assert [x[0] for x in r2] == [2]
        r_camel = con.sql("SELECT id FROM fts_search(docs, 'camel', 5)").fetchall()
        assert [x[0] for x in r_camel] == [2]

        # 2. Phrase, proximity, required (+), excluded (-), prefix (*), and field:term
        r_phrase = con.sql("SELECT id FROM fts_search(docs, '\"block max wand\"', 5)").fetchall()
        assert [x[0] for x in r_phrase] == [4]
        r_excl = con.sql("SELECT id FROM fts_search(docs, 'fsst -deprecated', 5)").fetchall()
        assert [x[0] for x in r_excl] == [1]
        r_pfx = con.sql("SELECT id FROM fts_search(docs, 'decomp*', 5)").fetchall()
        assert [x[0] for x in r_pfx] == [1]
        r_fld = con.sql("SELECT id FROM fts_search(docs, 'title:quantization', 5)").fetchall()
        assert [x[0] for x in r_fld] == [2]

        # 3. Outer WHERE collection isolation pushdown
        r_iso = con.sql(
            "SELECT id FROM fts_search(docs, 'fsst', 5) WHERE collection = 'code'"
        ).fetchall()
        assert [x[0] for x in r_iso] == [1]

        # 4. Live WAL delta merge (INSERT + DELETE + UPDATE without REINDEX)
        con.sql("DELETE FROM docs WHERE id = 1")
        con.sql(
            "INSERT INTO docs VALUES "
            "(5, 'code', 'Live WAL FSST Update', 'fsst_decode_single_from_mem', "
            "'Brand new WAL row covering fsst_decode_single_from_mem immediately.', 1.0)"
        )
        r_live = con.sql(
            "SELECT id FROM fts_search(docs, 'fsst_decode_single_from_mem', 5) WHERE collection = 'code'"
        ).fetchall()
        assert [x[0] for x in r_live] == [5]  # Deleted id=1 gone; live WAL id=5 immediately visible

        # 5. PRAGMA index_stats + REINDEX INDEX + ROLLBACK hygiene
        stats_before = con.sql("PRAGMA index_stats('docs')").fetchall()
        assert len(stats_before) == 1
        assert stats_before[0][0] == "idx_docs_fts"
        assert stats_before[0][1] == "fts"
        assert stats_before[0][3] >= 1  # delta_rows >= 1
        assert stats_before[0][4] >= 1  # deleted_in_base >= 1

        con.sql("REINDEX INDEX idx_docs_fts ON docs")
        stats_after = con.sql("PRAGMA index_stats('docs')").fetchall()
        assert stats_after[0][3] == 0  # delta_rows == 0
        assert stats_after[0][4] == 0  # deleted_in_base == 0

        # Verify ROLLBACK after DROP COLUMN preserves FTS index intact
        con.sql("BEGIN")
        con.sql("ALTER TABLE docs DROP COLUMN symbols")
        con.sql("ROLLBACK")
        r_after_rb = con.sql("SELECT id FROM fts_search(docs, 'fsst_decode_single_from_mem', 5) WHERE collection = 'code'").fetchall()
        assert [x[0] for x in r_after_rb] == [5]


def test_hybrid_search_adaptive_fusion_ivfpq_and_q8_recall(tmp_path: Path) -> None:
    db = tmp_path / "hybrid_db"
    rng = np.random.default_rng(7)
    n_docs = 600
    dim = 64
    vecs = rng.normal(size=(n_docs, dim)).astype(np.float32)
    vecs /= np.linalg.norm(vecs, axis=1, keepdims=True)

    # Inject a sharp lexical needle doc (id=123) whose vector is slightly farther than doc 456
    q_vec = vecs[456].copy()
    vecs[123] = 0.72 * q_vec + 0.69 * vecs[123]
    vecs[123] /= np.linalg.norm(vecs[123])

    with warpdb.connect(str(db)) as con:
        con.sql(
            "CREATE TABLE corpus ("
            "  id INT, "
            "  grp INT, "
            "  title VARCHAR, "
            "  body VARCHAR, "
            "  vec_f32 VECTOR(64), "
            "  vec_q8 VECTOR_Q8(64)"
            ")"
        )
        for start in range(0, n_docs, 50):
            vals = []
            for i in range(start, min(start + 50, n_docs)):
                grp = i % 10
                if i == 123:
                    title = "UniqueNeedle_Q1_15_Kernel"
                    body = "Exact documentation for UniqueNeedle_Q1_15_Kernel and WarpDB WFTS0001."
                elif i == 456:
                    title = "Generic Semantic Neighbor"
                    body = "Broad conceptual overview of numerical optimization methods and algebra."
                else:
                    title = f"Document {i} Topic {grp}"
                    body = f"Synthetic corpus entry {i} belonging to group {grp} with standard terms."
                vstr = "[" + ",".join(f"{float(x):.5f}" for x in vecs[i]) + "]"
                vals.append(f"({i}, {grp}, '{title}', '{body}', {vstr}, {vstr})")
            con.sql("INSERT INTO corpus VALUES " + ", ".join(vals))

        con.sql("CHECKPOINT")
        con.sql(
            "CREATE INDEX idx_c_fts ON corpus USING fts (title, body) "
            "WITH (tokenizer='tech_code', weights='4.0,1.0', positions=true)"
        )
        con.sql("CREATE INDEX idx_c_ivf ON corpus USING ivfpq (vec_q8) WITH (metric='cosine', nlist=16, m=8)")

        # 1. Verify Q8_0 vs F32 top-10 recall >= 0.90
        q_list = [float(x) for x in q_vec]
        f32_rows = con.sql("SELECT id FROM vec_search(corpus, $1, 10, col => 'vec_f32')", params={1: q_list}).fetchall()
        f32_ids = {r[0] for r in f32_rows}

        q8_rows = con.sql(
            "SELECT id, vec_zscore, vec_mad_zscore FROM vec_search(corpus, $1, 10, col => 'vec_q8')",
            params={1: q_list},
        ).fetchall()
        q8_ids = {r[0] for r in q8_rows}
        top_mad_z = q8_rows[0][2]

        assert len(f32_ids & q8_ids) >= 9, f"Q8_0 recall too low: {len(f32_ids & q8_ids)}/10"
        assert top_mad_z > 2.5, f"Expected sharp MAD z-score for exact match, got {top_mad_z}"

        # 2. Verify high-selectivity WHERE pushdown returns 100% exact filtered match
        r_filt = con.sql(
            "SELECT id, grp FROM vec_search(corpus, $1, 5, col => 'vec_q8') WHERE grp = 3",
            params={1: q_list},
        ).fetchall()
        assert len(r_filt) == 5
        assert all(r[1] == 3 for r in r_filt)
        assert r_filt[0][0] == 123

        # 3. Verify hybrid_search adaptive fusion ranks exact symbol needle (id=123) #1 (eliminating Fusion Tax)
        for mode in ("adaptive", "rrf", "linear", "dbsf"):
            r_hyb = con.sql(
                f"SELECT id, bm25_score, vec_score, fused_score, bm25_margin, vec_mad_zscore, snippet "
                f"FROM hybrid_search(corpus, 'UniqueNeedle_Q1_15_Kernel', $1, 5, "
                f"vec_col => 'vec_q8', fusion => '{mode}', snippet_col => 'body')",
                params={1: q_list},
            ).fetchall()
            assert len(r_hyb) == 5
            if mode == "adaptive":
                assert r_hyb[0][0] == 123, f"adaptive fusion should rank exact symbol needle #1, got {r_hyb[0][0]}"
            assert all(math.isfinite(r_hyb[0][j]) for j in (1, 2, 3, 4, 5))

        # 4. Verify $1 vector param works on standard SQL ORDER BY vec_cosine(vec_q8, $1) DESC LIMIT 3
        r_sql = con.sql(
            "SELECT id, vec_cosine(vec_q8, $1) AS sc FROM corpus ORDER BY sc DESC LIMIT 3",
            params={1: q_list},
        ).fetchall()
        assert len(r_sql) == 3
        assert r_sql[0][0] == 456
