# WarpDB

WarpDB is an in-process C++23 JIT analytical SQL engine built around Rysana's **FTLC** (`0.6.1`) and **[warpcc](https://github.com/CharlesScottBradley/warpcc)** (`v0.5.0`, an independent MIT fork of FTLC `0.6.1` adding `libwarpcc` zero-disk in-process W^X JIT loading, a pre-fork `libimage` CoW snapshot and standby child pool, pure C23 WJIT mode, separate `warpcc-ptx` / `libwarpcc_cuda.so` CUDA PTX JIT support, 10 built-in compile-time plugins including DFA regex and the `[[warpdb::udf]]` capability gate, OpenMP 4.5, and dynamic library linking), with automatic `clang++` and `g++` fallback. For PostgreSQL 16, 17, and 18 analytical acceleration and drop-in JIT compilation, see the companion extension **[pg_warp](https://github.com/CharlesScottBradley/pg_warp)**.

Vectorized interpreters (`DuckDB`, `Polars`) avoid compile lag by interpreting row batches through fixed operators, paying for intermediate vector materialization and slow Python/FFI UDF boundaries. LLVM JIT engines (`HyPer`, `SingleStore`) fuse loops into CPU registers at the cost of `500` to `2,000 ms` compile times. WarpDB v2.4 pairs a pure-AST auto-parameterizing query cache with a pre-warmed `4.6` to `13.0 ms` zero-header single-pass C++23 compiler zygote, in-process `WJIT` loading (`MAP_JIT` on macOS ARM64, W^X `mmap` on Linux), and zero-dependency native `ALP` float and `STR_FSST` string compression to compile SQL queries, inline C++23 UDFs/UDAFs, and filtered SIMD vector top-K scans directly into memory with zero subprocess spawns and zero temporary `.cpp` files, while routing small tables (`<= 8,192` rows) to an in-process evaluator (`0.13 ms` cold, `0` compiles).

**Version:** `2.11.0` | **License:** `MITNC-1.0` (source-available, SPDX `LicenseRef-MITNC-1.0`) | **Author:** Charles Scott Bradley (Copyright 2026)

![WarpDB v2.1 Benchmark Overview](docs/warpdb_v2_1_benchmarks.png)

Interactive 3-architecture benchmark explorer (100% JSON-driven, with cold ad-hoc, symmetric end-to-end, and kernel `exec_ms` toggles): [docs/benchmarks.html](docs/benchmarks.html).

---

## Benchmarks (Cold + Warm Symmetric End-to-End `.fetchall()`, Verified Parity vs. DuckDB 2.0.1, Polars 2.2.0, and NumPy 2.5.5)

Headline `v2.4.0` TPC-H, auto-parameterization, and compression benchmarks run on `warpcc v0.4.0` (`libwarpcc` in-process JIT) and `FTLC 0.5.10`, timing full end-to-end `.fetchall()` result materialization symmetrically for both WarpDB and warm in-memory `DuckDB 2.0.1` (earlier `v2.1` and `v2.3` suite rows below keep their locked artifact versions intact with no cross-version mixing). WarpDB v2.4 scans compressed `.warpdb` v3/v4 mmap tables with native `ALP_F64`/`ALP_F32` and `STR_FSST` codecs (`3.28 GiB` at SF10, `3.40x` smaller than uncompressed v2, `1.246x` DuckDB), verified to `<= 2.17e-16` max relative numeric diff across all 22 TPC-H queries. All locked JSON artifacts live in [results/](results/).

| Workload | Platform | WarpDB Warm E2E (Kernel Exec) | WarpDB Cold E2E / Compile | DuckDB 2.0.1 | Polars 2.2.0 / NumPy | Speedup (E2E) |
| :--- | :--- | ---: | ---: | ---: | ---: | :--- |
| **TPC-H SF10 (`v2.4.0`, 60M rows, 22Q)** | Apple Silicon M5 Max (18c) | **371.8 ms** (`348.0 ms` exec, `warpcc-jit`) / **421.8 ms** (`FTLC` subproc) | **646.9 ms** cold (`10.6 ms` med compile) | 906.8 ms (warm RAM) | N/A (`v2.1`: 1,036.4 ms) | **2.54x** warm (`2.85x` exec) vs. DuckDB (**22/22** sweep), cold beats warm DuckDB |
| **TPC-H SF10 (`v2.4.0`, 60M rows, 22Q)** | ARM64 Linux (20c) | **434.9 ms** (`393.3 ms` exec, `warpcc-jit`) / **477.5 ms** (`FTLC` subproc) | **987.9 ms** cold (`20.8 ms` med compile) | 1,355.8 ms (warm RAM) | N/A (`v2.1`: 2,050.5 ms) | **3.43x** warm (`3.92x` exec) vs. DuckDB (**22/22** sweep), cold beats warm DuckDB |
| **TPC-H SF1 (`v2.4.0`, 6M rows, 22Q)** | Mac 18c / ARM64 Linux 20c | **68.2 ms** (`49.5 ms` exec) / **92.5 ms** (`69.7 ms` exec) | **342.2 ms** (`11.8 ms` cmp) / **522.2 ms** (`17.3 ms` cmp) | 185.8 ms / 280.5 ms | N/A (`v2.1`: 158.1 / 391.4 ms) | **2.84x** (`21/22`) Mac / **3.53x** (**22/22** sweep) Linux warm vs. DuckDB |
| **100-Query Auto-Param (`v2.4.0`, empty cache)** | Mac 18c / ARM64 Linux 20c | **0.40 ms** (SF1) / **1.03 ms** (SF10) med hit Mac · **0.47 ms** / **1.19 ms** Linux | **57.9 ms** (SF1) / **168.9 ms** (SF10) Mac · **69.3 ms** / **133.3 ms** Linux (`1` cmp, `99` hits) | 106.0 / 337.5 ms Mac · 161.9 / 383.1 ms Linux | N/A | **13.45x** / **5.32x** Mac (**17.58x** / **9.41x** Linux) vs. `auto_param=off`, **1.83x** to **2.87x** vs. DuckDB |
| **Native `ALP` & `STR_FSST` Codecs (`v2.4.0`)** | Mac 18c / ARM64 Linux 20c | `STR_FSST` `=` **0.81 ms** vs `1.04 ms` raw Mac (`1M` URLs) | SF10 disk **3,359.3 MiB** (`-400.1 MiB` vs v2.3) | 2,695.8 MiB SF10 | N/A | **2.88x** lossless `ALP_F64`, **1.86x** `ALP_F32`, **1.82x** `STR_FSST` URLs, **3.40x** SF10 vs v2 raw |
| **TPC-H SF1 (`v2.1`, 6M rows, 22Q)** | x86_64 Linux AVX2 (4c CI, `FTLC 0.5.0`) | **281.2 ms** (`254.0 ms` exec, `FTLC 0.5.0`) / **264.6 ms** (`gcc`) | `53.8 ms` median compile (`26.6x` vs. GCC) | 606.4 ms | 689.4 ms | **2.44x** e2e (`2.97x` exec) vs. DuckDB (`21/22`), **2.74x** vs. Polars (`21/22`) |
| **Filtered SIMD `VEC_TOPK` (100K x 128d)** | Mac 18c / ARM64 Linux 20c | **0.56 ms** cos / **0.51 ms** L2 (Mac) · **0.84 ms** cos / **0.72 ms** L2 (Linux) | `18.9` to `22.9 ms` cold Mac (`0.15` to `0.20 ms` exec) | 4.20 / 3.51 ms Mac · 6.56 / 6.07 ms Linux (`FLOAT[128]`) | 1.71 / 1.44 ms Mac · 2.05 / 1.84 ms Linux (NumPy) | **7.45x** cos / **6.89x** L2 Mac (`7.85x` / **8.38x** Linux) vs. DuckDB, **3.04x** / **2.84x** Mac vs. NumPy |
| **20M-Row Inline C++23 UDAF `risk_wavg`** | Mac 18c / ARM64 Linux 20c (1-pass CTE) | **4.80 ms** (`4.17B rows/s`) / **6.20 ms** (`3.22B rows/s`) | `16.2 ms` / `15.8 ms` compile | 8.87 ms SQL / 1,031 ms PyArrow / 1,322 ms Py (Mac) | N/A | **1.85x** / **1.89x** vs. 1-pass SQL, **215x** / **263x** vs. PyArrow, **276x** / **478x** vs. Python |
| **10M-Row Compile-Time DFA Regex** | Mac 18c / ARM64 Linux 20c | **8.36 ms** (`8.18 ms` exec) / **11.50 ms** (`11.01 ms` exec, `warpcc` `re`) | `19.7 ms` / `16.6 ms` compile | 29.91 ms / 48.89 ms | 25.41 ms / 36.27 ms | **3.58x** / **4.25x** vs. DuckDB RE2, **3.04x** / **3.15x** vs. Polars, **17.2x** / **17.8x** vs. `std::regex` |
| **10 Small-Table Cold Queries (`<= 4,096` rows)** | Mac 18c / ARM64 Linux 20c | **4.24 ms** / **4.41 ms** (`eval`, `0` compiles) | **4.24 ms** / **4.41 ms** cold e2e | 7.82 ms / 15.43 ms | N/A | **1.84x** macOS (`9/10`) / **3.50x** Linux (**10/10** sweep) cold vs. DuckDB |
| **60M-Row Selective 32-bit Scans (`v2.3.0`)** | Mac 18c / ARM64 Linux 20c | **0.95 ms** (`IN` 4) / **1.08 ms** (range) Mac · **1.93 ms** / **2.09 ms** Linux (`exec`) | `4.56` to `6.85 ms` cold (`4.2` to `5.6 KB` WJIT) | 14.37 / 8.64 ms Mac · 14.11 / 8.68 ms Linux | N/A | **15.16x** (`IN` 4) / **7.97x** (range) exec Mac · **7.31x** / **4.15x** Linux vs. DuckDB |
| **10M-Row Zero-Disk SHM Arrow Scan** | Mac 18c / ARM64 Linux 20c (`0 B` disk) | **1.51 ms** (`1.12 ms` exec) / **2.88 ms** (`2.59 ms` exec) | `0 B` written in `db_dir` | 8.61 ms / 16.61 ms | N/A | **5.70x** / **5.77x** wall e2e (**7.66x** / **6.41x** exec) vs. DuckDB |

Note on `libwarpcc` in-process JIT: WarpDB loads `libwarpcc.{dylib,so}` optionally at runtime via `dlopen` (searching per-session paths set via `warpdb_set_warpcc_paths()`, `WARPCC_JIT_LIB`, symlink-resolved `warpcc` and `libwarpdb` sibling directories, `~/.ftlc/lib/`, and system library paths) with zero link-time dependency and strict `warpcc_jit_abi_version()` verification. When `libwarpcc` is present, cold queries bypass Mach-O `amfid` subprocess validation (`7.24x` to `9.91x` faster cold on macOS, `0` `.cpp` files written) and reuse mapped column pages across queries via the session `MmapCache`. When `libwarpcc` is absent, WarpDB falls back automatically to `ftlc`, `warpcc`, `clang++`, or `g++` subprocess workers.

---

## Four Capabilities of an In-Process Compiled C++23 Engine

### 1. Zero-Disk Auto-Parameterized In-Process C++23 JIT (`warpcc-jit`)
When `libwarpcc` (`warpcc v0.4.x`) is installed, queries pass through a pure-AST auto-parameterizer (`SET auto_parameterize = on`), emit zero `#include` headers, compile in memory through a pre-warmed standby compiler zygote into `WJIT` blobs, load directly into sanctioned `MAP_JIT` / W^X pages, cache in L1 RAM and L2 disk, and execute against `MmapCache` column pointers, dynamic per-stage zone-map row-group spans, and reusable `ScratchPool` bump arenas without spawning a process or writing `.cpp` files. Across all 22 TPC-H SF10 queries from an empty cache, cold execution takes `646.9 ms` on Apple Silicon macOS (`10.6 ms` median compile) and `987.9 ms` on ARM64 Linux (`20.8 ms` median compile), beating warm in-memory DuckDB (`906.8 ms` / `1,355.8 ms`). Across 100 varying-literal analytical queries from an empty cache, auto-parameterization compiles once (`99` hits) for `57.9 ms` SF1 / `168.9 ms` SF10 on macOS and `69.3 ms` SF1 / `133.3 ms` SF10 on ARM64 Linux (`1.83x` to `2.87x` faster than DuckDB including cold compile).

### 2. Fused Filtered SIMD Vector Top-K (`vec_cosine`, `vec_l2`, `vec_dot`)
Filtered vector search (`WHERE cat = 1 ORDER BY vec_cosine(emb, [...]) DESC LIMIT 10`) fuses relational filtering, NEON/AVX2 vector distance, and a per-thread K-element heap inside one scan loop, skipping non-matching rows before any floating-point multiply-add runs (`0.56 ms` cosine / `0.51 ms` L2 on `100K x 128d` float32 = `7.45x` / `6.89x` DuckDB `FLOAT[128]` and `3.04x` / `2.84x` NumPy).

### 3. Inline C++23 UDFs and UDAFs With Compile-Time Sandboxing
Custom scalar and aggregate functions compile directly into the multi-threaded scan loop in CPU registers with no FFI boundary. Under `udf_policy="checked"` (combining [warpcc](https://github.com/CharlesScottBradley/warpcc)'s `[[warpdb::udf]]` AST gate and WarpDB's lexer-aware pre-check), `system()`, file/socket I/O, raw pointer casts, preprocessor directives, digraph breakouts, `[[warpdb::arena]]` spoofing, brace/paren-init globals, inline `asm`, and custom `State` constructors/destructors are rejected before code generation (`48/48` adversarial vectors blocked).

```python
import warpdb

with warpdb.connect(udf_policy="checked") as con:
    con.sql("""
        CREATE AGGREGATE risk_wavg(price DOUBLE, decay DOUBLE)
        RETURNS DOUBLE LANGUAGE CPP AS $$
          struct State { double num = 0.0, den = 0.0; };
          static inline void update(State& s, double price, double decay) {
              double w = std::exp(-2.0 * decay);
              s.num += price * w; s.den += w;
          }
          static inline void merge(State& a, const State& b) { a.num += b.num; a.den += b.den; }
          static inline double finalize(const State& s) { return s.num / s.den; }
        $$;
    """)
    print(con.sql("SELECT grp, risk_wavg(price, decay) FROM 'ticks.parquet' GROUP BY grp").arrow())
```

Reproduce the 20M-row symmetric UDAF shootout locally:

```bash
python bench/demo_udaf.py
```

### 4. Standalone Native Query Binaries (`warpdb compile`) and Readable C++23 (`--emit-cpp`)
`warpdb compile` turns any SQL query (including inline C++23 UDFs/UDAFs and multi-stage CTEs) into a self-contained ~100 KB native executable with zero Python or database runtime dependencies, and `--emit-cpp` prints the generated C++23 source directly:

```bash
./build/warpdb import sales.parquet --as sales --db warehouse.db
./build/warpdb compile --db warehouse.db -o report_etl \
  "SELECT region, SUM(revenue) AS rev FROM sales GROUP BY region ORDER BY rev DESC"

cat incoming.csv | ./report_etl --stdin --format ndjson

./build/warpdb query --db warehouse.db --emit-cpp \
  -c "SELECT region, SUM(revenue) FROM sales WHERE qty < 24 GROUP BY region"
```

---

## Quick Start

### Build From Source (`warpcc` / `ftlc` or Automatic `clang++`/`g++` Fallback)

```bash
make all
# Builds with zero external link dependencies beyond libc/pthread/dl:
#   build/warpdb                    standalone CLI, REPL, ETL compiler, and pgwire v3 server
#   build/libwarpdb.{dylib,so}      C ABI shared library with Arrow C Data Interface
#   build/libwarpdb_adbc.{dylib,so} standard C Arrow ADBC 1.1.0 driver (links libwarpdb)
```

If `warpcc` or `ftlc` is absent, `make all` and the query runtime fall back automatically to system `clang++` or `g++` (`-std=c++23 -O3`). Installing [warpcc](https://github.com/CharlesScottBradley/warpcc) (`v0.4.x`, including `libwarpcc`) enables zero-disk, zero-header in-process `warpcc-jit` compilation (`76x` to `85x` faster compile than Clang/GCC).

### Self-Contained Platform Python Wheel

```bash
python scripts/build_wheel.py --verify --out-dir dist --keep
```

### Python, CLI, PostgreSQL Wire (`pgwire` v3), ADBC, Rust, and Node.js

```bash
# Direct SQL over Parquet, CSV, JSON/NDJSON, Delta Lake, Iceberg, or remote s3:// / https://
./build/warpdb query "SELECT region, SUM(revenue) FROM 'sales.parquet' GROUP BY region ORDER BY 2 DESC"

# Interactive REPL over a persistent catalog
./build/warpdb warehouse.db

# Serve over PostgreSQL wire protocol (pgwire v3) for psql / psycopg / BI clients
# Network C++ UDF compilation is off by default; non-loopback binds disable local file I/O by default
./build/warpdb serve warehouse.db --host 127.0.0.1 --port 5432 --password "$WARPDB_PASSWORD"
```

```python
import warpdb

with warpdb.connect() as con:
    # Composable lazy WarpRelation over Parquet or Lakehouse tables
    top = (
        con.from_parquet("sales.parquet")
        .filter("qty < 24")
        .aggregate("region, COUNT(*) AS n, SUM(price) AS rev", "region")
        .order("rev DESC")
        .limit(10)
    )
    print(top.arrow())

    # PEP 249 DB-API 2.0 with multi-table BEGIN / COMMIT / ROLLBACK transactions
    cur = con.cursor()
    cur.execute("CREATE TABLE accounts (id INT NOT NULL, bal BIGINT)")
    con.begin()
    cur.execute("INSERT INTO accounts VALUES (1, 100), (2, 200)")
    con.commit()
    cur.execute("SELECT id, bal FROM accounts WHERE bal >= ? ORDER BY id", [150])
    print(cur.fetchall())
```

---

## Feature Summary

- **Execution & JIT (`cpp/include/warpdb/{auto_param,host_ctx,exec_backend,mmap_cache,warpcc_jit}.h*`, `cpp/src/{auto_param,jit_backend,mmap_cache,codegen_*,runtime_eval}.cpp`):** Pure-AST auto-parameterization (`SET auto_parameterize`, dynamic per-stage zone-map row-group pruning via `warpdb_host_stage_active_rgs`, runtime-bound SWAR/DICT prologues), unified `WarpHostCtx` ABI v2 with lock-free 64-lane `ScratchPool` bump arenas, zero-header demand-driven WJIT codegen (`0` `#include`s across all 22 TPC-H queries, zero-allocation `WarpRgCursor`, direct 1-row global-aggregate emission, `4.2` to `5.6 KB` simple WJIT blobs), FTLC `0.5.10` single-reduction `IntVectorizer` fast path, portable GNU-vector NEON/SSE2 16-row `SWAR-8`/`16`/`32` predicate masks (`wv16u8`/`wv8u16`/`wv4u32`/`wv4i32`), hoisted `__restrict` hash-table loops, 3-tier execution (`eval` below `8,192` rows, in-process `warpcc-jit` via optional `dlopen` of `libwarpcc`, persistent `--serve` subprocess fallback), L1 RAM + L2 disk `WJIT` caching, session-owned `MmapCache`, content-hashed `.rodata` tiny-dimension baking, zero-null row-group stats propagation, and fused SIMD `VEC_TOPK` (`vec_dot`, `vec_l2`, `vec_cosine`).
- **Storage & Formats (`cpp/src/{alp_codec,fsst_codec,storage,v4_storage,parquet_io,json_io,csv_io,http_io,lakehouse_io}.cpp`):** Crash-safe `.warpdb` v4/v5 tables (CRC32 `WAL1`/`WLD1`/`WLU1` insert/delete/update WAL frames with torn-tail recovery, zero-copy mmap primary-key lookup, column-projected `DELETE`, deletion tombstones, per-table MVCC `flock` snapshots preventing dirty reads, multi-table transactions, `CHECKPOINT`, `VACUUM`), direct-on-compressed `.warpdb` v3/v4 codecs (`CONSTANT`, `DICT`, `FOR`, `SCALED`, bit-exact lossless `ALP_F64`/`ALP_F32`, O(1) random-access `STR_FSST` with compressed-domain equality and lazy Top-K output, parallel `STR_LZ4`), first-class 16-byte `UUID` across Arrow `"w:16"`, Parquet `LogicalType::UUID`, and `pgwire` OID `2950`, exact `__int128` `DECIMAL128` `ROUND`/`SUM` with overflow checks, `DATE32` arithmetic, Umbra 16-byte German strings, nested columnar `LIST`/`STRUCT`/`MAP` (Dremel rep/def Parquet + Arrow round-trip + compressed leaf decoding + struct leaf pushdown), native Parquet v1/v2 (`UNCOMPRESSED`/`SNAPPY`/`GZIP`/`ZSTD`), parallel CSV/JSON/NDJSON, remote `httpfs`/S3 SigV4 Range-request Parquet with `CREATE SECRET` and 64 MB LRU block cache, and native `delta_scan()` (strict allowlisted `readerFeatures`) / `iceberg_scan()` time-travel readers.
- **SQL & Optimizer (`cpp/include/warpdb/{utf8_ops,jsonb_ops}.hpp`, `cpp/src/{parser,planner,codegen_*,runtime_*}.cpp`):** Full 22-query TPC-H coverage, zero-dependency SWAR-accelerated UTF-8 codepoint string primitives (`SUBSTRING`/`SUBSTR`, `LEFT`, `RIGHT`, `STRPOS`/`POSITION`, `CHARACTER_LENGTH`, `LIKE '_'`), first-class 16-byte `INTERVAL` (multi-part/ISO parsing, calendar arithmetic, Arrow `"tin"`, v4 WAL, `pgwire` OID `1186`), native `SELECT DISTINCT ON`, semi-naive `WITH RECURSIVE` CTEs, two-tier decorrelated `LATERAL` subqueries, extended `JSONB` (`?`, `@>`, `<@`, negative-index `->`/`->>`, `JSON_ARRAY_LENGTH`, `JSON_TYPEOF`), exact PostgreSQL 3VL `ARRAY` (`ANY`/`ALL`, `@>`, `<@`, `&&`), single-binary multi-stage CTE/subquery fusion, automatic subquery decorrelation, Yannakakis semi-join reduction, `ASOF JOIN`, window functions, `QUALIFY`, `FILTER`, `ROLLUP`/`CUBE`/`GROUPING SETS`, `PIVOT`/`UNPIVOT`, `SUMMARIZE`, `VALUES`, `GENERATE_SERIES`, `LIST_TRANSFORM`/`LIST_FILTER` lambdas, compile-time DFA regex via `warpcc` `re` plugin, 64-partition out-of-core spilling under `SET memory_limit`, `< 3 ms` cooperative cancellation, and unified planner-backed in-process `eval`.
- **Retrieval, Quantized Vectors & Hybrid Search (`cpp/include/warpdb/{vec_simd,fts_index,ivfpq_index,retrieval_exec}.hpp`, `cpp/src/{fts_index,ivfpq_index,retrieval_exec,codegen_cuda,cuda_backend}.cpp`):** Mutable fixed-stride `FIXED_VEC` columns (`VECTOR(D)`, `VECTOR_F16(D)`, `VECTOR_Q8(D)`, `VECTOR_B1(D)`) across `.warpdb v4` WAL v2 and Arrow C Data Interface, native `INSERT ... ON CONFLICT DO NOTHING | DO UPDATE` and keyed point `UPDATE`, zero-copy mmap multi-field `WFTS0001` BM25F full-text indexes (`tech_code`, `unicode`, `whitespace` tokenizers, Block-Max WAND, phrase/proximity positions, live WAL delta merge, `REINDEX`, `PRAGMA index_stats`), composable `fts_search()` / `vec_search()` / `hybrid_search()` TVFs with outer `WHERE` zone-map pre-filter pushdown, adaptive lexical-dense fusion, `bm25_margin` and `vec_mad_zscore` abstention telemetry, NEON/AVX2 SIMD vector kernels, and optional FTLC `0.6.1` CUDA PTX kernels (`__dp4a` Q8, FP16, `__popc` B1, `float4` F32, GPU IVF-PQ scan and encoding) with unified ATS and discrete PCIe cost gates.
- **Ecosystem & Bindings (`cpp/src/{capi,adbc_driver,pgwire}.cpp`, `src/warpdb/`, `bindings/{rust,node}`):** Stable C ABI v2 (`warpdb_abi_version`, `warpdb_capabilities`, `warpdb_set_memory_limit`, `warpdb_set_temp_dir`, `warpdb_unregister_table`, `warpdb_set_warpcc_paths`, and read-only atomic `warpdb_export_parquet`) with zero-copy Apache Arrow C Data Interface, standard C Arrow ADBC 1.1.0 driver (`cpp/include/warpdb/adbc.h`, Apache-2.0, dynamically linked against `libwarpdb`), Arrow Flight RPC server (`warpdb flight`), hardened `pgwire` v3 server with `psql` meta-command catalog introspection, companion PostgreSQL 16/17/18 extension [pg_warp](https://github.com/CharlesScottBradley/pg_warp), zero-dependency Rust crate (`bindings/rust`, `warpdb-rs`), and zero-`node-gyp` C++23 Node.js N-API addon (`bindings/node`, `@warpdb/node`).

---

## Honest Trade-Offs (When to Use DuckDB, Polars, or NumPy Instead)

WarpDB is engineered for analytical SQL, filtered vector top-K, inline native C++23 UDFs/UDAFs, and standalone compiled query pipelines. Other engines remain better choices when you need:

- **Windows support:** WarpDB targets POSIX platforms (Apple Silicon macOS, ARM64 Linux, x86_64 Linux) and relies on `mmap`, `posix_spawn`, `pthread`, and POSIX shared memory.
- **Broad third-party extensions:** DuckDB has a mature extension ecosystem (spatial/PostGIS, Excel, MySQL/Postgres/SQLite scanners, full Iceberg delete-file merge-on-read). WarpDB rejects Delta `deletionVectors` / unsupported `readerFeatures` and Iceberg position/equality delete files explicitly rather than returning wrong rows.
- **Dense unfiltered matrix/vector BLAS workloads:** On 100% unfiltered dot products with no predicate selectivity, NumPy BLAS GEMV (`0.69 ms` on `100K x 128d`) beats WarpDB's per-row scan (`0.80 ms` Mac / `1.00 ms` Linux). WarpDB wins on filtered vector queries (`2.45x` to `3.04x` faster than NumPy) where SQL predicates skip non-matching rows before scoring.
- **One-shot ad-hoc scans over cold raw Parquet without `libwarpcc`:** Without `libwarpcc` installed, single-query exploratory runs over multi-GB raw Parquet pay the subprocess compile (and macOS `amfid`) cost on first run; installing `warpcc v0.4.x` (`libwarpcc`) eliminates the subprocess/Mach-O cold tax (`8.6` to `13.0 ms` median compile).
- **High-concurrency OLTP writes:** `.warpdb` v4 supports crash-safe multi-table DML and transactions with per-table MVCC file locking, not high-QPS row-level OLTP locking.
- **OSI-approved licensing requirement:** WarpDB is licensed under `MITNC-1.0` (`LICENSE`), which is source-available rather than OSI-approved. Its companion compiler fork [warpcc](https://github.com/CharlesScottBradley/warpcc) and `cpp/include/warpdb/adbc.h` remain MIT and Apache-2.0 respectively.

---

## Verification & Audit History

- **`828` pytest cases across all `36` test modules** (plus Rust `cargo test` and Node.js `node --test`) passing with `0` warnings under `-Wall -Wextra -Werror` across `ftlc 0.5.10`, `warpcc v0.4.0`, `clang++`, and `g++`.
- **`2,100 / 2,100`** differential SQL fuzzer queries vs. DuckDB, **`260 / 260`** 3-way `eval == compiled == DuckDB` parity queries, **`200 / 200`** `sqllogictest` cases, **`44 / 44`** TPC-H `--diff-opt` O0-vs-O3 checks, and **`48 / 48`** `[[warpdb::udf]]` compile-time security vectors blocked.
- **`0` sanitizer findings** across macOS `UBSan` (`libwarpdb_ubsan.dylib`) and Linux `ASan + UBSan + LSan` (`build/libwarpdb_asan.so`), with all test modules enabled in 6-job cross-architecture CI (`ubuntu-24.04`, `ubuntu-24.04-arm`, `macos-15`).
- Full release notes live in [CHANGELOG.md](CHANGELOG.md), milestone verdicts are archived in [docs/milestones/](docs/milestones/) (latest milestone reports: [docs/milestones/V2_5_VERDICT.md](docs/milestones/V2_5_VERDICT.md), [docs/milestones/V2_4_VERDICT.md](docs/milestones/V2_4_VERDICT.md), and [docs/milestones/V2_3_VERDICT.md](docs/milestones/V2_3_VERDICT.md)), and all reproducible benchmark scripts live in [bench/](bench/).

---

## Repository Layout

- `cpp/include/warpdb/` & `cpp/src/`: Zero-dependency C++23 storage, `MmapCache`, `InProcJitBackend`, Parquet/JSON/CSV/HTTP/S3/Delta/Iceberg I/O, SQL parser, optimizer, Neumann C++23 codegen, `pgwire` v3 server, C ABI, ADBC 1.1.0 driver, and CLI/REPL.
- `src/warpdb/`: Python client (`native.py`, `runtime.py`, `compiler.py`, `dbapi.py`, `relation.py`, `flight.py`, `cli.py`).
- `bindings/rust/` & `bindings/node/`: Native Rust (`warpdb-rs`) and Node.js N-API (`@warpdb/node`) bindings.
- `bench/` & `results/`: Reproducible symmetric benchmark suites (`run_v2_0_tpch_bench.py`, `run_v2_0_vec_topk_bench.py`, `demo_udaf.py`, `reproduce_all.sh`, `run_tpch_shootout.py`) and locked 3-architecture JSON artifacts.
- `docs/`: Interactive 100% JSON-driven benchmark dashboard ([benchmarks.html](docs/benchmarks.html)), benchmark summary cards, and archived milestone verdicts ([milestones/](docs/milestones/)).
- `tests/`, `scripts/`, `Formula/warpdb.rb`, `.github/workflows/`.

---

Built by **[Picasso Studio](https://picassostudio.cc)** ([@picassostudioai](https://x.com/picassostudioai)). Native C++23 and in-process JIT primitives from the Warp family power Picasso Studio, our local accelerator for coding agents.
