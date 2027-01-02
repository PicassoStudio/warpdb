UNAME_S := $(shell uname -s)
FTLC ?= $(shell if [ -x "$(HOME)/.ftlc/bin/ftlc" ]; then echo "$(HOME)/.ftlc/bin/ftlc"; elif command -v ftlc >/dev/null 2>&1; then command -v ftlc; fi)
ifeq ($(UNAME_S),Darwin)
  CXX_SHARED ?= clang++
  LIB_EXT := dylib
  LIB_SHARED_FLAGS := -dynamiclib -install_name @rpath/libwarpdb.dylib
  ADBC_SHARED_FLAGS := -dynamiclib -install_name @rpath/libwarpdb_adbc.dylib -Wl,-rpath,@loader_path
  ASAN_LIB_FLAGS := -dynamiclib -install_name @rpath/libwarpdb_asan.dylib
  ASAN_ADBC_FLAGS := -dynamiclib -install_name @rpath/libwarpdb_adbc_asan.dylib -Wl,-rpath,@loader_path
  UBSAN_LIB_FLAGS := -dynamiclib -install_name @rpath/libwarpdb_ubsan.dylib
  UBSAN_ADBC_FLAGS := -dynamiclib -install_name @rpath/libwarpdb_adbc_ubsan.dylib -Wl,-rpath,@loader_path
  DL_LIB :=
else
  CXX_SHARED ?= g++
  LIB_EXT := so
  LIB_SHARED_FLAGS := -shared -Wl,-soname,libwarpdb.so
  ADBC_SHARED_FLAGS := -shared -Wl,-soname,libwarpdb_adbc.so -Wl,-rpath,'$$ORIGIN'
  ASAN_LIB_FLAGS := -shared -Wl,-soname,libwarpdb_asan.so
  ASAN_ADBC_FLAGS := -shared -Wl,-soname,libwarpdb_adbc_asan.so -Wl,-rpath,'$$ORIGIN'
  UBSAN_LIB_FLAGS := -shared -Wl,-soname,libwarpdb_ubsan.so
  UBSAN_ADBC_FLAGS := -shared -Wl,-soname,libwarpdb_adbc_ubsan.so -Wl,-rpath,'$$ORIGIN'
  DL_LIB := -ldl
endif

CORE_SRCS := cpp/src/alp_codec.cpp cpp/src/fsst_codec.cpp cpp/src/fts_index.cpp cpp/src/ivfpq_index.cpp cpp/src/retrieval_exec.cpp cpp/src/warp_regex.cpp cpp/src/storage.cpp cpp/src/v4_storage.cpp cpp/src/http_io.cpp cpp/src/csv_io.cpp cpp/src/parquet_io.cpp cpp/src/json_io.cpp cpp/src/lakehouse_io.cpp cpp/src/parser.cpp cpp/src/auto_param.cpp cpp/src/planner.cpp \
	cpp/src/codegen_core.cpp cpp/src/codegen_expr.cpp cpp/src/codegen_join.cpp cpp/src/codegen_agg.cpp cpp/src/codegen_stage.cpp cpp/src/codegen_cuda.cpp \
	cpp/src/mmap_cache.cpp cpp/src/jit_backend.cpp cpp/src/cuda_backend.cpp \
	cpp/src/runtime_catalog.cpp cpp/src/runtime_exec.cpp cpp/src/runtime_ddl.cpp cpp/src/runtime_dml.cpp cpp/src/runtime_eval.cpp
CLI_SRCS := $(CORE_SRCS) cpp/src/pgwire.cpp cpp/src/cli_main.cpp
LIB_SRCS := $(CORE_SRCS) cpp/src/capi.cpp
ADBC_SRCS := cpp/src/adbc_driver.cpp

INC_FLAGS := -Icpp/include
WARN_FLAGS := -Wall -Wextra -Werror
HDRS := $(wildcard cpp/include/warpdb/*.hpp cpp/include/warpdb/*.h)

REL_CORE_OBJS := $(patsubst cpp/src/%.cpp,build/obj_rel/%.o,$(CORE_SRCS))
REL_CLI_OBJS := $(REL_CORE_OBJS) build/obj_rel/pgwire.o build/obj_rel/cli_main.o
REL_LIB_OBJS := $(REL_CORE_OBJS) build/obj_rel/capi.o
REL_ADBC_OBJS := build/obj_rel/adbc_driver.o

ASAN_CORE_OBJS := $(patsubst cpp/src/%.cpp,build/obj_asan/%.o,$(CORE_SRCS))
ASAN_CLI_OBJS := $(ASAN_CORE_OBJS) build/obj_asan/pgwire.o build/obj_asan/cli_main.o
ASAN_LIB_OBJS := $(ASAN_CORE_OBJS) build/obj_asan/capi.o
ASAN_ADBC_OBJS := build/obj_asan/adbc_driver.o

UBSAN_CORE_OBJS := $(patsubst cpp/src/%.cpp,build/obj_ubsan/%.o,$(CORE_SRCS))
UBSAN_CLI_OBJS := $(UBSAN_CORE_OBJS) build/obj_ubsan/pgwire.o build/obj_ubsan/cli_main.o
UBSAN_LIB_OBJS := $(UBSAN_CORE_OBJS) build/obj_ubsan/capi.o
UBSAN_ADBC_OBJS := build/obj_ubsan/adbc_driver.o

.PHONY: all cli lib adbc asan ubsan perf-audit clean

all: cli lib adbc

cli: build/warpdb

lib: build/libwarpdb.$(LIB_EXT)

adbc: build/libwarpdb_adbc.$(LIB_EXT)

build:
	mkdir -p build

build/obj_rel/%.o: cpp/src/%.cpp $(HDRS)
	@mkdir -p build/obj_rel
	$(CXX_SHARED) -std=c++23 -O3 -fPIC $(WARN_FLAGS) $(INC_FLAGS) -c $< -o $@

build/obj_asan/%.o: cpp/src/%.cpp $(HDRS)
	@mkdir -p build/obj_asan
	$(CXX_SHARED) -std=c++23 -O1 -g -fPIC -fno-omit-frame-pointer -fsanitize=address,undefined $(WARN_FLAGS) $(INC_FLAGS) -c $< -o $@

build/obj_ubsan/%.o: cpp/src/%.cpp $(HDRS)
	@mkdir -p build/obj_ubsan
	$(CXX_SHARED) -std=c++23 -O1 -g -fPIC -fno-omit-frame-pointer -fsanitize=undefined -fno-sanitize-recover=all $(WARN_FLAGS) $(INC_FLAGS) -c $< -o $@

ifeq ($(strip $(FTLC)),)
build/warpdb: $(REL_CLI_OBJS) | build
	@echo "info: ftlc not found; building build/warpdb with $(CXX_SHARED) -std=c++23 -O3"
	$(CXX_SHARED) -std=c++23 -O3 $(REL_CLI_OBJS) -o $@ -pthread $(DL_LIB)
else
build/warpdb: $(CLI_SRCS) $(HDRS) | build
	@RDYN=""; \
	if [ "$(UNAME_S)" = "Darwin" ] && "$(FTLC)" --plugins >/dev/null 2>&1; then RDYN="-rdynamic"; fi; \
	$(FTLC) -std=c++23 -O3 $$RDYN $(WARN_FLAGS) $(INC_FLAGS) $(CLI_SRCS) -o $@ -pthread
endif

perf-audit: | build
	$(FTLC) -std=c++23 -O3 -Wperf $(INC_FLAGS) $(CLI_SRCS) -o build/warpdb.perf_tmp -pthread $(DL_LIB) && rm -f build/warpdb.perf_tmp

build/libwarpdb.$(LIB_EXT): $(REL_LIB_OBJS) | build
	$(CXX_SHARED) -std=c++23 -O3 -fPIC $(LIB_SHARED_FLAGS) $(REL_LIB_OBJS) -o $@ -pthread $(DL_LIB)

build/libwarpdb_adbc.$(LIB_EXT): $(REL_ADBC_OBJS) build/libwarpdb.$(LIB_EXT) | build
	$(CXX_SHARED) -std=c++23 -O3 -fPIC $(ADBC_SHARED_FLAGS) $(REL_ADBC_OBJS) -Lbuild -lwarpdb -o $@ -pthread $(DL_LIB)

asan: $(ASAN_CLI_OBJS) $(ASAN_LIB_OBJS) $(ASAN_ADBC_OBJS) | build
	$(CXX_SHARED) -std=c++23 -O1 -g -fno-omit-frame-pointer -fsanitize=address,undefined $(ASAN_CLI_OBJS) -o build/warpdb_asan -pthread $(DL_LIB)
	$(CXX_SHARED) -std=c++23 -O1 -g -fPIC -fno-omit-frame-pointer -fsanitize=address,undefined $(ASAN_LIB_FLAGS) $(ASAN_LIB_OBJS) -o build/libwarpdb_asan.$(LIB_EXT) -pthread $(DL_LIB)
	$(CXX_SHARED) -std=c++23 -O1 -g -fPIC -fno-omit-frame-pointer -fsanitize=address,undefined $(ASAN_ADBC_FLAGS) $(ASAN_ADBC_OBJS) -Lbuild -lwarpdb_asan -o build/libwarpdb_adbc_asan.$(LIB_EXT) -pthread $(DL_LIB)

ubsan: $(UBSAN_CLI_OBJS) $(UBSAN_LIB_OBJS) $(UBSAN_ADBC_OBJS) | build
	$(CXX_SHARED) -std=c++23 -O1 -g -fno-omit-frame-pointer -fsanitize=undefined -fno-sanitize-recover=all $(UBSAN_CLI_OBJS) -o build/warpdb_ubsan -pthread $(DL_LIB)
	$(CXX_SHARED) -std=c++23 -O1 -g -fPIC -fno-omit-frame-pointer -fsanitize=undefined -fno-sanitize-recover=all $(UBSAN_LIB_FLAGS) $(UBSAN_LIB_OBJS) -o build/libwarpdb_ubsan.$(LIB_EXT) -pthread $(DL_LIB)
	$(CXX_SHARED) -std=c++23 -O1 -g -fPIC -fno-omit-frame-pointer -fsanitize=undefined -fno-sanitize-recover=all $(UBSAN_ADBC_FLAGS) $(UBSAN_ADBC_OBJS) -Lbuild -lwarpdb_ubsan -o build/libwarpdb_adbc_ubsan.$(LIB_EXT) -pthread $(DL_LIB)

clean:
	rm -rf build
