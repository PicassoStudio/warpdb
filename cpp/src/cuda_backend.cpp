#include "warpdb/cuda_backend.hpp"
#include "warpdb/alp_codec.hpp"
#include "warpdb/fsst_codec.hpp"
#include "warpdb/vec_simd.hpp"
#include "warpdb/german_string.hpp"
#include "warpdb/runtime_internal.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#if !(defined(__FTLC__) && defined(__linux__))
#include <dlfcn.h>
#endif
#include <fcntl.h>
#include <fstream>
#include <limits>
#include <numeric>
#include <poll.h>
#include <sstream>
#include <stdexcept>
#include <string>
#include <sys/mman.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <sys/time.h>
#include <sys/un.h>
#include <thread>
#include <unistd.h>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace warpdb {

namespace {

// ============================================================================
// ABI-Exact Minimal CUDA Driver API Declarations (ZERO <cuda.h> dependency)
// ============================================================================
using CUresult = int;
using CUdevice = int;
using CUdeviceptr = uint64_t;
using CUcontext = struct CUctx_st*;
using CUmodule = struct CUmod_st*;
using CUfunction = struct CUfunc_st*;
using CUstream = struct CUstream_st*;
using CUlinkState = struct CUlinkState_st*;

constexpr CUresult kCudaSuccess = 0;
constexpr CUresult kCudaErrorNotReady = 600;
constexpr int kCuAttrMultiprocessorCount = 16;
constexpr int kCuAttrComputeCapMajor = 75;
constexpr int kCuAttrComputeCapMinor = 76;
constexpr int kCuAttrPageableMemAccess = 88;
constexpr int kCuAttrPageableUsesHostPT = 100;
constexpr int kCuMemAdviseSetReadMostly = 1;
constexpr unsigned int kCuMemHostAllocDeviceMap = 0x02u;
constexpr unsigned int kCuStreamNonBlocking = 0x01u;
constexpr int kCuJitInputPtx = 1;
constexpr int kCuJitErrorLogBuffer = 5;
constexpr int kCuJitErrorLogBufferSizeBytes = 6;

struct CudaDriverApi {
    void* handle = nullptr;
    CUresult (*cuInit)(unsigned int) = nullptr;
    CUresult (*cuDriverGetVersion)(int*) = nullptr;
    CUresult (*cuDeviceGetCount)(int*) = nullptr;
    CUresult (*cuDeviceGet)(CUdevice*, int) = nullptr;
    CUresult (*cuDeviceGetName)(char*, int, CUdevice) = nullptr;
    CUresult (*cuDeviceGetAttribute)(int*, int, CUdevice) = nullptr;
    CUresult (*cuDeviceTotalMem)(size_t*, CUdevice) = nullptr;
    CUresult (*cuDevicePrimaryCtxRetain)(CUcontext*, CUdevice) = nullptr;
    CUresult (*cuDevicePrimaryCtxRelease)(CUdevice) = nullptr;
    CUresult (*cuCtxPushCurrent)(CUcontext) = nullptr;
    CUresult (*cuCtxPopCurrent)(CUcontext*) = nullptr;
    CUresult (*cuStreamCreate)(CUstream*, unsigned int) = nullptr;
    CUresult (*cuStreamDestroy)(CUstream) = nullptr;
    CUresult (*cuStreamQuery)(CUstream) = nullptr;
    CUresult (*cuStreamSynchronize)(CUstream) = nullptr;
    CUresult (*cuMemAlloc)(CUdeviceptr*, size_t) = nullptr;
    CUresult (*cuMemFree)(CUdeviceptr) = nullptr;
    CUresult (*cuMemsetD8Async)(CUdeviceptr, unsigned char, size_t, CUstream) = nullptr;
    CUresult (*cuMemsetD32Async)(CUdeviceptr, unsigned int, size_t, CUstream) = nullptr;
    CUresult (*cuMemcpyHtoDAsync)(CUdeviceptr, const void*, size_t, CUstream) = nullptr;
    CUresult (*cuMemcpyDtoHAsync)(void*, CUdeviceptr, size_t, CUstream) = nullptr;
    CUresult (*cuMemHostAlloc)(void**, size_t, unsigned int) = nullptr;
    CUresult (*cuMemFreeHost)(void*) = nullptr;
    CUresult (*cuMemHostGetDevicePointer)(CUdeviceptr*, void*, unsigned int) = nullptr;
    CUresult (*cuMemAdvise)(CUdeviceptr, size_t, int, CUdevice) = nullptr;
    CUresult (*cuLinkCreate)(unsigned int, int*, void**, CUlinkState*) = nullptr;
    CUresult (*cuLinkAddData)(CUlinkState, int, void*, size_t, const char*, unsigned int, int*, void**) = nullptr;
    CUresult (*cuLinkComplete)(CUlinkState, void**, size_t*) = nullptr;
    CUresult (*cuLinkDestroy)(CUlinkState) = nullptr;
    CUresult (*cuModuleLoadData)(CUmodule*, const void*) = nullptr;
    CUresult (*cuModuleUnload)(CUmodule) = nullptr;
    CUresult (*cuModuleGetFunction)(CUfunction*, CUmodule, const char*) = nullptr;
    CUresult (*cuLaunchKernel)(
        CUfunction,
        unsigned int, unsigned int, unsigned int,
        unsigned int, unsigned int, unsigned int,
        unsigned int, CUstream, void**, void**) = nullptr;
    CUresult (*cuGetErrorString)(CUresult, const char**) = nullptr;

    bool loaded() const {
        return handle && cuInit && cuDriverGetVersion && cuDeviceGetCount && cuDeviceGet &&
               cuDeviceGetName && cuDeviceGetAttribute && cuDeviceTotalMem &&
               cuDevicePrimaryCtxRetain && cuDevicePrimaryCtxRelease &&
               cuCtxPushCurrent && cuCtxPopCurrent &&
               cuStreamCreate && cuStreamDestroy && cuStreamQuery && cuStreamSynchronize &&
               cuMemAlloc && cuMemFree && cuMemsetD8Async && cuMemsetD32Async &&
               cuMemcpyHtoDAsync && cuMemcpyDtoHAsync &&
               cuMemHostAlloc && cuMemFreeHost && cuMemHostGetDevicePointer &&
               cuLinkCreate && cuLinkAddData && cuLinkComplete && cuLinkDestroy &&
               cuModuleLoadData && cuModuleUnload && cuModuleGetFunction && cuLaunchKernel;
    }

    std::string err_str(CUresult r) const {
        if (cuGetErrorString) {
            const char* s = nullptr;
            if (cuGetErrorString(r, &s) == kCudaSuccess && s) return std::string(s);
        }
        return "CUDA_ERROR_" + std::to_string(r);
    }
};

template <typename Fn>
bool load_sym(void* h, const char* name, Fn& out) {
    void* p = ::dlsym(h, name);
    if (!p) return false;
    std::memcpy(&out, &p, sizeof(out));
    return true;
}

template <typename Fn>
bool load_sym2(void* h, const char* n1, const char* n2, Fn& out) {
    return load_sym(h, n1, out) || load_sym(h, n2, out);
}

CudaDriverApi load_cuda_driver_api() {
    CudaDriverApi api{};
#if defined(__linux__)
    void* h = ::dlopen("libcuda.so.1", RTLD_LAZY | RTLD_LOCAL);
    if (!h) return api;
    api.handle = h;
    load_sym(h, "cuInit", api.cuInit);
    load_sym(h, "cuDriverGetVersion", api.cuDriverGetVersion);
    load_sym(h, "cuDeviceGetCount", api.cuDeviceGetCount);
    load_sym(h, "cuDeviceGet", api.cuDeviceGet);
    load_sym(h, "cuDeviceGetName", api.cuDeviceGetName);
    load_sym(h, "cuDeviceGetAttribute", api.cuDeviceGetAttribute);
    load_sym2(h, "cuDeviceTotalMem_v2", "cuDeviceTotalMem", api.cuDeviceTotalMem);
    load_sym(h, "cuDevicePrimaryCtxRetain", api.cuDevicePrimaryCtxRetain);
    load_sym2(h, "cuDevicePrimaryCtxRelease_v2", "cuDevicePrimaryCtxRelease", api.cuDevicePrimaryCtxRelease);
    load_sym2(h, "cuCtxPushCurrent_v2", "cuCtxPushCurrent", api.cuCtxPushCurrent);
    load_sym2(h, "cuCtxPopCurrent_v2", "cuCtxPopCurrent", api.cuCtxPopCurrent);
    load_sym(h, "cuStreamCreate", api.cuStreamCreate);
    load_sym2(h, "cuStreamDestroy_v2", "cuStreamDestroy", api.cuStreamDestroy);
    load_sym(h, "cuStreamQuery", api.cuStreamQuery);
    load_sym(h, "cuStreamSynchronize", api.cuStreamSynchronize);
    load_sym2(h, "cuMemAlloc_v2", "cuMemAlloc", api.cuMemAlloc);
    load_sym2(h, "cuMemFree_v2", "cuMemFree", api.cuMemFree);
    load_sym(h, "cuMemsetD8Async", api.cuMemsetD8Async);
    load_sym(h, "cuMemsetD32Async", api.cuMemsetD32Async);
    load_sym2(h, "cuMemcpyHtoDAsync_v2", "cuMemcpyHtoDAsync", api.cuMemcpyHtoDAsync);
    load_sym2(h, "cuMemcpyDtoHAsync_v2", "cuMemcpyDtoHAsync", api.cuMemcpyDtoHAsync);
    load_sym(h, "cuMemHostAlloc", api.cuMemHostAlloc);
    load_sym(h, "cuMemFreeHost", api.cuMemFreeHost);
    load_sym2(h, "cuMemHostGetDevicePointer_v2", "cuMemHostGetDevicePointer", api.cuMemHostGetDevicePointer);
    load_sym2(h, "cuMemAdvise_v2", "cuMemAdvise", api.cuMemAdvise);
    load_sym2(h, "cuLinkCreate_v2", "cuLinkCreate", api.cuLinkCreate);
    load_sym2(h, "cuLinkAddData_v2", "cuLinkAddData", api.cuLinkAddData);
    load_sym(h, "cuLinkComplete", api.cuLinkComplete);
    load_sym(h, "cuLinkDestroy", api.cuLinkDestroy);
    load_sym(h, "cuModuleLoadData", api.cuModuleLoadData);
    load_sym(h, "cuModuleUnload", api.cuModuleUnload);
    load_sym(h, "cuModuleGetFunction", api.cuModuleGetFunction);
    load_sym(h, "cuLaunchKernel", api.cuLaunchKernel);
    load_sym(h, "cuGetErrorString", api.cuGetErrorString);
#endif
    return api;
}

struct WarpccCudaApi {
    void* handle = nullptr;
    uint32_t (*abi_version)(void) = nullptr;
    void (*opts_init)(WarpccCudaOpts*) = nullptr;
    WarpccCudaCtx* (*create)(const WarpccCudaOpts*, char**) = nullptr;
    void (*destroy)(WarpccCudaCtx*) = nullptr;
    int (*compile_ptx)(WarpccCudaCtx*, const char*, size_t, uint32_t, uint32_t, char**, size_t*, char**) = nullptr;
    void (*free_ptr)(void*) = nullptr;

    bool loaded() const {
        return handle && abi_version && opts_init && create && destroy && compile_ptx && free_ptr;
    }
};

[[maybe_unused]] bool file_readable(const std::string& p) {
    return !p.empty() && ::access(p.c_str(), R_OK) == 0;
}

bool file_executable(const std::string& p) {
    if (p.empty()) return false;
    struct stat st{};
    return ::stat(p.c_str(), &st) == 0 && S_ISREG(st.st_mode) && ::access(p.c_str(), X_OK) == 0;
}

std::string resolve_ptx_bin(const std::string& explicit_bin) {
    if (!explicit_bin.empty()) return explicit_bin;
    if (const char* env = std::getenv("WARPCC_PTX_BIN"); env && *env) return std::string(env);
    std::string sib = InProcJitBackend::resolve_sibling_path(reinterpret_cast<const void*>(&resolve_ptx_bin), "../bin/warpcc-ptx");
    if (file_executable(sib)) return sib;
    std::string sib2 = InProcJitBackend::resolve_sibling_path(reinterpret_cast<const void*>(&resolve_ptx_bin), "warpcc-ptx");
    if (file_executable(sib2)) return sib2;
    if (const char* home = std::getenv("HOME"); home && *home) {
        std::string hbin = std::string(home) + "/.ftlc/bin/warpcc-ptx";
        if (file_executable(hbin)) return hbin;
    }
    return runtime_detail::find_in_path("warpcc-ptx");
}

WarpccCudaApi load_warpcc_cuda_api(const std::string& lib_path) {
    WarpccCudaApi api{};
#if defined(__linux__)
    if (lib_path.empty()) return api;
    void* h = ::dlopen(lib_path.c_str(), RTLD_LAZY | RTLD_LOCAL);
    if (!h) return api;
    api.handle = h;
    load_sym(h, "warpcc_cuda_abi_version", api.abi_version);
    load_sym(h, "warpcc_cuda_opts_init", api.opts_init);
    load_sym(h, "warpcc_cuda_create", api.create);
    load_sym(h, "warpcc_cuda_destroy", api.destroy);
    load_sym(h, "warpcc_cuda_compile_ptx", api.compile_ptx);
    load_sym(h, "warpcc_cuda_free", api.free_ptr);
    if (!api.loaded() || api.abi_version() != WARPCC_CUDA_ABI_VERSION) {
        ::dlclose(h);
        api = WarpccCudaApi{};
    }
#else
    (void)lib_path;
#endif
    return api;
}

std::string file_fingerprint(const std::string& p) {
    struct stat st{};
    if (p.empty() || ::stat(p.c_str(), &st) != 0) return "none";
    std::ostringstream oss;
    oss << static_cast<unsigned long long>(st.st_size) << ":"
        << static_cast<unsigned long long>(st.st_mtime);
    return oss.str();
}

// ============================================================================
// CudaPlanner Certification Helpers
// ============================================================================
bool is_gpu_scalar_type(WarpType t) {
    switch (t) {
        case WarpType::BOOL:
        case WarpType::INT32:
        case WarpType::INT64:
        case WarpType::FLOAT32:
        case WarpType::FLOAT64:
        case WarpType::DATE32:
        case WarpType::TIMESTAMP:
        case WarpType::TIMESTAMPTZ:
        case WarpType::TIME:
        case WarpType::DECIMAL64:
        case WarpType::DECIMAL128:
        case WarpType::DICT_STRING:
            return true;
        default:
            return false;
    }
}

bool is_gpu_int_key_type(WarpType t) {
    switch (t) {
        case WarpType::INT32:
        case WarpType::INT64:
        case WarpType::DATE32:
        case WarpType::TIMESTAMP:
        case WarpType::TIMESTAMPTZ:
        case WarpType::TIME:
        case WarpType::DICT_STRING:
        case WarpType::DECIMAL64:
            return true;
        default:
            return false;
    }
}

bool is_gpu_32bit_key_type(WarpType t) {
    return t == WarpType::INT32 || t == WarpType::DATE32 || t == WarpType::DICT_STRING;
}

bool is_gpu_phys_encoding(PhysEncoding pe) {
    switch (pe) {
        case PhysEncoding::RAW:
        case PhysEncoding::CONSTANT:
        case PhysEncoding::DICT_U8:
        case PhysEncoding::DICT_U16:
        case PhysEncoding::FOR_U8:
        case PhysEncoding::FOR_U16:
        case PhysEncoding::FOR_U32:
        case PhysEncoding::SCALED_U8:
        case PhysEncoding::SCALED_I16:
        case PhysEncoding::SCALED_I32:
        case PhysEncoding::ALP_F64:
        case PhysEncoding::ALP_F32:
            return true;
        default:
            return false;
    }
}

const ColumnMeta* find_plan_col_meta(const QueryPlan& plan, int32_t slot, int32_t col_idx, int32_t& out_used_pos) {
    out_used_pos = -1;
    if (slot < 0 || static_cast<size_t>(slot) >= plan.cols_used_per_slot.size()) return nullptr;
    const auto& uc = plan.cols_used_per_slot[static_cast<size_t>(slot)];
    for (size_t i = 0; i < uc.size(); ++i) {
        if (uc[i].index == col_idx) {
            out_used_pos = static_cast<int32_t>(i);
            return &uc[i];
        }
    }
    const auto& tbl = (slot == 0) ? plan.probe_table : plan.joins[static_cast<size_t>(slot - 1)].build_table;
    if (tbl && col_idx >= 0 && static_cast<size_t>(col_idx) < tbl->columns.size()) {
        return &tbl->columns[static_cast<size_t>(col_idx)];
    }
    return nullptr;
}

int32_t ensure_col_binding(
    CudaPlanSpec& spec,
    const QueryPlan& plan,
    int32_t slot,
    int32_t col_idx,
    bool allow_list_f32 = false,
    bool allow_german_str = false) {
    uint64_t k = (static_cast<uint64_t>(static_cast<uint32_t>(slot)) << 32) |
                 static_cast<uint32_t>(col_idx);
    auto it = spec.col_key_to_bind.find(k);
    if (it != spec.col_key_to_bind.end()) return it->second;

    int32_t used_pos = -1;
    const ColumnMeta* cm = find_plan_col_meta(plan, slot, col_idx, used_pos);
    if (!cm || used_pos < 0 || !cm->parent_valid_files.empty()) return -1;

    CudaColBinding cb;
    cb.table_slot = slot;
    cb.col_index = col_idx;
    cb.used_pos = used_pos;
    cb.dtype = cm->dtype;
    cb.phys = cm->phys_encoding;
    cb.phys_base = cm->phys_base;
    cb.phys_base_d = cm->phys_base_d;
    cb.phys_scale = cm->phys_scale;
    cb.decimal_scale = cm->decimal_scale;
    cb.has_nulls = cm->has_nulls && !cm->valid_file.empty();

    if (cm->dtype == WarpType::LIST) {
        if (!allow_list_f32) return -1;
        if (cm->children.size() != 1 || cm->children[0].dtype != WarpType::FLOAT32 ||
            cm->children[0].has_nulls || cm->children[0].phys_encoding != PhysEncoding::RAW) {
            return -1;
        }
        cb.is_list_f32 = true;
    } else if (cm->dtype == WarpType::FIXED_VEC) {
        if (!allow_list_f32 || cm->vec_dim <= 0 || cm->phys_encoding != PhysEncoding::RAW) return -1;
        cb.is_fixed_vec = true;
        cb.vec_elem = cm->vec_elem;
        cb.vec_dim = cm->vec_dim;
    } else if (cm->dtype == WarpType::GERMAN_STRING) {
        if (!allow_german_str ||
            (cm->phys_encoding != PhysEncoding::RAW && cm->phys_encoding != PhysEncoding::STR_FSST)) {
            return -1;
        }
        cb.is_german_str = true;
    } else {
        if (!is_gpu_scalar_type(cm->dtype) || !is_gpu_phys_encoding(cm->phys_encoding)) return -1;
    }

    int32_t bi = static_cast<int32_t>(spec.cols.size());
    spec.cols.push_back(cb);
    spec.col_key_to_bind[k] = bi;
    return bi;
}

bool ensure_param_binding(
    CudaPlanSpec& spec,
    const std::map<int32_t, ParamValue>& raw_params,
    int32_t pid,
    WarpType dtype) {
    if (!is_gpu_scalar_type(dtype)) return false;
    if (!raw_params.contains(pid)) return false;
    for (size_t i = 0; i < spec.param_ids.size(); ++i) {
        if (spec.param_ids[i] == pid) return spec.param_types[i] == dtype;
    }
    spec.param_ids.push_back(pid);
    spec.param_types.push_back(dtype);
    return true;
}

bool certify_expr(
    const ExprIRPtr& e,
    CudaPlanSpec& spec,
    const QueryPlan& plan,
    const std::map<int32_t, ParamValue>& raw_params,
    bool allow_build_slot) {
    if (!e) return true;
    if (!is_gpu_scalar_type(e->dtype)) return false;
    const int32_t max_slot = allow_build_slot ? static_cast<int32_t>(plan.joins.size()) : 0;
    switch (e->kind) {
        case ExprIR::Kind::Lit:
            return true;
        case ExprIR::Kind::Param:
            return ensure_param_binding(spec, raw_params, e->param_index, e->dtype);
        case ExprIR::Kind::ColRef:
            if (e->table_slot < 0 || e->table_slot > max_slot) return false;
            return ensure_col_binding(spec, plan, e->table_slot, e->col_index, false, false) >= 0;
        case ExprIR::Kind::Unary:
            if (e->op != "IS_NULL" && e->op != "IS_NOT_NULL" && e->op != "NOT" && e->op != "-" && e->op != "ABS") {
                return false;
            }
            return certify_expr(e->left, spec, plan, raw_params, allow_build_slot);
        case ExprIR::Kind::Cast:
            if (!e->left || !is_gpu_scalar_type(e->left->dtype)) return false;
            if (is_float(e->left->dtype) && !is_float(e->dtype)) return false;
            if (is_decimal(e->left->dtype) && !is_decimal(e->dtype) && !is_float(e->dtype)) return false;
            if (is_decimal(e->dtype) && is_decimal(e->left->dtype) && e->decimal_scale < e->left->decimal_scale) return false;
            if ((e->dtype == WarpType::DATE32 && is_timestamp(e->left->dtype)) ||
                (is_timestamp(e->dtype) && e->left->dtype == WarpType::DATE32) ||
                (e->dtype == WarpType::TIME && is_timestamp(e->left->dtype))) {
                return false;
            }
            if (e->left->dtype == WarpType::INT64 && e->dtype == WarpType::INT32) return false;
            return certify_expr(e->left, spec, plan, raw_params, allow_build_slot);
        case ExprIR::Kind::Coalesce:
            for (const auto& a : e->args) {
                if (!certify_expr(a, spec, plan, raw_params, allow_build_slot)) return false;
            }
            return !e->args.empty();
        case ExprIR::Kind::Case:
            for (const auto& w : e->whens) {
                if (!certify_expr(w.first, spec, plan, raw_params, allow_build_slot)) return false;
                if (!certify_expr(w.second, spec, plan, raw_params, allow_build_slot)) return false;
            }
            if (e->left && !certify_expr(e->left, spec, plan, raw_params, allow_build_slot)) return false;
            return !e->whens.empty();
        case ExprIR::Kind::InList:
            if (!certify_expr(e->left, spec, plan, raw_params, allow_build_slot)) return false;
            if (e->args.size() > 32) return false;
            for (const auto& a : e->args) {
                if (!certify_expr(a, spec, plan, raw_params, allow_build_slot)) return false;
            }
            return true;
        case ExprIR::Kind::Binary: {
            if (e->op != "AND" && e->op != "OR" &&
                e->op != "=" && e->op != "!=" && e->op != "<" && e->op != "<=" && e->op != ">" && e->op != ">=" &&
                e->op != "+" && e->op != "-" && e->op != "*" && e->op != "/") {
                return false;
            }
            if (e->op == "/" && is_decimal(e->dtype)) return false;
            if ((e->op == "+" || e->op == "-" || e->op == "*") && is_decimal(e->dtype)) {
                int32_t ls = (e->left && is_decimal(e->left->dtype)) ? e->left->decimal_scale : 0;
                int32_t rs = (e->right && is_decimal(e->right->dtype)) ? e->right->decimal_scale : 0;
                if (e->op == "*" && e->decimal_scale < ls + rs) return false;
                if ((e->op == "+" || e->op == "-") && (e->decimal_scale < ls || e->decimal_scale < rs)) return false;
            }
            return certify_expr(e->left, spec, plan, raw_params, allow_build_slot) &&
                   certify_expr(e->right, spec, plan, raw_params, allow_build_slot);
        }
        default:
            return false;
    }
}

bool extract_const_float_vec(
    const ExprIRPtr& arg,
    const std::map<int32_t, ParamValue>& raw_params,
    std::vector<float>& out) {
    if (!arg) return false;
    if (arg->kind == ExprIR::Kind::Param) {
        auto pit = raw_params.find(arg->param_index);
        if (pit == raw_params.end() || pit->second.is_null) return false;
        const auto& pv = pit->second;
        if (pv.fvec.size() >= 16 && pv.fvec.size() <= 16384) {
            out = pv.fvec;
            return true;
        }
        if (pv.dtype == WarpType::FIXED_VEC && pv.vec_dim >= 16 && pv.vec_dim <= 16384 && !pv.vec_raw.empty()) {
            out.resize(static_cast<size_t>(pv.vec_dim));
            decode_vec_row_to_f32(pv.vec_raw.data(), pv.vec_elem, pv.vec_dim, out.data());
            return true;
        }
        return false;
    }
    if (arg->kind != ExprIR::Kind::NestedFunc || arg->op != "LIST_LIT") return false;
    if (arg->args.size() < 16 || arg->args.size() > 16384) return false;
    out.clear();
    out.reserve(arg->args.size());
    for (const auto& el : arg->args) {
        if (!el) return false;
        double v = 0.0;
        if (el->kind == ExprIR::Kind::Lit && !el->is_null) {
            if (is_float(el->dtype)) v = el->dval;
            else if (is_integer(el->dtype)) v = static_cast<double>(el->ival);
            else if (is_decimal(el->dtype)) {
                double sc = std::pow(10.0, static_cast<double>(el->decimal_scale));
                v = (el->dtype == WarpType::DECIMAL128 ? static_cast<double>(el->i128val) : static_cast<double>(el->ival)) / sc;
            } else return false;
        } else if (el->kind == ExprIR::Kind::Unary && el->op == "-" && el->left &&
                   el->left->kind == ExprIR::Kind::Lit && !el->left->is_null) {
            if (is_float(el->left->dtype)) v = -el->left->dval;
            else if (is_integer(el->left->dtype)) v = -static_cast<double>(el->left->ival);
            else return false;
        } else {
            return false;
        }
        if (!std::isfinite(v)) return false;
        out.push_back(static_cast<float>(v));
    }
    return true;
}

bool certify_aggs_and_outputs(
    const QueryPlan& plan,
    const std::map<int32_t, ParamValue>& raw_params,
    bool is_grouped,
    bool allow_build_slot,
    CudaPlanSpec& spec) {
    if (plan.aggregates.empty() || plan.aggregates.size() > 16 || plan.having) return false;
    spec.aggs.reserve(plan.aggregates.size());
    for (const auto& ag : plan.aggregates) {
        if (ag.distinct || ag.filter) return false;
        if (ag.func != "COUNT_STAR" && ag.func != "COUNT" && ag.func != "SUM" &&
            ag.func != "AVG" && ag.func != "MIN" && ag.func != "MAX") {
            return false;
        }
        if (ag.func != "COUNT_STAR") {
            if (!ag.arg || !certify_expr(ag.arg, spec, plan, raw_params, allow_build_slot)) return false;
        }
        if (!is_gpu_scalar_type(ag.dtype)) return false;
        CudaAggItem item;
        item.func = ag.func;
        item.arg = ag.arg;
        item.dtype = ag.dtype;
        item.decimal_precision = ag.decimal_precision;
        item.decimal_scale = ag.decimal_scale;
        item.use_i128 = (ag.dtype == WarpType::DECIMAL128) ||
                        (ag.func == "AVG" && ag.arg && ag.arg->dtype == WarpType::DECIMAL128) ||
                        (ag.func == "SUM" && ag.arg && ag.arg->dtype == WarpType::DECIMAL128);
        item.is_float = is_float(ag.dtype) || (ag.func == "AVG" && !item.use_i128);
        if (is_grouped && (ag.func == "MIN" || ag.func == "MAX") && item.use_i128) {
            return false; // MIN/MAX DECIMAL128 handled on CPU for grouped agg
        }
        if (is_grouped && ag.func == "AVG" && item.use_i128) {
            // Supported cleanly via i128 sum + u64 cnt
        }
        spec.aggs.push_back(std::move(item));
    }
    // Every output must be a direct GroupKeyRef or AggRef
    for (const auto& oc : plan.outputs) {
        if (!oc.expr) return false;
        if (oc.expr->kind == ExprIR::Kind::GroupKeyRef) {
            if (!is_grouped || oc.expr->ref_index < 0 ||
                static_cast<size_t>(oc.expr->ref_index) >= plan.group_keys.size()) {
                return false;
            }
        } else if (oc.expr->kind == ExprIR::Kind::AggRef) {
            if (oc.expr->ref_index < 0 ||
                static_cast<size_t>(oc.expr->ref_index) >= plan.aggregates.size()) {
                return false;
            }
        } else {
            return false;
        }
    }
    return true;
}

bool certify_group_keys(
    const QueryPlan& plan,
    bool allow_build_slot,
    CudaPlanSpec& spec) {
    if (plan.group_keys.empty() || plan.group_keys.size() > 2) return false;
    const int32_t max_slot = allow_build_slot ? static_cast<int32_t>(plan.joins.size()) : 0;
    for (size_t gi = 0; gi < plan.group_keys.size(); ++gi) {
        const auto& ke = std::get<1>(plan.group_keys[gi]);
        if (!ke || ke->kind != ExprIR::Kind::ColRef) return false;
        if (ke->table_slot < 0 || ke->table_slot > max_slot) return false;
        if (ke->dtype == WarpType::GERMAN_STRING) {
            if (plan.group_keys.size() != 1) return false;
            int32_t bi = ensure_col_binding(spec, plan, ke->table_slot, ke->col_index, false, true);
            if (bi < 0) return false;
            spec.group_key_binds.push_back(bi);
            spec.group_key_types.push_back(ke->dtype);
            spec.group_key_bitwidths.push_back(64);
            spec.group_key_is_german_str = true;
            continue;
        }
        if (!is_gpu_int_key_type(ke->dtype)) return false;
        if (plan.group_keys.size() == 2 && !is_gpu_32bit_key_type(ke->dtype)) return false;
        int32_t bi = ensure_col_binding(spec, plan, ke->table_slot, ke->col_index, false, false);
        if (bi < 0) return false;
        if (plan.group_keys.size() == 2 && spec.cols[static_cast<size_t>(bi)].has_nulls) return false;
        spec.group_key_binds.push_back(bi);
        spec.group_key_types.push_back(ke->dtype);
        spec.group_key_bitwidths.push_back(is_gpu_32bit_key_type(ke->dtype) ? 32 : 64);
    }
    spec.est_groups = std::max<int64_t>(1, plan.est_groups);
    return true;
}

bool match_vec_score_expr(
    const ExprIRPtr& e,
    const std::map<int32_t, ParamValue>& raw_params,
    std::string& out_metric,
    VecScoreMode& out_mode,
    ExprIRPtr& out_col_arg,
    std::vector<float>& out_qvec) {
    if (!e) return false;
    ExprIRPtr inner = e;
    out_mode = VecScoreMode::Raw;

    // Match 1.0 - VEC_COSINE(col, q) (pgvector <=>) or 0.0 - VEC_DOT(col, q)
    if (e->kind == ExprIR::Kind::Binary && e->op == "-" && e->left && e->right) {
        if (e->left->kind == ExprIR::Kind::Lit && !e->left->is_null) {
            double lv = is_float(e->left->dtype) ? e->left->dval : static_cast<double>(e->left->ival);
            if (e->right->kind == ExprIR::Kind::NestedFunc && e->right->op == "VEC_COSINE" &&
                std::fabs(lv - 1.0) < 1e-12) {
                inner = e->right;
                out_mode = VecScoreMode::OneMinusCosine;
            } else if (e->right->kind == ExprIR::Kind::NestedFunc && e->right->op == "VEC_DOT" &&
                       std::fabs(lv) < 1e-12) {
                inner = e->right;
                out_mode = VecScoreMode::NegDot;
            }
        }
    } else if (e->kind == ExprIR::Kind::Unary && (e->op == "-" || e->op == "NEG") && e->left &&
               e->left->kind == ExprIR::Kind::NestedFunc && e->left->op == "VEC_DOT") {
        inner = e->left;
        out_mode = VecScoreMode::NegDot;
    }

    if (!inner || inner->kind != ExprIR::Kind::NestedFunc || inner->args.size() != 2) return false;
    if (inner->op != "VEC_DOT" && inner->op != "VEC_L2" && inner->op != "VEC_COSINE") return false;
    if (inner->args[0] && inner->args[0]->kind == ExprIR::Kind::ColRef &&
        extract_const_float_vec(inner->args[1], raw_params, out_qvec)) {
        out_col_arg = inner->args[0];
        out_metric = inner->op;
        return true;
    }
    if (inner->args[1] && inner->args[1]->kind == ExprIR::Kind::ColRef &&
        extract_const_float_vec(inner->args[0], raw_params, out_qvec)) {
        out_col_arg = inner->args[1];
        out_metric = inner->op;
        return true;
    }
    return false;
}

// Helper: bind up to max_joins INNER star-schema joins into spec.joins
bool bind_cuda_star_joins(
    const QueryPlan& plan,
    const std::map<int32_t, ParamValue>& raw_params,
    size_t max_joins,
    bool forced,
    int64_t probe_rows,
    bool require_sparse_cost_gate,
    CudaPlanSpec& spec) {
    if (plan.joins.empty() || plan.joins.size() > max_joins) return false;
    bool any_large_non_perfect = false;
    for (size_t ji = 0; ji < plan.joins.size(); ++ji) {
        const auto& j = plan.joins[ji];
        if (j.join_type != "INNER" || j.late_build_inverted) {
            return false;
        }
        if (!j.build_table || j.build_table->is_virtual || j.build_table->needs_v4_materialize()) {
            return false;
        }
        if (j.probe_keys.size() != 1 || j.build_keys.size() != 1) return false;
        const auto& pk = j.probe_keys[0];
        const auto& bk = j.build_keys[0];
        if (!pk || !bk || pk->kind != ExprIR::Kind::ColRef || bk->kind != ExprIR::Kind::ColRef) return false;
        int32_t bslot = static_cast<int32_t>(ji + 1);
        if (pk->table_slot < 0 || pk->table_slot >= bslot || bk->table_slot != bslot) return false;
        if (pk->dtype != bk->dtype || !is_gpu_int_key_type(pk->dtype)) return false;

        int64_t brows = j.build_table->num_rows;
        if (!forced && brows > 16000000) return false;
        if (!j.perfect_join_range.has_value() && brows >= 100000) any_large_non_perfect = true;

        CudaJoinSpec js;
        js.build_slot = bslot;
        js.probe_key_slot = pk->table_slot;
        js.build_has_tombstone = !j.build_table->tombstone_file.empty();
        js.probe_key_bind = ensure_col_binding(spec, plan, pk->table_slot, pk->col_index, false, false);
        js.build_key_bind = ensure_col_binding(spec, plan, bslot, bk->col_index, false, false);
        if (js.probe_key_bind < 0 || js.build_key_bind < 0) return false;
        if (j.build_filter) {
            js.build_filter = j.build_filter;
            if (!certify_expr(j.build_filter, spec, plan, raw_params, true)) return false;
        }
        if (j.post_filter) {
            js.post_filter = j.post_filter;
            if (!certify_expr(j.post_filter, spec, plan, raw_params, true)) return false;
        }
        spec.joins.push_back(std::move(js));
    }
    if (!forced && require_sparse_cost_gate) {
        // Multi-table star joins (2+ dims) on >= 5M rows OR single sparse join on >= 1M x >= 100K
        if (plan.joins.size() == 1) {
            if (!any_large_non_perfect || probe_rows < 1000000) return false;
        } else {
            if (probe_rows < 5000000 && !any_large_non_perfect) return false;
        }
    }
    return true;
}

int64_t effective_scan_rows(const QueryPlan& plan) {
    if (!plan.probe_table) return 0;
    if (!plan.zone_maps.active_rg_indices.empty() && plan.probe_table->row_group_size > 0) {
        int64_t est = static_cast<int64_t>(plan.zone_maps.active_rg_indices.size()) * plan.probe_table->row_group_size;
        return std::min(est, plan.probe_table->num_rows);
    }
    return plan.probe_table->num_rows;
}

// ============================================================================
// Host Result Assembly Utilities
// ============================================================================
struct HostCell {
    __int128 i128 = 0;
    std::string str;
    int64_t i64 = 0;
    double f64 = 0.0;
    bool is_null = false;
};

int compare_host_cell(
    const HostCell& a,
    const HostCell& b,
    WarpType t,
    bool nulls_first,
    const std::vector<std::string>* dict_vals = nullptr) {
    if (a.is_null && b.is_null) return 0;
    if (a.is_null) return nulls_first ? -1 : 1;
    if (b.is_null) return nulls_first ? 1 : -1;
    if (t == WarpType::GERMAN_STRING) {
        if (a.str < b.str) return -1;
        if (a.str > b.str) return 1;
        return 0;
    }
    if (t == WarpType::DICT_STRING && dict_vals && !dict_vals->empty()) {
        size_t ia = static_cast<size_t>(a.i64);
        size_t ib = static_cast<size_t>(b.i64);
        if (ia < dict_vals->size() && ib < dict_vals->size()) {
            const auto& sa = (*dict_vals)[ia];
            const auto& sb = (*dict_vals)[ib];
            if (sa < sb) return -1;
            if (sa > sb) return 1;
            return 0;
        }
    }
    if (t == WarpType::FLOAT32 || t == WarpType::FLOAT64) {
        bool an = std::isnan(a.f64), bn = std::isnan(b.f64);
        if (an && bn) return 0;
        if (an) return 1;
        if (bn) return -1;
        if (a.f64 < b.f64) return -1;
        if (a.f64 > b.f64) return 1;
        return 0;
    }
    if (t == WarpType::DECIMAL128) {
        if (a.i128 < b.i128) return -1;
        if (a.i128 > b.i128) return 1;
        return 0;
    }
    if (a.i64 < b.i64) return -1;
    if (a.i64 > b.i64) return 1;
    return 0;
}

void append_host_cell(ResultColumn& rc, const HostCell& c) {
    if (rc.nullable || c.is_null) {
        if (!rc.nullable) {
            size_t prev = 0;
            if (rc.dtype == WarpType::BOOL) prev = rc.data.size();
            else if (rc.dtype == WarpType::INT32 || rc.dtype == WarpType::FLOAT32 ||
                     rc.dtype == WarpType::DATE32 || rc.dtype == WarpType::DICT_STRING) prev = rc.data.size() / 4;
            else if (rc.dtype == WarpType::DECIMAL128 || rc.dtype == WarpType::GERMAN_STRING) prev = rc.data.size() / 16;
            else prev = rc.data.size() / 8;
            rc.valid.assign(prev, 1u);
            rc.nullable = true;
        }
        rc.valid.push_back(c.is_null ? 0u : 1u);
    }
    auto push_raw = [&](const void* p, size_t n) {
        const auto* bp = static_cast<const uint8_t*>(p);
        rc.data.insert(rc.data.end(), bp, bp + n);
    };
    switch (rc.dtype) {
        case WarpType::BOOL: {
            uint8_t v = c.is_null ? 0u : (c.i64 != 0 ? 1u : 0u);
            push_raw(&v, 1);
            break;
        }
        case WarpType::INT32:
        case WarpType::DATE32:
        case WarpType::DICT_STRING: {
            int32_t v = c.is_null ? 0 : static_cast<int32_t>(c.i64);
            push_raw(&v, 4);
            break;
        }
        case WarpType::FLOAT32: {
            float v = c.is_null ? 0.0f : static_cast<float>(c.f64);
            push_raw(&v, 4);
            break;
        }
        case WarpType::FLOAT64: {
            double v = c.is_null ? 0.0 : c.f64;
            push_raw(&v, 8);
            break;
        }
        case WarpType::DECIMAL128: {
            __int128 v = c.is_null ? 0 : c.i128;
            push_raw(&v, 16);
            break;
        }
        case WarpType::GERMAN_STRING: {
            GermanString gs = c.is_null ? GermanString{} : gs_encode(c.str, rc.blob);
            push_raw(&gs, sizeof(GermanString));
            break;
        }
        default: {
            int64_t v = c.is_null ? 0 : c.i64;
            push_raw(&v, 8);
            break;
        }
    }
}

void init_result_columns_from_plan(const QueryPlan& plan, ResultTable& rt) {
    rt.columns.clear();
    for (const auto& oc : plan.outputs) {
        if (oc.hidden_order_col) continue;
        ResultColumn rc;
        rc.name = oc.name;
        rc.dtype = oc.expr->dtype;
        rc.decimal_precision = oc.decimal_precision > 0 ? oc.decimal_precision : oc.expr->decimal_precision;
        rc.decimal_scale = oc.decimal_scale > 0 ? oc.decimal_scale : oc.expr->decimal_scale;
        rc.dict_values = oc.dict_values;
        rt.columns.push_back(std::move(rc));
    }
}

double recompute_exact_vec_score(
    const std::string& metric,
    VecScoreMode mode,
    const float* vp,
    const std::vector<float>& qv,
    int32_t dim) {
    if (metric == "VEC_DOT") {
        double acc = 0.0;
        for (int32_t d = 0; d < dim; ++d) acc += static_cast<double>(vp[d]) * static_cast<double>(qv[static_cast<size_t>(d)]);
        return (mode == VecScoreMode::NegDot) ? (-acc) : acc;
    }
    if (metric == "VEC_L2") {
        double acc = 0.0;
        for (int32_t d = 0; d < dim; ++d) {
            double df = static_cast<double>(vp[d]) - static_cast<double>(qv[static_cast<size_t>(d)]);
            acc += df * df;
        }
        return std::sqrt(acc);
    }
    double dot = 0.0, aa = 0.0, bb = 0.0;
    for (int32_t d = 0; d < dim; ++d) {
        double x = static_cast<double>(vp[d]);
        double y = static_cast<double>(qv[static_cast<size_t>(d)]);
        dot += x * y;
        aa += x * x;
        bb += y * y;
    }
    double denom = std::sqrt(aa * bb);
    double cos_v = (denom > 0.0) ? (dot / denom) : 0.0;
    return (mode == VecScoreMode::OneMinusCosine) ? (1.0 - cos_v) : cos_v;
}

} // namespace

// ============================================================================
// CudaPlanner::try_plan
// ============================================================================
std::optional<CudaPlanSpec> CudaPlanner::try_plan(
    const QueryPlan& plan,
    const std::map<int32_t, ParamValue>& raw_params,
    GpuMode mode,
    bool is_unified_ats,
    uint64_t gpu_mem_budget) {
    if (mode == GpuMode::Off) return std::nullopt;
    if (!plan.probe_table || plan.probe_table->is_virtual || plan.probe_table->needs_v4_materialize()) {
        return std::nullopt;
    }
    if (!plan.udfs_used.empty() || plan.has_windows || plan.has_unnest ||
        !plan.distinct_on_cols.empty() || plan.distinct || plan.witness.enabled || plan.with_ties) {
        return std::nullopt;
    }
    if (plan.joins.size() > 6) return std::nullopt;

    const int64_t probe_rows = effective_scan_rows(plan);
    const bool forced = (mode == GpuMode::On);

    // ------------------------------------------------------------------------
    // Op 1: VEC_TOPK (SELECT ..., VEC_{DOT|L2|COSINE} / (1-VEC_COSINE) / (-VEC_DOT) ... [JOIN dims] ORDER BY sc LIMIT K)
    // ------------------------------------------------------------------------
    if (plan.joins.size() <= 4 && !plan.is_aggregate && plan.group_keys.empty() && plan.aggregates.empty() &&
        !plan.having && plan.limit.has_value() && *plan.limit > 0 && plan.offset >= 0 &&
        (*plan.limit + plan.offset) <= 256 && plan.order_by.size() == 1) {
        const auto& ob = plan.order_by[0];
        if (ob.col_index >= 0 && static_cast<size_t>(ob.col_index) < plan.outputs.size()) {
            const auto& sc_expr = plan.outputs[static_cast<size_t>(ob.col_index)].expr;
            std::string vmetric;
            VecScoreMode vmode = VecScoreMode::Raw;
            ExprIRPtr col_arg;
            std::vector<float> qvec;
            if (match_vec_score_expr(sc_expr, raw_params, vmetric, vmode, col_arg, qvec) &&
                col_arg && col_arg->table_slot == 0) {
                const auto& vcm_check = plan.probe_table->columns[static_cast<size_t>(col_arg->col_index)];
                int64_t dim = static_cast<int64_t>(qvec.size());
                uint64_t row_b = (vcm_check.dtype == WarpType::FIXED_VEC)
                                     ? static_cast<uint64_t>(vec_row_bytes(vcm_check.vec_elem, vcm_check.vec_dim))
                                     : static_cast<uint64_t>(dim) * 4ULL;
                uint64_t work_bytes = static_cast<uint64_t>(std::max<int64_t>(0, probe_rows)) * row_b;
                bool dim_ok = (vcm_check.dtype != WarpType::FIXED_VEC) || (vcm_check.vec_dim == static_cast<int32_t>(dim));
                bool cost_ok = false;
                if (forced) {
                    cost_ok = true;
                } else if (is_unified_ats) {
                    cost_ok = (work_bytes >= 8ULL * 1024ULL * 1024ULL) || (probe_rows * dim >= 4000000LL);
                } else {
                    bool fits_budget = (gpu_mem_budget == 0ULL) || (work_bytes <= gpu_mem_budget / 2ULL);
                    cost_ok = fits_budget &&
                              ((work_bytes >= 32ULL * 1024ULL * 1024ULL) || (probe_rows * dim >= 32000000LL));
                }
                if (dim_ok && !(vcm_check.has_nulls && ob.nulls_first) && cost_ok) {
                    CudaPlanSpec spec;
                    spec.kind = CudaOpKind::VecTopK;
                    spec.probe_has_tombstone = !plan.probe_table->tombstone_file.empty();
                    int32_t vb = ensure_col_binding(spec, plan, 0, col_arg->col_index, true, false);
                    bool ok = (vb >= 0);
                    if (ok && !plan.joins.empty()) {
                        ok = bind_cuda_star_joins(plan, raw_params, 4, forced, probe_rows, false, spec);
                    }
                    if (ok && plan.probe_filter) {
                        spec.probe_filter = plan.probe_filter;
                        ok = certify_expr(plan.probe_filter, spec, plan, raw_params, false);
                    }
                    if (ok && plan.post_join_filter) {
                        spec.post_join_filter = plan.post_join_filter;
                        ok = certify_expr(plan.post_join_filter, spec, plan, raw_params, !plan.joins.empty());
                    }
                    // All non-score outputs must be direct ColRefs on slot 0 or joined dim slots (read on host for K winners)
                    const int32_t max_slot = static_cast<int32_t>(plan.joins.size());
                    if (ok) {
                        for (size_t oi = 0; oi < plan.outputs.size(); ++oi) {
                            if (static_cast<int32_t>(oi) == ob.col_index) continue;
                            const auto& oe = plan.outputs[oi].expr;
                            if (!oe || oe->kind != ExprIR::Kind::ColRef || oe->table_slot < 0 || oe->table_slot > max_slot) {
                                ok = false;
                                break;
                            }
                        }
                    }
                    if (ok) {
                        double qn2 = 0.0;
                        for (float v : qvec) qn2 += static_cast<double>(v) * static_cast<double>(v);
                        spec.vec_topk.metric = std::move(vmetric);
                        spec.vec_topk.score_mode = vmode;
                        spec.vec_topk.vec_col_bind = vb;
                        spec.vec_topk.query_vec = std::move(qvec);
                        spec.vec_topk.query_inv_norm = (qn2 > 0.0) ? static_cast<float>(1.0 / std::sqrt(qn2)) : 0.0f;
                        spec.vec_topk.dim = static_cast<int32_t>(dim);
                        spec.vec_topk.is_fixed_vec = (vcm_check.dtype == WarpType::FIXED_VEC);
                        spec.vec_topk.vec_elem = vcm_check.vec_elem;
                        spec.vec_topk.row_bytes = static_cast<int32_t>(row_b);
                        spec.vec_topk.top_k = static_cast<int32_t>(*plan.limit + plan.offset);
                        spec.vec_topk.desc = ob.desc;
                        spec.vec_topk.score_out_idx = ob.col_index;
                        return spec;
                    }
                }
            }
        }
    }

    // ------------------------------------------------------------------------
    // Op 5: OrderByTopK (single-table scan + filter + scalar ORDER BY col LIMIT K, K <= 256)
    // ------------------------------------------------------------------------
    if (plan.joins.empty() && !plan.is_aggregate && plan.group_keys.empty() && plan.aggregates.empty() &&
        !plan.having && plan.limit.has_value() && *plan.limit > 0 && plan.offset >= 0 &&
        (*plan.limit + plan.offset) <= 256 && plan.order_by.size() == 1) {
        if (forced) {
            const auto& ob = plan.order_by[0];
            if (ob.col_index >= 0 && static_cast<size_t>(ob.col_index) < plan.outputs.size()) {
                const auto& oe_sort = plan.outputs[static_cast<size_t>(ob.col_index)].expr;
                if (oe_sort && oe_sort->kind == ExprIR::Kind::ColRef && oe_sort->table_slot == 0 &&
                    is_gpu_scalar_type(oe_sort->dtype) && oe_sort->dtype != WarpType::DECIMAL128 &&
                    oe_sort->dtype != WarpType::DICT_STRING) {
                    CudaPlanSpec spec;
                    spec.kind = CudaOpKind::OrderByTopK;
                    spec.probe_has_tombstone = !plan.probe_table->tombstone_file.empty();
                    int32_t sb = ensure_col_binding(spec, plan, 0, oe_sort->col_index, false, false);
                    bool ok = (sb >= 0);
                    if (ok && plan.probe_filter) {
                        spec.probe_filter = plan.probe_filter;
                        ok = certify_expr(plan.probe_filter, spec, plan, raw_params, false);
                    }
                    if (ok) {
                        for (const auto& oc : plan.outputs) {
                            if (!oc.expr || oc.expr->kind != ExprIR::Kind::ColRef || oc.expr->table_slot != 0) {
                                ok = false;
                                break;
                            }
                        }
                    }
                    if (ok) {
                        spec.order_topk.sort_col_bind = sb;
                        spec.order_topk.sort_dtype = oe_sort->dtype;
                        spec.order_topk.top_k = static_cast<int32_t>(*plan.limit + plan.offset);
                        spec.order_topk.desc = ob.desc;
                        spec.order_topk.nulls_first = ob.nulls_first;
                        spec.order_topk.is_float = is_float(oe_sort->dtype);
                        return spec;
                    }
                }
            }
        }
        return std::nullopt;
    }

    // ------------------------------------------------------------------------
    // Op 3: SparseHashJoinAgg (1..6 INNER star-schema joins + global/grouped agg)
    // ------------------------------------------------------------------------
    if (!plan.joins.empty() && plan.is_aggregate && !plan.aggregates.empty() && !plan.having) {
        CudaPlanSpec spec;
        spec.kind = CudaOpKind::SparseHashJoinAgg;
        spec.probe_has_tombstone = !plan.probe_table->tombstone_file.empty();
        if (!bind_cuda_star_joins(plan, raw_params, 6, forced, probe_rows, true, spec)) {
            return std::nullopt;
        }
        if (plan.probe_filter) {
            spec.probe_filter = plan.probe_filter;
            if (!certify_expr(plan.probe_filter, spec, plan, raw_params, false)) return std::nullopt;
        }
        if (plan.post_join_filter) {
            spec.post_join_filter = plan.post_join_filter;
            if (!certify_expr(plan.post_join_filter, spec, plan, raw_params, true)) return std::nullopt;
        }
        const bool is_grouped = !plan.group_keys.empty();
        if (is_grouped && !certify_group_keys(plan, true, spec)) return std::nullopt;
        if (!certify_aggs_and_outputs(plan, raw_params, is_grouped, true, spec)) return std::nullopt;
        return spec;
    }

    // ------------------------------------------------------------------------
    // Op 2: GroupByHashAgg (single-table high-card 1- or 2-key GROUP BY)
    // ------------------------------------------------------------------------
    if (plan.joins.empty() && plan.is_aggregate && !plan.group_keys.empty() &&
        !plan.aggregates.empty() && !plan.having) {
        int64_t effective_groups = plan.est_groups;
        if (plan.dense_agg_range.has_value()) {
            int64_t span = plan.dense_agg_range->second - plan.dense_agg_range->first + 1;
            if (span > effective_groups) effective_groups = span;
        }
        if (!forced) {
            // CPU dense-array agg wins easily for <= 100K dense integer keys;
            // route high-cardinality (>= 250K groups or non-dense >= 64K) on >= 2M rows to GPU.
            const bool is_small_dense = plan.dense_agg_range.has_value() &&
                (plan.dense_agg_range->second - plan.dense_agg_range->first + 1) < 262144;
            if (is_small_dense || probe_rows < 2000000 || effective_groups < 65536 || effective_groups > 16000000) {
                return std::nullopt;
            }
        }
        CudaPlanSpec spec;
        spec.kind = CudaOpKind::GroupByHashAgg;
        spec.probe_has_tombstone = !plan.probe_table->tombstone_file.empty();
        if (!certify_group_keys(plan, false, spec)) return std::nullopt;
        spec.est_groups = std::max<int64_t>(spec.est_groups, effective_groups);
        if (plan.probe_filter) {
            spec.probe_filter = plan.probe_filter;
            if (!certify_expr(plan.probe_filter, spec, plan, raw_params, false)) return std::nullopt;
        }
        if (!certify_aggs_and_outputs(plan, raw_params, true, false, spec)) return std::nullopt;
        return spec;
    }

    // ------------------------------------------------------------------------
    // Op 4: ScanFilterGlobalAgg (large single-table scan + filter + global agg)
    // ------------------------------------------------------------------------
    if (plan.joins.empty() && plan.is_aggregate && plan.group_keys.empty() &&
        !plan.aggregates.empty() && !plan.having) {
        if (!forced && probe_rows < 30000000) return std::nullopt;
        CudaPlanSpec spec;
        spec.kind = CudaOpKind::ScanFilterGlobalAgg;
        spec.probe_has_tombstone = !plan.probe_table->tombstone_file.empty();
        if (plan.probe_filter) {
            spec.probe_filter = plan.probe_filter;
            if (!certify_expr(plan.probe_filter, spec, plan, raw_params, false)) return std::nullopt;
        }
        if (!certify_aggs_and_outputs(plan, raw_params, false, false, spec)) return std::nullopt;
        return spec;
    }

    return std::nullopt;
}

// ============================================================================
// Shared CPU-Only warpcc-ptx Zygote Unix Socket IPC Client (v2 protocol)
// ============================================================================
struct WarpPtxZygoteReqHdr {
    uint32_t magic;      // 0x574A4954U ("WJIT")
    uint32_t version;    // 2U
    uint32_t src_len;
    uint32_t opt_level;  // (1U << 16) | ((sm_arch & 0xFFU) << 8) | (opt & 0xFFU)
    uint64_t src_hash;
    uint64_t reserved;
};
static_assert(sizeof(WarpPtxZygoteReqHdr) == 32, "ReqHdr must be 32 bytes");

struct WarpPtxZygoteRespHdr {
    uint32_t magic;      // 0x574A4954U
    uint32_t status;     // 0 = OK
    uint32_t blob_len;
    uint32_t err_len;
};
static_assert(sizeof(WarpPtxZygoteRespHdr) == 16, "RespHdr must be 16 bytes");

enum class PtxSockStatus { Ok, CompileErr, TransportErr };

bool ptx_sock_wait_ready(int fd, short events, std::chrono::steady_clock::time_point deadline) {
    for (;;) {
        auto now = std::chrono::steady_clock::now();
        if (now >= deadline) return false;
        int rem_ms = static_cast<int>(
            std::chrono::duration_cast<std::chrono::milliseconds>(deadline - now).count());
        if (rem_ms <= 0) rem_ms = 1;
        struct pollfd pfd{};
        pfd.fd = fd;
        pfd.events = events;
        int rc = ::poll(&pfd, 1, rem_ms);
        if (rc > 0) return (pfd.revents & (events | POLLERR | POLLHUP)) != 0;
        if (rc < 0 && errno == EINTR) continue;
        return false;
    }
}

bool ptx_sock_write_all(int fd, const void* buf, size_t len, std::chrono::steady_clock::time_point deadline) {
    const auto* p = static_cast<const uint8_t*>(buf);
    size_t off = 0;
    while (off < len) {
        ssize_t n = ::send(fd, p + off, len - off,
#ifdef MSG_NOSIGNAL
                           MSG_NOSIGNAL
#else
                           0
#endif
        );
        if (n < 0) {
            if (errno == EINTR) continue;
            if (errno == EAGAIN || errno == EWOULDBLOCK) {
                if (!ptx_sock_wait_ready(fd, POLLOUT, deadline)) return false;
                continue;
            }
            return false;
        }
        if (n == 0) return false;
        off += static_cast<size_t>(n);
    }
    return true;
}

bool ptx_sock_read_all(int fd, void* buf, size_t len, std::chrono::steady_clock::time_point deadline) {
    auto* p = static_cast<uint8_t*>(buf);
    size_t off = 0;
    while (off < len) {
        ssize_t n = ::recv(fd, p + off, len - off, 0);
        if (n < 0) {
            if (errno == EINTR) continue;
            if (errno == EAGAIN || errno == EWOULDBLOCK) {
                if (!ptx_sock_wait_ready(fd, POLLIN, deadline)) return false;
                continue;
            }
            return false;
        }
        if (n == 0) return false;
        off += static_cast<size_t>(n);
    }
    return true;
}

PtxSockStatus compile_ptx_via_socket(
    const std::string& sock_path,
    const std::string& cu_src,
    uint32_t sm_arch,
    std::string& out_ptx,
    std::string& out_err) {
    out_ptx.clear();
    out_err.clear();
    if (sock_path.empty() || sock_path.size() >= sizeof(sockaddr_un::sun_path)) {
        out_err = "invalid PTX zygote socket path";
        return PtxSockStatus::TransportErr;
    }

    int stype = SOCK_STREAM;
#ifdef SOCK_CLOEXEC
    stype |= SOCK_CLOEXEC;
#endif
    int fd = ::socket(AF_UNIX, stype, 0);
    if (fd < 0) {
        out_err = "socket(AF_UNIX) failed";
        return PtxSockStatus::TransportErr;
    }
    struct FdGuard { int f; ~FdGuard() { if (f >= 0) ::close(f); } } fg{fd};
    (void)::fcntl(fd, F_SETFD, FD_CLOEXEC);

    int fl = ::fcntl(fd, F_GETFL, 0);
    if (fl >= 0) (void)::fcntl(fd, F_SETFL, fl | O_NONBLOCK);
    auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(25);

    sockaddr_un addr{};
    addr.sun_family = AF_UNIX;
    std::memcpy(addr.sun_path, sock_path.c_str(), sock_path.size() + 1);
    if (::connect(fd, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) != 0) {
        if (errno != EINPROGRESS) {
            out_err = "connect to PTX zygote failed";
            return PtxSockStatus::TransportErr;
        }
        if (!ptx_sock_wait_ready(fd, POLLOUT, deadline)) {
            out_err = "connect to PTX zygote timed out";
            return PtxSockStatus::TransportErr;
        }
        int so_err = 0;
        socklen_t so_len = sizeof(so_err);
        if (::getsockopt(fd, SOL_SOCKET, SO_ERROR, &so_err, &so_len) != 0 || so_err != 0) {
            out_err = "async connect to PTX zygote failed";
            return PtxSockStatus::TransportErr;
        }
    }

#if defined(__linux__) && defined(SO_PEERCRED)
    struct ucred cred{};
    socklen_t cred_len = sizeof(cred);
    if (::getsockopt(fd, SOL_SOCKET, SO_PEERCRED, &cred, &cred_len) != 0 ||
        cred.uid != ::geteuid()) {
        out_err = "PTX zygote peer UID mismatch";
        return PtxSockStatus::TransportErr;
    }
#endif

    uint64_t h = 14695981039346656037ULL;
    for (unsigned char c : cu_src) {
        h ^= c;
        h *= 1099511628211ULL;
    }

    WarpPtxZygoteReqHdr req{};
    req.magic = 0x574A4954u;
    req.version = 2u;
    req.src_len = static_cast<uint32_t>(cu_src.size());
    req.opt_level = (1u << 16) | ((sm_arch & 0xFFu) << 8) | 3u;
    req.src_hash = h;
    req.reserved = 0ULL;

    if (!ptx_sock_write_all(fd, &req, sizeof(req), deadline) ||
        !ptx_sock_write_all(fd, cu_src.data(), cu_src.size(), deadline)) {
        out_err = "write to PTX zygote failed or timed out";
        return PtxSockStatus::TransportErr;
    }

    WarpPtxZygoteRespHdr resp{};
    if (!ptx_sock_read_all(fd, &resp, sizeof(resp), deadline) || resp.magic != 0x574A4954u) {
        out_err = "read header from PTX zygote failed or timed out";
        return PtxSockStatus::TransportErr;
    }
    if (resp.blob_len > (32u << 20) || resp.err_len > (1u << 20)) {
        out_err = "PTX zygote response size out of bounds";
        return PtxSockStatus::TransportErr;
    }

    if (resp.blob_len > 0) {
        out_ptx.resize(resp.blob_len);
        if (!ptx_sock_read_all(fd, out_ptx.data(), resp.blob_len, deadline)) {
            out_ptx.clear();
            out_err = "truncated PTX blob from zygote";
            return PtxSockStatus::TransportErr;
        }
    }
    if (resp.err_len > 0) {
        out_err.resize(resp.err_len);
        if (!ptx_sock_read_all(fd, out_err.data(), resp.err_len, deadline)) {
            out_err = "truncated error log from zygote";
            return PtxSockStatus::TransportErr;
        }
    }
    if (resp.status != 0u || out_ptx.empty()) {
        if (out_err.empty()) out_err = "zygote PTX compilation failed";
        return PtxSockStatus::CompileErr;
    }
    return PtxSockStatus::Ok;
}

// ============================================================================
// CudaJitBackend::Impl
// ============================================================================
struct CudaJitBackend::Impl {
    struct LoadedMod {
        std::string key;
        CUmodule mod = nullptr;
        CUfunction main_fn = nullptr;
        std::vector<CUfunction> build_fns;
        int64_t cubin_bytes = 0;
    };

    struct DiscreteSlab {
        const void* host_ptr = nullptr;
        size_t bytes = 0;
        CUdeviceptr dev_ptr = 0;
    };

    struct CtxGuard {
        const CudaDriverApi& api;
        bool active = false;
        CtxGuard(const CudaDriverApi& a, CUcontext ctx) : api(a) {
            if (ctx && api.cuCtxPushCurrent && api.cuCtxPushCurrent(ctx) == kCudaSuccess) {
                active = true;
            }
        }
        ~CtxGuard() {
            if (active && api.cuCtxPopCurrent) {
                CUcontext popped = nullptr;
                api.cuCtxPopCurrent(&popped);
            }
        }
    };

    std::string cache_dir;
    std::string ptx_bin;
    std::string lib_path;
    std::string ptx_socket_path;
    uint64_t mem_limit_bytes = 0;
    size_t max_loaded_mods = 64;

    std::mutex mu;
    pid_t owner_pid = 0;
    CudaDriverApi cu{};
    WarpccCudaApi wcuda{};
    WarpccCudaCtx* ptx_ctx = nullptr;
    CudaDeviceSummary dev_info{};
    CUdevice cu_dev = 0;
    CUcontext cu_ctx = nullptr;
    CUstream cu_stream = nullptr;
    volatile uint32_t* host_cancel = nullptr;
    CUdeviceptr dev_cancel = 0;

    std::list<LoadedMod> mod_lru;
    std::unordered_map<std::string, std::list<LoadedMod>::iterator> mod_by_key;

    // ATS advised tracking & discrete LRU slab pool
    std::unordered_set<uint64_t> ats_advised;
    std::list<DiscreteSlab> slab_lru;
    std::unordered_map<uint64_t, std::list<DiscreteSlab>::iterator> slab_by_key;
    uint64_t slab_bytes_used = 0;

    Impl(std::string cdir, std::string pbin, std::string lpath, uint64_t mlim, size_t maxm)
        : cache_dir(std::move(cdir)),
          ptx_bin(std::move(pbin)),
          lib_path(std::move(lpath)),
          mem_limit_bytes(mlim),
          max_loaded_mods(maxm > 0 ? maxm : 1) {}

    ~Impl() {
        release_all_locked();
    }

    void reset_after_fork_locked() {
        // NEVER touch parent CUDA handles or zygote FDs in a forked child!
        mod_by_key.clear();
        mod_lru.clear();
        slab_by_key.clear();
        slab_lru.clear();
        slab_bytes_used = 0;
        ats_advised.clear();
        host_cancel = nullptr;
        dev_cancel = 0;
        cu_stream = nullptr;
        cu_ctx = nullptr;
        ptx_ctx = nullptr;
        dev_info = CudaDeviceSummary{};
        owner_pid = 0;
    }

    void release_all_locked() {
        if (owner_pid != 0 && owner_pid != ::getpid()) {
            reset_after_fork_locked();
            return;
        }
        if (cu.loaded() && cu_ctx) {
            CtxGuard cg(cu, cu_ctx);
            for (auto& m : mod_lru) {
                if (m.mod) cu.cuModuleUnload(m.mod);
            }
            mod_lru.clear();
            mod_by_key.clear();
            for (auto& s : slab_lru) {
                if (s.dev_ptr) cu.cuMemFree(s.dev_ptr);
            }
            slab_lru.clear();
            slab_by_key.clear();
            slab_bytes_used = 0;
            ats_advised.clear();
            if (host_cancel) {
                cu.cuMemFreeHost(const_cast<uint32_t*>(host_cancel));
                host_cancel = nullptr;
                dev_cancel = 0;
            }
            if (cu_stream) {
                cu.cuStreamDestroy(cu_stream);
                cu_stream = nullptr;
            }
        }
        if (cu.loaded() && cu_ctx) {
            cu.cuDevicePrimaryCtxRelease(cu_dev);
            cu_ctx = nullptr;
        }
        if (ptx_ctx && wcuda.destroy) {
            wcuda.destroy(ptx_ctx);
            ptx_ctx = nullptr;
        }
        if (wcuda.handle) {
            ::dlclose(wcuda.handle);
            wcuda = WarpccCudaApi{};
        }
        if (cu.handle) {
            ::dlclose(cu.handle);
            cu = CudaDriverApi{};
        }
        owner_pid = 0;
    }

    void ensure_local_ptx_compiler_locked() {
        if (ptx_ctx) return;
        std::string resolved_lib = CudaJitBackend::resolve_cuda_lib_path(ptx_bin, lib_path);
        if (!wcuda.loaded()) {
            wcuda = load_warpcc_cuda_api(resolved_lib);
            if (!wcuda.loaded()) {
                throw std::runtime_error("libwarpcc_cuda.so not found or incompatible ABI");
            }
        }
        WarpccCudaOpts copts;
        wcuda.opts_init(&copts);
        std::string rbin = resolve_ptx_bin(ptx_bin);
        if (!rbin.empty()) copts.warpcc_ptx_bin = rbin.c_str();
        copts.opt_level = 3;
        copts.max_workers = 2;
        copts.allow_host_includes = 0;
        char* err = nullptr;
        ptx_ctx = wcuda.create(&copts, &err);
        if (!ptx_ctx) {
            std::string msg = err ? std::string(err) : "warpcc_cuda_create failed";
            if (err) wcuda.free_ptr(err);
            throw std::runtime_error(msg);
        }
    }

    void ensure_initialized_locked() {
        pid_t cur_pid = ::getpid();
        if (owner_pid != 0 && owner_pid != cur_pid) {
            reset_after_fork_locked();
        }
        if (cu_ctx && owner_pid == cur_pid) return;

        if (!cu.loaded()) {
            cu = load_cuda_driver_api();
            if (!cu.loaded()) {
                throw std::runtime_error("CUDA driver (libcuda.so.1) not available");
            }
        }
        CUresult r = cu.cuInit(0);
        if (r != kCudaSuccess) {
            throw std::runtime_error("cuInit failed: " + cu.err_str(r));
        }
        int cnt = 0;
        r = cu.cuDeviceGetCount(&cnt);
        if (r != kCudaSuccess || cnt <= 0) {
            throw std::runtime_error("No CUDA GPU devices detected");
        }
        r = cu.cuDeviceGet(&cu_dev, 0);
        if (r != kCudaSuccess) {
            throw std::runtime_error("cuDeviceGet(0) failed: " + cu.err_str(r));
        }
        int maj = 0, min = 0, sms = 0, pma = 0, hpt = 0, drv = 0;
        char dname[128] = {};
        size_t tot_mem = 0;
        cu.cuDriverGetVersion(&drv);
        cu.cuDeviceGetName(dname, sizeof(dname), cu_dev);
        cu.cuDeviceGetAttribute(&maj, kCuAttrComputeCapMajor, cu_dev);
        cu.cuDeviceGetAttribute(&min, kCuAttrComputeCapMinor, cu_dev);
        cu.cuDeviceGetAttribute(&sms, kCuAttrMultiprocessorCount, cu_dev);
        cu.cuDeviceGetAttribute(&pma, kCuAttrPageableMemAccess, cu_dev);
        cu.cuDeviceGetAttribute(&hpt, kCuAttrPageableUsesHostPT, cu_dev);
        cu.cuDeviceTotalMem(&tot_mem, cu_dev);

        int32_t sm_arch = maj * 10 + min;
        if (sm_arch < 70) {
            throw std::runtime_error("CUDA GPU compute capability sm_" + std::to_string(sm_arch) + " is below minimum sm_70");
        }
        dev_info.available = true;
        dev_info.unified_ats = (pma != 0 && hpt != 0);
        dev_info.sm_arch = sm_arch;
        dev_info.sm_count = sms > 0 ? sms : 16;
        dev_info.driver_version = drv;
        dev_info.total_mem_bytes = static_cast<uint64_t>(tot_mem);
        dev_info.device_name = dname;

        // If a shared CPU-only PTX zygote socket is configured and accessible, skip spawning
        // local warpcc-ptx subprocesses (falls back lazily only if socket compile fails).
        const bool has_ptx_sock = !ptx_socket_path.empty() && ::access(ptx_socket_path.c_str(), R_OK | W_OK) == 0;
        if (!has_ptx_sock) {
            ensure_local_ptx_compiler_locked();
        }
        if (!cu_ctx) {
            r = cu.cuDevicePrimaryCtxRetain(&cu_ctx, cu_dev);
            if (r != kCudaSuccess || !cu_ctx) {
                throw std::runtime_error("cuDevicePrimaryCtxRetain failed: " + cu.err_str(r));
            }
            CtxGuard cg(cu, cu_ctx);
            r = cu.cuStreamCreate(&cu_stream, kCuStreamNonBlocking);
            if (r != kCudaSuccess) {
                cu.cuDevicePrimaryCtxRelease(cu_dev);
                cu_ctx = nullptr;
                throw std::runtime_error("cuStreamCreate failed: " + cu.err_str(r));
            }
            void* hc = nullptr;
            r = cu.cuMemHostAlloc(&hc, 64, kCuMemHostAllocDeviceMap);
            if (r != kCudaSuccess || !hc) {
                cu.cuStreamDestroy(cu_stream);
                cu_stream = nullptr;
                cu.cuDevicePrimaryCtxRelease(cu_dev);
                cu_ctx = nullptr;
                throw std::runtime_error("cuMemHostAlloc(cancel) failed: " + cu.err_str(r));
            }
            host_cancel = static_cast<volatile uint32_t*>(hc);
            *host_cancel = 0u;
            r = cu.cuMemHostGetDevicePointer(&dev_cancel, hc, 0);
            if (r != kCudaSuccess) {
                cu.cuMemFreeHost(hc);
                host_cancel = nullptr;
                cu.cuStreamDestroy(cu_stream);
                cu_stream = nullptr;
                cu.cuDevicePrimaryCtxRelease(cu_dev);
                cu_ctx = nullptr;
                throw std::runtime_error("cuMemHostGetDevicePointer(cancel) failed: " + cu.err_str(r));
            }
        }
        owner_pid = cur_pid;
    }

    uint64_t effective_budget_locked() const {
        uint64_t def_b = (dev_info.total_mem_bytes > 0) ? (dev_info.total_mem_bytes * 3ULL / 4ULL) : (4ULL << 30);
        if (mem_limit_bytes > 0 && mem_limit_bytes < def_b) return mem_limit_bytes;
        return def_b;
    }

    void evict_slabs_for_locked(size_t need_bytes) {
        uint64_t budget = effective_budget_locked();
        if (need_bytes > budget) {
            throw std::runtime_error("GPU working set (" + std::to_string(need_bytes) +
                                     " bytes) exceeds gpu_memory_limit (" + std::to_string(budget) + " bytes)");
        }
        while (!slab_lru.empty() && slab_bytes_used + need_bytes > budget) {
            auto& victim = slab_lru.back();
            uint64_t vk = reinterpret_cast<uintptr_t>(victim.host_ptr) ^ (static_cast<uint64_t>(victim.bytes) * 0x9e3779b97f4a7c15ULL);
            if (victim.dev_ptr) cu.cuMemFree(victim.dev_ptr);
            slab_bytes_used -= victim.bytes;
            slab_by_key.erase(vk);
            slab_lru.pop_back();
        }
    }

    CUdeviceptr map_ro_buffer_locked(const void* host_ptr, size_t bytes) {
        if (!host_ptr || bytes == 0) return 0;
        if (dev_info.unified_ats) {
            CUdeviceptr dp = static_cast<CUdeviceptr>(reinterpret_cast<uintptr_t>(host_ptr));
            uint64_t k = dp ^ (static_cast<uint64_t>(bytes) * 0x9e3779b97f4a7c15ULL);
            if (cu.cuMemAdvise && bytes >= 65536 && !ats_advised.contains(k)) {
                cu.cuMemAdvise(dp, bytes, kCuMemAdviseSetReadMostly, cu_dev);
                if (ats_advised.size() > 4096) ats_advised.clear();
                ats_advised.insert(k);
            }
            return dp;
        }
        uint64_t k = reinterpret_cast<uintptr_t>(host_ptr) ^ (static_cast<uint64_t>(bytes) * 0x9e3779b97f4a7c15ULL);
        auto it = slab_by_key.find(k);
        if (it != slab_by_key.end() && it->second->host_ptr == host_ptr && it->second->bytes == bytes) {
            slab_lru.splice(slab_lru.begin(), slab_lru, it->second);
            return it->second->dev_ptr;
        }
        evict_slabs_for_locked(bytes);
        CUdeviceptr dp = 0;
        CUresult r = cu.cuMemAlloc(&dp, bytes);
        if (r != kCudaSuccess) {
            throw std::runtime_error("cuMemAlloc(slab) failed: " + cu.err_str(r));
        }
        r = cu.cuMemcpyHtoDAsync(dp, host_ptr, bytes, cu_stream);
        if (r != kCudaSuccess) {
            cu.cuMemFree(dp);
            throw std::runtime_error("cuMemcpyHtoDAsync(slab) failed: " + cu.err_str(r));
        }
        slab_lru.push_front({host_ptr, bytes, dp});
        slab_by_key[k] = slab_lru.begin();
        slab_bytes_used += bytes;
        return dp;
    }

    struct TempDevBuf {
        const CudaDriverApi* cu = nullptr;
        CUdeviceptr ptr = 0;
        size_t bytes = 0;
        TempDevBuf() = default;
        TempDevBuf(const CudaDriverApi* a, size_t n) : cu(a), bytes(n) {
            if (n > 0) {
                CUresult r = cu->cuMemAlloc(&ptr, n);
                if (r != kCudaSuccess) {
                    ptr = 0;
                    throw std::runtime_error("cuMemAlloc(" + std::to_string(n) + ") failed: " + cu->err_str(r));
                }
            }
        }
        ~TempDevBuf() {
            if (ptr && cu && cu->cuMemFree) cu->cuMemFree(ptr);
        }
        TempDevBuf(const TempDevBuf&) = delete;
        TempDevBuf& operator=(const TempDevBuf&) = delete;
        TempDevBuf(TempDevBuf&& o) noexcept : cu(o.cu), ptr(o.ptr), bytes(o.bytes) { o.ptr = 0; o.bytes = 0; }
        TempDevBuf& operator=(TempDevBuf&& o) noexcept {
            if (this != &o) {
                if (ptr && cu && cu->cuMemFree) cu->cuMemFree(ptr);
                cu = o.cu; ptr = o.ptr; bytes = o.bytes;
                o.ptr = 0; o.bytes = 0;
            }
            return *this;
        }
    };

    void wait_stream_cancellable_locked(volatile uint32_t* ext_cancel) {
        if (!ext_cancel) {
            CUresult r = cu.cuStreamSynchronize(cu_stream);
            if (r != kCudaSuccess) {
                throw std::runtime_error("cuStreamSynchronize failed: " + cu.err_str(r));
            }
            return;
        }
        while (true) {
            if (*ext_cancel != 0u && host_cancel) {
                *host_cancel = 1u;
                std::atomic_thread_fence(std::memory_order_release);
            }
            CUresult r = cu.cuStreamQuery(cu_stream);
            if (r == kCudaSuccess) break;
            if (r != kCudaErrorNotReady) {
                throw std::runtime_error("cuStreamQuery failed: " + cu.err_str(r));
            }
            std::this_thread::sleep_for(std::chrono::microseconds(200));
        }
        if (*ext_cancel != 0u || (host_cancel && *host_cancel != 0u)) {
            throw std::runtime_error("Query cancelled");
        }
    }

    LoadedMod& get_or_compile_mod_locked(
        const CudaCodegenResult& cg,
        bool use_cache,
        double& out_compile_ms,
        bool& out_cache_hit) {
        std::string rbin = resolve_ptx_bin(ptx_bin);
        std::string ckey = runtime_detail::hash_hex_128(
            "wcuda1|sm" + std::to_string(dev_info.sm_arch) + "|" + file_fingerprint(rbin) + "|" + cg.cu_src);

        auto t0 = std::chrono::steady_clock::now();
        if (use_cache) {
            auto it = mod_by_key.find(ckey);
            if (it != mod_by_key.end()) {
                mod_lru.splice(mod_lru.begin(), mod_lru, it->second);
                out_compile_ms = 0.0;
                out_cache_hit = true;
                return *mod_lru.begin();
            }
        }

        std::string cubin_dir = cache_dir + "/cuda";
        std::string cubin_path = cubin_dir + "/" + ckey + ".cubin";
        std::vector<uint8_t> cubin_bytes;
        bool l2_hit = false;
        if (use_cache) {
            std::ifstream ifs(cubin_path, std::ios::binary | std::ios::ate);
            if (ifs) {
                std::streamsize sz = ifs.tellg();
                if (sz > 64 && sz < (32 << 20)) {
                    cubin_bytes.resize(static_cast<size_t>(sz));
                    ifs.seekg(0, std::ios::beg);
                    if (ifs.read(reinterpret_cast<char*>(cubin_bytes.data()), sz)) {
                        l2_hit = true;
                    } else {
                        cubin_bytes.clear();
                    }
                }
            }
        }

        if (!l2_hit) {
            std::string sock_ptx;
            std::string sock_err;
            const char* ptx_ptr = nullptr;
            size_t ptx_len = 0;
            char* local_ptx = nullptr;
            if (!ptx_socket_path.empty()) {
                // When a pre-fork CPU-only PTX zygote socket is configured (e.g. inside
                // PostgreSQL backends), NEVER fork a local compiler after cu_ctx exists.
                PtxSockStatus st = compile_ptx_via_socket(
                    ptx_socket_path, cg.cu_src, static_cast<uint32_t>(dev_info.sm_arch),
                    sock_ptx, sock_err);
                if (st == PtxSockStatus::Ok) {
                    ptx_ptr = sock_ptx.data();
                    ptx_len = sock_ptx.size();
                } else if (st == PtxSockStatus::CompileErr) {
                    throw std::runtime_error("CUDA PTX compile error (zygote): " + sock_err);
                } else {
                    throw std::runtime_error("CUDA PTX zygote transport unavailable: " + sock_err);
                }
            } else {
                ensure_local_ptx_compiler_locked();
                char* diag = nullptr;
                int rc = wcuda.compile_ptx(
                    ptx_ctx, cg.cu_src.data(), cg.cu_src.size(),
                    static_cast<uint32_t>(dev_info.sm_arch), 0u,
                    &local_ptx, &ptx_len, &diag);
                if (rc != 0 || !local_ptx || ptx_len == 0) {
                    std::string msg = diag ? std::string(diag) : "warpcc_cuda_compile_ptx failed";
                    if (local_ptx) wcuda.free_ptr(local_ptx);
                    if (diag) wcuda.free_ptr(diag);
                    throw std::runtime_error("CUDA PTX compile error: " + msg);
                }
                if (diag) wcuda.free_ptr(diag);
                ptx_ptr = local_ptx;
            }

            char err_log[2048] = {};
            size_t err_log_sz = sizeof(err_log);
            int lopts[2] = {kCuJitErrorLogBuffer, kCuJitErrorLogBufferSizeBytes};
            void* lvals[2] = {err_log, reinterpret_cast<void*>(err_log_sz)};
            CUlinkState lst = nullptr;
            CUresult lr = cu.cuLinkCreate(2, lopts, lvals, &lst);
            if (lr != kCudaSuccess || !lst) {
                if (local_ptx) wcuda.free_ptr(local_ptx);
                throw std::runtime_error("cuLinkCreate failed: " + cu.err_str(lr));
            }
            lr = cu.cuLinkAddData(lst, kCuJitInputPtx, const_cast<char*>(ptx_ptr), ptx_len, "warpdb_query.ptx", 0, nullptr, nullptr);
            if (local_ptx) wcuda.free_ptr(local_ptx);
            if (lr != kCudaSuccess) {
                cu.cuLinkDestroy(lst);
                throw std::runtime_error("cuLinkAddData(PTX) failed: " + cu.err_str(lr) +
                                         (err_log[0] ? (std::string(" | ") + err_log) : ""));
            }
            void* linked_cubin = nullptr;
            size_t linked_sz = 0;
            lr = cu.cuLinkComplete(lst, &linked_cubin, &linked_sz);
            if (lr != kCudaSuccess || !linked_cubin || linked_sz == 0) {
                cu.cuLinkDestroy(lst);
                throw std::runtime_error("cuLinkComplete failed: " + cu.err_str(lr) +
                                         (err_log[0] ? (std::string(" | ") + err_log) : ""));
            }
            cubin_bytes.assign(static_cast<const uint8_t*>(linked_cubin),
                               static_cast<const uint8_t*>(linked_cubin) + linked_sz);
            cu.cuLinkDestroy(lst);

            if (use_cache && !cache_dir.empty()) {
                ensure_dir(cubin_dir);
                std::string tmp_p = cubin_path + ".tmp." + std::to_string(::getpid());
                std::ofstream ofs(tmp_p, std::ios::binary | std::ios::trunc);
                if (ofs) {
                    ofs.write(reinterpret_cast<const char*>(cubin_bytes.data()),
                              static_cast<std::streamsize>(cubin_bytes.size()));
                    ofs.close();
                    if (ofs.good()) ::rename(tmp_p.c_str(), cubin_path.c_str());
                    else std::remove(tmp_p.c_str());
                }
            }
        }

        CUmodule mod = nullptr;
        CUresult mr = cu.cuModuleLoadData(&mod, cubin_bytes.data());
        if (mr != kCudaSuccess || !mod) {
            throw std::runtime_error("cuModuleLoadData failed: " + cu.err_str(mr));
        }
        CUfunction main_fn = nullptr;
        mr = cu.cuModuleGetFunction(&main_fn, mod, cg.kernel_name.c_str());
        if (mr != kCudaSuccess || !main_fn) {
            cu.cuModuleUnload(mod);
            throw std::runtime_error("cuModuleGetFunction(" + cg.kernel_name + ") failed: " + cu.err_str(mr));
        }
        std::vector<CUfunction> build_fns;
        build_fns.reserve(cg.build_kernel_names.size());
        for (const auto& bname : cg.build_kernel_names) {
            CUfunction bfn = nullptr;
            mr = cu.cuModuleGetFunction(&bfn, mod, bname.c_str());
            if (mr != kCudaSuccess || !bfn) {
                cu.cuModuleUnload(mod);
                throw std::runtime_error("cuModuleGetFunction(" + bname + ") failed: " + cu.err_str(mr));
            }
            build_fns.push_back(bfn);
        }

        out_compile_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        out_cache_hit = l2_hit;

        if (!use_cache) {
            // Evict any existing entry under same key and store temporarily at front
            auto old = mod_by_key.find(ckey);
            if (old != mod_by_key.end()) {
                if (old->second->mod) cu.cuModuleUnload(old->second->mod);
                mod_lru.erase(old->second);
                mod_by_key.erase(old);
            }
        }
        while (mod_lru.size() >= max_loaded_mods) {
            auto& victim = mod_lru.back();
            if (victim.mod) cu.cuModuleUnload(victim.mod);
            mod_by_key.erase(victim.key);
            mod_lru.pop_back();
        }
        mod_lru.push_front({ckey, mod, main_fn, std::move(build_fns), static_cast<int64_t>(cubin_bytes.size())});
        mod_by_key[ckey] = mod_lru.begin();
        return *mod_lru.begin();
    }

    // Helper: pack column & param pointers for cuLaunchKernel
    struct PackedColParamArgs {
        std::vector<CUdeviceptr> dptrs;
        std::vector<uint64_t> u64s;
        std::vector<int64_t> i64s;
        std::vector<int32_t> i32s;
        std::vector<uint32_t> u32s;
        std::vector<uint8_t> u8s;
        std::vector<float> f32s;
        std::vector<double> f64s;

        // Reserve up front so addresses never invalidate!
        void reserve_for(size_t n_cols, size_t n_params) {
            size_t m = n_cols * 3 + n_params * 3 + 16;
            dptrs.reserve(m);
            u64s.reserve(m);
            i64s.reserve(m);
            i32s.reserve(m);
            u32s.reserve(m);
            u8s.reserve(m);
            f32s.reserve(m);
            f64s.reserve(m);
        }

        void push_dptr(std::vector<void*>& kargs, CUdeviceptr p) {
            dptrs.push_back(p);
            kargs.push_back(&dptrs.back());
        }
        void push_u64(std::vector<void*>& kargs, uint64_t v) {
            u64s.push_back(v);
            kargs.push_back(&u64s.back());
        }
        void push_i64(std::vector<void*>& kargs, int64_t v) {
            i64s.push_back(v);
            kargs.push_back(&i64s.back());
        }
        void push_i32(std::vector<void*>& kargs, int32_t v) {
            i32s.push_back(v);
            kargs.push_back(&i32s.back());
        }
        void push_u32(std::vector<void*>& kargs, uint32_t v) {
            u32s.push_back(v);
            kargs.push_back(&u32s.back());
        }
        void push_u8(std::vector<void*>& kargs, uint8_t v) {
            u8s.push_back(v);
            kargs.push_back(&u8s.back());
        }
        void push_f32(std::vector<void*>& kargs, float v) {
            f32s.push_back(v);
            kargs.push_back(&f32s.back());
        }
        void push_f64(std::vector<void*>& kargs, double v) {
            f64s.push_back(v);
            kargs.push_back(&f64s.back());
        }
    };

    void append_col_and_param_kargs_locked(
        const CudaPlanSpec& spec,
        const BoundHostTables& bound,
        const std::map<int32_t, ParamValue>& raw_params,
        int32_t filter_slot_only,
        PackedColParamArgs& store,
        std::vector<void*>& kargs) {
        for (size_t bi = 0; bi < spec.cols.size(); ++bi) {
            const auto& cb = spec.cols[bi];
            if (filter_slot_only >= 0 && cb.table_slot != filter_slot_only) continue;
            const auto& ht = bound.tables[static_cast<size_t>(cb.table_slot)];
            const auto& hc = ht.cols[static_cast<size_t>(cb.col_index)];
            if (cb.phys == PhysEncoding::CONSTANT) {
                store.push_dptr(kargs, 0);
            } else {
                if (cb.phys == PhysEncoding::ALP_F64 || cb.phys == PhysEncoding::ALP_F32) {
                    if (!alp_validate_buffer(static_cast<const uint8_t*>(hc.data), hc.data_bytes,
                                             ht.num_rows, cb.phys == PhysEncoding::ALP_F64)) {
                        throw std::runtime_error("Corrupt ALP column buffer detected before GPU launch");
                    }
                } else if (cb.phys == PhysEncoding::STR_FSST) {
                    if (!fsst_validate_buffer(static_cast<const uint8_t*>(hc.data), hc.data_bytes, ht.num_rows)) {
                        throw std::runtime_error("Corrupt STR_FSST column buffer detected before GPU launch");
                    }
                }
                store.push_dptr(kargs, map_ro_buffer_locked(hc.data, hc.data_bytes));
            }
            if (cb.has_nulls) {
                store.push_dptr(kargs, map_ro_buffer_locked(hc.valid, hc.valid_bytes));
            }
            if (cb.is_list_f32) {
                if (hc.n_children < 1 || !hc.children) {
                    throw std::runtime_error("Missing LIST<FLOAT32> child buffer for GPU VEC_TOPK");
                }
                store.push_dptr(kargs, map_ro_buffer_locked(hc.children[0].data, hc.children[0].data_bytes));
            }
            if (cb.is_german_str && cb.phys != PhysEncoding::STR_FSST) {
                store.push_dptr(kargs, map_ro_buffer_locked(hc.blob, hc.blob_bytes));
            }
        }
        for (size_t pi = 0; pi < spec.param_ids.size(); ++pi) {
            int32_t pid = spec.param_ids[pi];
            WarpType pt = spec.param_types[pi];
            auto it = raw_params.find(pid);
            const ParamValue& pv = it->second;
            uint32_t ok = pv.is_null ? 0u : 1u;
            if (pt == WarpType::DECIMAL128) {
                uint64_t lo = static_cast<uint64_t>(static_cast<unsigned __int128>(pv.i128val));
                int64_t hi = static_cast<int64_t>(static_cast<unsigned __int128>(pv.i128val) >> 64);
                store.push_u64(kargs, lo);
                store.push_i64(kargs, hi);
                store.push_u32(kargs, ok);
            } else if (pt == WarpType::BOOL) {
                store.push_u8(kargs, pv.ival != 0 ? 1u : 0u);
                store.push_u32(kargs, ok);
            } else if (pt == WarpType::INT32 || pt == WarpType::DATE32 || pt == WarpType::DICT_STRING) {
                store.push_i32(kargs, static_cast<int32_t>(pv.ival));
                store.push_u32(kargs, ok);
            } else if (pt == WarpType::FLOAT32) {
                store.push_f32(kargs, static_cast<float>(pv.dval));
                store.push_u32(kargs, ok);
            } else if (pt == WarpType::FLOAT64) {
                store.push_f64(kargs, pv.dval);
                store.push_u32(kargs, ok);
            } else {
                store.push_i64(kargs, pv.ival);
                store.push_u32(kargs, ok);
            }
        }
    }

    struct JoinHtDev {
        TempDevBuf d_keys;
        TempDevBuf d_row_p1;
        uint64_t mask = 0;
    };

    bool build_join_hts_locked(
        const CudaPlanSpec& spec,
        const BoundHostTables& bound,
        const std::map<int32_t, ParamValue>& raw_params,
        LoadedMod& lmod,
        bool reject_dups,
        volatile uint32_t* ext_cancel,
        std::vector<JoinHtDev>& out_jhts) {
        out_jhts.clear();
        out_jhts.reserve(spec.joins.size());
        const uint64_t max_cap = 64ULL << 20;
        const uint64_t budget = effective_budget_locked();
        uint64_t total_ht_bytes = 0;

        for (size_t ji = 0; ji < spec.joins.size(); ++ji) {
            const auto& j = spec.joins[ji];
            const int64_t build_rows = bound.tables[static_cast<size_t>(j.build_slot)].num_rows;
            uint64_t jht_cap = 1024ULL;
            uint64_t target = static_cast<uint64_t>(std::max<int64_t>(build_rows, 256)) * 2ULL;
            while (jht_cap < target && jht_cap < max_cap) jht_cap <<= 1;

            const unsigned int b_grid = static_cast<unsigned int>(
                std::min<int64_t>(std::max<int64_t>(1, (build_rows + 255) / 256),
                                  static_cast<int64_t>(dev_info.sm_count) * 8LL));
            bool built_ok = false;
            for (int attempt = 0; attempt < 3; ++attempt) {
                uint64_t need = jht_cap * 16ULL;
                if (total_ht_bytes + need > budget / 2ULL) return false;
                TempDevBuf d_jkeys(&cu, static_cast<size_t>(jht_cap) * 8);
                TempDevBuf d_jrowp1(&cu, static_cast<size_t>(jht_cap) * 8);
                TempDevBuf d_jovf(&cu, 4);
                TempDevBuf d_jdup(&cu, reject_dups ? 4 : 0);
                cu.cuMemsetD8Async(d_jrowp1.ptr, 0u, d_jrowp1.bytes, cu_stream);
                cu.cuMemsetD32Async(d_jovf.ptr, 0u, 1, cu_stream);
                if (reject_dups) cu.cuMemsetD32Async(d_jdup.ptr, 0u, 1, cu_stream);

                PackedColParamArgs bstore;
                bstore.reserve_for(spec.cols.size() + 10, spec.param_ids.size());
                std::vector<void*> bargs;
                append_col_and_param_kargs_locked(spec, bound, raw_params, j.build_slot, bstore, bargs);
                bstore.push_dptr(bargs, d_jkeys.ptr);
                bstore.push_dptr(bargs, d_jrowp1.ptr);
                bstore.push_dptr(bargs, d_jovf.ptr);
                if (reject_dups) bstore.push_dptr(bargs, d_jdup.ptr);
                bstore.push_u64(bargs, jht_cap - 1ULL);
                bstore.push_i64(bargs, build_rows);
                if (j.build_has_tombstone) {
                    CUdeviceptr bt = map_ro_buffer_locked(
                        bound.tables[static_cast<size_t>(j.build_slot)].tombstone,
                        static_cast<size_t>((build_rows + 63) / 64) * 8);
                    bstore.push_dptr(bargs, bt);
                }
                bstore.push_dptr(bargs, dev_cancel);

                if (host_cancel) *host_cancel = (ext_cancel && *ext_cancel != 0u) ? 1u : 0u;
                CUresult lr = cu.cuLaunchKernel(lmod.build_fns[ji], b_grid, 1, 1, 256, 1, 1, 0, cu_stream, bargs.data(), nullptr);
                if (lr != kCudaSuccess) throw std::runtime_error("cuLaunchKernel(join_build) failed: " + cu.err_str(lr));

                uint32_t h_ovf = 0, h_dup = 0;
                cu.cuMemcpyDtoHAsync(&h_ovf, d_jovf.ptr, 4, cu_stream);
                if (reject_dups) cu.cuMemcpyDtoHAsync(&h_dup, d_jdup.ptr, 4, cu_stream);
                wait_stream_cancellable_locked(ext_cancel);

                if (h_ovf != 0u) {
                    if (jht_cap * 2ULL <= max_cap) {
                        jht_cap <<= 1;
                        continue;
                    }
                    return false;
                }
                if (reject_dups && h_dup != 0u) {
                    return false; // non-unique dim key -> fallback to exact CPU join+topk
                }
                total_ht_bytes += need;
                out_jhts.push_back({std::move(d_jkeys), std::move(d_jrowp1), jht_cap - 1ULL});
                built_ok = true;
                break;
            }
            if (!built_ok) return false;
        }
        return true;
    }

    // Shared helper: gather winning rows from any table slot (0 = probe, 1..J = dims) into rc
    static void gather_slot_column_rows(
        const TableMeta& tbl,
        const ColumnMeta& cm,
        const std::vector<int64_t>& rids,
        ResultColumn& rc) {
        const uint8_t* shm_base = nullptr;
        size_t shm_len = 0;
        struct ShmUnmapGuard {
            const uint8_t*& base;
            size_t& len;
            ~ShmUnmapGuard() {
                if (base && len > 0) ::munmap(const_cast<uint8_t*>(base), len);
            }
        } shm_guard{shm_base, shm_len};
        if (tbl.is_inmem_shm && tbl.shm_fd >= 0 && !rids.empty()) {
            struct stat st{};
            if (::fstat(tbl.shm_fd, &st) == 0 && st.st_size > 0) {
                void* p = ::mmap(nullptr, static_cast<size_t>(st.st_size), PROT_READ, MAP_SHARED, tbl.shm_fd, 0);
                if (p != MAP_FAILED) {
                    shm_base = static_cast<const uint8_t*>(p);
                    shm_len = static_cast<size_t>(st.st_size);
                }
            }
        }
        for (int64_t rid : rids) {
            ResultColumn single;
            bool ok_sl = false;
            if (tbl.is_inmem_shm) {
                ok_sl = (shm_base != nullptr) && slice_shm_column(shm_base, shm_len, cm, rid, 1, rc.name, single);
            } else {
                ok_sl = slice_disk_column(tbl, cm, rid, 1, rc.name, single);
            }
            if (!ok_sl) {
                throw std::runtime_error("Failed to slice winning column '" + cm.name + "'");
            }
            if (single.nullable && !single.valid.empty() && single.valid[0] == 0) {
                if (!rc.nullable) {
                    rc.valid.assign(static_cast<size_t>(rc.data.size() / std::max<size_t>(1, single.data.size())), 1u);
                    rc.nullable = true;
                }
                rc.valid.push_back(0u);
            } else if (rc.nullable) {
                rc.valid.push_back(1u);
            }
            if (is_gs_backed(rc.dtype)) {
                GermanString gs{};
                std::memcpy(&gs, single.data.data(), sizeof(GermanString));
                std::string sv = gs_decode(gs, single.blob.data());
                GermanString enc = gs_encode(sv, rc.blob);
                const auto* bp = reinterpret_cast<const uint8_t*>(&enc);
                rc.data.insert(rc.data.end(), bp, bp + sizeof(GermanString));
            } else {
                rc.data.insert(rc.data.end(), single.data.begin(), single.data.end());
            }
        }
    }

    std::optional<ResultTable> run_vec_topk_locked(
        const CudaPlanSpec& spec,
        const QueryPlan& plan,
        const BoundHostTables& bound,
        const std::map<int32_t, ParamValue>& raw_params,
        LoadedMod& lmod,
        volatile uint32_t* ext_cancel) {
        const auto& vt = spec.vec_topk;
        const size_t n_joins = spec.joins.size();
        std::vector<JoinHtDev> jhts;
        if (n_joins > 0) {
            if (!build_join_hts_locked(spec, bound, raw_params, lmod, /*reject_dups=*/true, ext_cancel, jhts)) {
                return std::nullopt;
            }
        }

        const int64_t n_rows = bound.tables[0].num_rows;
        const int32_t top_k = vt.top_k;
        const unsigned int grid_x = static_cast<unsigned int>(
            std::min<int64_t>(std::max<int64_t>(1, (n_rows + 7) / 8),
                              static_cast<int64_t>(dev_info.sm_count) * 4LL));

        std::vector<uint8_t> encoded_q;
        size_t q_upload_bytes = static_cast<size_t>(vt.dim) * sizeof(float);
        const void* q_upload_ptr = vt.query_vec.data();
        if (vt.is_fixed_vec && vt.vec_elem != VecElem::F32) {
            encoded_q.assign(static_cast<size_t>(vt.row_bytes), 0U);
            encode_f32_to_vec_row(vt.query_vec.data(), vt.vec_elem, vt.dim, encoded_q.data());
            q_upload_ptr = encoded_q.data();
            q_upload_bytes = encoded_q.size();
        }
        TempDevBuf d_qvec(&cu, q_upload_bytes);
        cu.cuMemcpyHtoDAsync(d_qvec.ptr, q_upload_ptr, d_qvec.bytes, cu_stream);

        TempDevBuf d_rgs(&cu, plan.zone_maps.active_rg_indices.size() * sizeof(int32_t));
        if (!plan.zone_maps.active_rg_indices.empty()) {
            cu.cuMemcpyHtoDAsync(d_rgs.ptr, plan.zone_maps.active_rg_indices.data(), d_rgs.bytes, cu_stream);
        }

        const size_t total_cands = static_cast<size_t>(grid_x) * static_cast<size_t>(top_k);
        TempDevBuf d_scores(&cu, total_cands * sizeof(float));
        TempDevBuf d_rids(&cu, total_cands * sizeof(int64_t));
        TempDevBuf d_dim_rids(&cu, n_joins > 0 ? total_cands * n_joins * sizeof(int64_t) : 0);

        PackedColParamArgs store;
        store.reserve_for(spec.cols.size() + n_joins * 3 + 16, spec.param_ids.size());
        std::vector<void*> kargs;
        append_col_and_param_kargs_locked(spec, bound, raw_params, n_joins > 0 ? -1 : 0, store, kargs);
        for (size_t ji = 0; ji < n_joins; ++ji) {
            store.push_dptr(kargs, jhts[ji].d_keys.ptr);
            store.push_dptr(kargs, jhts[ji].d_row_p1.ptr);
            store.push_u64(kargs, jhts[ji].mask);
        }

        int32_t n_rgs = static_cast<int32_t>(plan.zone_maps.active_rg_indices.size());
        int64_t rg_sz = bound.tables[0].row_group_size;
        CUdeviceptr d_tomb = spec.probe_has_tombstone
            ? map_ro_buffer_locked(bound.tables[0].tombstone, static_cast<size_t>((n_rows + 63) / 64) * 8)
            : 0;
        store.push_i64(kargs, n_rows);
        store.push_dptr(kargs, d_rgs.ptr);
        store.push_i32(kargs, n_rgs);
        store.push_i64(kargs, rg_sz);
        if (spec.probe_has_tombstone) store.push_dptr(kargs, d_tomb);
        store.push_dptr(kargs, dev_cancel);
        store.push_dptr(kargs, d_qvec.ptr);
        store.push_f32(kargs, vt.query_inv_norm);
        store.push_i32(kargs, vt.dim);
        store.push_i32(kargs, top_k);
        store.push_dptr(kargs, d_scores.ptr);
        store.push_dptr(kargs, d_rids.ptr);
        if (n_joins > 0) store.push_dptr(kargs, d_dim_rids.ptr);

        if (host_cancel) *host_cancel = (ext_cancel && *ext_cancel != 0u) ? 1u : 0u;
        CUresult lr = cu.cuLaunchKernel(lmod.main_fn, grid_x, 1, 1, 256, 1, 1, 0, cu_stream, kargs.data(), nullptr);
        if (lr != kCudaSuccess) throw std::runtime_error("cuLaunchKernel(vec_topk) failed: " + cu.err_str(lr));

        std::vector<float> h_scores(total_cands, 0.0f);
        std::vector<int64_t> h_rids(total_cands, -1);
        std::vector<int64_t> h_dim_rids(n_joins > 0 ? total_cands * n_joins : 0, -1);
        cu.cuMemcpyDtoHAsync(h_scores.data(), d_scores.ptr, d_scores.bytes, cu_stream);
        cu.cuMemcpyDtoHAsync(h_rids.data(), d_rids.ptr, d_rids.bytes, cu_stream);
        if (n_joins > 0) cu.cuMemcpyDtoHAsync(h_dim_rids.data(), d_dim_rids.ptr, d_dim_rids.bytes, cu_stream);
        wait_stream_cancellable_locked(ext_cancel);

        struct Cand { double sc; int64_t rid; size_t raw_idx; };
        std::vector<Cand> cands;
        cands.reserve(total_cands);
        const auto& vcb = spec.cols[static_cast<size_t>(vt.vec_col_bind)];
        const auto& vhc = bound.tables[0].cols[static_cast<size_t>(vcb.col_index)];
        const auto* v_offs = vt.is_fixed_vec ? nullptr : static_cast<const int32_t*>(vhc.data);
        const auto* v_ch0 = vt.is_fixed_vec ? nullptr : static_cast<const float*>(vhc.children[0].data);
        const auto* v_raw = vt.is_fixed_vec ? static_cast<const uint8_t*>(vhc.data) : nullptr;
        const int32_t m_id = (vt.metric == "VEC_L2") ? 1 : ((vt.metric == "VEC_DOT") ? 2 : 0);

        for (size_t i = 0; i < total_cands; ++i) {
            int64_t r = h_rids[i];
            if (r < 0 || r >= n_rows) continue;
            double exact_sc = 0.0;
            if (vt.is_fixed_vec) {
                exact_sc = score_fixed_vec_row(
                    v_raw + static_cast<size_t>(r) * static_cast<size_t>(vt.row_bytes),
                    static_cast<const uint8_t*>(q_upload_ptr), vt.vec_elem, vt.dim, m_id);
                if (vt.metric == "VEC_DOT" && vt.score_mode == VecScoreMode::NegDot) exact_sc = -exact_sc;
                if (vt.metric == "VEC_COSINE" && vt.score_mode == VecScoreMode::OneMinusCosine) exact_sc = 1.0 - exact_sc;
            } else {
                exact_sc = recompute_exact_vec_score(vt.metric, vt.score_mode, v_ch0 + v_offs[r], vt.query_vec, vt.dim);
            }
            if (!std::isnan(exact_sc)) cands.push_back({exact_sc, r, i});
        }
        // If vector column can contain NULLs and non-NULL winners < top_k, fall back to CPU
        // so NULL-score rows are returned in exact SQL NULLS LAST order.
        if (plan.probe_table->columns[static_cast<size_t>(vcb.col_index)].has_nulls &&
            static_cast<int32_t>(cands.size()) < top_k) {
            return std::nullopt;
        }
        std::sort(cands.begin(), cands.end(), [&](const Cand& a, const Cand& b) {
            if (a.sc != b.sc) return vt.desc ? (a.sc > b.sc) : (a.sc < b.sc);
            return a.rid < b.rid;
        });

        int64_t off = plan.offset;
        int64_t lim = plan.limit.value_or(static_cast<int64_t>(cands.size()));
        ResultTable rt;
        init_result_columns_from_plan(plan, rt);
        if (off >= static_cast<int64_t>(cands.size())) {
            rt.num_rows = 0;
            return rt;
        }
        size_t end_i = std::min(cands.size(), static_cast<size_t>(off + lim));
        std::vector<std::vector<int64_t>> win_rids_by_slot(n_joins + 1);
        std::vector<double> win_scores;
        for (size_t i = static_cast<size_t>(off); i < end_i; ++i) {
            win_rids_by_slot[0].push_back(cands[i].rid);
            for (size_t ji = 0; ji < n_joins; ++ji) {
                win_rids_by_slot[ji + 1].push_back(h_dim_rids[cands[i].raw_idx * n_joins + ji]);
            }
            win_scores.push_back(cands[i].sc);
        }
        rt.num_rows = static_cast<int64_t>(win_scores.size());

        size_t vis_ci = 0;
        for (size_t oi = 0; oi < plan.outputs.size(); ++oi) {
            if (plan.outputs[oi].hidden_order_col) continue;
            ResultColumn& rc = rt.columns[vis_ci++];
            if (static_cast<int32_t>(oi) == vt.score_out_idx) {
                for (double s : win_scores) {
                    HostCell hc;
                    hc.f64 = s;
                    append_host_cell(rc, hc);
                }
            } else {
                const auto& oe = plan.outputs[oi].expr;
                const auto& tbl = (oe->table_slot == 0)
                    ? *plan.probe_table
                    : *plan.joins[static_cast<size_t>(oe->table_slot - 1)].build_table;
                const auto& cm = tbl.columns[static_cast<size_t>(oe->col_index)];
                gather_slot_column_rows(tbl, cm, win_rids_by_slot[static_cast<size_t>(oe->table_slot)], rc);
            }
        }
        return rt;
    }

    ResultTable run_order_topk_locked(
        const CudaPlanSpec& spec,
        const QueryPlan& plan,
        const BoundHostTables& bound,
        const std::map<int32_t, ParamValue>& raw_params,
        LoadedMod& lmod,
        volatile uint32_t* ext_cancel) {
        const auto& ot = spec.order_topk;
        const int64_t n_rows = bound.tables[0].num_rows;
        const int32_t top_k = ot.top_k;
        const unsigned int grid_x = static_cast<unsigned int>(
            std::min<int64_t>(std::max<int64_t>(1, (n_rows + 255) / 256),
                              static_cast<int64_t>(dev_info.sm_count) * 4LL));

        TempDevBuf d_rgs(&cu, plan.zone_maps.active_rg_indices.size() * sizeof(int32_t));
        if (!plan.zone_maps.active_rg_indices.empty()) {
            cu.cuMemcpyHtoDAsync(d_rgs.ptr, plan.zone_maps.active_rg_indices.data(), d_rgs.bytes, cu_stream);
        }

        const size_t total_cands = static_cast<size_t>(grid_x) * static_cast<size_t>(top_k);
        TempDevBuf d_keys(&cu, total_cands * 8);
        TempDevBuf d_nulls(&cu, total_cands);
        TempDevBuf d_rids(&cu, total_cands * 8);

        PackedColParamArgs store;
        store.reserve_for(spec.cols.size() + 12, spec.param_ids.size());
        std::vector<void*> kargs;
        append_col_and_param_kargs_locked(spec, bound, raw_params, 0, store, kargs);

        int32_t n_rgs = static_cast<int32_t>(plan.zone_maps.active_rg_indices.size());
        int64_t rg_sz = bound.tables[0].row_group_size;
        CUdeviceptr d_tomb = spec.probe_has_tombstone
            ? map_ro_buffer_locked(bound.tables[0].tombstone, static_cast<size_t>((n_rows + 63) / 64) * 8)
            : 0;
        store.push_i64(kargs, n_rows);
        store.push_dptr(kargs, d_rgs.ptr);
        store.push_i32(kargs, n_rgs);
        store.push_i64(kargs, rg_sz);
        if (spec.probe_has_tombstone) store.push_dptr(kargs, d_tomb);
        store.push_dptr(kargs, dev_cancel);
        store.push_i32(kargs, top_k);
        store.push_dptr(kargs, d_keys.ptr);
        store.push_dptr(kargs, d_nulls.ptr);
        store.push_dptr(kargs, d_rids.ptr);

        if (host_cancel) *host_cancel = (ext_cancel && *ext_cancel != 0u) ? 1u : 0u;
        CUresult lr = cu.cuLaunchKernel(lmod.main_fn, grid_x, 1, 1, 256, 1, 1, 0, cu_stream, kargs.data(), nullptr);
        if (lr != kCudaSuccess) throw std::runtime_error("cuLaunchKernel(order_topk) failed: " + cu.err_str(lr));

        std::vector<uint64_t> h_keys(total_cands, 0);
        std::vector<uint8_t> h_nulls(total_cands, 0);
        std::vector<int64_t> h_rids(total_cands, -1);
        cu.cuMemcpyDtoHAsync(h_keys.data(), d_keys.ptr, d_keys.bytes, cu_stream);
        cu.cuMemcpyDtoHAsync(h_nulls.data(), d_nulls.ptr, d_nulls.bytes, cu_stream);
        cu.cuMemcpyDtoHAsync(h_rids.data(), d_rids.ptr, d_rids.bytes, cu_stream);
        wait_stream_cancellable_locked(ext_cancel);

        struct Cand { HostCell key; int64_t rid; };
        std::vector<Cand> cands;
        cands.reserve(total_cands);
        for (size_t i = 0; i < total_cands; ++i) {
            if (h_rids[i] < 0 || h_rids[i] >= n_rows) continue;
            HostCell hc;
            hc.is_null = (h_nulls[i] != 0u);
            if (!hc.is_null) {
                if (ot.is_float) std::memcpy(&hc.f64, &h_keys[i], 8);
                else hc.i64 = static_cast<int64_t>(h_keys[i]);
            }
            cands.push_back({std::move(hc), h_rids[i]});
        }
        std::sort(cands.begin(), cands.end(), [&](const Cand& a, const Cand& b) {
            int c = compare_host_cell(a.key, b.key, ot.sort_dtype, ot.nulls_first);
            if (c != 0) return ot.desc ? (c > 0) : (c < 0);
            return a.rid < b.rid;
        });

        int64_t off = plan.offset;
        int64_t lim = plan.limit.value_or(static_cast<int64_t>(cands.size()));
        ResultTable rt;
        init_result_columns_from_plan(plan, rt);
        if (off >= static_cast<int64_t>(cands.size())) {
            rt.num_rows = 0;
            return rt;
        }
        size_t end_i = std::min(cands.size(), static_cast<size_t>(off + lim));
        std::vector<int64_t> win_rids;
        for (size_t i = static_cast<size_t>(off); i < end_i; ++i) win_rids.push_back(cands[i].rid);
        rt.num_rows = static_cast<int64_t>(win_rids.size());

        size_t vis_ci = 0;
        for (size_t oi = 0; oi < plan.outputs.size(); ++oi) {
            if (plan.outputs[oi].hidden_order_col) continue;
            ResultColumn& rc = rt.columns[vis_ci++];
            const auto& oe = plan.outputs[oi].expr;
            const auto& cm = plan.probe_table->columns[static_cast<size_t>(oe->col_index)];
            gather_slot_column_rows(*plan.probe_table, cm, win_rids, rc);
        }
        return rt;
    }

    ResultTable run_global_agg_locked(
        const CudaPlanSpec& spec,
        const QueryPlan& plan,
        const BoundHostTables& bound,
        const std::map<int32_t, ParamValue>& raw_params,
        LoadedMod& lmod,
        const std::vector<JoinHtDev>& jhts,
        volatile uint32_t* ext_cancel) {
        const int64_t n_rows = bound.tables[0].num_rows;
        const unsigned int grid_x = static_cast<unsigned int>(
            std::min<int64_t>(std::max<int64_t>(1, (n_rows + 255) / 256),
                              static_cast<int64_t>(dev_info.sm_count) * 8LL));
        const size_t n_blks = static_cast<size_t>(grid_x);

        struct AggDevBufs {
            TempDevBuf b0, b1, b2;
        };
        std::vector<AggDevBufs> abufs(spec.aggs.size());
        for (size_t ai = 0; ai < spec.aggs.size(); ++ai) {
            const auto& ag = spec.aggs[ai];
            if (ag.func == "COUNT_STAR" || ag.func == "COUNT") {
                abufs[ai].b0 = TempDevBuf(&cu, n_blks * 8);
            } else if (ag.func == "SUM" || ag.func == "AVG") {
                if (ag.use_i128) {
                    abufs[ai].b0 = TempDevBuf(&cu, n_blks * 8);
                    abufs[ai].b1 = TempDevBuf(&cu, n_blks * 8);
                    abufs[ai].b2 = TempDevBuf(&cu, n_blks * 8);
                } else {
                    abufs[ai].b0 = TempDevBuf(&cu, n_blks * 8);
                    abufs[ai].b1 = TempDevBuf(&cu, n_blks * 8);
                }
            } else if (ag.func == "MIN" || ag.func == "MAX") {
                if (ag.use_i128) {
                    abufs[ai].b0 = TempDevBuf(&cu, n_blks * 8);
                    abufs[ai].b1 = TempDevBuf(&cu, n_blks * 8);
                    abufs[ai].b2 = TempDevBuf(&cu, n_blks * 4);
                } else {
                    abufs[ai].b0 = TempDevBuf(&cu, n_blks * 8);
                    abufs[ai].b1 = TempDevBuf(&cu, n_blks * 4);
                }
            }
        }

        TempDevBuf d_rgs(&cu, plan.zone_maps.active_rg_indices.size() * sizeof(int32_t));
        if (!plan.zone_maps.active_rg_indices.empty()) {
            cu.cuMemcpyHtoDAsync(d_rgs.ptr, plan.zone_maps.active_rg_indices.data(), d_rgs.bytes, cu_stream);
        }

        PackedColParamArgs store;
        store.reserve_for(spec.cols.size() + spec.aggs.size() * 3 + jhts.size() * 3 + 12, spec.param_ids.size());
        std::vector<void*> kargs;
        const int32_t filter_slot = (spec.kind == CudaOpKind::SparseHashJoinAgg) ? -1 : 0;
        append_col_and_param_kargs_locked(spec, bound, raw_params, filter_slot, store, kargs);

        for (size_t ai = 0; ai < spec.aggs.size(); ++ai) {
            const auto& ag = spec.aggs[ai];
            if (ag.func == "COUNT_STAR" || ag.func == "COUNT") {
                store.push_dptr(kargs, abufs[ai].b0.ptr);
            } else if (ag.func == "SUM" || ag.func == "AVG") {
                store.push_dptr(kargs, abufs[ai].b0.ptr);
                store.push_dptr(kargs, abufs[ai].b1.ptr);
                if (ag.use_i128) store.push_dptr(kargs, abufs[ai].b2.ptr);
            } else if (ag.func == "MIN" || ag.func == "MAX") {
                store.push_dptr(kargs, abufs[ai].b0.ptr);
                store.push_dptr(kargs, abufs[ai].b1.ptr);
                if (ag.use_i128) store.push_dptr(kargs, abufs[ai].b2.ptr);
            }
        }
        for (const auto& jh : jhts) {
            store.push_dptr(kargs, jh.d_keys.ptr);
            store.push_dptr(kargs, jh.d_row_p1.ptr);
            store.push_u64(kargs, jh.mask);
        }
        int32_t n_rgs = static_cast<int32_t>(plan.zone_maps.active_rg_indices.size());
        int64_t rg_sz = bound.tables[0].row_group_size;
        CUdeviceptr d_tomb = spec.probe_has_tombstone
            ? map_ro_buffer_locked(bound.tables[0].tombstone, static_cast<size_t>((n_rows + 63) / 64) * 8)
            : 0;
        store.push_i64(kargs, n_rows);
        store.push_dptr(kargs, d_rgs.ptr);
        store.push_i32(kargs, n_rgs);
        store.push_i64(kargs, rg_sz);
        if (spec.probe_has_tombstone) store.push_dptr(kargs, d_tomb);
        store.push_dptr(kargs, dev_cancel);

        if (host_cancel) *host_cancel = (ext_cancel && *ext_cancel != 0u) ? 1u : 0u;
        CUresult lr = cu.cuLaunchKernel(lmod.main_fn, grid_x, 1, 1, 256, 1, 1, 0, cu_stream, kargs.data(), nullptr);
        if (lr != kCudaSuccess) throw std::runtime_error("cuLaunchKernel(global_agg) failed: " + cu.err_str(lr));

        struct AggHostBufs {
            std::vector<uint64_t> u64_0, u64_1;
            std::vector<int64_t> i64_0, i64_1;
            std::vector<double> f64_0;
            std::vector<uint32_t> u32_0;
        };
        std::vector<AggHostBufs> hbufs(spec.aggs.size());
        for (size_t ai = 0; ai < spec.aggs.size(); ++ai) {
            const auto& ag = spec.aggs[ai];
            if (ag.func == "COUNT_STAR" || ag.func == "COUNT") {
                hbufs[ai].u64_0.resize(n_blks);
                cu.cuMemcpyDtoHAsync(hbufs[ai].u64_0.data(), abufs[ai].b0.ptr, n_blks * 8, cu_stream);
            } else if (ag.func == "SUM" || ag.func == "AVG") {
                if (ag.use_i128) {
                    hbufs[ai].u64_0.resize(n_blks);
                    hbufs[ai].i64_0.resize(n_blks);
                    hbufs[ai].u64_1.resize(n_blks);
                    cu.cuMemcpyDtoHAsync(hbufs[ai].u64_0.data(), abufs[ai].b0.ptr, n_blks * 8, cu_stream);
                    cu.cuMemcpyDtoHAsync(hbufs[ai].i64_0.data(), abufs[ai].b1.ptr, n_blks * 8, cu_stream);
                    cu.cuMemcpyDtoHAsync(hbufs[ai].u64_1.data(), abufs[ai].b2.ptr, n_blks * 8, cu_stream);
                } else if (ag.is_float) {
                    hbufs[ai].f64_0.resize(n_blks);
                    hbufs[ai].u64_1.resize(n_blks);
                    cu.cuMemcpyDtoHAsync(hbufs[ai].f64_0.data(), abufs[ai].b0.ptr, n_blks * 8, cu_stream);
                    cu.cuMemcpyDtoHAsync(hbufs[ai].u64_1.data(), abufs[ai].b1.ptr, n_blks * 8, cu_stream);
                } else {
                    hbufs[ai].i64_0.resize(n_blks);
                    hbufs[ai].u64_1.resize(n_blks);
                    cu.cuMemcpyDtoHAsync(hbufs[ai].i64_0.data(), abufs[ai].b0.ptr, n_blks * 8, cu_stream);
                    cu.cuMemcpyDtoHAsync(hbufs[ai].u64_1.data(), abufs[ai].b1.ptr, n_blks * 8, cu_stream);
                }
            } else if (ag.func == "MIN" || ag.func == "MAX") {
                hbufs[ai].u32_0.resize(n_blks);
                if (ag.use_i128) {
                    hbufs[ai].u64_0.resize(n_blks);
                    hbufs[ai].i64_0.resize(n_blks);
                    cu.cuMemcpyDtoHAsync(hbufs[ai].u64_0.data(), abufs[ai].b0.ptr, n_blks * 8, cu_stream);
                    cu.cuMemcpyDtoHAsync(hbufs[ai].i64_0.data(), abufs[ai].b1.ptr, n_blks * 8, cu_stream);
                    cu.cuMemcpyDtoHAsync(hbufs[ai].u32_0.data(), abufs[ai].b2.ptr, n_blks * 4, cu_stream);
                } else if (ag.is_float) {
                    hbufs[ai].f64_0.resize(n_blks);
                    cu.cuMemcpyDtoHAsync(hbufs[ai].f64_0.data(), abufs[ai].b0.ptr, n_blks * 8, cu_stream);
                    cu.cuMemcpyDtoHAsync(hbufs[ai].u32_0.data(), abufs[ai].b1.ptr, n_blks * 4, cu_stream);
                } else {
                    hbufs[ai].i64_0.resize(n_blks);
                    cu.cuMemcpyDtoHAsync(hbufs[ai].i64_0.data(), abufs[ai].b0.ptr, n_blks * 8, cu_stream);
                    cu.cuMemcpyDtoHAsync(hbufs[ai].u32_0.data(), abufs[ai].b1.ptr, n_blks * 4, cu_stream);
                }
            }
        }
        wait_stream_cancellable_locked(ext_cancel);

        // Merge block results on host with exact SQL NULL semantics
        std::vector<HostCell> agg_vals(spec.aggs.size());
        for (size_t ai = 0; ai < spec.aggs.size(); ++ai) {
            const auto& ag = spec.aggs[ai];
            HostCell& c = agg_vals[ai];
            if (ag.func == "COUNT_STAR" || ag.func == "COUNT") {
                uint64_t tot = 0;
                for (uint64_t v : hbufs[ai].u64_0) tot += v;
                c.i64 = static_cast<int64_t>(tot);
            } else if (ag.func == "SUM" || ag.func == "AVG") {
                uint64_t tot_cnt = 0;
                for (uint64_t v : hbufs[ai].u64_1) tot_cnt += v;
                if (tot_cnt == 0) {
                    c.is_null = true;
                } else if (ag.use_i128) {
                    __int128 tot = 0;
                    for (size_t b = 0; b < n_blks; ++b) {
                        __int128 bv = (static_cast<__int128>(hbufs[ai].i64_0[b]) << 64) |
                                      static_cast<unsigned __int128>(hbufs[ai].u64_0[b]);
                        tot += bv;
                    }
                    if (ag.func == "AVG") {
                        double scale = std::pow(10.0, static_cast<double>(ag.decimal_scale));
                        c.f64 = (static_cast<double>(tot) / scale) / static_cast<double>(tot_cnt);
                    } else {
                        c.i128 = tot;
                    }
                } else if (ag.is_float) {
                    double tot = 0.0;
                    for (double v : hbufs[ai].f64_0) tot += v;
                    c.f64 = (ag.func == "AVG") ? (tot / static_cast<double>(tot_cnt)) : tot;
                } else {
                    int64_t tot = 0;
                    for (int64_t v : hbufs[ai].i64_0) tot += v;
                    if (ag.func == "AVG") c.f64 = static_cast<double>(tot) / static_cast<double>(tot_cnt);
                    else c.i64 = tot;
                }
            } else if (ag.func == "MIN" || ag.func == "MAX") {
                bool is_min = (ag.func == "MIN");
                bool has = false;
                for (size_t b = 0; b < n_blks; ++b) {
                    if (hbufs[ai].u32_0[b] == 0u) continue;
                    if (ag.use_i128) {
                        __int128 bv = (static_cast<__int128>(hbufs[ai].i64_0[b]) << 64) |
                                      static_cast<unsigned __int128>(hbufs[ai].u64_0[b]);
                        if (!has || (is_min ? (bv < c.i128) : (bv > c.i128))) { c.i128 = bv; has = true; }
                    } else if (ag.is_float) {
                        double bv = hbufs[ai].f64_0[b];
                        if (!has || (is_min ? (bv < c.f64) : (bv > c.f64))) { c.f64 = bv; has = true; }
                    } else {
                        int64_t bv = hbufs[ai].i64_0[b];
                        if (!has || (is_min ? (bv < c.i64) : (bv > c.i64))) { c.i64 = bv; has = true; }
                    }
                }
                c.is_null = !has;
            }
        }

        ResultTable rt;
        init_result_columns_from_plan(plan, rt);
        if (plan.offset > 0 || (plan.limit.has_value() && *plan.limit == 0)) {
            rt.num_rows = 0;
            return rt;
        }
        rt.num_rows = 1;
        size_t vis_ci = 0;
        for (const auto& oc : plan.outputs) {
            if (oc.hidden_order_col) continue;
            append_host_cell(rt.columns[vis_ci++], agg_vals[static_cast<size_t>(oc.expr->ref_index)]);
        }
        return rt;
    }

    std::optional<ResultTable> run_group_agg_locked(
        const CudaPlanSpec& spec,
        const QueryPlan& plan,
        const BoundHostTables& bound,
        const std::map<int32_t, ParamValue>& raw_params,
        LoadedMod& lmod,
        const std::vector<JoinHtDev>& jhts,
        volatile uint32_t* ext_cancel) {
        const int64_t n_rows = bound.tables[0].num_rows;
        uint64_t ht_cap = 1024ULL;
        uint64_t target = static_cast<uint64_t>(std::max<int64_t>(spec.est_groups, 256)) * 2ULL;
        if (!plan.dense_agg_range.has_value() && n_rows >= 2000000 && target < 262144ULL) {
            target = 262144ULL;
        }
        while (ht_cap < target && ht_cap < (32ULL << 20)) ht_cap <<= 1;

        const uint64_t max_cap = 32ULL << 20;
        const uint64_t budget = effective_budget_locked();
        const unsigned int grid_x = static_cast<unsigned int>(
            std::min<int64_t>(std::max<int64_t>(1, (n_rows + 255) / 256),
                              static_cast<int64_t>(dev_info.sm_count) * 8LL));

        TempDevBuf d_rgs(&cu, plan.zone_maps.active_rg_indices.size() * sizeof(int32_t));
        if (!plan.zone_maps.active_rg_indices.empty()) {
            cu.cuMemcpyHtoDAsync(d_rgs.ptr, plan.zone_maps.active_rg_indices.data(), d_rgs.bytes, cu_stream);
        }

        for (int attempt = 0; attempt < 5; ++attempt) {
            const uint64_t n_slots = ht_cap + 2ULL;
            size_t bytes_per_slot = 12ULL; // keys(8) + valid_mask(4)
            for (const auto& ag : spec.aggs) {
                if (ag.func == "AVG") bytes_per_slot += ag.use_i128 ? 24ULL : 16ULL;
                else if (ag.use_i128) bytes_per_slot += 16ULL;
                else bytes_per_slot += 8ULL;
            }
            if (n_slots * bytes_per_slot > budget / 2ULL) {
                return std::nullopt; // too big for GPU budget -> clean CPU fallback
            }

            TempDevBuf d_keys(&cu, static_cast<size_t>(n_slots) * 8);
            TempDevBuf d_vmask(&cu, static_cast<size_t>(n_slots) * 4);
            TempDevBuf d_ovf(&cu, 4);
            if (spec.group_key_is_german_str) {
                cu.cuMemsetD8Async(d_keys.ptr, 0u, static_cast<size_t>(n_slots) * 8, cu_stream);
            } else {
                cu.cuMemsetD8Async(d_keys.ptr, 0xFFu, static_cast<size_t>(ht_cap) * 8, cu_stream);
                cu.cuMemsetD8Async(d_keys.ptr + ht_cap * 8, 0u, 16, cu_stream); // sentinel + null slots = 0
            }
            cu.cuMemsetD8Async(d_vmask.ptr, 0u, d_vmask.bytes, cu_stream);
            cu.cuMemsetD32Async(d_ovf.ptr, 0u, 1, cu_stream);

            struct HtAggBufs { TempDevBuf b0, b1, b2; };
            std::vector<HtAggBufs> hba(spec.aggs.size());
            for (size_t ai = 0; ai < spec.aggs.size(); ++ai) {
                const auto& ag = spec.aggs[ai];
                if (ag.func == "COUNT_STAR" || ag.func == "COUNT") {
                    hba[ai].b0 = TempDevBuf(&cu, static_cast<size_t>(n_slots) * 8);
                    cu.cuMemsetD8Async(hba[ai].b0.ptr, 0u, hba[ai].b0.bytes, cu_stream);
                } else if (ag.func == "SUM" || ag.func == "AVG") {
                    hba[ai].b0 = TempDevBuf(&cu, static_cast<size_t>(n_slots) * 8);
                    cu.cuMemsetD8Async(hba[ai].b0.ptr, 0u, hba[ai].b0.bytes, cu_stream);
                    if (ag.use_i128) {
                        hba[ai].b1 = TempDevBuf(&cu, static_cast<size_t>(n_slots) * 8);
                        cu.cuMemsetD8Async(hba[ai].b1.ptr, 0u, hba[ai].b1.bytes, cu_stream);
                    }
                    if (ag.func == "AVG") {
                        hba[ai].b2 = TempDevBuf(&cu, static_cast<size_t>(n_slots) * 8);
                        cu.cuMemsetD8Async(hba[ai].b2.ptr, 0u, hba[ai].b2.bytes, cu_stream);
                    }
                } else if (ag.func == "MIN" || ag.func == "MAX") {
                    hba[ai].b0 = TempDevBuf(&cu, static_cast<size_t>(n_slots) * 8);
                    uint64_t init_bits = 0;
                    if (ag.is_float) {
                        double infv = (ag.func == "MIN") ? std::numeric_limits<double>::infinity()
                                                         : -std::numeric_limits<double>::infinity();
                        std::memcpy(&init_bits, &infv, 8);
                    } else {
                        int64_t mmv = (ag.func == "MIN") ? std::numeric_limits<int64_t>::max()
                                                         : std::numeric_limits<int64_t>::min();
                        std::memcpy(&init_bits, &mmv, 8);
                    }
                    std::vector<uint64_t> init_vec(static_cast<size_t>(n_slots), init_bits);
                    cu.cuMemcpyHtoDAsync(hba[ai].b0.ptr, init_vec.data(), hba[ai].b0.bytes, cu_stream);
                }
            }

            PackedColParamArgs store;
            store.reserve_for(spec.cols.size() + spec.aggs.size() * 3 + jhts.size() * 3 + 12, spec.param_ids.size());
            std::vector<void*> kargs;
            const int32_t filter_slot = (spec.kind == CudaOpKind::SparseHashJoinAgg) ? -1 : 0;
            append_col_and_param_kargs_locked(spec, bound, raw_params, filter_slot, store, kargs);

            store.push_dptr(kargs, d_keys.ptr);
            store.push_dptr(kargs, d_vmask.ptr);
            for (size_t ai = 0; ai < spec.aggs.size(); ++ai) {
                const auto& ag = spec.aggs[ai];
                store.push_dptr(kargs, hba[ai].b0.ptr);
                if (ag.use_i128) store.push_dptr(kargs, hba[ai].b1.ptr);
                if (ag.func == "AVG") store.push_dptr(kargs, hba[ai].b2.ptr);
            }
            store.push_dptr(kargs, d_ovf.ptr);
            store.push_u64(kargs, ht_cap - 1ULL);
            store.push_u64(kargs, ht_cap);
            for (const auto& jh : jhts) {
                store.push_dptr(kargs, jh.d_keys.ptr);
                store.push_dptr(kargs, jh.d_row_p1.ptr);
                store.push_u64(kargs, jh.mask);
            }
            int32_t n_rgs = static_cast<int32_t>(plan.zone_maps.active_rg_indices.size());
            int64_t rg_sz = bound.tables[0].row_group_size;
            CUdeviceptr d_tomb = spec.probe_has_tombstone
                ? map_ro_buffer_locked(bound.tables[0].tombstone, static_cast<size_t>((n_rows + 63) / 64) * 8)
                : 0;
            store.push_i64(kargs, n_rows);
            store.push_dptr(kargs, d_rgs.ptr);
            store.push_i32(kargs, n_rgs);
            store.push_i64(kargs, rg_sz);
            if (spec.probe_has_tombstone) store.push_dptr(kargs, d_tomb);
            store.push_dptr(kargs, dev_cancel);

            if (host_cancel) *host_cancel = (ext_cancel && *ext_cancel != 0u) ? 1u : 0u;
            CUresult lr = cu.cuLaunchKernel(lmod.main_fn, grid_x, 1, 1, 256, 1, 1, 0, cu_stream, kargs.data(), nullptr);
            if (lr != kCudaSuccess) throw std::runtime_error("cuLaunchKernel(group_agg) failed: " + cu.err_str(lr));

            uint32_t h_ovf = 0;
            cu.cuMemcpyDtoHAsync(&h_ovf, d_ovf.ptr, 4, cu_stream);
            wait_stream_cancellable_locked(ext_cancel);

            if (h_ovf != 0u) {
                uint64_t next_cap = (ht_cap * 4ULL <= max_cap) ? (ht_cap * 4ULL) : (ht_cap * 2ULL);
                if (next_cap <= max_cap && next_cap > ht_cap) {
                    ht_cap = next_cap;
                    continue;
                }
                return std::nullopt;
            }

            std::vector<uint64_t> h_keys(static_cast<size_t>(n_slots));
            std::vector<uint32_t> h_vmask(static_cast<size_t>(n_slots));
            cu.cuMemcpyDtoHAsync(h_keys.data(), d_keys.ptr, d_keys.bytes, cu_stream);
            cu.cuMemcpyDtoHAsync(h_vmask.data(), d_vmask.ptr, d_vmask.bytes, cu_stream);
            std::vector<std::vector<uint64_t>> ha0(spec.aggs.size()), ha1(spec.aggs.size()), ha2(spec.aggs.size());
            for (size_t ai = 0; ai < spec.aggs.size(); ++ai) {
                const auto& ag = spec.aggs[ai];
                ha0[ai].resize(static_cast<size_t>(n_slots));
                cu.cuMemcpyDtoHAsync(ha0[ai].data(), hba[ai].b0.ptr, hba[ai].b0.bytes, cu_stream);
                if (ag.use_i128) {
                    ha1[ai].resize(static_cast<size_t>(n_slots));
                    cu.cuMemcpyDtoHAsync(ha1[ai].data(), hba[ai].b1.ptr, hba[ai].b1.bytes, cu_stream);
                }
                if (ag.func == "AVG") {
                    ha2[ai].resize(static_cast<size_t>(n_slots));
                    cu.cuMemcpyDtoHAsync(ha2[ai].data(), hba[ai].b2.ptr, hba[ai].b2.bytes, cu_stream);
                }
            }
            wait_stream_cancellable_locked(ext_cancel);

            // Gather occupied slot indices only (zero intermediate HostCell matrix allocation!)
            std::vector<uint64_t> occ_slots;
            occ_slots.reserve(static_cast<size_t>(std::min<uint64_t>(n_slots, 1048576ULL)));
            if (spec.group_key_is_german_str) {
                for (uint64_t s = 0; s < ht_cap; ++s) {
                    if (h_keys[s] != 0ULL) occ_slots.push_back(s);
                }
                if (h_keys[ht_cap + 1ULL] != 0ULL) occ_slots.push_back(ht_cap + 1ULL);
            } else {
                for (uint64_t s = 0; s < ht_cap; ++s) {
                    if (h_keys[s] != 0xFFFFFFFFFFFFFFFFULL) occ_slots.push_back(s);
                }
                if (h_keys[ht_cap] != 0ULL) occ_slots.push_back(ht_cap);
                if (h_keys[ht_cap + 1ULL] != 0ULL) occ_slots.push_back(ht_cap + 1ULL);
            }

            const size_t n_out = plan.outputs.size();
            const size_t n_grp = occ_slots.size();
            const GermanString* gs_col_arr = nullptr;
            const char* gs_col_blob = nullptr;
            const uint8_t* fsst_raw = nullptr;
            size_t fsst_bytes = 0;
            bool gs_is_fsst = false;
            if (spec.group_key_is_german_str) {
                const auto& gcb = spec.cols[static_cast<size_t>(spec.group_key_binds[0])];
                const auto& ghc = bound.tables[static_cast<size_t>(gcb.table_slot)].cols[static_cast<size_t>(gcb.col_index)];
                if (gcb.phys == PhysEncoding::STR_FSST) {
                    gs_is_fsst = true;
                    fsst_raw = static_cast<const uint8_t*>(ghc.data);
                    fsst_bytes = ghc.data_bytes;
                } else {
                    gs_col_arr = static_cast<const GermanString*>(ghc.data);
                    gs_col_blob = ghc.blob;
                }
            }

            auto extract_cell = [&](uint64_t s, size_t oi) -> HostCell {
                HostCell cell{};
                const auto& oe = plan.outputs[oi].expr;
                if (oe->kind == ExprIR::Kind::GroupKeyRef) {
                    int32_t gi = oe->ref_index;
                    if (s == ht_cap + 1ULL) {
                        cell.is_null = true;
                    } else if (spec.group_key_is_german_str) {
                        uint64_t rep_row = h_keys[s] - 1ULL;
                        if (gs_is_fsst) {
                            if (!fsst_decode_single_from_mem(fsst_raw, fsst_bytes, static_cast<int64_t>(rep_row), cell.str)) {
                                cell.str.clear();
                            }
                        } else {
                            cell.str = gs_decode(gs_col_arr[rep_row], gs_col_blob);
                        }
                    } else {
                        uint64_t packed_k = (s == ht_cap) ? 0xFFFFFFFFFFFFFFFFULL : h_keys[s];
                        if (spec.group_key_binds.size() == 1) {
                            cell.i64 = static_cast<int64_t>(packed_k);
                        } else if (gi == 0) {
                            cell.i64 = static_cast<int32_t>(static_cast<uint32_t>(packed_k >> 32));
                        } else {
                            cell.i64 = static_cast<int32_t>(static_cast<uint32_t>(packed_k & 0xFFFFFFFFULL));
                        }
                    }
                    return cell;
                }
                int32_t ai = oe->ref_index;
                const auto& ag = spec.aggs[static_cast<size_t>(ai)];
                if (ag.func == "COUNT_STAR" || ag.func == "COUNT") {
                    cell.i64 = static_cast<int64_t>(ha0[static_cast<size_t>(ai)][s]);
                } else if (ag.func == "SUM" || ag.func == "AVG") {
                    if ((h_vmask[s] & (1u << ai)) == 0u) {
                        cell.is_null = true;
                    } else if (ag.use_i128) {
                        __int128 sumv = (static_cast<__int128>(static_cast<int64_t>(ha1[static_cast<size_t>(ai)][s])) << 64) |
                                        static_cast<unsigned __int128>(ha0[static_cast<size_t>(ai)][s]);
                        if (ag.func == "AVG") {
                            uint64_t cnt = ha2[static_cast<size_t>(ai)][s];
                            double scale = std::pow(10.0, static_cast<double>(ag.decimal_scale));
                            if (cnt == 0) cell.is_null = true;
                            else cell.f64 = (static_cast<double>(sumv) / scale) / static_cast<double>(cnt);
                        } else {
                            cell.i128 = sumv;
                        }
                    } else if (ag.is_float) {
                        double sumd = 0.0;
                        std::memcpy(&sumd, &ha0[static_cast<size_t>(ai)][s], 8);
                        if (ag.func == "AVG") {
                            uint64_t cnt = ha2[static_cast<size_t>(ai)][s];
                            if (cnt == 0) cell.is_null = true;
                            else cell.f64 = sumd / static_cast<double>(cnt);
                        } else {
                            cell.f64 = sumd;
                        }
                    } else {
                        int64_t sumi = static_cast<int64_t>(ha0[static_cast<size_t>(ai)][s]);
                        if (ag.func == "AVG") {
                            uint64_t cnt = ha2[static_cast<size_t>(ai)][s];
                            if (cnt == 0) cell.is_null = true;
                            else cell.f64 = static_cast<double>(sumi) / static_cast<double>(cnt);
                        } else {
                            cell.i64 = sumi;
                        }
                    }
                } else if (ag.func == "MIN" || ag.func == "MAX") {
                    if ((h_vmask[s] & (1u << ai)) == 0u) {
                        cell.is_null = true;
                    } else if (ag.is_float) {
                        std::memcpy(&cell.f64, &ha0[static_cast<size_t>(ai)][s], 8);
                    } else {
                        cell.i64 = static_cast<int64_t>(ha0[static_cast<size_t>(ai)][s]);
                    }
                }
                return cell;
            };

            int64_t off = plan.offset;
            int64_t lim = plan.limit.value_or(static_cast<int64_t>(n_grp));
            size_t end_i = (off >= static_cast<int64_t>(n_grp))
                ? 0
                : std::min(n_grp, static_cast<size_t>(off + lim));
            if (!plan.order_by.empty() && n_grp > 1) {
                auto cmp_slots = [&](uint64_t sa, uint64_t sb) {
                    for (const auto& ob : plan.order_by) {
                        size_t ci = static_cast<size_t>(ob.col_index);
                        int cmp = compare_host_cell(extract_cell(sa, ci), extract_cell(sb, ci),
                                                    plan.outputs[ci].expr->dtype, ob.nulls_first,
                                                    &plan.outputs[ci].dict_values);
                        if (cmp != 0) return ob.desc ? (cmp > 0) : (cmp < 0);
                    }
                    return sa < sb;
                };
                if (plan.limit.has_value() && end_i > 0 && end_i < n_grp) {
                    std::partial_sort(occ_slots.begin(), occ_slots.begin() + static_cast<std::ptrdiff_t>(end_i),
                                      occ_slots.end(), cmp_slots);
                } else {
                    std::sort(occ_slots.begin(), occ_slots.end(), cmp_slots);
                }
            }

            ResultTable rt;
            init_result_columns_from_plan(plan, rt);
            if (off >= static_cast<int64_t>(n_grp)) {
                rt.num_rows = 0;
                return rt;
            }
            rt.num_rows = static_cast<int64_t>(end_i - static_cast<size_t>(off));
            for (size_t i = static_cast<size_t>(off); i < end_i; ++i) {
                uint64_t s = occ_slots[i];
                size_t vis_ci = 0;
                for (size_t oi = 0; oi < n_out; ++oi) {
                    if (plan.outputs[oi].hidden_order_col) continue;
                    append_host_cell(rt.columns[vis_ci++], extract_cell(s, oi));
                }
            }
            return rt;
        }
        return std::nullopt;
    }

    std::optional<ResultTable> run_sparse_join_locked(
        const CudaPlanSpec& spec,
        const QueryPlan& plan,
        const BoundHostTables& bound,
        const std::map<int32_t, ParamValue>& raw_params,
        LoadedMod& lmod,
        volatile uint32_t* ext_cancel) {
        std::vector<JoinHtDev> jhts;
        if (!build_join_hts_locked(spec, bound, raw_params, lmod, /*reject_dups=*/false, ext_cancel, jhts)) {
            return std::nullopt;
        }
        if (spec.group_key_binds.empty()) {
            return run_global_agg_locked(spec, plan, bound, raw_params, lmod, jhts, ext_cancel);
        }
        return run_group_agg_locked(spec, plan, bound, raw_params, lmod, jhts, ext_cancel);
    }
};

// ============================================================================
// CudaJitBackend Public Methods
// ============================================================================
CudaJitBackend::CudaJitBackend(
    std::string cache_dir,
    std::string warpcc_ptx_bin,
    std::string libwarpcc_cuda_path,
    uint64_t gpu_mem_limit_bytes,
    size_t max_loaded_mods)
    : impl_(std::make_unique<Impl>(
          std::move(cache_dir),
          std::move(warpcc_ptx_bin),
          std::move(libwarpcc_cuda_path),
          gpu_mem_limit_bytes,
          max_loaded_mods)) {}

CudaJitBackend::~CudaJitBackend() = default;

std::string CudaJitBackend::resolve_cuda_lib_path(
    const std::string& warpcc_ptx_bin,
    const std::string& explicit_lib_path) {
#if !defined(__linux__)
    (void)warpcc_ptx_bin;
    (void)explicit_lib_path;
    return "";
#else
    if (!explicit_lib_path.empty()) return file_readable(explicit_lib_path) ? explicit_lib_path : "";
    if (const char* env = std::getenv("WARPCC_CUDA_LIB"); env && *env) {
        return file_readable(env) ? std::string(env) : "";
    }
    if (!warpcc_ptx_bin.empty()) {
        size_t sl = warpcc_ptx_bin.rfind('/');
        if (sl != std::string::npos) {
            std::string dir = warpcc_ptx_bin.substr(0, sl);
            for (const std::string& cand : {dir + "/libwarpcc_cuda.so", dir + "/../lib/libwarpcc_cuda.so"}) {
                if (file_readable(cand)) return cand;
            }
        }
    }
    std::string sib1 = InProcJitBackend::resolve_sibling_path(reinterpret_cast<const void*>(&resolve_cuda_lib_path), "libwarpcc_cuda.so");
    if (file_readable(sib1)) return sib1;
    std::string sib2 = InProcJitBackend::resolve_sibling_path(reinterpret_cast<const void*>(&resolve_cuda_lib_path), "../lib/libwarpcc_cuda.so");
    if (file_readable(sib2)) return sib2;
    if (const char* home = std::getenv("HOME"); home && *home) {
        std::string hlib = std::string(home) + "/.ftlc/lib/libwarpcc_cuda.so";
        if (file_readable(hlib)) return hlib;
    }
    return "";
#endif
}

CudaDeviceSummary CudaJitBackend::probe_device(
    const std::string& warpcc_ptx_bin,
    const std::string& explicit_lib_path,
    const std::string& ptx_socket_path) {
    CudaDeviceSummary out;
#if !defined(__linux__)
    (void)warpcc_ptx_bin;
    (void)explicit_lib_path;
    (void)ptx_socket_path;
    return out;
#else
    const bool has_sock = !ptx_socket_path.empty() && ::access(ptx_socket_path.c_str(), R_OK | W_OK) == 0;
    if (!has_sock) {
        std::string lpath = resolve_cuda_lib_path(warpcc_ptx_bin, explicit_lib_path);
        if (lpath.empty()) return out;
        std::string rbin = resolve_ptx_bin(warpcc_ptx_bin);
        if (rbin.empty() || !file_executable(rbin)) return out;
    }

    CudaDriverApi cu = load_cuda_driver_api();
    if (!cu.loaded()) return out;
    // Note: intentionally do NOT call cuDevicePrimaryCtxRetain here (zero context creation!)
    if (cu.cuInit(0) != kCudaSuccess) {
        ::dlclose(cu.handle);
        return out;
    }
    int cnt = 0;
    CUdevice dev = 0;
    if (cu.cuDeviceGetCount(&cnt) != kCudaSuccess || cnt <= 0 || cu.cuDeviceGet(&dev, 0) != kCudaSuccess) {
        ::dlclose(cu.handle);
        return out;
    }
    int maj = 0, min = 0, sms = 0, pma = 0, hpt = 0, drv = 0;
    char dname[128] = {};
    size_t tot_mem = 0;
    cu.cuDriverGetVersion(&drv);
    cu.cuDeviceGetName(dname, sizeof(dname), dev);
    cu.cuDeviceGetAttribute(&maj, kCuAttrComputeCapMajor, dev);
    cu.cuDeviceGetAttribute(&min, kCuAttrComputeCapMinor, dev);
    cu.cuDeviceGetAttribute(&sms, kCuAttrMultiprocessorCount, dev);
    cu.cuDeviceGetAttribute(&pma, kCuAttrPageableMemAccess, dev);
    cu.cuDeviceGetAttribute(&hpt, kCuAttrPageableUsesHostPT, dev);
    cu.cuDeviceTotalMem(&tot_mem, dev);
    ::dlclose(cu.handle);

    int32_t sm_arch = maj * 10 + min;
    if (sm_arch < 70) return out;
    out.available = true;
    out.unified_ats = (pma != 0 && hpt != 0);
    out.sm_arch = sm_arch;
    out.sm_count = sms > 0 ? sms : 16;
    out.driver_version = drv;
    out.total_mem_bytes = static_cast<uint64_t>(tot_mem);
    out.device_name = dname;
    return out;
#endif
}

void CudaJitBackend::set_memory_limit_bytes(uint64_t limit_bytes) {
    std::lock_guard<std::mutex> lk(impl_->mu);
    impl_->mem_limit_bytes = limit_bytes;
}

void CudaJitBackend::set_warpcc_cuda_paths(const std::string& ptx_bin, const std::string& lib_path) {
    std::lock_guard<std::mutex> lk(impl_->mu);
    if (ptx_bin != impl_->ptx_bin || lib_path != impl_->lib_path) {
        impl_->release_all_locked();
        impl_->ptx_bin = ptx_bin;
        impl_->lib_path = lib_path;
    }
}

void CudaJitBackend::set_ptx_socket_path(const std::string& sock_path) {
    std::lock_guard<std::mutex> lk(impl_->mu);
    impl_->ptx_socket_path = sock_path;
}

void CudaJitBackend::clear_caches() {
    std::lock_guard<std::mutex> lk(impl_->mu);
    if (impl_->owner_pid != ::getpid()) {
        impl_->reset_after_fork_locked();
        return;
    }
    if (impl_->cu.loaded() && impl_->cu_ctx) {
        Impl::CtxGuard cg(impl_->cu, impl_->cu_ctx);
        for (auto& m : impl_->mod_lru) {
            if (m.mod) impl_->cu.cuModuleUnload(m.mod);
        }
        impl_->mod_lru.clear();
        impl_->mod_by_key.clear();
        for (auto& s : impl_->slab_lru) {
            if (s.dev_ptr) impl_->cu.cuMemFree(s.dev_ptr);
        }
        impl_->slab_lru.clear();
        impl_->slab_by_key.clear();
        impl_->slab_bytes_used = 0;
        impl_->ats_advised.clear();
    }
}

std::optional<JitRunOutcome> CudaJitBackend::execute(
    const CudaPlanSpec& spec,
    const QueryPlan& plan,
    const std::vector<DiskTableRef>& disk_tables,
    const std::map<int32_t, ParamValue>& raw_params,
    bool use_cache,
    GpuMode mode,
    volatile uint32_t* cancel_flag,
    MmapCache& mmap_cache) {
    std::lock_guard<std::mutex> lk(impl_->mu);
    try {
        impl_->ensure_initialized_locked();
        Impl::CtxGuard cg(impl_->cu, impl_->cu_ctx);

        auto t_wall0 = std::chrono::steady_clock::now();
        CudaCodegenResult cgr = generate_cuda_kernel(spec, plan);
        double compile_ms = 0.0;
        bool cache_hit = false;
        Impl::LoadedMod& lmod = impl_->get_or_compile_mod_locked(cgr, use_cache, compile_ms, cache_hit);

        BoundHostTables bound;
        for (size_t ti = 0; ti < disk_tables.size(); ++ti) {
            bool need_tomb = false;
            if (ti == 0) {
                need_tomb = spec.probe_has_tombstone;
            } else if (ti - 1 < spec.joins.size()) {
                need_tomb = spec.joins[ti - 1].build_has_tombstone;
            }
            const auto& used = (ti < plan.cols_used_per_slot.size())
                ? plan.cols_used_per_slot[ti]
                : std::vector<ColumnMeta>{};
            mmap_cache.bind_table(*disk_tables[ti].meta, used, need_tomb, bound);
        }

        auto t_ex0 = std::chrono::steady_clock::now();
        std::optional<ResultTable> rt;
        std::vector<Impl::JoinHtDev> empty_jhts;
        switch (spec.kind) {
            case CudaOpKind::VecTopK:
                rt = impl_->run_vec_topk_locked(spec, plan, bound, raw_params, lmod, cancel_flag);
                break;
            case CudaOpKind::OrderByTopK:
                rt = impl_->run_order_topk_locked(spec, plan, bound, raw_params, lmod, cancel_flag);
                break;
            case CudaOpKind::ScanFilterGlobalAgg:
                rt = impl_->run_global_agg_locked(spec, plan, bound, raw_params, lmod, empty_jhts, cancel_flag);
                break;
            case CudaOpKind::GroupByHashAgg:
                rt = impl_->run_group_agg_locked(spec, plan, bound, raw_params, lmod, empty_jhts, cancel_flag);
                break;
            case CudaOpKind::SparseHashJoinAgg:
                rt = impl_->run_sparse_join_locked(spec, plan, bound, raw_params, lmod, cancel_flag);
                break;
            default:
                return std::nullopt;
        }
        if (!rt.has_value()) {
            if (mode == GpuMode::On) {
                throw std::runtime_error("GPU execution declined due to hash-table overflow or memory budget");
            }
            return std::nullopt;
        }
        double exec_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_ex0).count();
        double wall_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_wall0).count();

        JitRunOutcome out;
        out.table = std::move(*rt);
        out.backend = "warpcc-cuda";
        out.compile_ms = compile_ms;
        out.exec_ms = exec_ms;
        out.wall_ms = wall_ms;
        out.binary_bytes = lmod.cubin_bytes;
        out.cache_hit = cache_hit;
        return out;
    } catch (const std::exception& ex) {
        if (std::string_view(ex.what()) == "Query cancelled") throw;
        if (mode == GpuMode::On) throw;
        return std::nullopt; // Silent fail-closed CPU fallback in Auto mode
    }
}

std::optional<std::vector<IvfPqCandidate>> CudaJitBackend::search_ivfpq_gpu(
    const IvfPqMmapView& idx,
    const float* query_vec,
    int32_t dim,
    int32_t nprobe,
    int32_t rerank_k,
    const uint64_t* tombstone,
    int64_t tombstone_rows,
    bool use_cache,
    volatile uint32_t* cancel_flag,
    double* out_compile_ms,
    bool* out_cache_hit) {
    if (!idx.is_open() || !query_vec || dim != static_cast<int32_t>(idx.dim()) || rerank_k <= 0) {
        return std::nullopt;
    }
    const uint32_t pq_m = idx.pq_m();
    const uint32_t pq_ksub = idx.pq_ksub();
    // Shared memory budget: LUT = pq_m * pq_ksub * 4 bytes (must fit comfortably in <= 32 KiB)
    const size_t lut_elems = static_cast<size_t>(pq_m) * static_cast<size_t>(pq_ksub);
    if (lut_elems == 0 || lut_elems > 8192) return std::nullopt;
    const int32_t per_blk_k = std::min<int32_t>(rerank_k, 256);

    std::vector<uint32_t> probe_lists;
    std::vector<float> luts;
    ivfpq_prepare_probe_and_luts(idx, query_vec, dim, nprobe, probe_lists, luts);
    if (probe_lists.empty()) return std::vector<IvfPqCandidate>{};

    std::lock_guard<std::mutex> lk(impl_->mu);
    try {
        impl_->ensure_initialized_locked();
        Impl::CtxGuard cg(impl_->cu, impl_->cu_ctx);

        // Compile/reuse a compact parameterized CUDA kernel for this (pq_m, pq_ksub)
        // Uses parallel threshold-filtered shared compaction to eliminate serial O(256*K) tile reduction.
        std::ostringstream ks;
        ks << "typedef unsigned char wu8;\n"
           << "typedef unsigned int wu32;\n"
           << "typedef int wi32;\n"
           << "typedef unsigned long long wu64;\n"
           << "typedef long long wi64;\n"
           << "extern \"C\" __global__ void warp_gpu_ivfpq_scan(\n"
           << "    const wu32* __restrict__ probe_lists,\n"
           << "    const float* __restrict__ all_luts,\n"
           << "    const wu64* __restrict__ list_offsets,\n"
           << "    const wu32* __restrict__ list_rowids,\n"
           << "    const wu8* __restrict__ list_codes,\n"
           << "    const wu64* __restrict__ tombstone,\n"
           << "    wi64 tombstone_rows,\n"
           << "    wi32 per_blk_k,\n"
           << "    float* __restrict__ out_dists,\n"
           << "    wu32* __restrict__ out_rids,\n"
           << "    volatile wu32* cancel_flag) {\n"
           << "    const wu32 pi = blockIdx.x;\n"
           << "    const wu32 tid = threadIdx.x;\n"
           << "    const wu32 lid = probe_lists[pi];\n"
           << "    const wu64 beg = list_offsets[lid];\n"
           << "    const wu64 end = list_offsets[lid + 1u];\n"
           << "    __shared__ float s_lut[" << lut_elems << "];\n"
           << "    __shared__ float b_d[256];\n"
           << "    __shared__ wu32  b_r[256];\n"
           << "    __shared__ float s_d[256];\n"
           << "    __shared__ wu32  s_r[256];\n"
           << "    __shared__ float s_thresh;\n"
           << "    __shared__ wu32  s_cnt;\n"
           << "    __shared__ wi32  s_wi;\n"
           << "    const float* g_lut = all_luts + (wu64)pi * " << lut_elems << "ULL;\n"
           << "    for (wu32 i = tid; i < " << lut_elems << "u; i += 256u) s_lut[i] = g_lut[i];\n"
           << "    if ((wi32)tid < per_blk_k) { b_d[tid] = 3.402823466e+38f; b_r[tid] = 0xffffffffu; }\n"
           << "    if (tid == 0u) { s_thresh = 3.402823466e+38f; s_cnt = 0u; s_wi = 0; }\n"
           << "    __syncthreads();\n"
           << "    for (wu64 base = beg; base < end; base += 256ULL) {\n"
           << "        if (cancel_flag != 0 && *cancel_flag != 0u) break;\n"
           << "        wu64 pos = base + (wu64)tid;\n"
           << "        if (pos < end) {\n"
           << "            wu32 cand_r = list_rowids[pos];\n"
           << "            int dead = (tombstone != 0 && (wi64)cand_r < tombstone_rows && ((tombstone[cand_r >> 6] >> (cand_r & 63)) & 1ULL) != 0ULL) ? 1 : 0;\n"
           << "            if (!dead) {\n"
           << "                const wu8* cp = list_codes + pos * " << pq_m << "ULL;\n"
           << "                float acc = 0.0f;\n";
        if ((pq_m & 3u) == 0u) {
            ks << "                for (wu32 m = 0u; m < " << pq_m << "u; m += 4u) {\n"
               << "                    wu32 b0 = m * " << pq_ksub << "u;\n"
               << "                    acc += (s_lut[b0 + (wu32)cp[m]] + s_lut[b0 + " << pq_ksub << "u + (wu32)cp[m + 1u]])\n"
               << "                         + (s_lut[b0 + " << (2u * pq_ksub) << "u + (wu32)cp[m + 2u]] + s_lut[b0 + " << (3u * pq_ksub) << "u + (wu32)cp[m + 3u]]);\n"
               << "                }\n";
        } else {
            ks << "                for (wu32 m = 0u; m < " << pq_m << "u; ++m) {\n"
               << "                    acc += s_lut[m * " << pq_ksub << "u + (wu32)cp[m]];\n"
               << "                }\n";
        }
        ks << "                if (acc < s_thresh) {\n"
           << "                    wu32 slot = atomicAdd(&s_cnt, 1u);\n"
           << "                    s_d[slot] = acc;\n"
           << "                    s_r[slot] = cand_r;\n"
           << "                }\n"
           << "            }\n"
           << "        }\n"
           << "        __syncthreads();\n"
           << "        wu32 cnt = s_cnt;\n"
           << "        if (cnt > 0u) {\n"
           << "            if (tid == 0u) {\n"
           << "                wi32 wi = s_wi;\n"
           << "                for (wu32 i = 0u; i < cnt; ++i) {\n"
           << "                    if (b_r[wi] == 0xffffffffu || s_d[i] < b_d[wi]) {\n"
           << "                        b_d[wi] = s_d[i]; b_r[wi] = s_r[i];\n"
           << "                        wi = 0;\n"
           << "                        for (wi32 k = 1; k < per_blk_k; ++k) {\n"
           << "                            if (b_r[k] == 0xffffffffu) { wi = k; break; }\n"
           << "                            if (b_d[k] > b_d[wi]) wi = k;\n"
           << "                        }\n"
           << "                    }\n"
           << "                }\n"
           << "                s_wi = wi;\n"
           << "                s_thresh = (b_r[wi] == 0xffffffffu) ? 3.402823466e+38f : b_d[wi];\n"
           << "                s_cnt = 0u;\n"
           << "            }\n"
           << "            __syncthreads();\n"
           << "        }\n"
           << "    }\n"
           << "    if ((wi32)tid < per_blk_k) {\n"
           << "        wu64 oi = (wu64)pi * (wu64)per_blk_k + (wu64)tid;\n"
           << "        out_dists[oi] = b_d[tid];\n"
           << "        out_rids[oi] = b_r[tid];\n"
           << "    }\n"
           << "}\n";

        CudaCodegenResult cgr;
        cgr.cu_src = ks.str();
        cgr.kernel_name = "warp_gpu_ivfpq_scan";
        double comp_ms = 0.0;
        bool chit = false;
        Impl::LoadedMod& lmod = impl_->get_or_compile_mod_locked(cgr, use_cache, comp_ms, chit);
        if (out_compile_ms) *out_compile_ms = comp_ms;
        if (out_cache_hit) *out_cache_hit = chit;

        const unsigned int grid_x = static_cast<unsigned int>(probe_lists.size());
        const size_t total_out = static_cast<size_t>(grid_x) * static_cast<size_t>(per_blk_k);

        Impl::TempDevBuf d_plists(&impl_->cu, probe_lists.size() * sizeof(uint32_t));
        Impl::TempDevBuf d_luts(&impl_->cu, luts.size() * sizeof(float));
        Impl::TempDevBuf d_od(&impl_->cu, total_out * sizeof(float));
        Impl::TempDevBuf d_or(&impl_->cu, total_out * sizeof(uint32_t));
        impl_->cu.cuMemcpyHtoDAsync(d_plists.ptr, probe_lists.data(), d_plists.bytes, impl_->cu_stream);
        impl_->cu.cuMemcpyHtoDAsync(d_luts.ptr, luts.data(), d_luts.bytes, impl_->cu_stream);

        CUdeviceptr d_lo = impl_->map_ro_buffer_locked(idx.list_offsets(), idx.list_offsets_bytes());
        CUdeviceptr d_rids = impl_->map_ro_buffer_locked(idx.list_rowids(), idx.list_rowids_bytes());
        CUdeviceptr d_codes = impl_->map_ro_buffer_locked(idx.list_codes(), idx.list_codes_bytes());
        CUdeviceptr d_tomb = (tombstone && tombstone_rows > 0)
            ? impl_->map_ro_buffer_locked(tombstone, static_cast<size_t>((tombstone_rows + 63) / 64) * 8)
            : 0;

        Impl::PackedColParamArgs store;
        store.reserve_for(16, 0);
        std::vector<void*> kargs;
        store.push_dptr(kargs, d_plists.ptr);
        store.push_dptr(kargs, d_luts.ptr);
        store.push_dptr(kargs, d_lo);
        store.push_dptr(kargs, d_rids);
        store.push_dptr(kargs, d_codes);
        store.push_dptr(kargs, d_tomb);
        store.push_i64(kargs, tombstone_rows);
        store.push_i32(kargs, per_blk_k);
        store.push_dptr(kargs, d_od.ptr);
        store.push_dptr(kargs, d_or.ptr);
        store.push_dptr(kargs, impl_->dev_cancel);

        if (impl_->host_cancel) *impl_->host_cancel = (cancel_flag && *cancel_flag != 0u) ? 1u : 0u;
        CUresult lr = impl_->cu.cuLaunchKernel(lmod.main_fn, grid_x, 1, 1, 256, 1, 1, 0, impl_->cu_stream, kargs.data(), nullptr);
        if (lr != kCudaSuccess) return std::nullopt;

        std::vector<float> h_d(total_out);
        std::vector<uint32_t> h_r(total_out);
        impl_->cu.cuMemcpyDtoHAsync(h_d.data(), d_od.ptr, d_od.bytes, impl_->cu_stream);
        impl_->cu.cuMemcpyDtoHAsync(h_r.data(), d_or.ptr, d_or.bytes, impl_->cu_stream);
        impl_->wait_stream_cancellable_locked(cancel_flag);

        std::vector<IvfPqCandidate> cands;
        cands.reserve(total_out);
        for (size_t i = 0; i < total_out; ++i) {
            if (h_r[i] == 0xFFFFFFFFu) continue;
            cands.push_back({h_d[i], h_r[i]});
        }
        std::sort(cands.begin(), cands.end(), [](const IvfPqCandidate& a, const IvfPqCandidate& b) {
            return (a.approx_dist != b.approx_dist) ? (a.approx_dist < b.approx_dist) : (a.row_id < b.row_id);
        });
        if (cands.size() > static_cast<size_t>(rerank_k)) cands.resize(static_cast<size_t>(rerank_k));
        return cands;
    } catch (const std::exception& ex) {
        if (std::string_view(ex.what()) == "Query cancelled") throw;
        return std::nullopt;
    }
}

std::optional<std::vector<std::pair<double, int64_t>>> CudaJitBackend::search_fixed_vec_gpu(
    const uint8_t* raw_vec_data,
    size_t raw_vec_bytes,
    VecElem vec_elem,
    int32_t dim,
    const uint8_t* valid,
    const uint64_t* tombstone,
    int64_t n_rows,
    const float* query_f32,
    AnnMetric metric,
    int32_t top_k,
    bool use_cache,
    volatile uint32_t* cancel_flag,
    double* out_compile_ms,
    bool* out_cache_hit) {
    if (!raw_vec_data || !query_f32 || dim <= 0 || n_rows <= 0 || top_k <= 0 || top_k > 256) {
        return std::nullopt;
    }
    const size_t rb = vec_row_bytes(vec_elem, dim);
    if (rb == 0 || static_cast<uint64_t>(n_rows) * rb > raw_vec_bytes) return std::nullopt;

    std::lock_guard<std::mutex> lk(impl_->mu);
    try {
        impl_->ensure_initialized_locked();
        Impl::CtxGuard cg(impl_->cu, impl_->cu_ctx);

        // Build synthetic single-column CudaPlanSpec to reuse the unified FTLC 0.6.1 PTX emitter!
        CudaPlanSpec spec;
        spec.kind = CudaOpKind::VecTopK;
        spec.probe_has_tombstone = (tombstone != nullptr);
        CudaColBinding cb;
        cb.table_slot = 0;
        cb.col_index = 0;
        cb.dtype = WarpType::FIXED_VEC;
        cb.phys = PhysEncoding::RAW;
        cb.has_nulls = (valid != nullptr);
        cb.is_fixed_vec = true;
        cb.vec_elem = vec_elem;
        cb.vec_dim = dim;
        spec.cols.push_back(cb);
        spec.col_key_to_bind[0ULL] = 0;

        double qn2 = 0.0;
        for (int32_t d = 0; d < dim; ++d) qn2 += static_cast<double>(query_f32[d]) * static_cast<double>(query_f32[d]);
        spec.vec_topk.metric = (metric == AnnMetric::L2) ? "VEC_L2"
                                                         : (metric == AnnMetric::InnerProduct ? "VEC_DOT" : "VEC_COSINE");
        spec.vec_topk.score_mode = VecScoreMode::Raw;
        spec.vec_topk.vec_col_bind = 0;
        spec.vec_topk.query_vec.assign(query_f32, query_f32 + dim);
        spec.vec_topk.query_inv_norm = (qn2 > 0.0) ? static_cast<float>(1.0 / std::sqrt(qn2)) : 0.0f;
        spec.vec_topk.dim = dim;
        spec.vec_topk.row_bytes = static_cast<int32_t>(rb);
        spec.vec_topk.is_fixed_vec = true;
        spec.vec_topk.vec_elem = vec_elem;
        spec.vec_topk.sm_arch = impl_->dev_info.sm_arch;
        spec.vec_topk.top_k = top_k;
        spec.vec_topk.desc = (metric != AnnMetric::L2);

        QueryPlan dummy_plan;
        CudaCodegenResult cgr = generate_cuda_kernel(spec, dummy_plan);
        double comp_ms = 0.0;
        bool chit = false;
        Impl::LoadedMod& lmod = impl_->get_or_compile_mod_locked(cgr, use_cache, comp_ms, chit);
        if (out_compile_ms) *out_compile_ms = comp_ms;
        if (out_cache_hit) *out_cache_hit = chit;

        std::vector<uint8_t> encoded_q(rb, 0U);
        encode_f32_to_vec_row(query_f32, vec_elem, dim, encoded_q.data());

        const unsigned int grid_x = static_cast<unsigned int>(
            std::min<int64_t>(std::max<int64_t>(1, (n_rows + 7) / 8),
                              static_cast<int64_t>(impl_->dev_info.sm_count) * 4LL));
        const size_t total_cands = static_cast<size_t>(grid_x) * static_cast<size_t>(top_k);

        CUdeviceptr d_vecs = impl_->map_ro_buffer_locked(raw_vec_data, raw_vec_bytes);
        CUdeviceptr d_valid = valid ? impl_->map_ro_buffer_locked(valid, static_cast<size_t>(n_rows)) : 0;
        CUdeviceptr d_tomb = tombstone
            ? impl_->map_ro_buffer_locked(tombstone, static_cast<size_t>((n_rows + 63) / 64) * 8)
            : 0;

        Impl::TempDevBuf d_q(&impl_->cu, encoded_q.size());
        impl_->cu.cuMemcpyHtoDAsync(d_q.ptr, encoded_q.data(), d_q.bytes, impl_->cu_stream);
        Impl::TempDevBuf d_scores(&impl_->cu, total_cands * sizeof(float));
        Impl::TempDevBuf d_rids(&impl_->cu, total_cands * sizeof(int64_t));

        Impl::PackedColParamArgs store;
        store.reserve_for(16, 0);
        std::vector<void*> kargs;
        store.push_dptr(kargs, d_vecs);
        if (valid) store.push_dptr(kargs, d_valid);
        store.push_i64(kargs, n_rows);
        store.push_dptr(kargs, 0); // active_rgs = nullptr
        store.push_i32(kargs, 0);  // n_active_rgs = 0
        store.push_i64(kargs, n_rows);
        if (tombstone) store.push_dptr(kargs, d_tomb);
        store.push_dptr(kargs, impl_->dev_cancel);
        store.push_dptr(kargs, d_q.ptr);
        store.push_f32(kargs, spec.vec_topk.query_inv_norm);
        store.push_i32(kargs, dim);
        store.push_i32(kargs, top_k);
        store.push_dptr(kargs, d_scores.ptr);
        store.push_dptr(kargs, d_rids.ptr);

        if (impl_->host_cancel) *impl_->host_cancel = (cancel_flag && *cancel_flag != 0u) ? 1u : 0u;
        CUresult lr = impl_->cu.cuLaunchKernel(lmod.main_fn, grid_x, 1, 1, 256, 1, 1, 0, impl_->cu_stream, kargs.data(), nullptr);
        if (lr != kCudaSuccess) return std::nullopt;

        std::vector<float> h_scores(total_cands, 0.0f);
        std::vector<int64_t> h_rids(total_cands, -1);
        impl_->cu.cuMemcpyDtoHAsync(h_scores.data(), d_scores.ptr, d_scores.bytes, impl_->cu_stream);
        impl_->cu.cuMemcpyDtoHAsync(h_rids.data(), d_rids.ptr, d_rids.bytes, impl_->cu_stream);
        impl_->wait_stream_cancellable_locked(cancel_flag);

        int32_t m_id = (metric == AnnMetric::L2) ? 1 : (metric == AnnMetric::InnerProduct ? 2 : 0);
        std::vector<std::pair<double, int64_t>> out;
        out.reserve(total_cands);
        for (size_t i = 0; i < total_cands; ++i) {
            int64_t r = h_rids[i];
            if (r < 0 || r >= n_rows) continue;
            double raw = score_fixed_vec_row(raw_vec_data + static_cast<size_t>(r) * rb, encoded_q.data(), vec_elem, dim, m_id);
            double sim = (metric == AnnMetric::L2) ? (-raw) : raw;
            if (!std::isnan(sim)) out.emplace_back(sim, r);
        }
        std::sort(out.begin(), out.end(), [](const auto& a, const auto& b) {
            if (a.first != b.first) return a.first > b.first;
            return a.second < b.second;
        });
        if (static_cast<int32_t>(out.size()) > top_k) out.resize(static_cast<size_t>(top_k));
        return out;
    } catch (const std::exception& ex) {
        if (std::string_view(ex.what()) == "Query cancelled") throw;
        return std::nullopt;
    }
}

bool CudaJitBackend::encode_ivfpq_gpu(
    const float* vecs_f32,
    size_t n_live,
    uint32_t dim,
    const float* centroids,
    uint32_t nlist,
    const float* codebooks,
    uint32_t pq_m,
    uint32_t pq_ksub,
    bool norm_cosine,
    std::vector<uint32_t>& out_row_list,
    std::vector<uint8_t>& out_row_codes) {
    if (!vecs_f32 || !centroids || !codebooks || n_live == 0 || dim == 0 || nlist == 0 || pq_m == 0 || pq_ksub == 0) {
        return false;
    }
    const uint32_t dsub = dim / pq_m;
    if (dsub == 0 || static_cast<size_t>(pq_ksub) * dsub * sizeof(float) > 32768ULL) return false;

    std::lock_guard<std::mutex> lk(impl_->mu);
    try {
        impl_->ensure_initialized_locked();
        Impl::CtxGuard cg(impl_->cu, impl_->cu_ctx);

        // Kernel 1: warp_gpu_kmeans_assign (1 thread per vector for coarse centroid assignment)
        // Kernel 2: warp_gpu_pq_encode (2D grid (tiles, pq_m) with __shared__ subspace codebook)
        std::ostringstream ks1;
        ks1 << "typedef unsigned int wu32;\n"
            << "typedef unsigned long long wu64;\n"
            << "extern \"C\" __global__ void warp_gpu_kmeans_assign(\n"
            << "    const float* __restrict__ vecs,\n"
            << "    const float* __restrict__ centroids,\n"
            << "    wu64 n_live, wu32 dim, wu32 nlist, wu32 norm_cos,\n"
            << "    wu32* __restrict__ out_list) {\n"
            << "    wu64 i = (wu64)blockIdx.x * (wu64)blockDim.x + (wu64)threadIdx.x;\n"
            << "    if (i >= n_live) return;\n"
            << "    const float* x = vecs + i * (wu64)dim;\n"
            << "    float inv_n = 1.0f;\n"
            << "    if (norm_cos != 0u) {\n"
            << "        float n2 = 0.0f;\n"
            << "        for (wu32 d = 0u; d < dim; ++d) n2 += x[d] * x[d];\n"
            << "        if (n2 > 0.0f) inv_n = rsqrtf(n2);\n"
            << "    }\n"
            << "    wu32 best_c = 0u;\n"
            << "    float best_d = 3.402823466e+38f;\n"
            << "    for (wu32 c = 0u; c < nlist; ++c) {\n"
            << "        const float* cc = centroids + (wu64)c * (wu64)dim;\n"
            << "        float d2 = 0.0f;\n"
            << "        for (wu32 d = 0u; d < dim; ++d) { float df = x[d] * inv_n - cc[d]; d2 = fmaf(df, df, d2); }\n"
            << "        if (d2 < best_d) { best_d = d2; best_c = c; }\n"
            << "    }\n"
            << "    out_list[i] = best_c;\n"
            << "}\n";

        const size_t cb_elems = static_cast<size_t>(pq_ksub) * static_cast<size_t>(dsub);
        std::ostringstream ks2;
        ks2 << "typedef unsigned char wu8;\n"
            << "typedef unsigned int wu32;\n"
            << "typedef unsigned long long wu64;\n"
            << "extern \"C\" __global__ void warp_gpu_pq_encode(\n"
            << "    const float* __restrict__ vecs,\n"
            << "    const float* __restrict__ centroids,\n"
            << "    const float* __restrict__ codebooks,\n"
            << "    const wu32* __restrict__ row_list,\n"
            << "    wu64 n_live, wu32 dim, wu32 pq_m, wu32 pq_ksub, wu32 dsub, wu32 norm_cos,\n"
            << "    wu8* __restrict__ out_codes) {\n"
            << "    __shared__ float s_cb[" << cb_elems << "];\n"
            << "    const wu32 m = blockIdx.y;\n"
            << "    const float* g_cb = codebooks + (wu64)m * (wu64)pq_ksub * (wu64)dsub;\n"
            << "    for (wu32 t = threadIdx.x; t < (wu32)" << cb_elems << "u; t += blockDim.x) s_cb[t] = g_cb[t];\n"
            << "    __syncthreads();\n"
            << "    wu64 i = (wu64)blockIdx.x * (wu64)blockDim.x + (wu64)threadIdx.x;\n"
            << "    if (i >= n_live) return;\n"
            << "    const float* x = vecs + i * (wu64)dim;\n"
            << "    float inv_n = 1.0f;\n"
            << "    if (norm_cos != 0u) {\n"
            << "        float n2 = 0.0f;\n"
            << "        for (wu32 d = 0u; d < dim; ++d) n2 += x[d] * x[d];\n"
            << "        if (n2 > 0.0f) inv_n = rsqrtf(n2);\n"
            << "    }\n"
            << "    const float* cc = centroids + (wu64)row_list[i] * (wu64)dim;\n"
            << "    const wu32 off = m * dsub;\n"
            << "    wu32 best_q = 0u;\n"
            << "    float best_d = 3.402823466e+38f;\n"
            << "    for (wu32 q = 0u; q < pq_ksub; ++q) {\n"
            << "        const float* cb = s_cb + q * dsub;\n"
            << "        float d2 = 0.0f;\n"
            << "        for (wu32 j = 0u; j < dsub; ++j) {\n"
            << "            float r = x[off + j] * inv_n - cc[off + j] - cb[j];\n"
            << "            d2 = fmaf(r, r, d2);\n"
            << "        }\n"
            << "        if (d2 < best_d) { best_d = d2; best_q = q; }\n"
            << "    }\n"
            << "    out_codes[i * (wu64)pq_m + (wu64)m] = (wu8)best_q;\n"
            << "}\n";

        CudaCodegenResult c1{ks1.str(), "warp_gpu_kmeans_assign", {}, "ivfpq_kma"};
        CudaCodegenResult c2{ks2.str(), "warp_gpu_pq_encode", {}, "ivfpq_pqe_" + std::to_string(cb_elems)};
        double cm1 = 0.0, cm2 = 0.0;
        bool ch1 = false, ch2 = false;
        Impl::LoadedMod& m1 = impl_->get_or_compile_mod_locked(c1, true, cm1, ch1);
        Impl::LoadedMod& m2 = impl_->get_or_compile_mod_locked(c2, true, cm2, ch2);

        CUdeviceptr d_vecs = impl_->map_ro_buffer_locked(vecs_f32, n_live * dim * sizeof(float));
        Impl::TempDevBuf d_cent(&impl_->cu, static_cast<size_t>(nlist) * dim * sizeof(float));
        Impl::TempDevBuf d_cb(&impl_->cu, static_cast<size_t>(pq_m) * pq_ksub * dsub * sizeof(float));
        Impl::TempDevBuf d_list(&impl_->cu, n_live * sizeof(uint32_t));
        Impl::TempDevBuf d_codes(&impl_->cu, n_live * pq_m);

        impl_->cu.cuMemcpyHtoDAsync(d_cent.ptr, centroids, d_cent.bytes, impl_->cu_stream);
        impl_->cu.cuMemcpyHtoDAsync(d_cb.ptr, codebooks, d_cb.bytes, impl_->cu_stream);

        unsigned int gx = static_cast<unsigned int>((n_live + 255ULL) / 256ULL);
        uint32_t ncos = norm_cosine ? 1u : 0u;
        {
            Impl::PackedColParamArgs s1;
            s1.reserve_for(8, 0);
            std::vector<void*> a1;
            s1.push_dptr(a1, d_vecs);
            s1.push_dptr(a1, d_cent.ptr);
            s1.push_u64(a1, static_cast<uint64_t>(n_live));
            s1.push_u32(a1, dim);
            s1.push_u32(a1, nlist);
            s1.push_u32(a1, ncos);
            s1.push_dptr(a1, d_list.ptr);
            if (impl_->cu.cuLaunchKernel(m1.main_fn, gx, 1, 1, 256, 1, 1, 0, impl_->cu_stream, a1.data(), nullptr) != kCudaSuccess) {
                return false;
            }
        }
        {
            Impl::PackedColParamArgs s2;
            s2.reserve_for(12, 0);
            std::vector<void*> a2;
            s2.push_dptr(a2, d_vecs);
            s2.push_dptr(a2, d_cent.ptr);
            s2.push_dptr(a2, d_cb.ptr);
            s2.push_dptr(a2, d_list.ptr);
            s2.push_u64(a2, static_cast<uint64_t>(n_live));
            s2.push_u32(a2, dim);
            s2.push_u32(a2, pq_m);
            s2.push_u32(a2, pq_ksub);
            s2.push_u32(a2, dsub);
            s2.push_u32(a2, ncos);
            s2.push_dptr(a2, d_codes.ptr);
            if (impl_->cu.cuLaunchKernel(m2.main_fn, gx, pq_m, 1, 256, 1, 1, 0, impl_->cu_stream, a2.data(), nullptr) != kCudaSuccess) {
                return false;
            }
        }

        out_row_list.resize(n_live);
        out_row_codes.resize(n_live * pq_m);
        impl_->cu.cuMemcpyDtoHAsync(out_row_list.data(), d_list.ptr, d_list.bytes, impl_->cu_stream);
        impl_->cu.cuMemcpyDtoHAsync(out_row_codes.data(), d_codes.ptr, d_codes.bytes, impl_->cu_stream);
        impl_->wait_stream_cancellable_locked(nullptr);
        return true;
    } catch (...) {
        return false;
    }
}

} // namespace warpdb
