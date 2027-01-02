#include "warpdb/alp_codec.hpp"
#include "warpdb/fsst_codec.hpp"
#include "warpdb/storage.hpp"

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <exception>
#include <fcntl.h>
#include <filesystem>
#include <fstream>
#include <limits>
#include <mutex>
#include <sstream>
#include <stdexcept>
#include <sys/stat.h>
#include <thread>
#include <unistd.h>

#include "warpdb/json_mini.hpp"
#include "warpdb/lz4_mini.hpp"
#include "warpdb/v4_storage.hpp"

namespace warpdb {

namespace {

std::atomic<uint64_t> g_storage_tmp_seq{1};

std::string make_storage_tmp_path(const std::string& path) {
    uint64_t seq = g_storage_tmp_seq.fetch_add(1, std::memory_order_relaxed);
    return path + ".tmp." + std::to_string(static_cast<long long>(::getpid())) + "." + std::to_string(seq);
}

bool fwrite_all(FILE* f, const void* data, size_t nbytes) {
    if (nbytes == 0) return true;
    return std::fwrite(data, 1, nbytes, f) == nbytes;
}

}  // namespace

void validate_safe_meta_filename(std::string_view fn, const char* label) {
    if (fn.empty()) {
        throw std::runtime_error(std::string("Invalid ") + label + ": filename cannot be empty");
    }
    if (fn.size() > 255) {
        throw std::runtime_error(std::string("Invalid ") + label + ": filename exceeds 255 bytes");
    }
    if (fn[0] == '.') {
        throw std::runtime_error(std::string("Invalid ") + label + " '" + std::string(fn) + "': leading '.' is forbidden");
    }
    if (fn.contains("..")) {
        throw std::runtime_error(std::string("Invalid ") + label + " '" + std::string(fn) + "': '..' is forbidden");
    }
    for (unsigned char c : fn) {
        bool ok = (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') ||
                  (c >= '0' && c <= '9') || c == '.' || c == '_' || c == '-';
        if (!ok) {
            throw std::runtime_error(std::string("Invalid ") + label + " '" + std::string(fn) + "': disallowed character in metadata filename");
        }
    }
}

void ensure_dir(const std::string& path) {
    std::error_code ec;
    std::filesystem::create_directories(path, ec);
}

std::string read_file_text(const std::string& path) {
    std::ifstream ifs(path, std::ios::binary);
    if (!ifs) throw std::runtime_error("Failed to open file: " + path);
    std::ostringstream oss;
    oss << ifs.rdbuf();
    return oss.str();
}

void write_file_bytes_aligned(const std::string& path, const void* data, size_t nbytes) {
    std::string tmp = make_storage_tmp_path(path);
    FILE* f = std::fopen(tmp.c_str(), "wb");
    if (!f) throw std::runtime_error("Failed to open temp file for write: " + tmp);
    static const uint8_t zeros[64] = {};
    bool ok = true;
    if (nbytes > 0) {
        ok = fwrite_all(f, data, nbytes);
        size_t rem = nbytes & 63U;
        if (ok && rem != 0) ok = fwrite_all(f, zeros, 64 - rem);
    } else {
        ok = fwrite_all(f, zeros, 64);
    }
    if (ok && std::fflush(f) != 0) ok = false;
    if (std::fclose(f) != 0) ok = false;
    if (!ok) {
        int e = errno;
        ::unlink(tmp.c_str());
        throw std::runtime_error("Failed writing aligned file '" + path + "': " + std::strerror(e));
    }
    if (::rename(tmp.c_str(), path.c_str()) != 0) {
        int e = errno;
        ::unlink(tmp.c_str());
        throw std::runtime_error("Atomic rename failed for '" + path + "': " + std::strerror(e));
    }
}

template <typename OffT>
static std::vector<ZoneMap> write_str_lz4_impl(
    int64_t n_rows,
    const OffT* offsets,
    const char* bytes,
    const uint8_t* valid,
    const std::string& data_path,
    int64_t rg_size) {
    std::vector<ZoneMap> zones;
    if (n_rows <= 0) {
        uint64_t hdr[2] = {0ULL, 16ULL};
        write_file_bytes_aligned(data_path, hdr, sizeof(hdr));
        return zones;
    }
    int64_t n_rg = (n_rows + rg_size - 1) / rg_size;
    zones.resize(static_cast<size_t>(n_rg));
    std::vector<std::vector<uint8_t>> blocks(static_cast<size_t>(n_rg));

    unsigned nthreads = std::thread::hardware_concurrency();
    if (nthreads == 0) nthreads = 1;
    if (static_cast<int64_t>(nthreads) > n_rg) nthreads = static_cast<unsigned>(n_rg);

    std::atomic<int64_t> next_g{0};
    std::mutex err_mu;
    std::exception_ptr first_err;
    auto worker = [&]() {
        try {
            std::vector<uint8_t> raw_buf;
            std::vector<uint8_t> comp_buf;
            for (;;) {
                int64_t g = next_g.fetch_add(1, std::memory_order_relaxed);
                if (g >= n_rg) break;
                int64_t lo = g * rg_size;
                int64_t hi = std::min(n_rows, lo + rg_size);
                size_t rcnt = static_cast<size_t>(hi - lo);

                ZoneMap zm;
                size_t total_chars = 0;
                size_t max_len = 0;
                for (int64_t i = lo; i < hi; ++i) {
                    if (valid && valid[i] == 0) {
                        ++zm.null_count;
                        continue;
                    }
                    OffT o0 = offsets[i];
                    OffT o1 = offsets[i + 1];
                    size_t len = (o1 > o0) ? static_cast<size_t>(o1 - o0) : 0;
                    total_chars += len;
                    if (len > max_len) max_len = len;
                    uint32_t p = gs_pack_prefix(bytes + o0, static_cast<uint32_t>(len));
                    if (!zm.has_bounds) {
                        zm.min_prefix = zm.max_prefix = p;
                        zm.has_bounds = true;
                    } else {
                        if (p < zm.min_prefix) zm.min_prefix = p;
                        if (p > zm.max_prefix) zm.max_prefix = p;
                    }
                }
                zones[static_cast<size_t>(g)] = zm;

                bool use_u8_lens = (max_len <= 255);
                size_t meta_bytes = use_u8_lens ? rcnt : ((rcnt + 1) * sizeof(uint32_t));
                if (total_chars > 0x7FFFFFFFULL || meta_bytes > 0x7FFFFFFFULL - total_chars) {
                    throw std::runtime_error("STR_LZ4 row group exceeds 2 GiB maximum block size");
                }
                size_t raw_bytes = meta_bytes + total_chars;
                raw_buf.resize(raw_bytes);
                uint8_t* rchars = raw_buf.data() + meta_bytes;
                uint32_t cur = 0;
                if (use_u8_lens) {
                    uint8_t* rlens = raw_buf.data();
                    for (size_t k = 0; k < rcnt; ++k) {
                        int64_t i = lo + static_cast<int64_t>(k);
                        if (valid && valid[i] == 0) { rlens[k] = 0; continue; }
                        OffT o0 = offsets[i];
                        OffT o1 = offsets[i + 1];
                        size_t len = (o1 > o0) ? static_cast<size_t>(o1 - o0) : 0;
                        rlens[k] = static_cast<uint8_t>(len);
                        if (len > 0) {
                            std::memcpy(rchars + cur, bytes + o0, len);
                            cur += static_cast<uint32_t>(len);
                        }
                    }
                } else {
                    auto* roffs = reinterpret_cast<uint32_t*>(raw_buf.data());
                    for (size_t k = 0; k < rcnt; ++k) {
                        roffs[k] = cur;
                        int64_t i = lo + static_cast<int64_t>(k);
                        if (valid && valid[i] == 0) continue;
                        OffT o0 = offsets[i];
                        OffT o1 = offsets[i + 1];
                        size_t len = (o1 > o0) ? static_cast<size_t>(o1 - o0) : 0;
                        if (len > 0) {
                            std::memcpy(rchars + cur, bytes + o0, len);
                            cur += static_cast<uint32_t>(len);
                        }
                    }
                    roffs[rcnt] = cur;
                }

                lz4_compress_block(raw_buf.data(), raw_bytes, comp_buf);
                bool use_comp = (comp_buf.size() + 64 < raw_bytes && comp_buf.size() <= 0xFFFFFFFFULL);
                uint32_t hdr[2] = {
                    static_cast<uint32_t>(raw_bytes) | (use_u8_lens ? 0x80000000U : 0U),
                    use_comp ? static_cast<uint32_t>(comp_buf.size()) : 0U
                };
                auto& blk = blocks[static_cast<size_t>(g)];
                const uint8_t* payload = use_comp ? comp_buf.data() : raw_buf.data();
                size_t psz = use_comp ? comp_buf.size() : raw_bytes;
                blk.resize(8 + psz);
                std::memcpy(blk.data(), hdr, 8);
                if (psz > 0) std::memcpy(blk.data() + 8, payload, psz);
            }
        } catch (...) {
            std::lock_guard<std::mutex> lk(err_mu);
            if (!first_err) first_err = std::current_exception();
        }
    };

    if (nthreads <= 1) {
        worker();
    } else {
        std::vector<std::thread> ths;
        ths.reserve(nthreads - 1);
        for (unsigned t = 1; t < nthreads; ++t) ths.emplace_back(worker);
        worker();
        for (auto& th : ths) th.join();
    }
    if (first_err) std::rethrow_exception(first_err);

    std::string tmp_path = make_storage_tmp_path(data_path);
    FILE* f = std::fopen(tmp_path.c_str(), "wb");
    if (!f) throw std::runtime_error("Failed to open temp STR_LZ4 file: " + tmp_path);
    uint64_t n_rg_u64 = static_cast<uint64_t>(n_rg);
    std::vector<uint64_t> rg_offs(static_cast<size_t>(n_rg) + 1);
    uint64_t cur_off = 8ULL + static_cast<uint64_t>(n_rg + 1) * 8ULL;
    for (int64_t g = 0; g < n_rg; ++g) {
        rg_offs[static_cast<size_t>(g)] = cur_off;
        cur_off += blocks[static_cast<size_t>(g)].size();
    }
    rg_offs[static_cast<size_t>(n_rg)] = cur_off;

    bool ok = fwrite_all(f, &n_rg_u64, sizeof(uint64_t)) &&
              fwrite_all(f, rg_offs.data(), rg_offs.size() * sizeof(uint64_t));
    for (int64_t g = 0; ok && g < n_rg; ++g) {
        const auto& blk = blocks[static_cast<size_t>(g)];
        if (!blk.empty()) ok = fwrite_all(f, blk.data(), blk.size());
    }
    static const uint8_t zeros[64] = {};
    size_t rem = static_cast<size_t>(cur_off) & 63U;
    if (ok && rem != 0) ok = fwrite_all(f, zeros, 64 - rem);
    if (ok && std::fflush(f) != 0) ok = false;
    if (std::fclose(f) != 0) ok = false;
    if (!ok) {
        int e = errno;
        ::unlink(tmp_path.c_str());
        throw std::runtime_error("Failed writing STR_LZ4 file '" + data_path + "': " + std::strerror(e));
    }
    if (::rename(tmp_path.c_str(), data_path.c_str()) != 0) {
        int e = errno;
        ::unlink(tmp_path.c_str());
        throw std::runtime_error("Atomic rename failed for STR_LZ4 file '" + data_path + "': " + std::strerror(e));
    }
    return zones;
}

std::vector<ZoneMap> write_str_lz4_from_offsets32(
    int64_t n_rows,
    const int32_t* offsets,
    const char* bytes,
    const uint8_t* valid,
    const std::string& data_path,
    int64_t row_group_size) {
    return write_str_lz4_impl<int32_t>(n_rows, offsets, bytes, valid, data_path, row_group_size);
}

std::vector<ZoneMap> write_str_lz4_from_offsets64(
    int64_t n_rows,
    const int64_t* offsets,
    const char* bytes,
    const uint8_t* valid,
    const std::string& data_path,
    int64_t row_group_size) {
    return write_str_lz4_impl<int64_t>(n_rows, offsets, bytes, valid, data_path, row_group_size);
}

void read_str_lz4_to_offsets64(
    const std::string& data_path,
    int64_t n_rows,
    int64_t row_group_size,
    std::vector<int64_t>& out_offsets,
    std::vector<char>& out_bytes) {
    if (n_rows < 0) throw std::runtime_error("Negative row count in STR_LZ4 reader");
    out_offsets.assign(static_cast<size_t>(n_rows) + 1, 0);
    out_bytes.clear();
    if (n_rows == 0) return;
    if (row_group_size <= 0) throw std::runtime_error("Invalid row_group_size in STR_LZ4 reader");

    FILE* f = std::fopen(data_path.c_str(), "rb");
    if (!f) throw std::runtime_error("Failed to open STR_LZ4 file: " + data_path);
    if (std::fseek(f, 0, SEEK_END) != 0) {
        std::fclose(f);
        throw std::runtime_error("Failed to seek STR_LZ4 file: " + data_path);
    }
    long fsz = std::ftell(f);
    if (fsz < 0 || std::fseek(f, 0, SEEK_SET) != 0) {
        std::fclose(f);
        throw std::runtime_error("Failed to determine size of STR_LZ4 file: " + data_path);
    }
    std::vector<uint8_t> fbuf(static_cast<size_t>(fsz));
    if (!fbuf.empty()) {
        if (std::fread(fbuf.data(), 1, fbuf.size(), f) != fbuf.size()) {
            std::fclose(f);
            throw std::runtime_error("Short read on STR_LZ4 file: " + data_path);
        }
    }
    std::fclose(f);
    if (fbuf.size() < 16) throw std::runtime_error("Corrupt STR_LZ4 header: " + data_path);

    uint64_t n_rg = 0;
    std::memcpy(&n_rg, fbuf.data(), 8);
    uint64_t expected_rg = static_cast<uint64_t>((n_rows + row_group_size - 1) / row_group_size);
    if (n_rg > (fbuf.size() - 16ULL) / 8ULL || n_rg != expected_rg) {
        throw std::runtime_error("Corrupt or truncated STR_LZ4 rg table");
    }
    std::vector<uint64_t> rg_offs(static_cast<size_t>(n_rg) + 1);
    std::memcpy(rg_offs.data(), fbuf.data() + 8, (static_cast<size_t>(n_rg) + 1) * 8);

    std::vector<uint8_t> raw_buf;
    int64_t cur_byte = 0;
    for (uint64_t g = 0; g < n_rg; ++g) {
        int64_t lo = static_cast<int64_t>(g) * row_group_size;
        if (lo < 0 || lo >= n_rows) throw std::runtime_error("Corrupt STR_LZ4 row group bounds");
        int64_t hi = std::min(n_rows, lo + row_group_size);
        size_t rcnt = static_cast<size_t>(hi - lo);
        uint64_t bo = rg_offs[static_cast<size_t>(g)];
        uint64_t be = rg_offs[static_cast<size_t>(g) + 1];
        if (bo > fbuf.size() || be > fbuf.size() || be < bo || (be - bo) < 8ULL) {
            throw std::runtime_error("Corrupt STR_LZ4 block range");
        }
        uint64_t avail = be - bo - 8ULL;
        uint32_t raw_hdr = 0, comp_bytes = 0;
        std::memcpy(&raw_hdr, fbuf.data() + bo, 4);
        std::memcpy(&comp_bytes, fbuf.data() + bo + 4, 4);
        bool is_u8 = (raw_hdr & 0x80000000U) != 0U;
        uint32_t raw_bytes = raw_hdr & 0x7FFFFFFFU;
        const uint8_t* payload = nullptr;
        if (comp_bytes == 0) {
            if (static_cast<uint64_t>(raw_bytes) > avail) {
                throw std::runtime_error("Corrupt STR_LZ4 uncompressed block exceeds range");
            }
            payload = fbuf.data() + bo + 8;
        } else {
            if (static_cast<uint64_t>(comp_bytes) > avail) {
                throw std::runtime_error("Corrupt STR_LZ4 compressed block exceeds range");
            }
            if (is_u8 && static_cast<uint64_t>(raw_bytes) > static_cast<uint64_t>(rcnt) * 256ULL) {
                throw std::runtime_error("Corrupt STR_LZ4 u8 raw size exceeds maximum");
            }
            if (static_cast<uint64_t>(raw_bytes) > static_cast<uint64_t>(comp_bytes) * 255ULL + 256ULL) {
                throw std::runtime_error("Corrupt STR_LZ4 raw size exceeds LZ4 expansion bound");
            }
            raw_buf.resize(raw_bytes);
            if (!lz4_decompress_block(fbuf.data() + bo + 8, comp_bytes, raw_buf.data(), raw_bytes)) {
                throw std::runtime_error("STR_LZ4 decompression failed");
            }
            payload = raw_buf.data();
        }
        if (is_u8) {
            if (raw_bytes < rcnt) throw std::runtime_error("Corrupt STR_LZ4 u8 block");
            const uint8_t* rlens = payload;
            const char* rchars = reinterpret_cast<const char*>(payload + rcnt);
            uint32_t rg_chars = raw_bytes - static_cast<uint32_t>(rcnt);
            int64_t lcur = 0;
            for (size_t k = 0; k < rcnt; ++k) {
                out_offsets[static_cast<size_t>(lo) + k] = cur_byte + lcur;
                lcur += static_cast<int64_t>(rlens[k]);
                if (static_cast<uint64_t>(lcur) > static_cast<uint64_t>(rg_chars)) {
                    throw std::runtime_error("Corrupt STR_LZ4 u8 string lengths exceed block payload");
                }
            }
            out_bytes.insert(out_bytes.end(), rchars, rchars + lcur);
            cur_byte += lcur;
        } else {
            uint64_t offs_bytes = (static_cast<uint64_t>(rcnt) + 1ULL) * sizeof(uint32_t);
            if (static_cast<uint64_t>(raw_bytes) < offs_bytes) {
                throw std::runtime_error("Corrupt STR_LZ4 decoded block");
            }
            const auto* roffs = reinterpret_cast<const uint32_t*>(payload);
            const char* rchars = reinterpret_cast<const char*>(payload + offs_bytes);
            uint64_t chars_cap = static_cast<uint64_t>(raw_bytes) - offs_bytes;
            uint32_t rg_chars = roffs[rcnt];
            if (static_cast<uint64_t>(rg_chars) > chars_cap) {
                throw std::runtime_error("Corrupt STR_LZ4 string offset exceeds block payload");
            }
            uint32_t prev = 0;
            for (size_t k = 0; k < rcnt; ++k) {
                uint32_t cur_o = roffs[k];
                uint32_t nxt_o = roffs[k + 1];
                if (cur_o < prev || nxt_o < cur_o || static_cast<uint64_t>(nxt_o) > static_cast<uint64_t>(rg_chars)) {
                    throw std::runtime_error("Corrupt STR_LZ4 non-monotonic or out-of-bounds offset");
                }
                out_offsets[static_cast<size_t>(lo) + k] = cur_byte + static_cast<int64_t>(cur_o);
                prev = cur_o;
            }
            out_bytes.insert(out_bytes.end(), rchars, rchars + rg_chars);
            cur_byte += static_cast<int64_t>(rg_chars);
        }
    }
    out_offsets[static_cast<size_t>(n_rows)] = cur_byte;
}

static ColumnMeta parse_column_meta_json(const JsonValue& cj, int depth = 0) {
    if (depth > 64) {
        throw std::runtime_error("Column metadata nesting depth exceeds maximum (64)");
    }
    ColumnMeta cm;
    cm.index = cj.has("index") ? static_cast<int32_t>(cj.at("index").as_int()) : 0;
    cm.name = cj.at("name").sval;
    if (cj.has("col_id") && !cj.at("col_id").is_null()) {
        cm.col_id = cj.at("col_id").as_int();
    }
    cm.dtype = parse_warp_type(cj.at("dtype").sval);
    cm.has_nulls = cj.has("has_nulls") ? cj.at("has_nulls").bval : false;
    if (cj.has("phys_encoding") && cj.at("phys_encoding").is_string()) {
        cm.phys_encoding = parse_phys_encoding(cj.at("phys_encoding").sval);
    }
    if (cj.has("phys_base") && !cj.at("phys_base").is_null()) {
        cm.phys_base = cj.at("phys_base").as_int();
    }
    if (cj.has("phys_base_d") && !cj.at("phys_base_d").is_null()) {
        cm.phys_base_d = cj.at("phys_base_d").as_double();
    }
    if (cj.has("phys_scale") && !cj.at("phys_scale").is_null()) {
        cm.phys_scale = static_cast<int32_t>(cj.at("phys_scale").as_int());
    }
    if (cj.has("decimal_precision") && !cj.at("decimal_precision").is_null()) {
        cm.decimal_precision = static_cast<int32_t>(cj.at("decimal_precision").as_int());
    }
    if (cj.has("decimal_scale") && !cj.at("decimal_scale").is_null()) {
        cm.decimal_scale = static_cast<int32_t>(cj.at("decimal_scale").as_int());
    }
    if (cj.has("vec_dim") && !cj.at("vec_dim").is_null()) {
        cm.vec_dim = static_cast<int32_t>(cj.at("vec_dim").as_int());
    }
    if (cj.has("vec_elem") && cj.at("vec_elem").is_string()) {
        const auto& ve = cj.at("vec_elem").sval;
        cm.vec_elem = parse_vec_elem(ve.data(), ve.size());
    }
    if (cj.has("is_sorted") && !cj.at("is_sorted").is_null()) {
        cm.is_sorted = cj.at("is_sorted").bval;
    }
    if (cj.has("is_unique") && !cj.at("is_unique").is_null()) {
        cm.is_unique = cj.at("is_unique").bval;
    }
    if (cj.has("data_file") && cj.at("data_file").is_string()) {
        cm.data_file = cj.at("data_file").sval;
        if (!cm.data_file.empty()) {
            validate_safe_meta_filename(cm.data_file, "data_file");
        }
    }
    if (cj.has("valid_file") && cj.at("valid_file").is_string()) {
        cm.valid_file = cj.at("valid_file").sval;
        if (!cm.valid_file.empty()) {
            validate_safe_meta_filename(cm.valid_file, "valid_file");
        }
    }
    if (cj.has("blob_file") && cj.at("blob_file").is_string()) {
        cm.blob_file = cj.at("blob_file").sval;
        if (!cm.blob_file.empty()) {
            validate_safe_meta_filename(cm.blob_file, "blob_file");
        }
    }
    if (cj.has("parent_valid_files") && cj.at("parent_valid_files").is_array()) {
        for (const auto& pv : cj.at("parent_valid_files").arr) {
            if (pv.is_string() && !pv.sval.empty()) {
                validate_safe_meta_filename(pv.sval, "parent_valid_file");
                cm.parent_valid_files.push_back(pv.sval);
            }
        }
    }
    if (cj.has("dict_values") && cj.at("dict_values").is_array()) {
        for (const auto& dv : cj.at("dict_values").arr) {
            cm.dict_values.push_back(dv.sval);
        }
    }
    if (cj.has("zone_maps") && cj.at("zone_maps").is_array()) {
        for (const auto& zmj : cj.at("zone_maps").arr) {
            ZoneMap zm;
            if (zmj.is_array() && zmj.arr.size() >= 3) {
                zm.null_count = zmj.arr[2].as_int();
                if (!zmj.arr[0].is_null() && !zmj.arr[1].is_null()) {
                    zm.has_bounds = true;
                    if (is_gs_backed(cm.dtype)) {
                        zm.min_prefix = static_cast<uint32_t>(zmj.arr[0].as_int());
                        zm.max_prefix = static_cast<uint32_t>(zmj.arr[1].as_int());
                    } else if (is_float(cm.dtype)) {
                        zm.is_float = true;
                        zm.min_d = zmj.arr[0].as_double();
                        zm.max_d = zmj.arr[1].as_double();
                    } else {
                        zm.min_i = zmj.arr[0].as_int();
                        zm.max_i = zmj.arr[1].as_int();
                    }
                }
            }
            cm.zone_maps.push_back(zm);
        }
    }
    // Zero-null row-group statistics propagation: if zone maps prove 0 nulls across
    // all row groups, mark column non-nullable so codegen emits branchless SIMD loops.
    if (cm.has_nulls && !cm.zone_maps.empty()) {
        int64_t total_nulls = 0;
        for (const auto& zm : cm.zone_maps) total_nulls += zm.null_count;
        if (total_nulls == 0) {
            cm.has_nulls = false;
            cm.valid_file.clear();
        }
    }
    if (cj.has("child_rows") && !cj.at("child_rows").is_null()) {
        cm.child_rows = cj.at("child_rows").as_int();
    }
    if (cj.has("children") && cj.at("children").is_array()) {
        cm.children.reserve(cj.at("children").arr.size());
        for (const auto& chj : cj.at("children").arr) {
            cm.children.push_back(parse_column_meta_json(chj, depth + 1));
        }
    }
    return cm;
}

std::shared_ptr<TableMeta> open_table_meta(const std::string& dir_path, const std::string& name_override) {
    if (is_v4_table_dir(dir_path)) {
        return open_v4_table_meta(dir_path, name_override);
    }
    std::string meta_path = dir_path + "/table.meta.json";
    std::string txt = read_file_text(meta_path);
    JsonValue root = parse_json(txt);

    auto tm = std::make_shared<TableMeta>();
    tm->path = dir_path;
    tm->format_version = root.has("version") ? static_cast<int32_t>(root.at("version").as_int()) : 2;
    tm->name = name_override.empty() ? root.at("name").sval : name_override;
    tm->num_rows = root.at("num_rows").as_int();
    if (tm->num_rows < 0) {
        throw std::runtime_error("Corrupt table.meta.json: negative num_rows");
    }
    tm->row_group_size = root.has("row_group_size") ? root.at("row_group_size").as_int() : kDefaultRowGroupSize;
    if (tm->row_group_size <= 0) {
        throw std::runtime_error("Corrupt table.meta.json: non-positive row_group_size");
    }
    if (root.has("tombstone_file") && root.at("tombstone_file").is_string() && !root.at("tombstone_file").sval.empty()) {
        validate_safe_meta_filename(root.at("tombstone_file").sval, "tombstone_file");
        tm->tombstone_file = root.at("tombstone_file").sval;
    }

    const auto& cols = root.at("columns").arr;
    tm->columns.reserve(cols.size());
    for (const auto& cj : cols) {
        ColumnMeta cm = parse_column_meta_json(cj, 0);
        tm->col_index_by_lower[to_lower(cm.name)] = static_cast<int32_t>(tm->columns.size());
        tm->columns.push_back(std::move(cm));
    }
    if (root.has("indexes") && root.at("indexes").is_array()) {
        for (const auto& ij : root.at("indexes").arr) {
            TableIndexMeta im;
            im.name = ij.at("name").sval;
            im.col_name = ij.has("col_name") ? ij.at("col_name").sval : "";
            im.index_type = ij.has("index_type") ? ij.at("index_type").sval : "ivfpq";
            im.metric = ij.has("metric") ? ij.at("metric").sval : "cosine";
            im.file_name = ij.at("file_name").sval;
            validate_safe_meta_filename(im.file_name, "index file_name");
            if (ij.has("col_id")) im.col_id = ij.at("col_id").as_int();
            if (ij.has("col_names") && ij.at("col_names").is_array()) {
                for (const auto& cn : ij.at("col_names").arr) im.col_names.push_back(cn.sval);
            }
            if (ij.has("col_ids") && ij.at("col_ids").is_array()) {
                for (const auto& cid : ij.at("col_ids").arr) im.col_ids.push_back(cid.as_int());
            }
            if (ij.has("field_weights") && ij.at("field_weights").is_array()) {
                for (const auto& fw : ij.at("field_weights").arr) im.field_weights.push_back(static_cast<float>(fw.as_double()));
            }
            if (im.col_names.empty() && !im.col_name.empty()) im.col_names.push_back(im.col_name);
            if (im.col_ids.empty() && im.col_id > 0) im.col_ids.push_back(im.col_id);
            if (im.field_weights.empty() && !im.col_names.empty()) im.field_weights.assign(im.col_names.size(), 1.0f);
            if (ij.has("built_epoch")) im.built_epoch = static_cast<uint64_t>(ij.at("built_epoch").as_int());
            if (ij.has("indexed_base_rows")) im.indexed_base_rows = ij.at("indexed_base_rows").as_int();
            if (ij.has("indexed_seg_count")) im.indexed_seg_count = static_cast<int32_t>(ij.at("indexed_seg_count").as_int());
            if (ij.has("indexed_segs") && ij.at("indexed_segs").is_array()) {
                for (const auto& sj : ij.at("indexed_segs").arr) {
                    if (sj.is_array() && sj.arr.size() >= 3) {
                        im.indexed_segs.push_back({static_cast<int32_t>(sj.arr[0].as_int()), sj.arr[1].as_int(), sj.arr[2].as_int()});
                    }
                }
            }
            if (im.indexed_segs.empty() && im.indexed_base_rows > 0) {
                im.indexed_segs.push_back({0, im.indexed_base_rows, 0});
                im.indexed_seg_count = 1;
            }
            if (ij.has("nlist")) im.nlist = static_cast<int32_t>(ij.at("nlist").as_int());
            if (ij.has("pq_m")) im.pq_m = static_cast<int32_t>(ij.at("pq_m").as_int());
            if (ij.has("dim")) im.dim = static_cast<int32_t>(ij.at("dim").as_int());
            if (ij.has("tokenizer") && ij.at("tokenizer").is_string()) im.tokenizer = ij.at("tokenizer").sval;
            if (ij.has("stemmer") && ij.at("stemmer").is_string()) im.stemmer = ij.at("stemmer").sval;
            if (ij.has("stopwords") && ij.at("stopwords").is_string()) im.stopwords = ij.at("stopwords").sval;
            if (ij.has("bm25_k1")) im.bm25_k1 = static_cast<float>(ij.at("bm25_k1").as_double());
            if (ij.has("bm25_b")) im.bm25_b = static_cast<float>(ij.at("bm25_b").as_double());
            if (ij.has("store_positions")) im.store_positions = ij.at("store_positions").bval;
            tm->indexes.push_back(std::move(im));
        }
    }
    return tm;
}

template <typename T>
static std::vector<ZoneMap> compute_numeric_zones(const T* data, const uint8_t* valid, int64_t n, int64_t rg_size, bool flt, bool& is_sorted_out, bool& is_unique_out) {
    std::vector<ZoneMap> out;
    is_sorted_out = false;
    is_unique_out = false;
    if (n <= 0) return out;
    bool sorted = (valid == nullptr);
    bool strict_inc = (valid == nullptr && !flt);
    int64_t n_rg = (n + rg_size - 1) / rg_size;
    out.reserve(static_cast<size_t>(n_rg));
    for (int64_t g = 0; g < n_rg; ++g) {
        int64_t lo = g * rg_size;
        int64_t hi = std::min(n, lo + rg_size);
        ZoneMap zm;
        zm.is_float = flt;
        bool has_nan = false;
        for (int64_t i = lo; i < hi; ++i) {
            if (valid && valid[i] == 0) {
                ++zm.null_count;
                sorted = false;
                strict_inc = false;
                continue;
            }
            if ((sorted || strict_inc) && i > 0) {
                if (flt) {
                    if (std::isnan(static_cast<double>(data[i])) || static_cast<double>(data[i]) < static_cast<double>(data[i - 1])) sorted = false;
                } else {
                    if (data[i] < data[i - 1]) { sorted = false; strict_inc = false; }
                    else if (data[i] == data[i - 1]) { strict_inc = false; }
                }
            }
            if (flt) {
                double v = static_cast<double>(data[i]);
                if (std::isnan(v)) { has_nan = true; sorted = false; continue; }
                if (!zm.has_bounds) { zm.min_d = zm.max_d = v; zm.has_bounds = true; }
                else { if (v < zm.min_d) zm.min_d = v; if (v > zm.max_d) zm.max_d = v; }
            } else {
                int64_t v = static_cast<int64_t>(data[i]);
                if (!zm.has_bounds) { zm.min_i = zm.max_i = v; zm.has_bounds = true; }
                else { if (v < zm.min_i) zm.min_i = v; if (v > zm.max_i) zm.max_i = v; }
            }
        }
        if (has_nan) zm.has_bounds = false;
        out.push_back(zm);
    }
    is_sorted_out = sorted;
    is_unique_out = strict_inc;
    return out;
}

static std::vector<ZoneMap> compute_gs_zones(const GermanString* data, const uint8_t* valid, int64_t n, int64_t rg_size) {
    std::vector<ZoneMap> out;
    if (n <= 0) return out;
    int64_t n_rg = (n + rg_size - 1) / rg_size;
    out.reserve(static_cast<size_t>(n_rg));
    for (int64_t g = 0; g < n_rg; ++g) {
        int64_t lo = g * rg_size;
        int64_t hi = std::min(n, lo + rg_size);
        ZoneMap zm;
        for (int64_t i = lo; i < hi; ++i) {
            if (valid && valid[i] == 0) {
                ++zm.null_count;
                continue;
            }
            uint32_t p = data[i].prefix;
            if (!zm.has_bounds) { zm.min_prefix = zm.max_prefix = p; zm.has_bounds = true; }
            else { if (p < zm.min_prefix) zm.min_prefix = p; if (p > zm.max_prefix) zm.max_prefix = p; }
        }
        out.push_back(zm);
    }
    return out;
}

template <typename T>
static bool try_write_for_int(
    const T* data,
    const uint8_t* valid,
    int64_t n,
    int64_t gmin,
    int64_t gmax,
    bool has_nulls,
    const std::string& path,
    ColumnMeta& cm) {
    if (n <= 0) return false;
    if (!has_nulls && gmin == gmax) {
        cm.phys_encoding = PhysEncoding::CONSTANT;
        cm.phys_base = gmin;
        write_file_bytes_aligned(path, nullptr, 0);
        return true;
    }
    if (gmax < gmin) return false;
    uint64_t span = static_cast<uint64_t>(gmax) - static_cast<uint64_t>(gmin);
    size_t orig_w = sizeof(T);
    if (span <= 255ULL && orig_w > 1) {
        std::vector<uint8_t> buf(static_cast<size_t>(n));
        for (int64_t i = 0; i < n; ++i) {
            buf[static_cast<size_t>(i)] = (valid && valid[i] == 0) ? 0 : static_cast<uint8_t>(static_cast<uint64_t>(static_cast<int64_t>(data[i])) - static_cast<uint64_t>(gmin));
        }
        cm.phys_encoding = PhysEncoding::FOR_U8;
        cm.phys_base = gmin;
        write_file_bytes_aligned(path, buf.data(), buf.size());
        return true;
    }
    if (span <= 65535ULL && orig_w > 2) {
        std::vector<uint16_t> buf(static_cast<size_t>(n));
        for (int64_t i = 0; i < n; ++i) {
            buf[static_cast<size_t>(i)] = (valid && valid[i] == 0) ? 0 : static_cast<uint16_t>(static_cast<uint64_t>(static_cast<int64_t>(data[i])) - static_cast<uint64_t>(gmin));
        }
        cm.phys_encoding = PhysEncoding::FOR_U16;
        cm.phys_base = gmin;
        write_file_bytes_aligned(path, buf.data(), buf.size() * sizeof(uint16_t));
        return true;
    }
    if (span <= 4294967295ULL && orig_w > 4) {
        std::vector<uint32_t> buf(static_cast<size_t>(n));
        for (int64_t i = 0; i < n; ++i) {
            buf[static_cast<size_t>(i)] = (valid && valid[i] == 0) ? 0 : static_cast<uint32_t>(static_cast<uint64_t>(static_cast<int64_t>(data[i])) - static_cast<uint64_t>(gmin));
        }
        cm.phys_encoding = PhysEncoding::FOR_U32;
        cm.phys_base = gmin;
        write_file_bytes_aligned(path, buf.data(), buf.size() * sizeof(uint32_t));
        return true;
    }
    return false;
}

static bool try_write_scaled_f64(
    const double* data,
    const uint8_t* valid,
    int64_t n,
    double gmin,
    double gmax,
    bool has_nulls,
    const std::string& path,
    ColumnMeta& cm) {
    if (n <= 0 || !std::isfinite(gmin) || !std::isfinite(gmax)) return false;
    if (!has_nulls && gmin == gmax) {
        bool bit_identical = true;
        if (gmin == 0.0) {
            for (int64_t i = 0; i < n; ++i) {
                if (std::memcmp(&data[i], &data[0], sizeof(double)) != 0) {
                    bit_identical = false;
                    break;
                }
            }
        }
        if (bit_identical) {
            cm.phys_encoding = PhysEncoding::CONSTANT;
            cm.phys_base_d = data[0];
            write_file_bytes_aligned(path, nullptr, 0);
            return true;
        }
    }
    static constexpr double kPow10[5] = {1.0, 10.0, 100.0, 1000.0, 10000.0};
    for (int scale = 0; scale <= 4; ++scale) {
        double p10 = kPow10[scale];
        double lo_s = std::floor(gmin * p10) - 1.0;
        double hi_s = std::ceil(gmax * p10) + 1.0;
        if (hi_s > 2147483647.0 || lo_s < -2147483648.0) continue;

        bool ok = true;
        int64_t rmin = std::numeric_limits<int64_t>::max();
        int64_t rmax = std::numeric_limits<int64_t>::min();
        for (int64_t i = 0; i < n; ++i) {
            if (valid && valid[i] == 0) continue;
            double v = data[i];
            if (!std::isfinite(v)) { ok = false; break; }
            double sv = v * p10;
            if (sv < -2147483648.0 || sv > 2147483647.0) { ok = false; break; }
            int64_t r = static_cast<int64_t>(std::llround(sv));
            if (r < -2147483648LL || r > 2147483647LL) { ok = false; break; }
            double rec = static_cast<double>(r) / p10;
            if (std::memcmp(&rec, &v, sizeof(double)) != 0) { ok = false; break; }
            if (r < rmin) rmin = r;
            if (r > rmax) rmax = r;
        }
        if (!ok) continue;

        cm.phys_scale = scale;
        if (rmin >= 0 && rmax <= 255) {
            std::vector<uint8_t> buf(static_cast<size_t>(n));
            for (int64_t i = 0; i < n; ++i) {
                buf[static_cast<size_t>(i)] = (valid && valid[i] == 0) ? 0 : static_cast<uint8_t>(std::llround(data[i] * p10));
            }
            cm.phys_encoding = PhysEncoding::SCALED_U8;
            write_file_bytes_aligned(path, buf.data(), buf.size());
            return true;
        }
        if (rmin >= -32768 && rmax <= 32767) {
            std::vector<int16_t> buf(static_cast<size_t>(n));
            for (int64_t i = 0; i < n; ++i) {
                buf[static_cast<size_t>(i)] = (valid && valid[i] == 0) ? 0 : static_cast<int16_t>(std::llround(data[i] * p10));
            }
            cm.phys_encoding = PhysEncoding::SCALED_I16;
            write_file_bytes_aligned(path, buf.data(), buf.size() * sizeof(int16_t));
            return true;
        }
        if (rmin >= -2147483648LL && rmax <= 2147483647LL) {
            std::vector<int32_t> buf(static_cast<size_t>(n));
            for (int64_t i = 0; i < n; ++i) {
                buf[static_cast<size_t>(i)] = (valid && valid[i] == 0) ? 0 : static_cast<int32_t>(std::llround(data[i] * p10));
            }
            cm.phys_encoding = PhysEncoding::SCALED_I32;
            write_file_bytes_aligned(path, buf.data(), buf.size() * sizeof(int32_t));
            return true;
        }
    }
    return false;
}

static void write_column_recursive(
    const ResultColumn& rc,
    int64_t n_rows,
    const std::string& dest_dir,
    const std::string& file_prefix,
    int32_t col_idx,
    int64_t row_group_size,
    bool compress,
    ColumnMeta& cm,
    std::ostringstream& meta_json) {
    cm.index = col_idx;
    cm.name = rc.name;
    cm.col_id = rc.col_id;
    cm.dtype = rc.dtype;
    cm.decimal_precision = rc.decimal_precision;
    cm.decimal_scale = rc.decimal_scale;
    cm.vec_dim = rc.vec_dim;
    cm.vec_elem = rc.vec_elem;
    cm.phys_encoding = PhysEncoding::RAW;

    const uint8_t* vptr = nullptr;
    if (rc.nullable && !rc.valid.empty()) {
        bool any_null = false;
        for (uint8_t b : rc.valid) { if (b == 0) { any_null = true; break; } }
        if (any_null) {
            cm.has_nulls = true;
            cm.valid_file = file_prefix + ".valid.bin";
            write_file_bytes_aligned(dest_dir + "/" + cm.valid_file, rc.valid.data(), rc.valid.size());
            vptr = rc.valid.data();
        }
    }

    if (rc.dtype == WarpType::LIST || rc.dtype == WarpType::MAP) {
        cm.data_file = file_prefix + ".data.bin";
        std::string full_data_path = dest_dir + "/" + cm.data_file;
        std::vector<int32_t> fallback_offs;
        const void* off_ptr = rc.data.data();
        size_t off_bytes = rc.data.size();
        int64_t child_n = 0;
        if (off_bytes >= static_cast<size_t>(n_rows + 1) * sizeof(int32_t)) {
            int32_t last_off = 0;
            std::memcpy(&last_off, rc.data.data() + static_cast<size_t>(n_rows) * sizeof(int32_t), sizeof(int32_t));
            child_n = std::max<int64_t>(0, last_off);
        } else {
            fallback_offs.assign(static_cast<size_t>(n_rows + 1), 0);
            off_ptr = fallback_offs.data();
            off_bytes = fallback_offs.size() * sizeof(int32_t);
        }
        write_file_bytes_aligned(full_data_path, off_ptr, off_bytes);
        cm.child_rows = child_n;
        cm.children.resize(rc.children.size());
        std::ostringstream ch_json;
        for (size_t k = 0; k < rc.children.size(); ++k) {
            if (k > 0) ch_json << ",";
            int64_t cn = (rc.children[k].num_values >= 0) ? rc.children[k].num_values : child_n;
            write_column_recursive(
                rc.children[k], cn, dest_dir,
                file_prefix + "_" + std::to_string(k),
                static_cast<int32_t>(k), row_group_size, false,
                cm.children[k], ch_json);
        }
        meta_json << "{\"index\":" << cm.index
                  << ",\"name\":" << json_escape(cm.name)
                  << ",\"col_id\":" << cm.col_id
                  << ",\"dtype\":" << json_escape(warp_type_name(cm.dtype))
                  << ",\"has_nulls\":" << (cm.has_nulls ? "true" : "false")
                  << ",\"phys_encoding\":\"RAW\",\"phys_base\":0,\"phys_base_d\":0,\"phys_scale\":0"
                  << ",\"decimal_precision\":0,\"decimal_scale\":0,\"is_sorted\":false,\"is_unique\":false"
                  << ",\"data_file\":" << json_escape(cm.data_file)
                  << ",\"valid_file\":" << (cm.valid_file.empty() ? "null" : json_escape(cm.valid_file))
                  << ",\"blob_file\":null,\"dict_values\":[],\"zone_maps\":[]"
                  << ",\"child_rows\":" << cm.child_rows
                  << ",\"children\":[" << ch_json.str() << "]}";
        return;
    }

    if (rc.dtype == WarpType::STRUCT) {
        cm.data_file.clear();
        cm.child_rows = n_rows;
        cm.children.resize(rc.children.size());
        std::ostringstream ch_json;
        for (size_t k = 0; k < rc.children.size(); ++k) {
            if (k > 0) ch_json << ",";
            int64_t cn = (rc.children[k].num_values >= 0) ? rc.children[k].num_values : n_rows;
            write_column_recursive(
                rc.children[k], cn, dest_dir,
                file_prefix + "_" + std::to_string(k),
                static_cast<int32_t>(k), row_group_size, compress,
                cm.children[k], ch_json);
        }
        meta_json << "{\"index\":" << cm.index
                  << ",\"name\":" << json_escape(cm.name)
                  << ",\"col_id\":" << cm.col_id
                  << ",\"dtype\":" << json_escape(warp_type_name(cm.dtype))
                  << ",\"has_nulls\":" << (cm.has_nulls ? "true" : "false")
                  << ",\"phys_encoding\":\"RAW\",\"phys_base\":0,\"phys_base_d\":0,\"phys_scale\":0"
                  << ",\"decimal_precision\":0,\"decimal_scale\":0,\"is_sorted\":false,\"is_unique\":false"
                  << ",\"data_file\":\"\""
                  << ",\"valid_file\":" << (cm.valid_file.empty() ? "null" : json_escape(cm.valid_file))
                  << ",\"blob_file\":null,\"dict_values\":[],\"zone_maps\":[]"
                  << ",\"child_rows\":" << cm.child_rows
                  << ",\"children\":[" << ch_json.str() << "]}";
        return;
    }

    cm.data_file = file_prefix + ".data.bin";
    std::string full_data_path = dest_dir + "/" + cm.data_file;

    bool wrote_compressed = false;
    if (is_gs_backed(rc.dtype)) {
        const auto* gs_ptr = reinterpret_cast<const GermanString*>(rc.data.data());
        uint64_t total_len = 0;
        for (int64_t i = 0; i < n_rows; ++i) {
            if (vptr && vptr[i] == 0) continue;
            total_len += gs_ptr[i].len;
        }
        double avg_len = (n_rows > 0) ? (static_cast<double>(total_len) / static_cast<double>(n_rows)) : 0.0;
        if (rc.dtype == WarpType::GERMAN_STRING && compress && n_rows >= 4096 && avg_len >= 8.0) {
            std::vector<int64_t> offs(static_cast<size_t>(n_rows) + 1);
            std::vector<char> chars;
            chars.reserve(static_cast<size_t>(total_len));
            for (int64_t i = 0; i < n_rows; ++i) {
                offs[static_cast<size_t>(i)] = static_cast<int64_t>(chars.size());
                if (vptr && vptr[i] == 0) continue;
                std::string sv = gs_decode(gs_ptr[i], rc.blob.data());
                chars.insert(chars.end(), sv.data(), sv.data() + sv.size());
            }
            offs[static_cast<size_t>(n_rows)] = static_cast<int64_t>(chars.size());
            uint64_t raw_gs_bytes = static_cast<uint64_t>(rc.data.size()) + static_cast<uint64_t>(rc.blob.size());
            uint64_t max_fsst = static_cast<uint64_t>(static_cast<double>(raw_gs_bytes) / 1.30);
            std::vector<ZoneMap> fsst_zones;
            if (write_str_fsst_from_offsets64(n_rows, offs.data(), chars.data(), vptr, full_data_path, row_group_size, fsst_zones, max_fsst)) {
                cm.phys_encoding = PhysEncoding::STR_FSST;
                cm.zone_maps = std::move(fsst_zones);
                wrote_compressed = true;
            } else if (n_rows >= 65536 && avg_len >= 14.5) {
                cm.phys_encoding = PhysEncoding::STR_LZ4;
                cm.zone_maps = write_str_lz4_from_offsets64(n_rows, offs.data(), chars.data(), vptr, full_data_path, row_group_size);
                wrote_compressed = true;
            }
        }
        if (!wrote_compressed) {
            write_file_bytes_aligned(full_data_path, rc.data.data(), rc.data.size());
            cm.blob_file = file_prefix + ".blob.bin";
            write_file_bytes_aligned(dest_dir + "/" + cm.blob_file, rc.blob.data(), rc.blob.size());
            cm.zone_maps = compute_gs_zones(gs_ptr, vptr, n_rows, row_group_size);
            wrote_compressed = true;
        }
    } else {
        cm.dict_values = rc.dict_values;
        switch (rc.dtype) {
            case WarpType::INT32:
            case WarpType::DATE32:
            case WarpType::DICT_STRING:
                cm.zone_maps = compute_numeric_zones(reinterpret_cast<const int32_t*>(rc.data.data()), vptr, n_rows, row_group_size, false, cm.is_sorted, cm.is_unique);
                break;
            case WarpType::INT64:
            case WarpType::TIMESTAMP:
            case WarpType::TIMESTAMPTZ:
            case WarpType::TIME:
            case WarpType::DECIMAL64:
                cm.zone_maps = compute_numeric_zones(reinterpret_cast<const int64_t*>(rc.data.data()), vptr, n_rows, row_group_size, false, cm.is_sorted, cm.is_unique);
                break;
            case WarpType::DECIMAL128: {
                int64_t n_rg = (n_rows > 0) ? ((n_rows + row_group_size - 1) / row_group_size) : 0;
                cm.zone_maps.resize(static_cast<size_t>(n_rg));
                const auto* d128 = reinterpret_cast<const __int128*>(rc.data.data());
                bool sorted = (vptr == nullptr);
                for (int64_t g = 0; g < n_rg; ++g) {
                    int64_t lo = g * row_group_size;
                    int64_t hi = std::min(n_rows, lo + row_group_size);
                    ZoneMap zm;
                    for (int64_t i = lo; i < hi; ++i) {
                        if (vptr && vptr[i] == 0) { ++zm.null_count; sorted = false; continue; }
                        if (sorted && i > 0 && d128[i] < d128[i - 1]) sorted = false;
                    }
                    cm.zone_maps[static_cast<size_t>(g)] = zm;
                }
                cm.is_sorted = sorted;
                break;
            }
            case WarpType::UUID: {
                int64_t n_rg = (n_rows > 0) ? ((n_rows + row_group_size - 1) / row_group_size) : 0;
                cm.zone_maps.resize(static_cast<size_t>(n_rg));
                const auto* uu = reinterpret_cast<const WarpUuid*>(rc.data.data());
                bool sorted = (vptr == nullptr);
                bool uniq = (vptr == nullptr);
                for (int64_t g = 0; g < n_rg; ++g) {
                    int64_t lo = g * row_group_size;
                    int64_t hi = std::min(n_rows, lo + row_group_size);
                    ZoneMap zm;
                    for (int64_t i = lo; i < hi; ++i) {
                        if (vptr && vptr[i] == 0) { ++zm.null_count; sorted = false; uniq = false; continue; }
                        int64_t zk = uuid_zone_key(uu[i]);
                        if (!zm.has_bounds) { zm.has_bounds = true; zm.min_i = zm.max_i = zk; }
                        else { if (zk < zm.min_i) zm.min_i = zk; if (zk > zm.max_i) zm.max_i = zk; }
                        if (i > 0 && (sorted || uniq)) {
                            int cmp = uuid_cmp(uu[i], uu[i - 1]);
                            if (cmp < 0) { sorted = false; uniq = false; }
                            else if (cmp == 0) uniq = false;
                        }
                    }
                    cm.zone_maps[static_cast<size_t>(g)] = zm;
                }
                cm.is_sorted = sorted;
                cm.is_unique = sorted && uniq;
                break;
            }
            case WarpType::INTERVAL: {
                int64_t n_rg = (n_rows > 0) ? ((n_rows + row_group_size - 1) / row_group_size) : 0;
                cm.zone_maps.resize(static_cast<size_t>(n_rg));
                const auto* ivs = reinterpret_cast<const WarpInterval*>(rc.data.data());
                bool sorted = (vptr == nullptr);
                bool uniq = (vptr == nullptr);
                for (int64_t g = 0; g < n_rg; ++g) {
                    int64_t lo = g * row_group_size;
                    int64_t hi = std::min(n_rows, lo + row_group_size);
                    ZoneMap zm;
                    for (int64_t i = lo; i < hi; ++i) {
                        if (vptr && vptr[i] == 0) { ++zm.null_count; sorted = false; uniq = false; continue; }
                        int64_t zk = interval_zone_key(ivs[i]);
                        if (!zm.has_bounds) { zm.has_bounds = true; zm.min_i = zm.max_i = zk; }
                        else { if (zk < zm.min_i) zm.min_i = zk; if (zk > zm.max_i) zm.max_i = zk; }
                        if (i > 0 && (sorted || uniq)) {
                            int cmp = interval_cmp(ivs[i], ivs[i - 1]);
                            if (cmp < 0) { sorted = false; uniq = false; }
                            else if (cmp == 0) uniq = false;
                        }
                    }
                    cm.zone_maps[static_cast<size_t>(g)] = zm;
                }
                cm.is_sorted = sorted;
                cm.is_unique = sorted && uniq;
                break;
            }
            case WarpType::FLOAT32:
                cm.zone_maps = compute_numeric_zones(reinterpret_cast<const float*>(rc.data.data()), vptr, n_rows, row_group_size, true, cm.is_sorted, cm.is_unique);
                break;
            case WarpType::FLOAT64:
                cm.zone_maps = compute_numeric_zones(reinterpret_cast<const double*>(rc.data.data()), vptr, n_rows, row_group_size, true, cm.is_sorted, cm.is_unique);
                break;
            case WarpType::BOOL:
                cm.zone_maps = compute_numeric_zones(rc.data.data(), vptr, n_rows, row_group_size, false, cm.is_sorted, cm.is_unique);
                break;
            case WarpType::GERMAN_STRING:
            case WarpType::BYTEA:
            case WarpType::INET:
            case WarpType::FIXED_VEC:
            case WarpType::LIST:
            case WarpType::STRUCT:
            case WarpType::MAP:
                break;
        }

        if (compress && n_rows > 0) {
            bool any_b = false;
            bool all_b = true;
            int64_t gmin_i = 0, gmax_i = 0;
            double gmin_d = 0.0, gmax_d = 0.0;
            for (const auto& z : cm.zone_maps) {
                if (!z.has_bounds) {
                    if (z.null_count < row_group_size) all_b = false;
                    continue;
                }
                if (z.is_float) {
                    if (!any_b) { gmin_d = z.min_d; gmax_d = z.max_d; any_b = true; }
                    else { if (z.min_d < gmin_d) gmin_d = z.min_d; if (z.max_d > gmax_d) gmax_d = z.max_d; }
                } else {
                    if (!any_b) { gmin_i = z.min_i; gmax_i = z.max_i; any_b = true; }
                    else { if (z.min_i < gmin_i) gmin_i = z.min_i; if (z.max_i > gmax_i) gmax_i = z.max_i; }
                }
            }
            if (any_b && all_b) {
                if (rc.dtype == WarpType::DICT_STRING) {
                    const auto* d32 = reinterpret_cast<const int32_t*>(rc.data.data());
                    if (!cm.has_nulls && gmin_i == gmax_i) {
                        cm.phys_encoding = PhysEncoding::CONSTANT;
                        cm.phys_base = gmin_i;
                        write_file_bytes_aligned(full_data_path, nullptr, 0);
                        wrote_compressed = true;
                    } else if (cm.dict_values.size() <= 255) {
                        std::vector<uint8_t> buf(static_cast<size_t>(n_rows));
                        for (int64_t i = 0; i < n_rows; ++i) buf[static_cast<size_t>(i)] = static_cast<uint8_t>(d32[i]);
                        cm.phys_encoding = PhysEncoding::DICT_U8;
                        write_file_bytes_aligned(full_data_path, buf.data(), buf.size());
                        wrote_compressed = true;
                    } else if (cm.dict_values.size() <= 65535) {
                        std::vector<uint16_t> buf(static_cast<size_t>(n_rows));
                        for (int64_t i = 0; i < n_rows; ++i) buf[static_cast<size_t>(i)] = static_cast<uint16_t>(d32[i]);
                        cm.phys_encoding = PhysEncoding::DICT_U16;
                        write_file_bytes_aligned(full_data_path, buf.data(), buf.size() * sizeof(uint16_t));
                        wrote_compressed = true;
                    }
                } else if (rc.dtype == WarpType::INT32 || rc.dtype == WarpType::DATE32) {
                    wrote_compressed = try_write_for_int(reinterpret_cast<const int32_t*>(rc.data.data()), vptr, n_rows, gmin_i, gmax_i, cm.has_nulls, full_data_path, cm);
                } else if (rc.dtype == WarpType::INT64 || rc.dtype == WarpType::TIMESTAMP ||
                           rc.dtype == WarpType::TIMESTAMPTZ || rc.dtype == WarpType::TIME ||
                           rc.dtype == WarpType::DECIMAL64) {
                    wrote_compressed = try_write_for_int(reinterpret_cast<const int64_t*>(rc.data.data()), vptr, n_rows, gmin_i, gmax_i, cm.has_nulls, full_data_path, cm);
                } else if (rc.dtype == WarpType::BOOL && !cm.has_nulls && gmin_i == gmax_i) {
                    cm.phys_encoding = PhysEncoding::CONSTANT;
                    cm.phys_base = gmin_i;
                    write_file_bytes_aligned(full_data_path, nullptr, 0);
                    wrote_compressed = true;
                } else if (rc.dtype == WarpType::FLOAT64) {
                    wrote_compressed = try_write_scaled_f64(reinterpret_cast<const double*>(rc.data.data()), vptr, n_rows, gmin_d, gmax_d, cm.has_nulls, full_data_path, cm);
                } else if (rc.dtype == WarpType::FLOAT32) {
                    const auto* f32p = reinterpret_cast<const float*>(rc.data.data());
                    if (!cm.has_nulls && std::isfinite(gmin_d) && gmin_d == gmax_d) {
                        bool bit_id = true;
                        if (gmin_d == 0.0) {
                            for (int64_t i = 0; i < n_rows; ++i) {
                                if (std::memcmp(&f32p[i], &f32p[0], 4) != 0) { bit_id = false; break; }
                            }
                        }
                        if (bit_id) {
                            cm.phys_encoding = PhysEncoding::CONSTANT;
                            cm.phys_base_d = gmin_d;
                            write_file_bytes_aligned(full_data_path, nullptr, 0);
                            wrote_compressed = true;
                        }
                    }
                }
            }
            // Single bit-exact ALP fallback for all uncompressed float columns (both finite and NaN/Inf)
            if (!wrote_compressed && n_rows >= 1024 && rc.dtype == WarpType::FLOAT64) {
                std::vector<uint8_t> alp_buf;
                if (alp_encode_f64(reinterpret_cast<const double*>(rc.data.data()), vptr, n_rows, alp_buf, 1.25, static_cast<uint64_t>(n_rows) * 8ULL)) {
                    cm.phys_encoding = PhysEncoding::ALP_F64;
                    write_file_bytes_aligned(full_data_path, alp_buf.data(), alp_buf.size());
                    wrote_compressed = true;
                }
            } else if (!wrote_compressed && n_rows >= 1024 && rc.dtype == WarpType::FLOAT32) {
                std::vector<uint8_t> alp_buf;
                if (alp_encode_f32(reinterpret_cast<const float*>(rc.data.data()), vptr, n_rows, alp_buf, 1.25, static_cast<uint64_t>(n_rows) * 4ULL)) {
                    cm.phys_encoding = PhysEncoding::ALP_F32;
                    write_file_bytes_aligned(full_data_path, alp_buf.data(), alp_buf.size());
                    wrote_compressed = true;
                }
            }
        }
        if (!wrote_compressed) {
            write_file_bytes_aligned(full_data_path, rc.data.data(), rc.data.size());
        }
    }

    meta_json << "{\"index\":" << cm.index
              << ",\"name\":" << json_escape(cm.name)
              << ",\"col_id\":" << cm.col_id
              << ",\"dtype\":" << json_escape(warp_type_name(cm.dtype))
              << ",\"has_nulls\":" << (cm.has_nulls ? "true" : "false")
              << ",\"phys_encoding\":" << json_escape(phys_encoding_name(cm.phys_encoding))
              << ",\"phys_base\":" << cm.phys_base;
    {
        char bd[64];
        std::snprintf(bd, sizeof(bd), "%.17g", std::isfinite(cm.phys_base_d) ? cm.phys_base_d : 0.0);
        meta_json << ",\"phys_base_d\":" << bd;
    }
    meta_json << ",\"phys_scale\":" << cm.phys_scale
              << ",\"decimal_precision\":" << cm.decimal_precision
              << ",\"decimal_scale\":" << cm.decimal_scale;
    if (cm.dtype == WarpType::FIXED_VEC) {
        meta_json << ",\"vec_elem\":" << json_escape(vec_elem_name(cm.vec_elem))
                  << ",\"vec_dim\":" << cm.vec_dim;
    }
    meta_json << ",\"is_sorted\":" << (cm.is_sorted ? "true" : "false")
              << ",\"is_unique\":" << (cm.is_unique ? "true" : "false")
              << ",\"data_file\":" << json_escape(cm.data_file)
              << ",\"valid_file\":" << (cm.valid_file.empty() ? "null" : json_escape(cm.valid_file))
              << ",\"blob_file\":" << (cm.blob_file.empty() ? "null" : json_escape(cm.blob_file))
              << ",\"dict_values\":[";
    for (size_t di = 0; di < cm.dict_values.size(); ++di) {
        if (di > 0) meta_json << ",";
        meta_json << json_escape(cm.dict_values[di]);
    }
    meta_json << "],\"zone_maps\":[";
    for (size_t zi = 0; zi < cm.zone_maps.size(); ++zi) {
        if (zi > 0) meta_json << ",";
        const auto& z = cm.zone_maps[zi];
        meta_json << "[";
        if (!z.has_bounds) {
            meta_json << "null,null";
        } else if (is_gs_backed(cm.dtype)) {
            meta_json << z.min_prefix << "," << z.max_prefix;
        } else if (z.is_float) {
            char b1[64], b2[64];
            std::snprintf(b1, sizeof(b1), "%.17g", z.min_d);
            std::snprintf(b2, sizeof(b2), "%.17g", z.max_d);
            meta_json << b1 << "," << b2;
        } else {
            meta_json << z.min_i << "," << z.max_i;
        }
        meta_json << "," << z.null_count << "]";
    }
    meta_json << "]}";
}

std::shared_ptr<TableMeta> write_result_as_table(
    const ResultTable& res,
    const std::string& dest_dir,
    const std::string& table_name,
    int64_t row_group_size,
    bool compress) {
    ensure_dir(dest_dir);
    auto tm = std::make_shared<TableMeta>();
    tm->name = table_name;
    tm->path = dest_dir;
    bool has_nested = result_has_nested_cols(res);
    tm->format_version = has_nested ? 5 : (compress ? 3 : 2);
    tm->num_rows = res.num_rows;
    tm->row_group_size = row_group_size;

    std::ostringstream meta_json;
    meta_json << "{\"version\":" << tm->format_version
              << ",\"name\":" << json_escape(table_name)
              << ",\"num_rows\":" << res.num_rows
              << ",\"row_group_size\":" << row_group_size
              << ",\"columns\":[";

    for (size_t ci = 0; ci < res.columns.size(); ++ci) {
        if (ci > 0) meta_json << ",";
        ColumnMeta cm;
        write_column_recursive(
            res.columns[ci], res.num_rows, dest_dir,
            "col_" + std::to_string(ci),
            static_cast<int32_t>(ci), row_group_size, compress,
            cm, meta_json);
        tm->col_index_by_lower[to_lower(cm.name)] = static_cast<int32_t>(tm->columns.size());
        tm->columns.push_back(std::move(cm));
    }
    meta_json << "]}";

    atomic_write_text_durable(dest_dir + "/table.meta.json", meta_json.str(), false);
    return tm;
}

static int64_t result_col_row_count(const ResultColumn& col) {
    if (col.num_values >= 0) return col.num_values;
    if (col.dtype == WarpType::LIST || col.dtype == WarpType::MAP) {
        return (col.data.size() >= sizeof(int32_t)) ? static_cast<int64_t>(col.data.size() / sizeof(int32_t)) - 1 : 0;
    }
    if (col.dtype == WarpType::STRUCT) {
        if (!col.valid.empty()) return static_cast<int64_t>(col.valid.size());
        return col.children.empty() ? 0 : result_col_row_count(col.children[0]);
    }
    size_t isz = warp_type_itemsize(col.dtype);
    return isz > 0 ? static_cast<int64_t>(col.data.size() / isz) : 0;
}

static std::string format_scalar_cell_nested(const ResultColumn& col, int64_t row_idx, bool json_mode) {
    if (row_idx < 0) return json_mode ? "null" : "NULL";
    if (col.nullable && !col.valid.empty() && static_cast<size_t>(row_idx) < col.valid.size() && col.valid[static_cast<size_t>(row_idx)] == 0) {
        return json_mode ? "null" : "NULL";
    }
    if (!is_nested(col.dtype)) {
        size_t isz = warp_type_itemsize(col.dtype);
        if (static_cast<uint64_t>(row_idx) + 1ULL > col.data.size() / std::max<size_t>(1, isz)) {
            return json_mode ? "null" : "NULL";
        }
    }
    switch (col.dtype) {
        case WarpType::INT32: {
            int32_t v = 0;
            std::memcpy(&v, col.data.data() + static_cast<size_t>(row_idx) * 4, 4);
            return std::to_string(v);
        }
        case WarpType::INT64: {
            int64_t v = 0;
            std::memcpy(&v, col.data.data() + static_cast<size_t>(row_idx) * 8, 8);
            return std::to_string(v);
        }
        case WarpType::FLOAT32: {
            float v = 0.0f;
            std::memcpy(&v, col.data.data() + static_cast<size_t>(row_idx) * 4, 4);
            if (!std::isfinite(v)) return json_mode ? "null" : "NaN";
            char b[64];
            std::snprintf(b, sizeof(b), "%.7g", static_cast<double>(v));
            return b;
        }
        case WarpType::FLOAT64: {
            double v = 0.0;
            std::memcpy(&v, col.data.data() + static_cast<size_t>(row_idx) * 8, 8);
            if (!std::isfinite(v)) return json_mode ? "null" : "NaN";
            char b[64];
            std::snprintf(b, sizeof(b), "%.15g", v);
            return b;
        }
        case WarpType::BOOL:
            return col.data[static_cast<size_t>(row_idx)] ? "true" : "false";
        case WarpType::DATE32: {
            int32_t v = 0;
            std::memcpy(&v, col.data.data() + static_cast<size_t>(row_idx) * 4, 4);
            std::string s = format_date_literal(v);
            return json_mode ? json_escape(s) : s;
        }
        case WarpType::TIMESTAMP:
        case WarpType::TIMESTAMPTZ: {
            int64_t v = 0;
            std::memcpy(&v, col.data.data() + static_cast<size_t>(row_idx) * 8, 8);
            std::string s = format_timestamp_literal(v, col.dtype == WarpType::TIMESTAMPTZ);
            return json_mode ? json_escape(s) : s;
        }
        case WarpType::TIME: {
            int64_t v = 0;
            std::memcpy(&v, col.data.data() + static_cast<size_t>(row_idx) * 8, 8);
            std::string s = format_time_literal(v);
            return json_mode ? json_escape(s) : s;
        }
        case WarpType::DECIMAL64: {
            int64_t v = 0;
            std::memcpy(&v, col.data.data() + static_cast<size_t>(row_idx) * 8, 8);
            return format_decimal_i128(static_cast<__int128>(v), col.decimal_scale);
        }
        case WarpType::DECIMAL128: {
            __int128 v = 0;
            std::memcpy(&v, col.data.data() + static_cast<size_t>(row_idx) * 16, 16);
            return format_decimal_i128(v, col.decimal_scale);
        }
        case WarpType::UUID: {
            WarpUuid u{};
            std::memcpy(&u, col.data.data() + static_cast<size_t>(row_idx) * 16, 16);
            std::string s = format_uuid_literal(u);
            return json_mode ? json_escape(s) : ("'" + s + "'");
        }
        case WarpType::INTERVAL: {
            WarpInterval iv{};
            std::memcpy(&iv, col.data.data() + static_cast<size_t>(row_idx) * 16, 16);
            std::string s = format_interval_literal(iv);
            return json_mode ? json_escape(s) : ("'" + s + "'");
        }
        case WarpType::INET: {
            WarpInet v{};
            std::memcpy(&v, col.data.data() + static_cast<size_t>(row_idx) * 24, 24);
            std::string s = format_inet_literal(v);
            return json_mode ? json_escape(s) : ("'" + s + "'");
        }
        case WarpType::FIXED_VEC: {
            size_t rbytes = vec_row_bytes(col.vec_elem, col.vec_dim);
            if (rbytes == 0 || col.vec_dim <= 0) return "[]";
            std::vector<float> tmp(static_cast<size_t>(col.vec_dim));
            decode_vec_row_to_f32(col.data.data() + static_cast<size_t>(row_idx) * rbytes, col.vec_elem, col.vec_dim, tmp.data());
            std::string out = "[";
            char buf[32];
            for (int32_t i = 0; i < col.vec_dim; ++i) {
                if (i) out += ",";
                std::snprintf(buf, sizeof(buf), "%.7g", tmp[static_cast<size_t>(i)]);
                out += buf;
            }
            out += "]";
            return out;
        }
        case WarpType::BYTEA: {
            GermanString g{};
            std::memcpy(&g, col.data.data() + static_cast<size_t>(row_idx) * sizeof(GermanString), sizeof(GermanString));
            std::string raw = gs_decode(g, col.blob.data());
            std::string s = format_bytea_hex(raw);
            return json_mode ? json_escape(s) : ("'" + s + "'");
        }
        case WarpType::DICT_STRING: {
            int32_t code = 0;
            std::memcpy(&code, col.data.data() + static_cast<size_t>(row_idx) * 4, 4);
            std::string s = (code >= 0 && static_cast<size_t>(code) < col.dict_values.size()) ? col.dict_values[static_cast<size_t>(code)] : "";
            return json_mode ? json_escape(s) : ("'" + s + "'");
        }
        case WarpType::GERMAN_STRING: {
            GermanString g{};
            std::memcpy(&g, col.data.data() + static_cast<size_t>(row_idx) * sizeof(GermanString), sizeof(GermanString));
            std::string s = gs_decode(g, col.blob.data());
            return json_mode ? json_escape(s) : ("'" + s + "'");
        }
        case WarpType::LIST:
        case WarpType::STRUCT:
        case WarpType::MAP:
            return format_nested_cell(col, row_idx, json_mode);
    }
    return json_mode ? "null" : "NULL";
}

std::string format_nested_cell(const ResultColumn& col, int64_t row_idx, bool json_mode) {
    if (row_idx < 0) return json_mode ? "null" : "NULL";
    if (col.nullable && !col.valid.empty() && static_cast<size_t>(row_idx) < col.valid.size() && col.valid[static_cast<size_t>(row_idx)] == 0) {
        return json_mode ? "null" : "NULL";
    }
    if (col.dtype == WarpType::LIST) {
        if (col.children.empty() || col.data.size() < static_cast<size_t>(row_idx + 2) * sizeof(int32_t)) {
            return "[]";
        }
        int32_t s0 = 0, s1 = 0;
        std::memcpy(&s0, col.data.data() + static_cast<size_t>(row_idx) * 4, 4);
        std::memcpy(&s1, col.data.data() + static_cast<size_t>(row_idx + 1) * 4, 4);
        int64_t child_cnt = result_col_row_count(col.children[0]);
        if (s0 < 0 || s1 < s0 || static_cast<int64_t>(s1) > child_cnt) {
            return "[]";
        }
        std::string out = "[";
        for (int32_t i = s0; i < s1; ++i) {
            if (i > s0) out += ", ";
            out += format_scalar_cell_nested(col.children[0], i, json_mode);
        }
        out += "]";
        return out;
    }
    if (col.dtype == WarpType::STRUCT) {
        std::string out = "{";
        for (size_t k = 0; k < col.children.size(); ++k) {
            if (k > 0) out += ", ";
            if (json_mode) out += json_escape(col.children[k].name) + ":";
            else out += "'" + col.children[k].name + "': ";
            out += format_scalar_cell_nested(col.children[k], row_idx, json_mode);
        }
        out += "}";
        return out;
    }
    if (col.dtype == WarpType::MAP) {
        if (col.children.empty() || col.children[0].children.size() < 2 ||
            col.data.size() < static_cast<size_t>(row_idx + 2) * sizeof(int32_t)) {
            return "{}";
        }
        int32_t s0 = 0, s1 = 0;
        std::memcpy(&s0, col.data.data() + static_cast<size_t>(row_idx) * 4, 4);
        std::memcpy(&s1, col.data.data() + static_cast<size_t>(row_idx + 1) * 4, 4);
        const auto& kcol = col.children[0].children[0];
        const auto& vcol = col.children[0].children[1];
        int64_t child_cnt = std::min(result_col_row_count(kcol), result_col_row_count(vcol));
        if (s0 < 0 || s1 < s0 || static_cast<int64_t>(s1) > child_cnt) {
            return "{}";
        }
        std::string out = "{";
        for (int32_t i = s0; i < s1; ++i) {
            if (i > s0) out += ", ";
            if (json_mode) {
                std::string ks = format_scalar_cell_nested(kcol, i, false);
                if (ks.size() >= 2 && ks.front() == '\'' && ks.back() == '\'') ks = ks.substr(1, ks.size() - 2);
                out += json_escape(ks) + ":";
                out += format_scalar_cell_nested(vcol, i, true);
            } else {
                out += format_scalar_cell_nested(kcol, i, false) + "=" + format_scalar_cell_nested(vcol, i, false);
            }
        }
        out += "}";
        return out;
    }
    return format_scalar_cell_nested(col, row_idx, json_mode);
}

std::string format_cell_value(
    const ResultColumn& col,
    int64_t row_idx,
    bool json_mode,
    bool pg_bool,
    bool* is_null_out) {
    if (col.nullable && !col.valid.empty() && static_cast<size_t>(row_idx) < col.valid.size() &&
        col.valid[static_cast<size_t>(row_idx)] == 0) {
        if (is_null_out) *is_null_out = true;
        return json_mode ? "null" : "NULL";
    }
    if (is_null_out) *is_null_out = false;
    switch (col.dtype) {
        case WarpType::INT32: {
            int32_t v = 0;
            std::memcpy(&v, col.data.data() + static_cast<size_t>(row_idx) * 4, 4);
            return std::to_string(v);
        }
        case WarpType::INT64: {
            int64_t v = 0;
            std::memcpy(&v, col.data.data() + static_cast<size_t>(row_idx) * 8, 8);
            return std::to_string(v);
        }
        case WarpType::FLOAT32: {
            float v = 0.0f;
            std::memcpy(&v, col.data.data() + static_cast<size_t>(row_idx) * 4, 4);
            if (std::isnan(v)) return json_mode ? "null" : "NaN";
            if (std::isinf(v)) return json_mode ? "null" : (v < 0 ? "-Infinity" : "Infinity");
            char b[64];
            std::snprintf(b, sizeof(b), pg_bool ? "%.9g" : "%.7g", static_cast<double>(v));
            return b;
        }
        case WarpType::FLOAT64: {
            double v = 0.0;
            std::memcpy(&v, col.data.data() + static_cast<size_t>(row_idx) * 8, 8);
            if (std::isnan(v)) return json_mode ? "null" : "NaN";
            if (std::isinf(v)) return json_mode ? "null" : (v < 0 ? "-Infinity" : "Infinity");
            char b[64];
            std::snprintf(b, sizeof(b), pg_bool ? "%.17g" : "%.15g", v);
            return b;
        }
        case WarpType::BOOL:
            if (pg_bool && !json_mode) return col.data[static_cast<size_t>(row_idx)] ? "t" : "f";
            return col.data[static_cast<size_t>(row_idx)] ? "true" : "false";
        case WarpType::DATE32: {
            int32_t v = 0;
            std::memcpy(&v, col.data.data() + static_cast<size_t>(row_idx) * 4, 4);
            std::string s = format_date_literal(v);
            return json_mode ? json_escape(s) : s;
        }
        case WarpType::TIMESTAMP:
        case WarpType::TIMESTAMPTZ: {
            int64_t v = 0;
            std::memcpy(&v, col.data.data() + static_cast<size_t>(row_idx) * 8, 8);
            std::string s = format_timestamp_literal(v, col.dtype == WarpType::TIMESTAMPTZ);
            return json_mode ? json_escape(s) : s;
        }
        case WarpType::TIME: {
            int64_t v = 0;
            std::memcpy(&v, col.data.data() + static_cast<size_t>(row_idx) * 8, 8);
            std::string s = format_time_literal(v);
            return json_mode ? json_escape(s) : s;
        }
        case WarpType::DECIMAL64: {
            int64_t v = 0;
            std::memcpy(&v, col.data.data() + static_cast<size_t>(row_idx) * 8, 8);
            return format_decimal_i128(static_cast<__int128>(v), col.decimal_scale);
        }
        case WarpType::DECIMAL128: {
            __int128 v = 0;
            std::memcpy(&v, col.data.data() + static_cast<size_t>(row_idx) * 16, 16);
            return format_decimal_i128(v, col.decimal_scale);
        }
        case WarpType::UUID: {
            WarpUuid u{};
            std::memcpy(&u, col.data.data() + static_cast<size_t>(row_idx) * 16, 16);
            std::string s = format_uuid_literal(u);
            return json_mode ? json_escape(s) : s;
        }
        case WarpType::INTERVAL: {
            WarpInterval iv{};
            std::memcpy(&iv, col.data.data() + static_cast<size_t>(row_idx) * 16, 16);
            std::string s = format_interval_literal(iv);
            return json_mode ? json_escape(s) : s;
        }
        case WarpType::INET: {
            WarpInet v{};
            std::memcpy(&v, col.data.data() + static_cast<size_t>(row_idx) * 24, 24);
            std::string s = format_inet_literal(v);
            return json_mode ? json_escape(s) : s;
        }
        case WarpType::FIXED_VEC: {
            size_t rbytes = vec_row_bytes(col.vec_elem, col.vec_dim);
            if (rbytes == 0 || col.vec_dim <= 0) return "[]";
            std::vector<float> tmp(static_cast<size_t>(col.vec_dim));
            decode_vec_row_to_f32(col.data.data() + static_cast<size_t>(row_idx) * rbytes, col.vec_elem, col.vec_dim, tmp.data());
            std::string out = "[";
            char buf[32];
            for (int32_t i = 0; i < col.vec_dim; ++i) {
                if (i) out += ",";
                std::snprintf(buf, sizeof(buf), "%.7g", tmp[static_cast<size_t>(i)]);
                out += buf;
            }
            out += "]";
            return out;
        }
        case WarpType::BYTEA: {
            GermanString g{};
            std::memcpy(&g, col.data.data() + static_cast<size_t>(row_idx) * sizeof(GermanString), sizeof(GermanString));
            std::string raw = gs_decode(g, col.blob.data());
            std::string s = format_bytea_hex(raw);
            return json_mode ? json_escape(s) : s;
        }
        case WarpType::DICT_STRING: {
            int32_t code = 0;
            std::memcpy(&code, col.data.data() + static_cast<size_t>(row_idx) * 4, 4);
            std::string s = (code >= 0 && static_cast<size_t>(code) < col.dict_values.size())
                                ? col.dict_values[static_cast<size_t>(code)]
                                : "";
            return json_mode ? json_escape(s) : s;
        }
        case WarpType::GERMAN_STRING: {
            GermanString g{};
            std::memcpy(&g, col.data.data() + static_cast<size_t>(row_idx) * sizeof(GermanString), sizeof(GermanString));
            std::string s = gs_decode(g, col.blob.data());
            return json_mode ? json_escape(s) : s;
        }
        case WarpType::LIST:
        case WarpType::STRUCT:
        case WarpType::MAP:
            return format_nested_cell(col, row_idx, json_mode);
    }
    return json_mode ? "null" : "NULL";
}

namespace {

struct NestedWireReader {
    static constexpr int kMaxNestedDepth = 128;
    const uint8_t* p = nullptr;
    size_t len = 0;
    size_t pos = 0;

    uint8_t read_u8() {
        if (pos >= len) throw std::runtime_error("Truncated nested binary stream");
        return p[pos++];
    }
    uint32_t read_u32() {
        if (len - pos < 4) throw std::runtime_error("Truncated nested binary stream");
        uint32_t v = 0;
        std::memcpy(&v, p + pos, 4);
        pos += 4;
        return v;
    }
    int64_t read_i64() {
        if (len - pos < 8) throw std::runtime_error("Truncated nested binary stream");
        int64_t v = 0;
        std::memcpy(&v, p + pos, 8);
        pos += 8;
        return v;
    }
    double read_f64() {
        if (len - pos < 8) throw std::runtime_error("Truncated nested binary stream");
        double v = 0.0;
        std::memcpy(&v, p + pos, 8);
        pos += 8;
        return v;
    }
    __int128 read_i128() {
        if (len - pos < 16) throw std::runtime_error("Truncated nested binary stream");
        __int128 v = 0;
        std::memcpy(&v, p + pos, 16);
        pos += 16;
        return v;
    }
    std::string_view read_str() {
        uint32_t n = read_u32();
        if (static_cast<size_t>(n) > len - pos) throw std::runtime_error("Truncated nested string in binary stream");
        std::string_view sv(reinterpret_cast<const char*>(p + pos), n);
        pos += n;
        return sv;
    }
    void skip_value_body(uint8_t tag, int depth) {
        if (depth > kMaxNestedDepth) {
            throw std::runtime_error("Nested binary value exceeds maximum nesting depth");
        }
        switch (tag) {
            case 0: break;
            case 1: (void)read_u8(); break;
            case 2: (void)read_i64(); break;
            case 3: (void)read_f64(); break;
            case 4: (void)read_str(); break;
            case 5:
            case 6: {
                uint32_t cnt = read_u32();
                for (uint32_t i = 0; i < cnt; ++i) skip_value(depth + 1);
                break;
            }
            case 7: {
                uint32_t np = read_u32();
                for (uint32_t i = 0; i < np; ++i) {
                    skip_value(depth + 1);
                    skip_value(depth + 1);
                }
                break;
            }
            case 8: (void)read_i128(); break;
            case 9: (void)read_i128(); break;
            case 10:
            case 11:
            case 12: (void)read_i64(); break;
            default: throw std::runtime_error("Unknown nested binary tag");
        }
    }
    void skip_value(int depth = 0) {
        uint8_t tag = read_u8();
        skip_value_body(tag, depth);
    }
};

template <typename T>
inline void append_pod_bytes(std::vector<uint8_t>& buf, T val) {
    size_t old = buf.size();
    buf.resize(old + sizeof(T));
    std::memcpy(buf.data() + old, &val, sizeof(T));
}

static void init_nested_result_skeleton(ResultColumn& rc, const std::string& name, const TypeDesc& td, bool nullable) {
    rc.name = name.empty() ? td.field_name : name;
    rc.dtype = td.dtype;
    rc.decimal_precision = td.decimal_precision;
    rc.decimal_scale = td.decimal_scale;
    rc.nullable = nullable;
    rc.num_values = 0;
    if (td.dtype == WarpType::LIST) {
        append_pod_bytes<int32_t>(rc.data, 0);
        rc.children.resize(1);
        TypeDesc elem_td = td.children.empty() ? TypeDesc::scalar(WarpType::INT64, 0, 0, "item") : td.children[0];
        init_nested_result_skeleton(rc.children[0], elem_td.field_name.empty() ? "item" : elem_td.field_name, elem_td, true);
    } else if (td.dtype == WarpType::STRUCT) {
        rc.children.resize(td.children.size());
        for (size_t k = 0; k < td.children.size(); ++k) {
            init_nested_result_skeleton(rc.children[k], td.children[k].field_name, td.children[k], true);
        }
    } else if (td.dtype == WarpType::MAP) {
        append_pod_bytes<int32_t>(rc.data, 0);
        rc.children.resize(1);
        TypeDesc ent_td = (!td.children.empty() && td.children[0].children.size() >= 2)
                              ? td.children[0]
                              : TypeDesc::map_of(TypeDesc::scalar(WarpType::GERMAN_STRING), TypeDesc::scalar(WarpType::INT64)).children[0];
        init_nested_result_skeleton(rc.children[0], "entries", ent_td, false);
        rc.children[0].children[0].nullable = false;
        rc.children[0].children[1].nullable = true;
    }
}

static void append_null_to_result_col(ResultColumn& rc, const TypeDesc& td) {
    rc.nullable = true;
    rc.valid.push_back(0);
    rc.num_values += 1;
    switch (td.dtype) {
        case WarpType::INT32:
        case WarpType::DATE32:
        case WarpType::DICT_STRING: append_pod_bytes<int32_t>(rc.data, 0); break;
        case WarpType::INT64:
        case WarpType::TIMESTAMP:
        case WarpType::TIMESTAMPTZ:
        case WarpType::TIME:
        case WarpType::DECIMAL64: append_pod_bytes<int64_t>(rc.data, 0); break;
        case WarpType::FLOAT32: append_pod_bytes<float>(rc.data, 0.0f); break;
        case WarpType::FLOAT64: append_pod_bytes<double>(rc.data, 0.0); break;
        case WarpType::BOOL: rc.data.push_back(0); break;
        case WarpType::DECIMAL128: append_pod_bytes<__int128>(rc.data, 0); break;
        case WarpType::UUID: append_pod_bytes<WarpUuid>(rc.data, WarpUuid{}); break;
        case WarpType::INTERVAL: append_pod_bytes<WarpInterval>(rc.data, WarpInterval{}); break;
        case WarpType::INET: append_pod_bytes<WarpInet>(rc.data, WarpInet{}); break;
        case WarpType::FIXED_VEC: {
            size_t rbytes = vec_row_bytes(td.vec_elem, td.vec_dim);
            rc.data.insert(rc.data.end(), rbytes, 0);
            break;
        }
        case WarpType::GERMAN_STRING:
        case WarpType::BYTEA: append_pod_bytes<GermanString>(rc.data, GermanString{}); break;
        case WarpType::LIST:
        case WarpType::MAP: {
            int32_t cur = 0;
            std::memcpy(&cur, rc.data.data() + rc.data.size() - 4, 4);
            append_pod_bytes<int32_t>(rc.data, cur);
            break;
        }
        case WarpType::STRUCT:
            for (size_t k = 0; k < rc.children.size(); ++k) {
                append_null_to_result_col(rc.children[k], td.children[k]);
            }
            break;
    }
}

static void append_wire_value_to_result_col(NestedWireReader& r, ResultColumn& rc, const TypeDesc& td, int depth = 0) {
    if (depth > NestedWireReader::kMaxNestedDepth) {
        throw std::runtime_error("Nested binary output exceeds maximum nesting depth");
    }
    uint8_t tag = r.read_u8();
    if (tag == 0) {
        append_null_to_result_col(rc, td);
        return;
    }
    rc.valid.push_back(1);
    rc.num_values += 1;
    if (td.dtype == WarpType::LIST) {
        if (tag != 5) throw std::runtime_error("Expected LIST tag in nested output");
        uint32_t cnt = r.read_u32();
        int32_t cur = 0;
        std::memcpy(&cur, rc.data.data() + rc.data.size() - 4, 4);
        if (cnt > static_cast<uint32_t>(std::numeric_limits<int32_t>::max() - cur)) {
            throw std::runtime_error("Nested LIST offset overflow");
        }
        TypeDesc elem_td = td.children.empty() ? TypeDesc::scalar(WarpType::INT64, 0, 0, "item") : td.children[0];
        for (uint32_t i = 0; i < cnt; ++i) {
            append_wire_value_to_result_col(r, rc.children[0], elem_td, depth + 1);
        }
        append_pod_bytes<int32_t>(rc.data, cur + static_cast<int32_t>(cnt));
        return;
    }
    if (td.dtype == WarpType::STRUCT) {
        if (tag != 6) throw std::runtime_error("Expected STRUCT tag in nested output");
        uint32_t nf = r.read_u32();
        for (uint32_t k = 0; k < nf; ++k) {
            if (k < rc.children.size()) {
                append_wire_value_to_result_col(r, rc.children[k], td.children[k], depth + 1);
            } else {
                r.skip_value(depth + 1);
            }
        }
        for (size_t k = nf; k < rc.children.size(); ++k) {
            append_null_to_result_col(rc.children[k], td.children[k]);
        }
        return;
    }
    if (td.dtype == WarpType::MAP) {
        if (tag != 7) throw std::runtime_error("Expected MAP tag in nested output");
        uint32_t np = r.read_u32();
        int32_t cur = 0;
        std::memcpy(&cur, rc.data.data() + rc.data.size() - 4, 4);
        if (np > static_cast<uint32_t>(std::numeric_limits<int32_t>::max() - cur)) {
            throw std::runtime_error("Nested MAP offset overflow");
        }
        auto& ent = rc.children[0];
        const auto& ktd = td.children[0].children[0];
        const auto& vtd = td.children[0].children[1];
        for (uint32_t i = 0; i < np; ++i) {
            ent.valid.push_back(1);
            ent.num_values += 1;
            append_wire_value_to_result_col(r, ent.children[0], ktd, depth + 1);
            append_wire_value_to_result_col(r, ent.children[1], vtd, depth + 1);
        }
        append_pod_bytes<int32_t>(rc.data, cur + static_cast<int32_t>(np));
        return;
    }

    // Scalar leaf decoding with clean widening coercions
    auto read_as_i64 = [&]() -> int64_t {
        if (tag == 2 || tag == 10 || tag == 11 || tag == 12) return r.read_i64();
        if (tag == 1) return r.read_u8() ? 1 : 0;
        if (tag == 3) return static_cast<int64_t>(r.read_f64());
        if (tag == 8) return static_cast<int64_t>(r.read_i128());
        if (tag == 4) { auto sv = r.read_str(); return std::strtoll(std::string(sv).c_str(), nullptr, 10); }
        r.skip_value_body(tag, depth + 1); return 0;
    };
    auto read_as_f64 = [&]() -> double {
        if (tag == 3) return r.read_f64();
        if (tag == 2 || tag == 10 || tag == 11 || tag == 12) return static_cast<double>(r.read_i64());
        if (tag == 1) return r.read_u8() ? 1.0 : 0.0;
        if (tag == 8) return static_cast<double>(r.read_i128());
        if (tag == 4) { auto sv = r.read_str(); return std::strtod(std::string(sv).c_str(), nullptr); }
        r.skip_value_body(tag, depth + 1); return 0.0;
    };
    switch (td.dtype) {
        case WarpType::BOOL:
            rc.data.push_back((tag == 1) ? r.read_u8() : (read_as_i64() != 0 ? 1 : 0));
            break;
        case WarpType::INT32:
        case WarpType::DATE32:
        case WarpType::DICT_STRING:
            append_pod_bytes<int32_t>(rc.data, static_cast<int32_t>(read_as_i64()));
            break;
        case WarpType::INT64:
        case WarpType::TIMESTAMP:
        case WarpType::TIMESTAMPTZ:
        case WarpType::TIME:
        case WarpType::DECIMAL64:
            append_pod_bytes<int64_t>(rc.data, read_as_i64());
            break;
        case WarpType::FLOAT32:
            append_pod_bytes<float>(rc.data, static_cast<float>(read_as_f64()));
            break;
        case WarpType::FLOAT64:
            append_pod_bytes<double>(rc.data, read_as_f64());
            break;
        case WarpType::DECIMAL128:
            append_pod_bytes<__int128>(rc.data, (tag == 8) ? r.read_i128() : static_cast<__int128>(read_as_i64()));
            break;
        case WarpType::UUID: {
            WarpUuid u{};
            if (tag == 4) {
                auto sv = r.read_str();
                (void)try_parse_uuid_literal(sv, u);
            } else if (tag == 8) {
                u = uuid_from_raw128(r.read_i128());
            } else {
                r.skip_value_body(tag, depth + 1);
            }
            append_pod_bytes<WarpUuid>(rc.data, u);
            break;
        }
        case WarpType::INTERVAL: {
            WarpInterval iv{};
            if (tag == 9 || tag == 8) {
                iv = interval_from_raw128(r.read_i128());
            } else if (tag == 4) {
                auto sv = r.read_str();
                (void)try_parse_interval_literal(sv, iv);
            } else {
                r.skip_value_body(tag, depth + 1);
            }
            append_pod_bytes<WarpInterval>(rc.data, iv);
            break;
        }
        case WarpType::INET: {
            WarpInet iv{};
            if (tag == 4) {
                auto sv = r.read_str();
                (void)try_parse_inet_literal(sv, iv);
            } else {
                r.skip_value_body(tag, depth + 1);
            }
            append_pod_bytes<WarpInet>(rc.data, iv);
            break;
        }
        case WarpType::FIXED_VEC: {
            size_t rbytes = vec_row_bytes(td.vec_elem, td.vec_dim);
            r.skip_value_body(tag, depth + 1);
            rc.data.insert(rc.data.end(), rbytes, 0);
            break;
        }
        case WarpType::GERMAN_STRING:
        case WarpType::BYTEA: {
            std::string tmp;
            std::string_view sv;
            if (tag == 4) sv = r.read_str();
            else if (tag == 2) { tmp = std::to_string(r.read_i64()); sv = tmp; }
            else if (tag == 10) { tmp = format_date_literal(static_cast<int32_t>(r.read_i64())); sv = tmp; }
            else if (tag == 11) { tmp = format_timestamp_literal(r.read_i64()); sv = tmp; }
            else if (tag == 12) { tmp = format_time_literal(r.read_i64()); sv = tmp; }
            else if (tag == 3) { tmp = std::to_string(r.read_f64()); sv = tmp; }
            else if (tag == 1) { tmp = r.read_u8() ? "true" : "false"; sv = tmp; }
            else if (tag == 8) { tmp = i128_to_string(r.read_i128()); sv = tmp; }
            else if (tag == 9) { tmp = format_interval_literal(interval_from_raw128(r.read_i128())); sv = tmp; }
            else { r.skip_value_body(tag, depth + 1); }
            append_pod_bytes<GermanString>(rc.data, gs_encode(sv, rc.blob));
            break;
        }
        case WarpType::LIST:
        case WarpType::STRUCT:
        case WarpType::MAP:
            break;
    }
}

static void finalize_nested_validity(ResultColumn& rc) {
    bool any_null = false;
    for (uint8_t b : rc.valid) { if (b == 0) { any_null = true; break; } }
    if (!any_null) {
        rc.valid.clear();
        rc.nullable = false;
    } else {
        rc.nullable = true;
    }
    for (auto& ch : rc.children) finalize_nested_validity(ch);
}

}  // namespace

ResultColumn unpack_nested_column(
    const uint8_t* raw,
    size_t raw_len,
    int64_t n_rows,
    const std::string& name,
    const TypeDesc& td,
    bool nullable) {
    ResultColumn rc;
    init_nested_result_skeleton(rc, name, td, nullable);
    NestedWireReader reader{raw, raw_len, 0};
    for (int64_t i = 0; i < n_rows; ++i) {
        append_wire_value_to_result_col(reader, rc, td);
    }
    finalize_nested_validity(rc);
    return rc;
}

bool pread_exact(int fd, void* dst, size_t nbytes, int64_t off) {
    if (off < 0) return false;
    uint8_t* p = static_cast<uint8_t*>(dst);
    size_t done = 0;
    while (done < nbytes) {
        ssize_t got = ::pread(fd, p + done, nbytes - done, static_cast<off_t>(off) + static_cast<off_t>(done));
        if (got <= 0) return false;
        done += static_cast<size_t>(got);
    }
    return true;
}

bool slice_disk_column(
    const TableMeta& tm,
    const ColumnMeta& cm,
    int64_t start_row,
    int64_t count,
    const std::string& out_name,
    ResultColumn& rc) {
    if (is_nested(cm.dtype) || start_row < 0 || count < 0) return false;
    rc = ResultColumn{};
    rc.name = out_name;
    rc.col_id = cm.col_id;
    rc.dtype = cm.dtype;
    rc.decimal_precision = cm.decimal_precision;
    rc.decimal_scale = cm.decimal_scale;
    rc.vec_dim = cm.vec_dim;
    rc.vec_elem = cm.vec_elem;
    rc.nullable = cm.has_nulls;
    rc.dict_values = cm.dict_values;

    if (count == 0) return true;

    if (cm.has_nulls && !cm.valid_file.empty()) {
        int vfd = ::open((tm.path + "/" + cm.valid_file).c_str(), O_RDONLY);
        if (vfd < 0) return false;
        rc.valid.resize(static_cast<size_t>(count));
        bool ok = pread_exact(vfd, rc.valid.data(), static_cast<size_t>(count), start_row);
        ::close(vfd);
        if (!ok) return false;
    }

    size_t item_sz = col_row_bytes(cm.dtype, cm.vec_elem, cm.vec_dim);

    if (cm.phys_encoding == PhysEncoding::CONSTANT) {
        rc.data.resize(static_cast<size_t>(count) * item_sz);
        for (int64_t i = 0; i < count; ++i) {
            uint8_t* dst = rc.data.data() + static_cast<size_t>(i) * item_sz;
            if (cm.dtype == WarpType::INT32 || cm.dtype == WarpType::DATE32 || cm.dtype == WarpType::DICT_STRING) {
                int32_t v = static_cast<int32_t>(cm.phys_base);
                std::memcpy(dst, &v, 4);
            } else if (cm.dtype == WarpType::INT64 || cm.dtype == WarpType::TIMESTAMP ||
                       cm.dtype == WarpType::TIMESTAMPTZ || cm.dtype == WarpType::TIME ||
                       cm.dtype == WarpType::DECIMAL64) {
                int64_t v = cm.phys_base;
                std::memcpy(dst, &v, 8);
            } else if (cm.dtype == WarpType::FLOAT32) {
                float v = static_cast<float>(cm.phys_base_d);
                std::memcpy(dst, &v, 4);
            } else if (cm.dtype == WarpType::FLOAT64) {
                double v = cm.phys_base_d;
                std::memcpy(dst, &v, 8);
            } else if (cm.dtype == WarpType::BOOL) {
                dst[0] = cm.phys_base ? 1 : 0;
            } else {
                return false;
            }
        }
        return true;
    }

    std::string dpath = tm.path + "/" + cm.data_file;
    int dfd = ::open(dpath.c_str(), O_RDONLY);
    if (dfd < 0) return false;

    if (cm.phys_encoding == PhysEncoding::RAW) {
        if (is_gs_backed(cm.dtype)) {
            std::vector<GermanString> raw_gs(static_cast<size_t>(count));
            bool ok = pread_exact(dfd, raw_gs.data(), static_cast<size_t>(count) * sizeof(GermanString),
                                  start_row * static_cast<int64_t>(sizeof(GermanString)));
            ::close(dfd);
            if (!ok) return false;
            int bfd = -1;
            if (!cm.blob_file.empty()) {
                bfd = ::open((tm.path + "/" + cm.blob_file).c_str(), O_RDONLY);
            }
            rc.data.reserve(static_cast<size_t>(count) * sizeof(GermanString));
            std::string tmp;
            for (int64_t i = 0; i < count; ++i) {
                if (rc.nullable && i < static_cast<int64_t>(rc.valid.size()) && rc.valid[static_cast<size_t>(i)] == 0) {
                    GermanString z{};
                    rc.data.insert(rc.data.end(), reinterpret_cast<const uint8_t*>(&z), reinterpret_cast<const uint8_t*>(&z) + sizeof(GermanString));
                    continue;
                }
                const auto& g = raw_gs[static_cast<size_t>(i)];
                if (g.len <= 12) {
                    rc.data.insert(rc.data.end(), reinterpret_cast<const uint8_t*>(&g), reinterpret_cast<const uint8_t*>(&g) + sizeof(GermanString));
                } else {
                    if (bfd < 0) return false;
                    tmp.resize(g.len);
                    if (!pread_exact(bfd, tmp.data(), g.len, static_cast<int64_t>(g.offset))) {
                        ::close(bfd);
                        return false;
                    }
                    GermanString ng = gs_encode(tmp, rc.blob);
                    rc.data.insert(rc.data.end(), reinterpret_cast<const uint8_t*>(&ng), reinterpret_cast<const uint8_t*>(&ng) + sizeof(GermanString));
                }
            }
            if (bfd >= 0) ::close(bfd);
            return true;
        }
        rc.data.resize(static_cast<size_t>(count) * item_sz);
        bool ok = pread_exact(dfd, rc.data.data(), rc.data.size(), start_row * static_cast<int64_t>(item_sz));
        ::close(dfd);
        return ok;
    }

    if (cm.phys_encoding == PhysEncoding::DICT_U8 || cm.phys_encoding == PhysEncoding::DICT_U16) {
        size_t w = (cm.phys_encoding == PhysEncoding::DICT_U8) ? 1 : 2;
        std::vector<uint8_t> raw(static_cast<size_t>(count) * w);
        bool ok = pread_exact(dfd, raw.data(), raw.size(), start_row * static_cast<int64_t>(w));
        ::close(dfd);
        if (!ok) return false;
        rc.data.resize(static_cast<size_t>(count) * 4);
        auto* out32 = reinterpret_cast<int32_t*>(rc.data.data());
        for (int64_t i = 0; i < count; ++i) {
            if (w == 1) out32[i] = static_cast<int32_t>(raw[static_cast<size_t>(i)]);
            else {
                uint16_t u = 0;
                std::memcpy(&u, raw.data() + static_cast<size_t>(i) * 2, 2);
                out32[i] = static_cast<int32_t>(u);
            }
        }
        return true;
    }

    if (cm.phys_encoding == PhysEncoding::FOR_U8 || cm.phys_encoding == PhysEncoding::FOR_U16 || cm.phys_encoding == PhysEncoding::FOR_U32) {
        size_t w = (cm.phys_encoding == PhysEncoding::FOR_U8) ? 1 : (cm.phys_encoding == PhysEncoding::FOR_U16 ? 2 : 4);
        std::vector<uint8_t> raw(static_cast<size_t>(count) * w);
        bool ok = pread_exact(dfd, raw.data(), raw.size(), start_row * static_cast<int64_t>(w));
        ::close(dfd);
        if (!ok) return false;
        rc.data.resize(static_cast<size_t>(count) * item_sz);
        for (int64_t i = 0; i < count; ++i) {
            uint64_t delta = 0;
            if (w == 1) delta = raw[static_cast<size_t>(i)];
            else if (w == 2) { uint16_t u = 0; std::memcpy(&u, raw.data() + static_cast<size_t>(i) * 2, 2); delta = u; }
            else { uint32_t u = 0; std::memcpy(&u, raw.data() + static_cast<size_t>(i) * 4, 4); delta = u; }
            int64_t val = cm.phys_base + static_cast<int64_t>(delta);
            uint8_t* dst = rc.data.data() + static_cast<size_t>(i) * item_sz;
            if (item_sz == 4) { int32_t v32 = static_cast<int32_t>(val); std::memcpy(dst, &v32, 4); }
            else { std::memcpy(dst, &val, 8); }
        }
        return true;
    }

    if (cm.phys_encoding == PhysEncoding::SCALED_U8 || cm.phys_encoding == PhysEncoding::SCALED_I16 || cm.phys_encoding == PhysEncoding::SCALED_I32) {
        size_t w = (cm.phys_encoding == PhysEncoding::SCALED_U8) ? 1 : (cm.phys_encoding == PhysEncoding::SCALED_I16 ? 2 : 4);
        std::vector<uint8_t> raw(static_cast<size_t>(count) * w);
        bool ok = pread_exact(dfd, raw.data(), raw.size(), start_row * static_cast<int64_t>(w));
        ::close(dfd);
        if (!ok) return false;
        static constexpr double kPow10[5] = {1.0, 10.0, 100.0, 1000.0, 10000.0};
        double denom = kPow10[std::clamp(cm.phys_scale, 0, 4)];
        rc.data.resize(static_cast<size_t>(count) * 8);
        auto* out_d = reinterpret_cast<double*>(rc.data.data());
        for (int64_t i = 0; i < count; ++i) {
            int64_t sv = 0;
            if (w == 1) sv = raw[static_cast<size_t>(i)];
            else if (w == 2) { int16_t v = 0; std::memcpy(&v, raw.data() + static_cast<size_t>(i) * 2, 2); sv = v; }
            else { int32_t v = 0; std::memcpy(&v, raw.data() + static_cast<size_t>(i) * 4, 4); sv = v; }
            out_d[i] = static_cast<double>(sv) / denom;
        }
        return true;
    }

    if (cm.phys_encoding == PhysEncoding::ALP_F64) {
        ::close(dfd);
        std::vector<double> vals;
        if (!alp_read_file_f64(dpath, start_row, count, vals)) return false;
        rc.data.resize(static_cast<size_t>(count) * sizeof(double));
        std::memcpy(rc.data.data(), vals.data(), rc.data.size());
        return true;
    }

    if (cm.phys_encoding == PhysEncoding::ALP_F32) {
        ::close(dfd);
        std::vector<float> vals;
        if (!alp_read_file_f32(dpath, start_row, count, vals)) return false;
        rc.data.resize(static_cast<size_t>(count) * sizeof(float));
        std::memcpy(rc.data.data(), vals.data(), rc.data.size());
        return true;
    }

    if (cm.phys_encoding == PhysEncoding::STR_FSST) {
        ::close(dfd);
        const uint8_t* vslice = (rc.nullable && !rc.valid.empty()) ? rc.valid.data() : nullptr;
        return fsst_slice_file_to_gs(
            dpath, tm.num_rows, tm.row_group_size > 0 ? tm.row_group_size : kDefaultRowGroupSize,
            start_row, count, vslice, rc.data, rc.blob);
    }

    if (cm.phys_encoding == PhysEncoding::STR_LZ4) {
        struct stat st{};
        if (::fstat(dfd, &st) != 0 || st.st_size < 16) { ::close(dfd); return false; }
        uint64_t fsz = static_cast<uint64_t>(st.st_size);
        if (start_row > tm.num_rows || count > tm.num_rows - start_row) { ::close(dfd); return false; }
        uint64_t n_rg = 0;
        if (!pread_exact(dfd, &n_rg, 8, 0)) { ::close(dfd); return false; }
        if (n_rg > (fsz - 16ULL) / 8ULL) { ::close(dfd); return false; }
        int64_t rg_sz = tm.row_group_size > 0 ? tm.row_group_size : kDefaultRowGroupSize;
        int64_t g_first = start_row / rg_sz;
        int64_t g_last = (start_row + count - 1) / rg_sz;
        if (g_first < 0 || g_last < g_first || static_cast<uint64_t>(g_last) >= n_rg) { ::close(dfd); return false; }

        size_t rg_span = static_cast<size_t>(g_last - g_first + 2);
        std::vector<uint64_t> rg_offs(rg_span);
        if (!pread_exact(dfd, rg_offs.data(), rg_span * 8, 8 + g_first * 8)) {
            ::close(dfd);
            return false;
        }

        rc.data.reserve(static_cast<size_t>(count) * sizeof(GermanString));
        std::vector<uint8_t> comp_buf;
        std::vector<uint8_t> raw_buf;

        for (int64_t g = g_first; g <= g_last; ++g) {
            int64_t rg_lo = g * rg_sz;
            int64_t rg_hi = std::min(tm.num_rows, rg_lo + rg_sz);
            if (rg_hi < rg_lo) { ::close(dfd); return false; }
            size_t rcnt = static_cast<size_t>(rg_hi - rg_lo);

            uint64_t bo = rg_offs[static_cast<size_t>(g - g_first)];
            uint64_t be = rg_offs[static_cast<size_t>(g - g_first + 1)];
            if (bo > fsz || be > fsz || be < bo || (be - bo) < 8ULL) { ::close(dfd); return false; }
            size_t bsz = static_cast<size_t>(be - bo);
            comp_buf.resize(bsz);
            if (!pread_exact(dfd, comp_buf.data(), bsz, static_cast<int64_t>(bo))) { ::close(dfd); return false; }

            uint32_t raw_hdr = 0, comp_bytes = 0;
            std::memcpy(&raw_hdr, comp_buf.data(), 4);
            std::memcpy(&comp_bytes, comp_buf.data() + 4, 4);
            bool is_u8 = (raw_hdr & 0x80000000U) != 0U;
            uint32_t raw_bytes = raw_hdr & 0x7FFFFFFFU;
            size_t k_lo = static_cast<size_t>(std::max<int64_t>(start_row, rg_lo) - rg_lo);
            size_t k_hi = static_cast<size_t>(std::min<int64_t>(start_row + count, rg_hi) - rg_lo);
            if (k_hi > rcnt) { ::close(dfd); return false; }

            const uint8_t* payload = nullptr;
            size_t payload_len = 0;
            if (comp_bytes == 0) {
                if (raw_bytes > bsz - 8) { ::close(dfd); return false; }
                payload = comp_buf.data() + 8;
                payload_len = raw_bytes;
            } else if (is_u8) {
                if (comp_bytes > bsz - 8) { ::close(dfd); return false; }
                if (static_cast<uint64_t>(raw_bytes) > static_cast<uint64_t>(rcnt) * 256ULL ||
                    static_cast<uint64_t>(raw_bytes) > static_cast<uint64_t>(comp_bytes) * 255ULL + 256ULL) {
                    ::close(dfd);
                    return false;
                }
                size_t stop_bytes = std::min<size_t>(raw_bytes, rcnt + k_hi * 255ULL);
                raw_buf.resize(stop_bytes);
                if (!lz4_decompress_prefix(comp_buf.data() + 8, comp_bytes, raw_buf.data(), stop_bytes, stop_bytes)) {
                    ::close(dfd);
                    return false;
                }
                payload = raw_buf.data();
                payload_len = stop_bytes;
            } else {
                if (comp_bytes > bsz - 8) { ::close(dfd); return false; }
                if (static_cast<uint64_t>(raw_bytes) > static_cast<uint64_t>(comp_bytes) * 255ULL + 256ULL) {
                    ::close(dfd);
                    return false;
                }
                raw_buf.resize(raw_bytes);
                if (!lz4_decompress_block(comp_buf.data() + 8, comp_bytes, raw_buf.data(), raw_bytes)) {
                    ::close(dfd);
                    return false;
                }
                payload = raw_buf.data();
                payload_len = raw_bytes;
            }

            if (is_u8) {
                if (payload_len < rcnt) { ::close(dfd); return false; }
                const uint8_t* rlens = payload;
                const char* rchars = reinterpret_cast<const char*>(payload + rcnt);
                size_t chars_cap = payload_len - rcnt;
                size_t cur_ch = 0;
                for (size_t k = 0; k < k_lo; ++k) cur_ch += rlens[k];
                if (cur_ch > chars_cap) { ::close(dfd); return false; }
                for (size_t k = k_lo; k < k_hi; ++k) {
                    size_t sl = rlens[k];
                    if (sl > chars_cap - cur_ch) { ::close(dfd); return false; }
                    int64_t out_i = (rg_lo + static_cast<int64_t>(k)) - start_row;
                    if (rc.nullable && static_cast<size_t>(out_i) < rc.valid.size() && rc.valid[static_cast<size_t>(out_i)] == 0) {
                        GermanString z{};
                        rc.data.insert(rc.data.end(), reinterpret_cast<const uint8_t*>(&z), reinterpret_cast<const uint8_t*>(&z) + sizeof(GermanString));
                    } else {
                        GermanString ng = gs_encode(std::string_view(rchars + cur_ch, sl), rc.blob);
                        rc.data.insert(rc.data.end(), reinterpret_cast<const uint8_t*>(&ng), reinterpret_cast<const uint8_t*>(&ng) + sizeof(GermanString));
                    }
                    cur_ch += sl;
                }
            } else {
                size_t offs_bytes = (rcnt + 1) * sizeof(uint32_t);
                if (payload_len < offs_bytes) { ::close(dfd); return false; }
                const auto* roffs = reinterpret_cast<const uint32_t*>(payload);
                const char* rchars = reinterpret_cast<const char*>(payload + offs_bytes);
                size_t chars_cap = payload_len - offs_bytes;
                for (size_t k = k_lo; k < k_hi; ++k) {
                    int64_t out_i = (rg_lo + static_cast<int64_t>(k)) - start_row;
                    if (rc.nullable && static_cast<size_t>(out_i) < rc.valid.size() && rc.valid[static_cast<size_t>(out_i)] == 0) {
                        GermanString z{};
                        rc.data.insert(rc.data.end(), reinterpret_cast<const uint8_t*>(&z), reinterpret_cast<const uint8_t*>(&z) + sizeof(GermanString));
                    } else {
                        size_t o0 = roffs[k], o1 = roffs[k + 1];
                        if (o1 < o0 || o1 > chars_cap) { ::close(dfd); return false; }
                        GermanString ng = gs_encode(std::string_view(rchars + o0, o1 - o0), rc.blob);
                        rc.data.insert(rc.data.end(), reinterpret_cast<const uint8_t*>(&ng), reinterpret_cast<const uint8_t*>(&ng) + sizeof(GermanString));
                    }
                }
            }
        }
        ::close(dfd);
        return true;
    }

    ::close(dfd);
    return false;
}

bool slice_shm_column(
    const uint8_t* shm_base,
    size_t shm_len,
    const ColumnMeta& cm,
    int64_t start_row,
    int64_t count,
    const std::string& out_name,
    ResultColumn& rc) {
    constexpr uint64_t kWarpShmMagic = 0x5741525053484D31ULL;
    if (start_row < 0 || count < 0) return false;
    if (is_nested(cm.dtype) && cm.dtype != WarpType::LIST) return false;
    if (!shm_base || shm_len < 16) return false;
    const auto* hdr = reinterpret_cast<const uint64_t*>(shm_base);
    if (hdr[0] != kWarpShmMagic) return false;
    uint64_t nnodes = hdr[1];

    // Resolve pre-order SHM node index from cm.data_file ("<ni>d"), falling back to cm.index.
    size_t ni = 0;
    bool parsed_ni = false;
    if (cm.data_file.size() >= 2 && cm.data_file.back() == 'd') {
        char* ep = nullptr;
        unsigned long long v = std::strtoull(cm.data_file.c_str(), &ep, 10);
        if (ep == cm.data_file.c_str() + cm.data_file.size() - 1) {
            ni = static_cast<size_t>(v);
            parsed_ni = true;
        }
    }
    if (!parsed_ni) {
        if (cm.index < 0) return false;
        ni = static_cast<size_t>(cm.index);
    }
    if (ni >= nnodes) return false;
    if ((2ULL + static_cast<uint64_t>(ni) * 6ULL + 6ULL) * sizeof(uint64_t) > shm_len) return false;

    uint64_t d_off = hdr[2 + ni * 6 + 0];
    uint64_t d_len = hdr[2 + ni * 6 + 1];
    uint64_t v_off = hdr[2 + ni * 6 + 2];
    uint64_t v_len = hdr[2 + ni * 6 + 3];
    uint64_t b_off = hdr[2 + ni * 6 + 4];
    uint64_t b_len = hdr[2 + ni * 6 + 5];

    rc = ResultColumn{};
    rc.name = out_name;
    rc.col_id = cm.col_id;
    rc.dtype = cm.dtype;
    rc.decimal_precision = cm.decimal_precision;
    rc.decimal_scale = cm.decimal_scale;
    rc.vec_dim = cm.vec_dim;
    rc.vec_elem = cm.vec_elem;
    rc.nullable = cm.has_nulls;
    rc.dict_values = cm.dict_values;

    if (cm.dtype == WarpType::LIST) {
        if (cm.children.size() != 1) return false;
        rc.num_values = count;
        if (count == 0) {
            rc.data.resize(sizeof(int32_t), 0);
            rc.children.resize(1);
            return slice_shm_column(shm_base, shm_len, cm.children[0], 0, 0, cm.children[0].name, rc.children[0]);
        }
        uint64_t end_row = static_cast<uint64_t>(start_row) + static_cast<uint64_t>(count);
        if (cm.has_nulls && v_len > 0) {
            if (end_row > v_len || v_off > shm_len || end_row > shm_len - v_off) return false;
            const uint8_t* vp = shm_base + v_off + start_row;
            rc.valid.assign(vp, vp + count);
        }
        uint64_t need_off_bytes = (end_row + 1ULL) * sizeof(int32_t);
        if (need_off_bytes > d_len || d_off > shm_len || need_off_bytes > shm_len - d_off) return false;
        const auto* src_offs = reinterpret_cast<const int32_t*>(shm_base + d_off) + start_row;
        int32_t base_c = src_offs[0];
        int32_t end_c = src_offs[count];
        if (base_c < 0 || end_c < base_c) return false;
        rc.data.resize(static_cast<size_t>(count + 1) * sizeof(int32_t));
        auto* dst_offs = reinterpret_cast<int32_t*>(rc.data.data());
        for (int64_t i = 0; i <= count; ++i) dst_offs[i] = src_offs[i] - base_c;
        rc.children.resize(1);
        return slice_shm_column(shm_base, shm_len, cm.children[0], base_c, end_c - base_c, cm.children[0].name, rc.children[0]);
    }

    if (count == 0) return true;

    uint64_t end_row = static_cast<uint64_t>(start_row) + static_cast<uint64_t>(count);
    if (cm.has_nulls && v_len > 0) {
        if (end_row > v_len || v_off > shm_len || end_row > shm_len - v_off) return false;
        const uint8_t* vp = shm_base + v_off + start_row;
        rc.valid.assign(vp, vp + count);
    }

    size_t item_sz = col_row_bytes(cm.dtype, cm.vec_elem, cm.vec_dim);
    uint64_t need_end = end_row * static_cast<uint64_t>(item_sz);
    if (need_end > d_len || d_off > shm_len || need_end > shm_len - d_off) return false;

    if (is_gs_backed(cm.dtype)) {
        if (b_off > shm_len || b_len > shm_len - b_off) return false;
        const auto* gs = reinterpret_cast<const GermanString*>(shm_base + d_off);
        const char* blob = reinterpret_cast<const char*>(shm_base + b_off);
        rc.data.reserve(static_cast<size_t>(count) * sizeof(GermanString));
        for (int64_t i = 0; i < count; ++i) {
            if (rc.nullable && static_cast<size_t>(i) < rc.valid.size() && rc.valid[static_cast<size_t>(i)] == 0) {
                GermanString z{};
                rc.data.insert(rc.data.end(), reinterpret_cast<const uint8_t*>(&z), reinterpret_cast<const uint8_t*>(&z) + sizeof(GermanString));
                continue;
            }
            const auto& g = gs[start_row + i];
            if (g.len > 12) {
                if (g.offset > b_len || static_cast<uint64_t>(g.len) > b_len - g.offset) return false;
            }
            std::string sv = gs_decode(g, blob);
            GermanString ng = gs_encode(sv, rc.blob);
            rc.data.insert(rc.data.end(), reinterpret_cast<const uint8_t*>(&ng), reinterpret_cast<const uint8_t*>(&ng) + sizeof(GermanString));
        }
        return true;
    }

    const uint8_t* dp = shm_base + d_off + static_cast<size_t>(start_row) * item_sz;
    rc.data.assign(dp, dp + static_cast<size_t>(count) * item_sz);
    return true;
}

}  // namespace warpdb
