#include "warpdb/fts_index.hpp"
#include "warpdb/fsst_codec.hpp"
#include "warpdb/utf8_ops.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <fcntl.h>
#include <limits>
#include <queue>
#include <stdexcept>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#include <unordered_map>
#include <unordered_set>

namespace warpdb {

namespace {

inline size_t align64(size_t n) {
    return (n + 63ULL) & ~63ULL;
}

inline void write_uvarint(std::vector<uint8_t>& out, uint32_t v) {
    while (v >= 0x80U) {
        out.push_back(static_cast<uint8_t>((v & 0x7FU) | 0x80U));
        v >>= 7;
    }
    out.push_back(static_cast<uint8_t>(v));
}

inline bool read_uvarint(const uint8_t* p, const uint8_t* end, const uint8_t*& cur, uint32_t& out) {
    uint32_t res = 0;
    uint32_t shift = 0;
    const uint8_t* q = p;
    while (q < end && shift <= 28U) {
        uint8_t b = *q++;
        res |= static_cast<uint32_t>(b & 0x7FU) << shift;
        if ((b & 0x80U) == 0U) {
            cur = q;
            out = res;
            return true;
        }
        shift += 7U;
    }
    cur = end;
    out = 0;
    return false;
}

inline uint8_t bits_needed_u32(uint32_t v) {
    if (v == 0U) return 0U;
    return static_cast<uint8_t>(32U - static_cast<uint32_t>(__builtin_clz(v)));
}

void bitpack_u32(const uint32_t* vals, size_t count, uint8_t bits, std::vector<uint8_t>& out) {
    if (count == 0 || bits == 0) return;
    uint64_t buf = 0;
    int32_t nbits = 0;
    for (size_t i = 0; i < count; ++i) {
        buf |= (static_cast<uint64_t>(vals[i]) << nbits);
        nbits += bits;
        while (nbits >= 8) {
            out.push_back(static_cast<uint8_t>(buf & 0xFFU));
            buf >>= 8;
            nbits -= 8;
        }
    }
    if (nbits > 0) {
        out.push_back(static_cast<uint8_t>(buf & 0xFFU));
    }
}

bool bitunpack_u32(
    const uint8_t* p,
    const uint8_t* end,
    size_t count,
    uint8_t bits,
    uint32_t* out,
    const uint8_t*& next_p) {
    if (count == 0 || bits == 0) {
        for (size_t i = 0; i < count; ++i) out[i] = 0U;
        next_p = p;
        return true;
    }
    if (bits > 32U) return false;
    size_t total_bytes = (count * static_cast<size_t>(bits) + 7ULL) >> 3;
    if (static_cast<size_t>(end - p) < total_bytes) return false;
    uint64_t mask = (bits == 32U) ? 0xFFFFFFFFULL : ((1ULL << bits) - 1ULL);
    uint64_t buf = 0;
    int32_t nbits = 0;
    const uint8_t* q = p;
    for (size_t i = 0; i < count; ++i) {
        while (nbits < bits) {
            buf |= static_cast<uint64_t>(*q++) << nbits;
            nbits += 8;
        }
        out[i] = static_cast<uint32_t>(buf & mask);
        buf >>= bits;
        nbits -= bits;
    }
    next_p = p + total_bytes;
    return true;
}

inline bool is_ascii_alpha(unsigned char c) {
    return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z');
}
inline bool is_ascii_digit(unsigned char c) {
    return (c >= '0' && c <= '9');
}
inline bool is_ascii_alnum(unsigned char c) {
    return is_ascii_alpha(c) || is_ascii_digit(c);
}
inline bool is_ascii_upper(unsigned char c) {
    return (c >= 'A' && c <= 'Z');
}
inline bool is_ascii_lower(unsigned char c) {
    return (c >= 'a' && c <= 'z');
}
inline char ascii_lower(unsigned char c) {
    return is_ascii_upper(c) ? static_cast<char>(c - 'A' + 'a') : static_cast<char>(c);
}
inline bool is_tech_joiner(unsigned char c) {
    return c == '_' || c == '.' || c == '-' || c == ':' || c == '/';
}

inline bool is_en_stopword(std::string_view w) {
    static const std::unordered_set<std::string_view> kStop = {
        "a", "an", "and", "are", "as", "at", "be", "but", "by", "for",
        "from", "has", "have", "in", "into", "is", "it", "its", "of", "on",
        "or", "that", "the", "their", "there", "these", "this", "to", "was",
        "were", "will", "with"
    };
    return kStop.contains(w);
}

inline bool is_pure_ascii_alpha_str(std::string_view s) {
    for (unsigned char c : s) {
        if (c < 'a' || c > 'z') return false;
    }
    return !s.empty();
}

std::string stem_light_word(std::string_view w) {
    if (w.size() < 4 || !is_pure_ascii_alpha_str(w)) return std::string(w);
    std::string s(w);
    auto ends_with = [&](std::string_view suf) -> bool {
        return s.size() > suf.size() + 2 && s.compare(s.size() - suf.size(), suf.size(), suf) == 0;
    };
    if (ends_with("ation")) { s.resize(s.size() - 5); return s; }
    if (ends_with("ition")) { s.resize(s.size() - 5); return s; }
    if (ends_with("ment"))  { s.resize(s.size() - 4); return s; }
    if (ends_with("ness"))  { s.resize(s.size() - 4); return s; }
    if (ends_with("ings"))  { s.resize(s.size() - 4); return s; }
    if (ends_with("ing"))   { s.resize(s.size() - 3); return s; }
    if (ends_with("ied"))   { s.resize(s.size() - 3); s.push_back('y'); return s; }
    if (ends_with("ies"))   { s.resize(s.size() - 3); s.push_back('y'); return s; }
    if (ends_with("ers"))   { s.resize(s.size() - 3); return s; }
    if (ends_with("ed"))    { s.resize(s.size() - 2); return s; }
    if (ends_with("er"))    { s.resize(s.size() - 2); return s; }
    if (ends_with("es") && s.size() >= 5) { s.resize(s.size() - 2); return s; }
    if (s.size() >= 4 && s.back() == 's' && s[s.size() - 2] != 's' && s[s.size() - 2] != 'u') {
        s.pop_back();
    }
    return s;
}

std::string stem_porter_word(std::string_view w) {
    if (w.size() < 4 || !is_pure_ascii_alpha_str(w)) return std::string(w);
    std::string s(w);
    auto is_vowel = [&](size_t idx) -> bool {
        char c = s[idx];
        return c == 'a' || c == 'e' || c == 'i' || c == 'o' || c == 'u' ||
               (c == 'y' && idx > 0 && !(s[idx - 1] == 'a' || s[idx - 1] == 'e' ||
                                         s[idx - 1] == 'i' || s[idx - 1] == 'o' || s[idx - 1] == 'u'));
    };
    auto has_vowel = [&](size_t len) -> bool {
        for (size_t i = 0; i < len; ++i) {
            if (is_vowel(i)) return true;
        }
        return false;
    };
    auto ends_with = [&](std::string_view suf) -> bool {
        return s.size() >= suf.size() && s.compare(s.size() - suf.size(), suf.size(), suf) == 0;
    };
    // Step 1a
    if (ends_with("sses")) s.resize(s.size() - 2);
    else if (ends_with("ies") && s.size() > 4) s.resize(s.size() - 2);
    else if (s.size() > 3 && s.back() == 's' && s[s.size() - 2] != 's' && s[s.size() - 2] != 'u') s.pop_back();

    // Step 1b
    if (ends_with("eed") && s.size() > 4) {
        s.pop_back();
    } else if (ends_with("ing") && s.size() > 5 && has_vowel(s.size() - 3)) {
        s.resize(s.size() - 3);
        if (s.size() >= 2 && s.back() == s[s.size() - 2] &&
            s.back() != 'l' && s.back() != 's' && s.back() != 'z') {
            s.pop_back();
        }
    } else if (ends_with("ed") && s.size() > 4 && has_vowel(s.size() - 2)) {
        s.resize(s.size() - 2);
        if (s.size() >= 2 && s.back() == s[s.size() - 2] &&
            s.back() != 'l' && s.back() != 's' && s.back() != 'z') {
            s.pop_back();
        }
    }

    // Step 2 common suffixes
    struct Rule { const char* suf; size_t slen; const char* rep; };
    static constexpr Rule kStep2[] = {
        {"ational", 7, "ate"}, {"tional", 6, "tion"}, {"ization", 7, "ize"},
        {"ation", 5, "ate"}, {"ator", 4, "ate"}, {"iveness", 7, "ive"},
        {"fulness", 7, "ful"}, {"ousness", 7, "ous"}, {"aliti", 5, "al"},
        {"iviti", 5, "ive"}, {"biliti", 6, "ble"}, {"ment", 4, ""},
        {"ness", 4, ""}, {"able", 4, ""}, {"ible", 4, ""}, {"ance", 4, ""},
        {"ence", 4, ""}
    };
    for (const auto& r : kStep2) {
        if (s.size() > r.slen + 2 && ends_with(std::string_view(r.suf, r.slen))) {
            s.resize(s.size() - r.slen);
            s.append(r.rep);
            break;
        }
    }
    return s;
}

std::string normalize_stem_token(std::string tok, FtsStemmer stemmer) {
    if (tok.size() > 96) tok.resize(96);
    if (stemmer == FtsStemmer::Light) return stem_light_word(tok);
    if (stemmer == FtsStemmer::Porter) return stem_porter_word(tok);
    return tok;
}

void emit_token_checked(
    std::string raw_lower,
    uint32_t pos,
    FtsStemmer stemmer,
    FtsStopwords stopwords,
    std::vector<FtsToken>& out) {
    if (raw_lower.empty()) return;
    if (stopwords == FtsStopwords::En && is_en_stopword(raw_lower)) return;
    std::string fin = normalize_stem_token(std::move(raw_lower), stemmer);
    if (fin.empty()) return;
    out.push_back({std::move(fin), pos});
}

void split_and_emit_tech_compound(
    std::string_view orig,
    uint32_t& pos_counter,
    FtsStemmer stemmer,
    FtsStopwords stopwords,
    std::vector<FtsToken>& out) {
    // Trim leading/trailing joiners
    size_t b = 0, e = orig.size();
    while (b < e && !is_ascii_alnum(static_cast<unsigned char>(orig[b]))) ++b;
    while (e > b && !is_ascii_alnum(static_cast<unsigned char>(orig[e - 1]))) --e;
    if (b >= e) return;
    std::string_view core = orig.substr(b, e - b);

    // Lowercase full compound
    std::string full_lo;
    full_lo.reserve(core.size());
    bool has_joiner = false;
    bool has_camel = false;
    for (size_t i = 0; i < core.size(); ++i) {
        unsigned char c = static_cast<unsigned char>(core[i]);
        if (is_tech_joiner(c)) has_joiner = true;
        if (i > 0 && is_ascii_upper(c) && is_ascii_lower(static_cast<unsigned char>(core[i - 1]))) {
            has_camel = true;
        }
        full_lo.push_back(ascii_lower(c));
    }

    uint32_t base_pos = pos_counter;
    if (!has_joiner && !has_camel) {
        emit_token_checked(std::move(full_lo), base_pos, stemmer, stopwords, out);
        ++pos_counter;
        return;
    }

    // Emit full compound at base_pos (never stemmed when containing joiners/digits)
    if (stopwords != FtsStopwords::En || !is_en_stopword(full_lo)) {
        std::string comp = full_lo;
        if (comp.size() > 96) comp.resize(96);
        out.push_back({std::move(comp), base_pos});
    }

    // Split into alphanumeric sub-tokens on joiners and camelCase transitions
    std::vector<std::string> subs;
    size_t i = 0;
    while (i < core.size()) {
        if (!is_ascii_alnum(static_cast<unsigned char>(core[i]))) {
            ++i;
            continue;
        }
        size_t s = i;
        ++i;
        while (i < core.size() && is_ascii_alnum(static_cast<unsigned char>(core[i]))) {
            unsigned char prev = static_cast<unsigned char>(core[i - 1]);
            unsigned char cur = static_cast<unsigned char>(core[i]);
            bool split_here = false;
            if (is_ascii_lower(prev) && is_ascii_upper(cur)) {
                split_here = true;
            } else if (is_ascii_upper(prev) && is_ascii_upper(cur) &&
                       i + 1 < core.size() && is_ascii_lower(static_cast<unsigned char>(core[i + 1]))) {
                split_here = true;
            }
            if (split_here) break;
            ++i;
        }
        std::string sub;
        sub.reserve(i - s);
        for (size_t k = s; k < i; ++k) sub.push_back(ascii_lower(static_cast<unsigned char>(core[k])));
        if (!sub.empty() && sub != full_lo) {
            subs.push_back(std::move(sub));
        }
    }

    if (subs.empty()) {
        ++pos_counter;
        return;
    }
    for (size_t si = 0; si < subs.size(); ++si) {
        emit_token_checked(std::move(subs[si]), base_pos + static_cast<uint32_t>(si), stemmer, stopwords, out);
    }
    pos_counter += static_cast<uint32_t>(subs.size());
}

inline bool is_unicode_word_cp(uint32_t cp) {
    if (cp < 128U) return is_ascii_alnum(static_cast<unsigned char>(cp));
    // Latin, Greek, Cyrillic, CJK, general letters/digits (exclude common Unicode punctuation/spaces)
    if (cp == 0x00A0U || (cp >= 0x2000U && cp <= 0x206FU) || (cp >= 0x3000U && cp <= 0x303FU)) return false;
    return true;
}

inline void append_utf8_cp(std::string& out, uint32_t cp) {
    if (cp < 0x80U) {
        out.push_back(static_cast<char>(cp));
    } else if (cp < 0x800U) {
        out.push_back(static_cast<char>(0xC0U | (cp >> 6)));
        out.push_back(static_cast<char>(0x80U | (cp & 0x3FU)));
    } else if (cp < 0x10000U) {
        out.push_back(static_cast<char>(0xE0U | (cp >> 12)));
        out.push_back(static_cast<char>(0x80U | ((cp >> 6) & 0x3FU)));
        out.push_back(static_cast<char>(0x80U | (cp & 0x3FU)));
    } else {
        out.push_back(static_cast<char>(0xF0U | (cp >> 18)));
        out.push_back(static_cast<char>(0x80U | ((cp >> 12) & 0x3FU)));
        out.push_back(static_cast<char>(0x80U | ((cp >> 6) & 0x3FU)));
        out.push_back(static_cast<char>(0x80U | (cp & 0x3FU)));
    }
}

inline bool bm_get(const std::vector<uint64_t>& bm, uint64_t idx) {
    size_t w = static_cast<size_t>(idx >> 6);
    if (w >= bm.size()) return false;
    return ((bm[w] >> (idx & 63ULL)) & 1ULL) != 0ULL;
}

inline bool allow_bits_any_in_range(const std::vector<uint64_t>& allow, uint32_t lo, uint32_t hi) {
    if (lo > hi) return false;
    size_t w0 = static_cast<size_t>(lo >> 6);
    size_t w1 = static_cast<size_t>(hi >> 6);
    if (w0 >= allow.size()) return false;
    if (w1 >= allow.size()) w1 = allow.size() - 1;
    if (w0 == w1) {
        uint64_t mask_lo = ~0ULL << (lo & 63U);
        uint32_t hi_bit = hi & 63U;
        uint64_t mask_hi = (hi_bit == 63U) ? ~0ULL : ((1ULL << (hi_bit + 1U)) - 1ULL);
        return (allow[w0] & mask_lo & mask_hi) != 0ULL;
    }
    uint64_t first_mask = ~0ULL << (lo & 63U);
    if ((allow[w0] & first_mask) != 0ULL) return true;
    for (size_t w = w0 + 1; w < w1; ++w) {
        if (allow[w] != 0ULL) return true;
    }
    uint32_t hi_bit = hi & 63U;
    uint64_t last_mask = (hi_bit == 63U) ? ~0ULL : ((1ULL << (hi_bit + 1U)) - 1ULL);
    return (allow[w1] & last_mask) != 0ULL;
}

inline double bm25_idf(int64_t n_docs, uint64_t df) {
    double n = static_cast<double>(std::max<int64_t>(n_docs, 1));
    double d = static_cast<double>(df);
    double ratio = (n - d + 0.5) / (d + 0.5);
    if (ratio < 0.0) ratio = 0.0;
    return std::log(1.0 + ratio);
}

std::string read_result_col_text_row(const ResultColumn& rc, int64_t r) {
    if (r < 0) return {};
    size_t ur = static_cast<size_t>(r);
    if (rc.nullable && ur < rc.valid.size() && rc.valid[ur] == 0) return {};
    if (is_gs_backed(rc.dtype)) {
        if ((ur + 1) * sizeof(GermanString) > rc.data.size()) return {};
        GermanString g{};
        std::memcpy(&g, rc.data.data() + ur * sizeof(GermanString), sizeof(GermanString));
        if (g.len <= 12 || g.offset + g.len <= rc.blob.size()) {
            return gs_decode(g, rc.blob.data());
        }
        return {};
    }
    if (rc.dtype == WarpType::DICT_STRING) {
        if ((ur + 1) * 4 > rc.data.size()) return {};
        int32_t code = 0;
        std::memcpy(&code, rc.data.data() + ur * 4, 4);
        if (code >= 0 && static_cast<size_t>(code) < rc.dict_values.size()) {
            return rc.dict_values[static_cast<size_t>(code)];
        }
        return {};
    }
    return {};
}

// Lightweight query AST for WFTS0001 search
struct QueryClause {
    enum class Kind { Term, Prefix, Phrase };
    Kind kind = Kind::Term;
    bool required = false;
    bool excluded = false;
    int32_t field_filter = -1; // -1 = all fields
    uint32_t phrase_slop = 0;
    std::string raw_term;
    std::vector<std::string> terms; // 1 for Term/Prefix, >=1 for Phrase/compound
};

std::vector<QueryClause> parse_fts_query(
    std::string_view q,
    FtsTokenizer tokenizer,
    FtsStemmer stemmer,
    FtsStopwords stopwords,
    const std::vector<std::string>& field_names) {
    std::vector<QueryClause> clauses;
    auto find_field = [&](std::string_view fn) -> int32_t {
        std::string lo = to_lower(fn);
        for (size_t i = 0; i < field_names.size(); ++i) {
            if (to_lower(field_names[i]) == lo) return static_cast<int32_t>(i);
        }
        return -1;
    };

    size_t i = 0;
    size_t n = q.size();
    while (i < n) {
        while (i < n && std::isspace(static_cast<unsigned char>(q[i]))) ++i;
        if (i >= n) break;

        bool req = false;
        bool excl = false;
        if (q[i] == '+' && i + 1 < n && !std::isspace(static_cast<unsigned char>(q[i + 1]))) {
            req = true;
            ++i;
        } else if (q[i] == '-' && i + 1 < n && !std::isspace(static_cast<unsigned char>(q[i + 1]))) {
            excl = true;
            ++i;
        }

        // Check optional field: prefix (only if field name matches a real index field)
        int32_t fidx = -1;
        {
            size_t scan = i;
            while (scan < n && (is_ascii_alnum(static_cast<unsigned char>(q[scan])) || q[scan] == '_')) ++scan;
            if (scan > i && scan < n && q[scan] == ':' && scan + 1 < n &&
                !std::isspace(static_cast<unsigned char>(q[scan + 1]))) {
                int32_t cand = find_field(q.substr(i, scan - i));
                if (cand >= 0) {
                    fidx = cand;
                    i = scan + 1;
                }
            }
        }

        if (i < n && q[i] == '"') {
            ++i;
            size_t start = i;
            while (i < n && q[i] != '"') ++i;
            std::string_view phrase = q.substr(start, i - start);
            if (i < n && q[i] == '"') ++i;
            uint32_t slop = 0;
            if (i < n && q[i] == '~') {
                ++i;
                while (i < n && is_ascii_digit(static_cast<unsigned char>(q[i]))) {
                    slop = slop * 10U + static_cast<uint32_t>(q[i] - '0');
                    ++i;
                }
            }
            std::vector<FtsToken> toks;
            fts_tokenize(phrase, tokenizer, stemmer, stopwords, toks);
            if (!toks.empty()) {
                QueryClause cl;
                cl.kind = (toks.size() == 1) ? QueryClause::Kind::Term : QueryClause::Kind::Phrase;
                cl.required = req || (cl.kind == QueryClause::Kind::Phrase && !excl);
                cl.excluded = excl;
                cl.field_filter = fidx;
                cl.phrase_slop = slop;
                cl.raw_term = std::string(phrase);
                for (const auto& t : toks) cl.terms.push_back(t.term);
                clauses.push_back(std::move(cl));
            }
            continue;
        }

        size_t start = i;
        while (i < n && !std::isspace(static_cast<unsigned char>(q[i]))) ++i;
        std::string_view tok = q.substr(start, i - start);
        if (tok.empty()) continue;

        if (tok.size() >= 2 && tok.back() == '*') {
            std::string_view pfx_raw = tok.substr(0, tok.size() - 1);
            std::string pfx;
            pfx.reserve(pfx_raw.size());
            for (unsigned char c : pfx_raw) pfx.push_back(ascii_lower(c));
            if (!pfx.empty()) {
                QueryClause cl;
                cl.kind = QueryClause::Kind::Prefix;
                cl.required = req;
                cl.excluded = excl;
                cl.field_filter = fidx;
                cl.raw_term = pfx;
                cl.terms.push_back(pfx);
                clauses.push_back(std::move(cl));
            }
            continue;
        }

        std::vector<FtsToken> toks;
        fts_tokenize(tok, tokenizer, stemmer, stopwords, toks);
        if (toks.empty()) continue;
        // Deduplicate sub-tokens while preserving compound first
        std::unordered_set<std::string> seen;
        for (const auto& t : toks) {
            if (!seen.insert(t.term).second) continue;
            QueryClause cl;
            cl.kind = QueryClause::Kind::Term;
            cl.required = req && (t.term == toks[0].term);
            cl.excluded = excl;
            cl.field_filter = fidx;
            cl.raw_term = t.term;
            cl.terms.push_back(t.term);
            clauses.push_back(std::move(cl));
        }
    }
    return clauses;
}

}  // namespace

void fts_tokenize(
    std::string_view text,
    FtsTokenizer tokenizer,
    FtsStemmer stemmer,
    FtsStopwords stopwords,
    std::vector<FtsToken>& out_tokens) {
    out_tokens.clear();
    if (text.empty()) return;

    const char* p = text.data();
    const size_t n = text.size();
    uint32_t pos = 0;

    if (tokenizer == FtsTokenizer::Whitespace) {
        size_t i = 0;
        while (i < n) {
            while (i < n && std::isspace(static_cast<unsigned char>(p[i]))) ++i;
            size_t s = i;
            while (i < n && !std::isspace(static_cast<unsigned char>(p[i]))) ++i;
            if (i > s) {
                std::string tok;
                if (utf8_is_pure_ascii(p + s, i - s)) {
                    tok.reserve(i - s);
                    for (size_t k = s; k < i; ++k) tok.push_back(ascii_lower(static_cast<unsigned char>(p[k])));
                } else {
                    size_t cpos = s;
                    while (cpos < i) {
                        bool ok_cp = false;
                        uint32_t cp = utf8_decode_cp(p, i, cpos, ok_cp);
                        if (ok_cp) append_utf8_cp(tok, utf8_tolower_cp(cp));
                    }
                }
                emit_token_checked(std::move(tok), pos++, stemmer, stopwords, out_tokens);
            }
        }
        return;
    }

    bool pure_ascii = utf8_is_pure_ascii(p, n);
    if (tokenizer == FtsTokenizer::Unicode) {
        if (pure_ascii) {
            size_t i = 0;
            while (i < n) {
                while (i < n && !is_ascii_alnum(static_cast<unsigned char>(p[i]))) ++i;
                size_t s = i;
                while (i < n && is_ascii_alnum(static_cast<unsigned char>(p[i]))) ++i;
                if (i > s) {
                    std::string tok;
                    tok.reserve(i - s);
                    for (size_t k = s; k < i; ++k) tok.push_back(ascii_lower(static_cast<unsigned char>(p[k])));
                    emit_token_checked(std::move(tok), pos++, stemmer, stopwords, out_tokens);
                }
            }
        } else {
            size_t i = 0;
            while (i < n) {
                std::string tok;
                while (i < n) {
                    size_t prev = i;
                    bool ok_cp = false;
                    uint32_t cp = utf8_decode_cp(p, n, i, ok_cp);
                    if (ok_cp && is_unicode_word_cp(cp)) {
                        append_utf8_cp(tok, utf8_tolower_cp(cp));
                    } else {
                        if (!tok.empty()) break;
                        (void)prev;
                    }
                }
                if (!tok.empty()) {
                    emit_token_checked(std::move(tok), pos++, stemmer, stopwords, out_tokens);
                }
            }
        }
        return;
    }

    // TechCode tokenizer: fast ASCII compound + camelCase/snake_case/delimiter dual-channel path
    if (pure_ascii) {
        size_t i = 0;
        while (i < n) {
            while (i < n && !is_ascii_alnum(static_cast<unsigned char>(p[i]))) ++i;
            if (i >= n) break;
            size_t s = i;
            while (i < n) {
                unsigned char c = static_cast<unsigned char>(p[i]);
                if (is_ascii_alnum(c)) {
                    ++i;
                } else if (is_tech_joiner(c)) {
                    // Only keep joiner inside a compound if followed by alnum (or double-colon `::`)
                    if (i + 1 < n && is_ascii_alnum(static_cast<unsigned char>(p[i + 1]))) {
                        ++i;
                    } else if (c == ':' && i + 2 < n && p[i + 1] == ':' &&
                               is_ascii_alnum(static_cast<unsigned char>(p[i + 2]))) {
                        i += 2;
                    } else {
                        break;
                    }
                } else {
                    break;
                }
            }
            if (i > s) {
                split_and_emit_tech_compound(std::string_view(p + s, i - s), pos, stemmer, stopwords, out_tokens);
            }
        }
    } else {
        size_t i = 0;
        while (i < n) {
            size_t cur = i;
            bool ok_cp = false;
            uint32_t cp = utf8_decode_cp(p, n, cur, ok_cp);
            if (!ok_cp) {
                i = cur;
                continue;
            }
            if (cp < 128U) {
                if (!is_ascii_alnum(static_cast<unsigned char>(cp))) {
                    i = cur;
                    continue;
                }
                size_t s = i;
                while (i < n && static_cast<unsigned char>(p[i]) < 128U) {
                    unsigned char c = static_cast<unsigned char>(p[i]);
                    if (is_ascii_alnum(c)) {
                        ++i;
                    } else if (is_tech_joiner(c) && i + 1 < n &&
                               static_cast<unsigned char>(p[i + 1]) < 128U &&
                               is_ascii_alnum(static_cast<unsigned char>(p[i + 1]))) {
                        ++i;
                    } else if (c == ':' && i + 2 < n && p[i + 1] == ':' &&
                               is_ascii_alnum(static_cast<unsigned char>(p[i + 2]))) {
                        i += 2;
                    } else {
                        break;
                    }
                }
                split_and_emit_tech_compound(std::string_view(p + s, i - s), pos, stemmer, stopwords, out_tokens);
            } else {
                std::string tok;
                while (i < n) {
                    size_t next_i = i;
                    bool ok_wcp = false;
                    uint32_t wcp = utf8_decode_cp(p, n, next_i, ok_wcp);
                    if (ok_wcp && is_unicode_word_cp(wcp)) {
                        append_utf8_cp(tok, utf8_tolower_cp(wcp));
                        i = next_i;
                    } else {
                        if (!tok.empty()) break;
                        i = next_i;
                    }
                }
                if (!tok.empty()) {
                    emit_token_checked(std::move(tok), pos++, stemmer, stopwords, out_tokens);
                }
            }
        }
    }
}

FtsBuildResult build_fts_index_for_table(
    const TableMeta& tm,
    const FtsBuildParams& params,
    const std::string& out_path) {
    if (params.col_names.empty() || params.col_names.size() > kFtsMaxFields) {
        throw std::runtime_error("FTS index requires 1 to 16 text columns");
    }
    const uint32_t nf = static_cast<uint32_t>(params.col_names.size());
    std::vector<float> weights(nf, 1.0f);
    for (uint32_t f = 0; f < nf; ++f) {
        if (f < params.field_weights.size() && params.field_weights[f] > 0.0f) {
            weights[f] = params.field_weights[f];
        }
    }

    // Collect segments to index (either v4 manifest segments or single-segment/SHM table)
    struct SegSrc {
        int32_t seg_id = 0;
        int64_t num_rows = 0;
        int64_t base_doc_id = 0;
        std::shared_ptr<TableMeta> seg_tm;
        std::string tomb_path;
        bool is_shm = false;
    };
    std::vector<SegSrc> segs;
    uint64_t built_epoch = tm.epoch;

    if (!tm.is_inmem_shm && tm.format_version >= 4 && !tm.v4_root_dir.empty()) {
        // Checkpoint or read committed segments from v4 manifest via open_table_meta per segment
        auto fresh = open_v4_table_meta(tm.v4_root_dir, tm.name);
        built_epoch = fresh->epoch;
        // Read active segments from fresh->v4_segments or fallback to single segment
        if (!fresh->segments.empty()) {
            int64_t base_id = 0;
            for (const auto& sref : fresh->segments) {
                std::string sdir = tm.v4_root_dir + "/" + sref.rel_dir;
                auto stm = open_table_meta(sdir, tm.name);
                SegSrc ss;
                ss.seg_id = sref.seg_id;
                ss.num_rows = sref.num_rows;
                ss.base_doc_id = base_id;
                ss.seg_tm = stm;
                if (!sref.tombstone_file.empty()) ss.tomb_path = sdir + "/" + sref.tombstone_file;
                segs.push_back(std::move(ss));
                base_id += sref.num_rows;
            }
        } else if (fresh->num_rows > 0 && !fresh->path.empty()) {
            SegSrc ss;
            ss.seg_id = 0;
            ss.num_rows = fresh->num_rows;
            ss.base_doc_id = 0;
            ss.seg_tm = fresh;
            if (!fresh->tombstone_file.empty()) ss.tomb_path = fresh->path + "/" + fresh->tombstone_file;
            segs.push_back(std::move(ss));
        }
    } else {
        SegSrc ss;
        ss.seg_id = 0;
        ss.num_rows = tm.num_rows;
        ss.base_doc_id = 0;
        ss.seg_tm = std::make_shared<TableMeta>(tm);
        ss.is_shm = tm.is_inmem_shm;
        if (!tm.tombstone_file.empty() && !tm.path.empty()) ss.tomb_path = tm.path + "/" + tm.tombstone_file;
        segs.push_back(std::move(ss));
    }

    int64_t total_base_rows = 0;
    for (const auto& ss : segs) total_base_rows += ss.num_rows;
    if (total_base_rows > static_cast<int64_t>(std::numeric_limits<uint32_t>::max() - 1U)) {
        throw std::runtime_error("WFTS0001 supports up to 4 billion base rows per table");
    }

    std::vector<uint16_t> field_lens(static_cast<size_t>(nf) * static_cast<size_t>(total_base_rows), 0U);
    std::vector<FtsFieldMeta> fmeta(nf);
    for (uint32_t f = 0; f < nf; ++f) {
        fmeta[f].col_id = (f < params.col_ids.size()) ? params.col_ids[f] : static_cast<int64_t>(f + 1);
        fmeta[f].total_tokens = 0;
        fmeta[f].non_empty_docs = 0;
        fmeta[f].weight = weights[f];
        fmeta[f].avg_len = 1.0f;
    }

    struct RawPosting {
        uint32_t doc_id = 0;
        uint16_t field_mask = 0;
        std::vector<uint32_t> tfs; // aligned to set bits of field_mask
        std::vector<std::vector<uint32_t>> positions; // aligned to set bits if store_positions
    };
    std::unordered_map<std::string, std::vector<RawPosting>> inverted;
    uint64_t live_docs = 0;

    std::vector<FtsToken> toks;
    std::unordered_map<std::string, std::pair<uint32_t, std::vector<uint32_t>>> doc_field_terms;
    std::unordered_map<std::string, RawPosting> doc_terms;

    for (const auto& ss : segs) {
        if (ss.num_rows <= 0) continue;

        // Load tombstone bitmap for this segment if present
        std::vector<uint64_t> tomb_words;
        if (!ss.tomb_path.empty()) {
            int tfd = ::open(ss.tomb_path.c_str(), O_RDONLY);
            if (tfd >= 0) {
                struct stat st{};
                if (::fstat(tfd, &st) == 0 && st.st_size > 0) {
                    tomb_words.resize(static_cast<size_t>((st.st_size + 7) / 8), 0ULL);
                    ssize_t nr = ::pread(tfd, tomb_words.data(), static_cast<size_t>(st.st_size), 0);
                    (void)nr;
                }
                ::close(tfd);
            }
        }

        // Resolve field columns in this segment (match by col_id first, then col_name)
        std::vector<const ColumnMeta*> seg_fcols(nf, nullptr);
        bool seg_has_col_ids = false;
        for (const auto& cm : ss.seg_tm->columns) {
            if (cm.col_id > 0) { seg_has_col_ids = true; break; }
        }
        for (uint32_t f = 0; f < nf; ++f) {
            int64_t cid = fmeta[f].col_id;
            if (cid > 0 && seg_has_col_ids) {
                for (const auto& cm : ss.seg_tm->columns) {
                    if (cm.col_id == cid) { seg_fcols[f] = &cm; break; }
                }
            }
            if (!seg_fcols[f]) {
                int32_t ci = ss.seg_tm->find_col(params.col_names[f]);
                if (ci >= 0) seg_fcols[f] = &ss.seg_tm->columns[static_cast<size_t>(ci)];
            }
        }

        // Stream chunk-by-chunk (65536 rows) to keep build RAM bounded
        constexpr int64_t kChunk = 65536;
        void* shm_ptr = nullptr;
        size_t shm_size = 0;
        if (ss.is_shm && ss.seg_tm->shm_fd >= 0) {
            struct stat st{};
            if (::fstat(ss.seg_tm->shm_fd, &st) == 0 && st.st_size > 0) {
                shm_size = static_cast<size_t>(st.st_size);
                shm_ptr = ::mmap(nullptr, shm_size, PROT_READ, MAP_SHARED, ss.seg_tm->shm_fd, 0);
                if (shm_ptr == MAP_FAILED) shm_ptr = nullptr;
            }
        }

        for (int64_t start = 0; start < ss.num_rows; start += kChunk) {
            int64_t cnt = std::min<int64_t>(kChunk, ss.num_rows - start);
            std::vector<ResultColumn> chunk_cols(nf);
            for (uint32_t f = 0; f < nf; ++f) {
                if (!seg_fcols[f]) continue;
                if (ss.is_shm) {
                    if (shm_ptr) {
                        slice_shm_column(
                            static_cast<const uint8_t*>(shm_ptr), shm_size,
                            *seg_fcols[f], start, cnt, seg_fcols[f]->name, chunk_cols[f]);
                    }
                } else {
                    slice_disk_column(*ss.seg_tm, *seg_fcols[f], start, cnt, seg_fcols[f]->name, chunk_cols[f]);
                }
            }

            for (int64_t off = 0; off < cnt; ++off) {
                int64_t local_row = start + off;
                if (!tomb_words.empty() && bm_get(tomb_words, static_cast<uint64_t>(local_row))) {
                    continue;
                }
                uint32_t doc_id = static_cast<uint32_t>(ss.base_doc_id + local_row);
                ++live_docs;
                doc_terms.clear();

                for (uint32_t f = 0; f < nf; ++f) {
                    if (!seg_fcols[f] || chunk_cols[f].data.empty()) continue;
                    std::string txt = read_result_col_text_row(chunk_cols[f], off);
                    if (txt.empty()) continue;
                    fts_tokenize(txt, params.tokenizer, params.stemmer, params.stopwords, toks);
                    if (toks.empty()) continue;
                    uint32_t flen = static_cast<uint32_t>(toks.size());
                    field_lens[static_cast<size_t>(f) * static_cast<size_t>(total_base_rows) + doc_id] =
                        static_cast<uint16_t>(std::min<uint32_t>(flen, 65535U));
                    fmeta[f].total_tokens += flen;
                    ++fmeta[f].non_empty_docs;

                    doc_field_terms.clear();
                    for (const auto& tk : toks) {
                        auto& ent = doc_field_terms[tk.term];
                        ++ent.first;
                        if (params.store_positions) ent.second.push_back(tk.pos);
                    }
                    uint16_t fbit = static_cast<uint16_t>(1U << f);
                    for (auto& kv : doc_field_terms) {
                        auto& rp = doc_terms[kv.first];
                        rp.doc_id = doc_id;
                        rp.field_mask |= fbit;
                        rp.tfs.push_back(kv.second.first);
                        if (params.store_positions) rp.positions.push_back(std::move(kv.second.second));
                    }
                }

                for (auto& kv : doc_terms) {
                    inverted[kv.first].push_back(std::move(kv.second));
                }
            }
        }

        if (shm_ptr) ::munmap(shm_ptr, shm_size);
    }

    // Finalize field average lengths
    for (uint32_t f = 0; f < nf; ++f) {
        if (live_docs > 0 && fmeta[f].total_tokens > 0) {
            fmeta[f].avg_len = static_cast<float>(static_cast<double>(fmeta[f].total_tokens) /
                                                  static_cast<double>(live_docs));
        } else {
            fmeta[f].avg_len = 1.0f;
        }
        if (fmeta[f].avg_len < 1e-4f) fmeta[f].avg_len = 1.0f;
    }

    // Sort vocabulary lexicographically
    std::vector<std::string> vocab;
    vocab.reserve(inverted.size());
    for (const auto& kv : inverted) vocab.push_back(kv.first);
    std::sort(vocab.begin(), vocab.end());

    // Build sorted term_keys, term_entries, 128-doc blocks, postings, and optional positions
    std::string term_keys_buf;
    std::vector<FtsTermEntry> term_entries;
    term_entries.reserve(vocab.size());
    std::vector<FtsBlockMeta> block_metas;
    std::vector<uint8_t> postings_buf;
    std::vector<uint8_t> positions_buf;
    uint64_t total_postings = 0;

    const double k1 = static_cast<double>(params.bm25_k1);
    const double b = static_cast<double>(params.bm25_b);

    for (const auto& term : vocab) {
        const auto& plist = inverted[term];
        uint32_t df = static_cast<uint32_t>(plist.size());
        total_postings += df;
        double idf = bm25_idf(static_cast<int64_t>(live_docs), df);

        FtsTermEntry te{};
        te.key_off = static_cast<uint32_t>(term_keys_buf.size());
        te.key_len = static_cast<uint32_t>(term.size());
        te.df = df;
        te.first_block_idx = static_cast<uint32_t>(block_metas.size());
        te.posting_byte_off = static_cast<uint64_t>(postings_buf.size());
        term_keys_buf.append(term);

        float term_max = 0.0f;
        uint32_t nblocks = 0;
        for (size_t bi = 0; bi < plist.size(); bi += kFtsBlockSize) {
            size_t bcnt = std::min<size_t>(kFtsBlockSize, plist.size() - bi);
            FtsBlockMeta bm{};
            bm.max_doc_id = plist[bi + bcnt - 1].doc_id;
            bm.rel_posting_off = static_cast<uint32_t>(postings_buf.size() - te.posting_byte_off);
            bm.doc_count = static_cast<uint16_t>(bcnt);
            bm.pos_byte_off = params.store_positions ? static_cast<uint64_t>(positions_buf.size()) : 0ULL;

            // 1. First doc_id + bitpacked (delta - 1)
            uint32_t first_doc = plist[bi].doc_id;
            uint32_t deltas[kFtsBlockSize];
            uint32_t max_d = 0;
            for (size_t k = 1; k < bcnt; ++k) {
                uint32_t d = plist[bi + k].doc_id - plist[bi + k - 1].doc_id - 1U;
                deltas[k - 1] = d;
                if (d > max_d) max_d = d;
            }
            uint8_t d_bits = (bcnt > 1) ? bits_needed_u32(max_d) : 0U;
            bm.codec_flags = static_cast<uint16_t>(d_bits);

            size_t p_start = postings_buf.size();
            const uint8_t* fd_p = reinterpret_cast<const uint8_t*>(&first_doc);
            postings_buf.insert(postings_buf.end(), fd_p, fd_p + 4);
            if (bcnt > 1) bitpack_u32(deltas, bcnt - 1, d_bits, postings_buf);

            // 2. Field masks + varint (tf - 1) + block_max_score calculation
            float blk_max = 0.0f;
            for (size_t k = 0; k < bcnt; ++k) {
                const auto& rp = plist[bi + k];
                if (nf <= 8U) {
                    postings_buf.push_back(static_cast<uint8_t>(rp.field_mask & 0xFFU));
                } else {
                    postings_buf.push_back(static_cast<uint8_t>(rp.field_mask & 0xFFU));
                    postings_buf.push_back(static_cast<uint8_t>((rp.field_mask >> 8) & 0xFFU));
                }
                double pseudo_tf = 0.0;
                size_t tf_i = 0;
                for (uint32_t f = 0; f < nf; ++f) {
                    if ((rp.field_mask & (1U << f)) == 0U) continue;
                    uint32_t tf = rp.tfs[tf_i++];
                    write_uvarint(postings_buf, tf > 0U ? tf - 1U : 0U);
                    double fl = static_cast<double>(
                        field_lens[static_cast<size_t>(f) * static_cast<size_t>(total_base_rows) + rp.doc_id]);
                    double norm = 1.0 - b + b * (fl / static_cast<double>(fmeta[f].avg_len));
                    if (norm < 1e-6) norm = 1e-6;
                    pseudo_tf += static_cast<double>(fmeta[f].weight) * (static_cast<double>(tf) / norm);
                }
                float sc = static_cast<float>(idf * (pseudo_tf * (k1 + 1.0)) / (pseudo_tf + k1));
                if (sc > blk_max) blk_max = sc;

                if (params.store_positions) {
                    size_t pi = 0;
                    for (uint32_t f = 0; f < nf; ++f) {
                        if ((rp.field_mask & (1U << f)) == 0U) continue;
                        const auto& pvec = rp.positions[pi++];
                        write_uvarint(positions_buf, static_cast<uint32_t>(pvec.size()));
                        uint32_t prev_p = 0;
                        for (uint32_t pv : pvec) {
                            write_uvarint(positions_buf, pv - prev_p);
                            prev_p = pv;
                        }
                    }
                }
            }

            bm.posting_bytes = static_cast<uint32_t>(postings_buf.size() - p_start);
            bm.block_max_score = blk_max;
            if (blk_max > term_max) term_max = blk_max;
            block_metas.push_back(bm);
            ++nblocks;
        }
        te.num_blocks = nblocks;
        te.term_max_score = term_max;
        term_entries.push_back(te);
    }

    // Assemble 64-byte-aligned sections
    std::vector<FtsSegSpan> seg_spans;
    seg_spans.reserve(segs.size());
    std::vector<IndexedSegSpan> out_seg_spans;
    out_seg_spans.reserve(segs.size());
    for (const auto& ss : segs) {
        seg_spans.push_back({ss.num_rows, ss.base_doc_id, ss.seg_id, 0U});
        out_seg_spans.push_back({ss.seg_id, ss.num_rows, ss.base_doc_id});
    }

    size_t off_field_meta   = align64(sizeof(FtsFileHeader));
    size_t off_seg_spans    = align64(off_field_meta + fmeta.size() * sizeof(FtsFieldMeta));
    size_t off_field_lens   = align64(off_seg_spans + seg_spans.size() * sizeof(FtsSegSpan));
    size_t off_term_keys    = align64(off_field_lens + field_lens.size() * sizeof(uint16_t));
    size_t off_term_entries = align64(off_term_keys + term_keys_buf.size());
    size_t off_block_meta   = align64(off_term_entries + term_entries.size() * sizeof(FtsTermEntry));
    size_t off_postings     = align64(off_block_meta + block_metas.size() * sizeof(FtsBlockMeta));
    size_t off_positions    = align64(off_postings + postings_buf.size());
    size_t total_bytes      = align64(off_positions + positions_buf.size());

    std::vector<uint8_t> image(total_bytes, 0U);
    if (!fmeta.empty()) std::memcpy(image.data() + off_field_meta, fmeta.data(), fmeta.size() * sizeof(FtsFieldMeta));
    if (!seg_spans.empty()) std::memcpy(image.data() + off_seg_spans, seg_spans.data(), seg_spans.size() * sizeof(FtsSegSpan));
    if (!field_lens.empty()) std::memcpy(image.data() + off_field_lens, field_lens.data(), field_lens.size() * sizeof(uint16_t));
    if (!term_keys_buf.empty()) std::memcpy(image.data() + off_term_keys, term_keys_buf.data(), term_keys_buf.size());
    if (!term_entries.empty()) std::memcpy(image.data() + off_term_entries, term_entries.data(), term_entries.size() * sizeof(FtsTermEntry));
    if (!block_metas.empty()) std::memcpy(image.data() + off_block_meta, block_metas.data(), block_metas.size() * sizeof(FtsBlockMeta));
    if (!postings_buf.empty()) std::memcpy(image.data() + off_postings, postings_buf.data(), postings_buf.size());
    if (!positions_buf.empty()) std::memcpy(image.data() + off_positions, positions_buf.data(), positions_buf.size());

    FtsFileHeader hdr{};
    std::memcpy(hdr.magic, "WFTS0001", 8);
    hdr.version = 1U;
    hdr.flags = kFtsFlagCaseFolded | kFtsFlagHasCrc32 | (params.store_positions ? kFtsFlagHasPositions : 0U);
    hdr.num_fields = nf;
    hdr.tokenizer_id = static_cast<uint32_t>(params.tokenizer);
    hdr.stemmer_id = static_cast<uint32_t>(params.stemmer);
    hdr.stopwords_id = static_cast<uint32_t>(params.stopwords);
    hdr.k1 = params.bm25_k1;
    hdr.b = params.bm25_b;
    hdr.num_docs = live_docs;
    hdr.num_terms = static_cast<uint64_t>(term_entries.size());
    hdr.num_blocks = static_cast<uint64_t>(block_metas.size());
    hdr.num_segs = static_cast<uint64_t>(seg_spans.size());
    hdr.indexed_base_rows = static_cast<uint64_t>(total_base_rows);
    hdr.built_epoch = built_epoch;
    hdr.total_postings = total_postings;
    hdr.off_field_meta = off_field_meta;
    hdr.off_seg_spans = off_seg_spans;
    hdr.off_field_lens = off_field_lens;
    hdr.off_term_keys = off_term_keys;
    hdr.off_term_entries = off_term_entries;
    hdr.off_block_meta = off_block_meta;
    hdr.off_postings = off_postings;
    hdr.off_positions = off_positions;
    hdr.total_bytes = total_bytes;
    hdr.term_keys_bytes = static_cast<uint64_t>(term_keys_buf.size());
    hdr.header_crc32 = warp_crc32(&hdr, 184);
    hdr.payload_crc32 = (total_bytes > sizeof(FtsFileHeader))
                            ? warp_crc32(image.data() + sizeof(FtsFileHeader), total_bytes - sizeof(FtsFileHeader))
                            : 0U;
    std::memcpy(image.data(), &hdr, sizeof(FtsFileHeader));

    atomic_write_bytes_durable(out_path, image.data(), image.size());

    FtsBuildResult res;
    res.indexed_base_rows = total_base_rows;
    res.live_docs = static_cast<int64_t>(live_docs);
    res.num_terms = hdr.num_terms;
    res.num_blocks = hdr.num_blocks;
    res.file_bytes = total_bytes;
    res.built_epoch = built_epoch;
    res.indexed_segs = std::move(out_seg_spans);
    return res;
}

FtsMmapView::~FtsMmapView() { close(); }

FtsMmapView::FtsMmapView(FtsMmapView&& other) noexcept
    : base_(other.base_), map_len_(other.map_len_), hdr_(other.hdr_),
      fields_(other.fields_), seg_spans_(other.seg_spans_), field_lens_(other.field_lens_),
      term_keys_(other.term_keys_), term_entries_(other.term_entries_),
      block_metas_(other.block_metas_), postings_base_(other.postings_base_),
      postings_bytes_(other.postings_bytes_), positions_base_(other.positions_base_),
      positions_bytes_(other.positions_bytes_) {
    other.base_ = nullptr;
    other.map_len_ = 0;
}

FtsMmapView& FtsMmapView::operator=(FtsMmapView&& other) noexcept {
    if (this != &other) {
        close();
        base_ = other.base_;
        map_len_ = other.map_len_;
        hdr_ = other.hdr_;
        fields_ = other.fields_;
        seg_spans_ = other.seg_spans_;
        field_lens_ = other.field_lens_;
        term_keys_ = other.term_keys_;
        term_entries_ = other.term_entries_;
        block_metas_ = other.block_metas_;
        postings_base_ = other.postings_base_;
        postings_bytes_ = other.postings_bytes_;
        positions_base_ = other.positions_base_;
        positions_bytes_ = other.positions_bytes_;
        other.base_ = nullptr;
        other.map_len_ = 0;
    }
    return *this;
}

void FtsMmapView::close() {
    if (base_ != nullptr) {
        ::munmap(base_, map_len_);
        base_ = nullptr;
        map_len_ = 0;
    }
    fields_ = nullptr;
    seg_spans_ = nullptr;
    field_lens_ = nullptr;
    term_keys_ = nullptr;
    term_entries_ = nullptr;
    block_metas_ = nullptr;
    postings_base_ = nullptr;
    postings_bytes_ = 0;
    positions_base_ = nullptr;
    positions_bytes_ = 0;
}

bool FtsMmapView::open(const std::string& path, bool verify_payload_crc) {
    close();
    int fd = ::open(path.c_str(), O_RDONLY);
    if (fd < 0) return false;
    struct stat st{};
    if (::fstat(fd, &st) != 0 || st.st_size < static_cast<off_t>(sizeof(FtsFileHeader))) {
        ::close(fd);
        return false;
    }
    size_t sz = static_cast<size_t>(st.st_size);
    void* p = ::mmap(nullptr, sz, PROT_READ, MAP_SHARED, fd, 0);
    ::close(fd);
    if (p == MAP_FAILED) return false;

    FtsFileHeader h{};
    std::memcpy(&h, p, sizeof(FtsFileHeader));
    if (std::memcmp(h.magic, "WFTS0001", 8) != 0 || h.version != 1U ||
        h.num_fields == 0U || h.num_fields > kFtsMaxFields ||
        h.total_bytes > sz || h.total_bytes < sizeof(FtsFileHeader)) {
        ::munmap(p, sz);
        return false;
    }
    if ((h.flags & kFtsFlagHasCrc32) != 0U) {
        uint32_t hc = warp_crc32(&h, 184);
        if (hc != h.header_crc32) {
            ::munmap(p, sz);
            return false;
        }
        if (verify_payload_crc && h.total_bytes > sizeof(FtsFileHeader)) {
            uint32_t pc = warp_crc32(static_cast<const uint8_t*>(p) + sizeof(FtsFileHeader),
                                     h.total_bytes - sizeof(FtsFileHeader));
            if (pc != h.payload_crc32) {
                ::munmap(p, sz);
                return false;
            }
        }
    }

    auto check_span = [&](uint64_t off, uint64_t bytes) -> bool {
        return off <= h.total_bytes && bytes <= h.total_bytes - off;
    };
    if (!check_span(h.off_field_meta, static_cast<uint64_t>(h.num_fields) * sizeof(FtsFieldMeta)) ||
        !check_span(h.off_seg_spans, h.num_segs * sizeof(FtsSegSpan)) ||
        !check_span(h.off_field_lens, static_cast<uint64_t>(h.num_fields) * h.indexed_base_rows * sizeof(uint16_t)) ||
        !check_span(h.off_term_keys, h.term_keys_bytes) ||
        !check_span(h.off_term_entries, h.num_terms * sizeof(FtsTermEntry)) ||
        !check_span(h.off_block_meta, h.num_blocks * sizeof(FtsBlockMeta)) ||
        h.off_postings > h.off_positions || h.off_positions > h.total_bytes) {
        ::munmap(p, sz);
        return false;
    }

    const uint8_t* b = static_cast<const uint8_t*>(p);
    base_ = p;
    map_len_ = sz;
    hdr_ = h;
    fields_ = reinterpret_cast<const FtsFieldMeta*>(b + h.off_field_meta);
    seg_spans_ = reinterpret_cast<const FtsSegSpan*>(b + h.off_seg_spans);
    field_lens_ = reinterpret_cast<const uint16_t*>(b + h.off_field_lens);
    term_keys_ = reinterpret_cast<const char*>(b + h.off_term_keys);
    term_entries_ = reinterpret_cast<const FtsTermEntry*>(b + h.off_term_entries);
    block_metas_ = reinterpret_cast<const FtsBlockMeta*>(b + h.off_block_meta);
    postings_base_ = b + h.off_postings;
    postings_bytes_ = static_cast<size_t>(h.off_positions - h.off_postings);
    positions_base_ = b + h.off_positions;
    positions_bytes_ = static_cast<size_t>(h.total_bytes - h.off_positions);
    return true;
}

int64_t FtsMmapView::find_term(std::string_view term) const {
    if (!base_ || hdr_.num_terms == 0) return -1;
    uint64_t lo = 0, hi = hdr_.num_terms;
    while (lo < hi) {
        uint64_t mid = lo + ((hi - lo) >> 1);
        std::string_view kv = term_key_sv(mid);
        if (kv < term) lo = mid + 1;
        else hi = mid;
    }
    if (lo < hdr_.num_terms && term_key_sv(lo) == term) return static_cast<int64_t>(lo);
    return -1;
}

void FtsMmapView::find_prefix_range(std::string_view prefix, uint64_t& lo_idx, uint64_t& hi_idx) const {
    lo_idx = 0;
    hi_idx = 0;
    if (!base_ || hdr_.num_terms == 0 || prefix.empty()) return;
    uint64_t lo = 0, hi = hdr_.num_terms;
    while (lo < hi) {
        uint64_t mid = lo + ((hi - lo) >> 1);
        if (term_key_sv(mid) < prefix) lo = mid + 1;
        else hi = mid;
    }
    lo_idx = lo;
    hi_idx = lo;
    while (hi_idx < hdr_.num_terms) {
        std::string_view kv = term_key_sv(hi_idx);
        if (kv.size() < prefix.size() || kv.compare(0, prefix.size(), prefix) != 0) break;
        ++hi_idx;
    }
}

int64_t FtsMmapView::dense_doc_to_encoded_rowid(
    uint32_t doc_id,
    int32_t* out_seg_pos,
    int64_t* out_local_row) const {
    if (hdr_.num_segs == 0) {
        if (out_seg_pos) *out_seg_pos = 0;
        if (out_local_row) *out_local_row = doc_id;
        return static_cast<int64_t>(doc_id);
    }
    uint64_t lo = 0, hi = hdr_.num_segs;
    int64_t d = static_cast<int64_t>(doc_id);
    while (lo + 1 < hi) {
        uint64_t mid = lo + ((hi - lo) >> 1);
        if (seg_spans_[mid].base_doc_id <= d) lo = mid;
        else hi = mid;
    }
    int64_t local_r = d - seg_spans_[lo].base_doc_id;
    if (out_seg_pos) *out_seg_pos = static_cast<int32_t>(lo);
    if (out_local_row) *out_local_row = local_r;
    return (static_cast<int64_t>(seg_spans_[lo].seg_id) << 36) | local_r;
}

namespace {

struct DecodedBlock {
    uint32_t count = 0;
    uint32_t doc_ids[kFtsBlockSize];
    uint16_t field_masks[kFtsBlockSize];
    uint32_t tfs[kFtsBlockSize][kFtsMaxFields];
};

bool decode_fts_block(
    const FtsMmapView& idx,
    const FtsTermEntry& te,
    const FtsBlockMeta& bm,
    DecodedBlock& out) {
    out.count = 0;
    if (bm.doc_count == 0 || bm.doc_count > kFtsBlockSize) return false;
    uint64_t off = te.posting_byte_off + bm.rel_posting_off;
    if (off + bm.posting_bytes > idx.postings_bytes() || bm.posting_bytes < 4U) return false;
    const uint8_t* p = idx.postings_base() + off;
    const uint8_t* end = p + bm.posting_bytes;

    uint32_t first_doc = 0;
    std::memcpy(&first_doc, p, 4);
    p += 4;
    out.doc_ids[0] = first_doc;

    uint8_t d_bits = static_cast<uint8_t>(bm.codec_flags & 0xFFU);
    uint32_t deltas[kFtsBlockSize];
    if (bm.doc_count > 1) {
        const uint8_t* next_p = nullptr;
        if (!bitunpack_u32(p, end, static_cast<size_t>(bm.doc_count - 1), d_bits, deltas, next_p)) return false;
        p = next_p;
        for (uint16_t k = 1; k < bm.doc_count; ++k) {
            out.doc_ids[k] = out.doc_ids[k - 1] + deltas[k - 1] + 1U;
        }
    }

    const uint32_t nf = idx.header().num_fields;
    for (uint16_t k = 0; k < bm.doc_count; ++k) {
        uint16_t fm = 0;
        if (nf <= 8U) {
            if (p >= end) return false;
            fm = *p++;
        } else {
            if (p + 2 > end) return false;
            fm = static_cast<uint16_t>(p[0]) | (static_cast<uint16_t>(p[1]) << 8);
            p += 2;
        }
        out.field_masks[k] = fm;
        for (uint32_t f = 0; f < nf; ++f) {
            if ((fm & (1U << f)) == 0U) {
                out.tfs[k][f] = 0U;
                continue;
            }
            uint32_t v = 0;
            if (!read_uvarint(p, end, p, v)) return false;
            out.tfs[k][f] = v + 1U;
        }
    }
    out.count = bm.doc_count;
    return true;
}

bool decode_block_positions_for_slot(
    const FtsMmapView& idx,
    const FtsBlockMeta& bm,
    const DecodedBlock& blk,
    uint32_t slot,
    int32_t field_filter,
    std::vector<uint32_t>& out_positions) {
    out_positions.clear();
    if ((idx.header().flags & kFtsFlagHasPositions) == 0U) return false;
    if (bm.pos_byte_off >= idx.positions_bytes()) return false;
    const uint8_t* p = idx.positions_base() + bm.pos_byte_off;
    const uint8_t* end = idx.positions_base() + idx.positions_bytes();
    const uint32_t nf = idx.header().num_fields;

    for (uint32_t k = 0; k <= slot && k < blk.count; ++k) {
        uint16_t fm = blk.field_masks[k];
        for (uint32_t f = 0; f < nf; ++f) {
            if ((fm & (1U << f)) == 0U) continue;
            uint32_t cnt = 0;
            if (!read_uvarint(p, end, p, cnt)) return false;
            uint32_t acc = 0;
            for (uint32_t j = 0; j < cnt; ++j) {
                uint32_t d = 0;
                if (!read_uvarint(p, end, p, d)) return false;
                acc += d;
                if (k == slot && (field_filter < 0 || static_cast<uint32_t>(field_filter) == f)) {
                    out_positions.push_back(acc);
                }
            }
        }
    }
    if (field_filter < 0 && out_positions.size() > 1) {
        std::sort(out_positions.begin(), out_positions.end());
    }
    return !out_positions.empty();
}

bool positions_satisfy_phrase(const std::vector<std::vector<uint32_t>>& term_pos, uint32_t slop) {
    if (term_pos.empty()) return false;
    for (const auto& pv : term_pos) {
        if (pv.empty()) return false;
    }
    if (term_pos.size() == 1) return true;
    for (uint32_t p0 : term_pos[0]) {
        uint32_t prev = p0;
        bool ok = true;
        for (size_t ti = 1; ti < term_pos.size(); ++ti) {
            const auto& pv = term_pos[ti];
            auto it = std::lower_bound(pv.begin(), pv.end(), prev + 1U);
            if (it == pv.end() || *it > prev + 1U + slop) {
                ok = false;
                break;
            }
            prev = *it;
        }
        if (ok) return true;
    }
    return false;
}

struct PostingCursor {
    const FtsMmapView* idx = nullptr;
    uint64_t term_idx = 0;
    uint32_t clause_id = 0;
    int32_t field_filter = -1;
    bool required = false;
    bool excluded = false;
    double idf_live = 0.0;
    double max_score = 0.0; // scaled by idf_scale for sound WAND pruning

    uint32_t cur_blk = 0;
    uint32_t end_blk = 0;
    uint32_t slot = 0;
    bool blk_loaded = false;
    uint32_t cur_doc = UINT32_MAX;
    DecodedBlock blk;

    void init(const FtsMmapView& v, uint64_t tidx, uint32_t cid, int32_t ffilt,
              bool req, bool excl, double idf_l, double idf_scale) {
        idx = &v;
        term_idx = tidx;
        clause_id = cid;
        field_filter = ffilt;
        required = req;
        excluded = excl;
        idf_live = idf_l;
        const auto& te = v.term_entries()[tidx];
        max_score = static_cast<double>(te.term_max_score) * idf_scale;
        cur_blk = te.first_block_idx;
        end_blk = te.first_block_idx + te.num_blocks;
        slot = 0;
        blk_loaded = false;
        cur_doc = UINT32_MAX;
        if (cur_blk < end_blk) {
            load_block();
        }
    }

    void load_block() {
        blk_loaded = false;
        while (cur_blk < end_blk) {
            const auto& te = idx->term_entries()[term_idx];
            const auto& bm = idx->block_metas()[cur_blk];
            if (decode_fts_block(*idx, te, bm, blk) && blk.count > 0) {
                slot = 0;
                cur_doc = blk.doc_ids[0];
                blk_loaded = true;
                return;
            }
            ++cur_blk;
        }
        cur_doc = UINT32_MAX;
    }

    double current_block_max(double idf_scale) const {
        if (cur_blk >= end_blk) return 0.0;
        return static_cast<double>(idx->block_metas()[cur_blk].block_max_score) * idf_scale;
    }

    uint32_t current_block_max_doc() const {
        if (cur_blk >= end_blk) return UINT32_MAX;
        return idx->block_metas()[cur_blk].max_doc_id;
    }

    void advance_to(uint32_t target, const std::vector<uint64_t>* allow_bits) {
        if (cur_doc == UINT32_MAX) return;
        if (cur_doc >= target) return;
        // Skip whole blocks whose max_doc_id < target (or have zero allowed docs!)
        if (!blk_loaded || target > idx->block_metas()[cur_blk].max_doc_id) {
            while (cur_blk < end_blk) {
                const auto& bm = idx->block_metas()[cur_blk];
                if (bm.max_doc_id < target) {
                    ++cur_blk;
                    blk_loaded = false;
                    continue;
                }
                if (allow_bits) {
                    uint32_t lo_est = (cur_blk > idx->term_entries()[term_idx].first_block_idx)
                                          ? (idx->block_metas()[cur_blk - 1].max_doc_id + 1U)
                                          : 0U;
                    uint32_t scan_lo = std::max(lo_est, target);
                    if (!allow_bits_any_in_range(*allow_bits, scan_lo, bm.max_doc_id)) {
                        ++cur_blk;
                        blk_loaded = false;
                        continue;
                    }
                }
                break;
            }
            if (cur_blk >= end_blk) {
                cur_doc = UINT32_MAX;
                blk_loaded = false;
                return;
            }
            if (!blk_loaded) load_block();
        }
        // Binary search within decoded block
        if (blk_loaded && cur_doc < target) {
            const uint32_t* b_beg = blk.doc_ids + slot;
            const uint32_t* b_end = blk.doc_ids + blk.count;
            const uint32_t* it = std::lower_bound(b_beg, b_end, target);
            if (it == b_end) {
                ++cur_blk;
                load_block();
                if (cur_doc < target) advance_to(target, allow_bits);
            } else {
                slot = static_cast<uint32_t>(it - blk.doc_ids);
                cur_doc = blk.doc_ids[slot];
            }
        }
    }

    double score_current(double k1, double b) const {
        if (cur_doc == UINT32_MAX || !blk_loaded) return 0.0;
        uint16_t fm = blk.field_masks[slot];
        if (field_filter >= 0) {
            if ((fm & (1U << field_filter)) == 0U) return 0.0;
            fm = static_cast<uint16_t>(1U << field_filter);
        }
        const uint32_t nf = idx->header().num_fields;
        const uint64_t base_rows = idx->header().indexed_base_rows;
        const uint16_t* flens = idx->field_lens();
        const FtsFieldMeta* fms = idx->fields();
        double pseudo_tf = 0.0;
        for (uint32_t f = 0; f < nf; ++f) {
            if ((fm & (1U << f)) == 0U) continue;
            uint32_t tf = blk.tfs[slot][f];
            if (tf == 0U) continue;
            double fl = static_cast<double>(flens[static_cast<size_t>(f) * base_rows + cur_doc]);
            double norm = 1.0 - b + b * (fl / static_cast<double>(fms[f].avg_len));
            if (norm < 1e-6) norm = 1e-6;
            pseudo_tf += static_cast<double>(fms[f].weight) * (static_cast<double>(tf) / norm);
        }
        if (pseudo_tf <= 0.0) return 0.0;
        return idf_live * (pseudo_tf * (k1 + 1.0)) / (pseudo_tf + k1);
    }
};

}  // namespace

FtsSearchResult search_fts_index(
    const FtsMmapView& idx,
    const FtsSearchOptions& opts) {
    FtsSearchResult res;
    if (!idx.is_open() || opts.top_k <= 0) return res;

    const auto& hdr = idx.header();
    const FtsTokenizer tokenizer = static_cast<FtsTokenizer>(hdr.tokenizer_id);
    const FtsStemmer stemmer = static_cast<FtsStemmer>(hdr.stemmer_id);
    const FtsStopwords stopwords = static_cast<FtsStopwords>(hdr.stopwords_id);
    const double k1 = static_cast<double>(hdr.k1);
    const double b = static_cast<double>(hdr.b);
    const uint32_t nf = hdr.num_fields;

    auto clauses = parse_fts_query(opts.query, tokenizer, stemmer, stopwords, opts.field_names);
    if (clauses.empty()) return res;

    // 1. Live N_docs calculation (accounting for tombstones + unindexed post-index/WAL delta rows)
    int64_t base_live = static_cast<int64_t>(hdr.num_docs);
    int64_t delta_live = 0;
    if (opts.live_snap) {
        base_live = std::max<int64_t>(0, opts.live_snap->base_live_rows);
        delta_live = std::max<int64_t>(0, opts.live_snap->delta_live_rows);
    }
    int64_t n_live = std::max<int64_t>(1, base_live + delta_live);
    res.total_live_docs = base_live + delta_live;

    // 2. Collect query term universe + run delta leg FIRST so delta_df is exact before base WAND
    std::unordered_map<std::string, uint64_t> delta_df;
    struct DeltaDocInfo {
        int64_t encoded_rowid = 0;
        int32_t delta_row_idx = 0;
        std::vector<uint32_t> field_len;
        // term -> per-field (tf, positions)
        std::unordered_map<std::string, std::vector<std::pair<uint32_t, std::vector<uint32_t>>>> tmap;
    };
    std::vector<DeltaDocInfo> delta_docs;

    if (opts.live_snap && opts.live_snap->delta_rows.num_rows > 0) {
        const auto& drt = opts.live_snap->delta_rows;
        size_t rid_col = drt.columns.size() - 1; // synthetic __warp_rowid__
        std::vector<FtsToken> toks;
        std::unordered_set<std::string> doc_seen_terms;
        for (int64_t r = 0; r < drt.num_rows; ++r) {
            if (opts.delta_allow_mask && static_cast<size_t>(r) < opts.delta_allow_mask->size() &&
                (*opts.delta_allow_mask)[static_cast<size_t>(r)] == 0) {
                continue;
            }
            DeltaDocInfo ddi;
            ddi.delta_row_idx = static_cast<int32_t>(r);
            std::memcpy(&ddi.encoded_rowid, drt.columns[rid_col].data.data() + static_cast<size_t>(r) * 8, 8);
            ddi.field_len.assign(nf, 0U);
            doc_seen_terms.clear();

            for (uint32_t f = 0; f < nf; ++f) {
                if (f >= opts.delta_field_cols.size() || opts.delta_field_cols[f] < 0) continue;
                int32_t ci = opts.delta_field_cols[f];
                if (static_cast<size_t>(ci) >= drt.columns.size()) continue;
                std::string txt = read_result_col_text_row(drt.columns[static_cast<size_t>(ci)], r);
                if (txt.empty()) continue;
                fts_tokenize(txt, tokenizer, stemmer, stopwords, toks);
                ddi.field_len[f] = static_cast<uint32_t>(toks.size());
                for (const auto& tk : toks) {
                    auto& vec = ddi.tmap[tk.term];
                    if (vec.empty()) vec.resize(nf);
                    ++vec[f].first;
                    vec[f].second.push_back(tk.pos);
                    if (doc_seen_terms.insert(tk.term).second) {
                        ++delta_df[tk.term];
                    }
                }
            }
            if (!ddi.tmap.empty()) delta_docs.push_back(std::move(ddi));
        }
    }

    // Helper: exact total df (base + delta) for a normalized term
    auto get_total_df = [&](std::string_view term, int64_t base_tidx) -> uint64_t {
        uint64_t df = (base_tidx >= 0) ? static_cast<uint64_t>(idx.term_entries()[static_cast<uint64_t>(base_tidx)].df) : 0ULL;
        auto it = delta_df.find(std::string(term));
        if (it != delta_df.end()) df += it->second;
        return df;
    };

    // Count positive clauses (for lex_cov_1)
    uint32_t num_pos_clauses = 0;
    for (const auto& cl : clauses) {
        if (!cl.excluded) ++num_pos_clauses;
    }

    // Top-K min-heap (worst hit at top)
    auto heap_cmp = [](const FtsHit& a, const FtsHit& b_hit) {
        if (a.bm25_score != b_hit.bm25_score) return a.bm25_score > b_hit.bm25_score;
        return a.encoded_rowid < b_hit.encoded_rowid;
    };
    std::priority_queue<FtsHit, std::vector<FtsHit>, decltype(heap_cmp)> topk(heap_cmp);
    double theta = 0.0;
    auto push_hit = [&](const FtsHit& h) {
        if (h.bm25_score <= 0.0) return;
        if (static_cast<int32_t>(topk.size()) < opts.top_k) {
            topk.push(h);
            if (static_cast<int32_t>(topk.size()) == opts.top_k) theta = topk.top().bm25_score;
        } else if (h.bm25_score > topk.top().bm25_score ||
                   (h.bm25_score == topk.top().bm25_score && h.encoded_rowid < topk.top().encoded_rowid)) {
            topk.pop();
            topk.push(h);
            theta = topk.top().bm25_score;
        }
    };

    // 3. Score delta docs FIRST to seed WAND threshold theta!
    for (const auto& dd : delta_docs) {
        double score = 0.0;
        uint32_t matched_pos = 0;
        bool failed_req_or_excl = false;
        for (const auto& cl : clauses) {
            bool cl_matched = false;
            double cl_score = 0.0;
            if (cl.kind == QueryClause::Kind::Prefix) {
                for (const auto& kv : dd.tmap) {
                    if (kv.first.size() < cl.raw_term.size() ||
                        kv.first.compare(0, cl.raw_term.size(), cl.raw_term) != 0) continue;
                    double pseudo_tf = 0.0;
                    for (uint32_t f = 0; f < nf; ++f) {
                        if (cl.field_filter >= 0 && static_cast<uint32_t>(cl.field_filter) != f) continue;
                        uint32_t tf = kv.second[f].first;
                        if (tf == 0U) continue;
                        double norm = 1.0 - b + b * (static_cast<double>(dd.field_len[f]) /
                                                     static_cast<double>(idx.fields()[f].avg_len));
                        if (norm < 1e-6) norm = 1e-6;
                        pseudo_tf += static_cast<double>(idx.fields()[f].weight) * (static_cast<double>(tf) / norm);
                    }
                    if (pseudo_tf > 0.0) {
                        cl_matched = true;
                        int64_t tidx = idx.find_term(kv.first);
                        double idf = bm25_idf(n_live, get_total_df(kv.first, tidx));
                        cl_score += idf * (pseudo_tf * (k1 + 1.0)) / (pseudo_tf + k1);
                    }
                }
            } else if (cl.kind == QueryClause::Kind::Phrase) {
                std::vector<std::vector<uint32_t>> tpos(cl.terms.size());
                bool all_present = true;
                double pscore = 0.0;
                for (size_t ti = 0; ti < cl.terms.size(); ++ti) {
                    auto it = dd.tmap.find(cl.terms[ti]);
                    if (it == dd.tmap.end()) { all_present = false; break; }
                    double pseudo_tf = 0.0;
                    for (uint32_t f = 0; f < nf; ++f) {
                        if (cl.field_filter >= 0 && static_cast<uint32_t>(cl.field_filter) != f) continue;
                        uint32_t tf = it->second[f].first;
                        if (tf == 0U) continue;
                        for (uint32_t pv : it->second[f].second) tpos[ti].push_back(pv);
                        double norm = 1.0 - b + b * (static_cast<double>(dd.field_len[f]) /
                                                     static_cast<double>(idx.fields()[f].avg_len));
                        if (norm < 1e-6) norm = 1e-6;
                        pseudo_tf += static_cast<double>(idx.fields()[f].weight) * (static_cast<double>(tf) / norm);
                    }
                    if (pseudo_tf <= 0.0) { all_present = false; break; }
                    std::sort(tpos[ti].begin(), tpos[ti].end());
                    int64_t tidx = idx.find_term(cl.terms[ti]);
                    double idf = bm25_idf(n_live, get_total_df(cl.terms[ti], tidx));
                    pscore += idf * (pseudo_tf * (k1 + 1.0)) / (pseudo_tf + k1);
                }
                if (all_present && positions_satisfy_phrase(tpos, cl.phrase_slop)) {
                    cl_matched = true;
                    cl_score = pscore;
                }
            } else {
                auto it = dd.tmap.find(cl.terms[0]);
                if (it != dd.tmap.end()) {
                    double pseudo_tf = 0.0;
                    for (uint32_t f = 0; f < nf; ++f) {
                        if (cl.field_filter >= 0 && static_cast<uint32_t>(cl.field_filter) != f) continue;
                        uint32_t tf = it->second[f].first;
                        if (tf == 0U) continue;
                        double norm = 1.0 - b + b * (static_cast<double>(dd.field_len[f]) /
                                                     static_cast<double>(idx.fields()[f].avg_len));
                        if (norm < 1e-6) norm = 1e-6;
                        pseudo_tf += static_cast<double>(idx.fields()[f].weight) * (static_cast<double>(tf) / norm);
                    }
                    if (pseudo_tf > 0.0) {
                        cl_matched = true;
                        int64_t tidx = idx.find_term(cl.terms[0]);
                        double idf = bm25_idf(n_live, get_total_df(cl.terms[0], tidx));
                        cl_score = idf * (pseudo_tf * (k1 + 1.0)) / (pseudo_tf + k1);
                    }
                }
            }

            if (cl.excluded) {
                if (cl_matched) { failed_req_or_excl = true; break; }
            } else {
                if (cl.required && !cl_matched) { failed_req_or_excl = true; break; }
                if (cl_matched) {
                    score += cl_score;
                    ++matched_pos;
                }
            }
        }
        if (!failed_req_or_excl && score > 0.0) {
            FtsHit h;
            h.encoded_rowid = dd.encoded_rowid;
            h.bm25_score = score;
            h.base_doc_id = -1;
            h.delta_row_idx = dd.delta_row_idx;
            h.matched_clauses = matched_pos;
            h.total_clauses = num_pos_clauses;
            push_hit(h);
        }
    }

    // 4. Build base posting cursors for Block-Max WAND
    std::vector<PostingCursor> pos_cursors;
    std::vector<double> pos_idf_scales;
    std::vector<PostingCursor> excl_cursors;
    struct PhraseCheck {
        uint32_t clause_id = 0;
        int32_t field_filter = -1;
        uint32_t slop = 0;
        std::vector<size_t> cursor_indices; // indices into pos_cursors
    };
    std::vector<PhraseCheck> phrase_checks;
    std::vector<uint32_t> required_clause_ids;
    bool impossible_base = false;

    for (size_t ci = 0; ci < clauses.size(); ++ci) {
        const auto& cl = clauses[ci];
        if (cl.required && !cl.excluded) required_clause_ids.push_back(static_cast<uint32_t>(ci));

        auto add_term_cursor = [&](uint64_t tidx, bool is_excl, bool is_req) -> size_t {
            uint64_t df_base = idx.term_entries()[tidx].df;
            double idf_b = bm25_idf(static_cast<int64_t>(hdr.num_docs), df_base);
            uint64_t df_tot = get_total_df(idx.term_key_sv(tidx), static_cast<int64_t>(tidx));
            double idf_l = bm25_idf(n_live, df_tot);
            double idf_scale = std::max(1.0, idf_l / std::max(idf_b, 1e-6));
            PostingCursor cur;
            cur.init(idx, tidx, static_cast<uint32_t>(ci), cl.field_filter, is_req, is_excl, idf_l, idf_scale);
            if (is_excl) {
                excl_cursors.push_back(std::move(cur));
                return excl_cursors.size() - 1;
            }
            pos_cursors.push_back(std::move(cur));
            pos_idf_scales.push_back(idf_scale);
            return pos_cursors.size() - 1;
        };

        if (cl.kind == QueryClause::Kind::Prefix && opts.allow_prefix_expansion) {
            uint64_t lo = 0, hi = 0;
            idx.find_prefix_range(cl.raw_term, lo, hi);
            std::vector<std::pair<float, uint64_t>> cands;
            for (uint64_t tidx = lo; tidx < hi; ++tidx) {
                cands.emplace_back(idx.term_entries()[tidx].term_max_score, tidx);
            }
            if (cands.size() > 64) {
                std::partial_sort(cands.begin(), cands.begin() + 64, cands.end(),
                                  [](const auto& a, const auto& b2) { return a.first > b2.first; });
                cands.resize(64);
            }
            if (cands.empty() && cl.required && !cl.excluded) { impossible_base = true; break; }
            for (const auto& cp : cands) add_term_cursor(cp.second, cl.excluded, false);
        } else if (cl.kind == QueryClause::Kind::Phrase) {
            PhraseCheck pc;
            pc.clause_id = static_cast<uint32_t>(ci);
            pc.field_filter = cl.field_filter;
            pc.slop = cl.phrase_slop;
            bool missing = false;
            for (const auto& t : cl.terms) {
                int64_t tidx = idx.find_term(t);
                if (tidx < 0) { missing = true; break; }
                size_t c_idx = add_term_cursor(static_cast<uint64_t>(tidx), cl.excluded, cl.required && !cl.excluded);
                if (!cl.excluded) pc.cursor_indices.push_back(c_idx);
            }
            if (missing) {
                if (cl.required && !cl.excluded) { impossible_base = true; break; }
            } else if (!cl.excluded) {
                phrase_checks.push_back(std::move(pc));
            }
        } else {
            int64_t tidx = idx.find_term(cl.terms[0]);
            if (tidx < 0) {
                if (cl.required && !cl.excluded) { impossible_base = true; break; }
            } else {
                add_term_cursor(static_cast<uint64_t>(tidx), cl.excluded, cl.required && !cl.excluded);
            }
        }
    }

    // Helper: check effective_tombstone for dense base doc_id
    auto is_base_doc_dead = [&](uint32_t doc_id) -> bool {
        if (!opts.live_snap || opts.live_snap->seg_effective_tombstones.empty()) return false;
        int32_t seg_pos = 0;
        int64_t local_row = 0;
        idx.dense_doc_to_encoded_rowid(doc_id, &seg_pos, &local_row);
        if (seg_pos >= 0 && static_cast<size_t>(seg_pos) < opts.live_snap->seg_effective_tombstones.size()) {
            const auto& bm = opts.live_snap->seg_effective_tombstones[static_cast<size_t>(seg_pos)];
            if (!bm.empty() && bm_get(bm, static_cast<uint64_t>(local_row))) return true;
        }
        return false;
    };

    // 5. Block-Max WAND loop over base postings
    if (!impossible_base && !pos_cursors.empty()) {
        std::vector<size_t> order(pos_cursors.size());
        for (size_t i = 0; i < order.size(); ++i) order[i] = i;
        std::vector<uint8_t> clause_hit(clauses.size(), 0);

        while (true) {
            // Sort active cursor indices by current doc_id ascending
            std::sort(order.begin(), order.end(), [&](size_t a, size_t b_i) {
                return pos_cursors[a].cur_doc < pos_cursors[b_i].cur_doc;
            });
            // Drop exhausted cursors from consideration
            size_t active = 0;
            while (active < order.size() && pos_cursors[order[active]].cur_doc != UINT32_MAX) ++active;
            if (active == 0) break;

            // Find WAND pivot where cumulative max_score exceeds current threshold theta
            double ub_sum = 0.0;
            size_t pivot_pos = active;
            for (size_t i = 0; i < active; ++i) {
                ub_sum += pos_cursors[order[i]].max_score;
                if (ub_sum > theta || static_cast<int32_t>(topk.size()) < opts.top_k) {
                    pivot_pos = i;
                    break;
                }
            }
            if (pivot_pos == active) break; // No remaining doc can beat theta!

            uint32_t pivot_doc = pos_cursors[order[pivot_pos]].cur_doc;
            // Extend pivot_pos to include all cursors currently positioned at pivot_doc
            while (pivot_pos + 1 < active && pos_cursors[order[pivot_pos + 1]].cur_doc == pivot_doc) {
                ++pivot_pos;
            }

            if (pos_cursors[order[0]].cur_doc == pivot_doc) {
                // Pre-check block-level upper bound before full evaluation
                double blk_ub = 0.0;
                for (size_t i = 0; i <= pivot_pos; ++i) {
                    size_t ci = order[i];
                    blk_ub += pos_cursors[ci].current_block_max(pos_idf_scales[ci]);
                }
                bool allowed = (!opts.base_allow_bits || bm_get(*opts.base_allow_bits, pivot_doc));
                if (allowed && (blk_ub > theta || static_cast<int32_t>(topk.size()) < opts.top_k) &&
                    !is_base_doc_dead(pivot_doc)) {
                    // Check excluded terms
                    bool is_excl = false;
                    for (auto& ec : excl_cursors) {
                        ec.advance_to(pivot_doc, nullptr);
                        if (ec.cur_doc == pivot_doc) {
                            if (ec.score_current(k1, b) > 0.0) { is_excl = true; break; }
                        }
                    }

                    if (!is_excl) {
                        std::fill(clause_hit.begin(), clause_hit.end(), 0);
                        double total_score = 0.0;
                        for (size_t i = 0; i <= pivot_pos; ++i) {
                            const auto& c = pos_cursors[order[i]];
                            double sc = c.score_current(k1, b);
                            if (sc > 0.0) {
                                total_score += sc;
                                clause_hit[c.clause_id] = 1;
                            }
                        }

                        // Verify phrase/proximity constraints if present
                        bool ok_phrases = true;
                        for (const auto& pc : phrase_checks) {
                            bool all_at_doc = true;
                            for (size_t c_idx : pc.cursor_indices) {
                                if (pos_cursors[c_idx].cur_doc != pivot_doc) {
                                    all_at_doc = false;
                                    break;
                                }
                            }
                            if (!all_at_doc) {
                                clause_hit[pc.clause_id] = 0;
                                ok_phrases = false;
                                break;
                            }
                            if ((hdr.flags & kFtsFlagHasPositions) != 0U) {
                                std::vector<std::vector<uint32_t>> tpos(pc.cursor_indices.size());
                                for (size_t ti = 0; ti < pc.cursor_indices.size(); ++ti) {
                                    const auto& c = pos_cursors[pc.cursor_indices[ti]];
                                    const auto& bm = idx.block_metas()[c.cur_blk];
                                    decode_block_positions_for_slot(idx, bm, c.blk, c.slot, pc.field_filter, tpos[ti]);
                                }
                                if (!positions_satisfy_phrase(tpos, pc.slop)) {
                                    clause_hit[pc.clause_id] = 0;
                                    ok_phrases = false;
                                    break;
                                }
                            }
                        }

                        bool ok_req = ok_phrases;
                        if (ok_req) {
                            for (uint32_t rcid : required_clause_ids) {
                                if (clause_hit[rcid] == 0) { ok_req = false; break; }
                            }
                        }

                        if (ok_req && total_score > 0.0) {
                            uint32_t matched_pos = 0;
                            for (size_t ci = 0; ci < clauses.size(); ++ci) {
                                if (!clauses[ci].excluded && clause_hit[ci] != 0) ++matched_pos;
                            }
                            FtsHit h;
                            h.encoded_rowid = idx.dense_doc_to_encoded_rowid(pivot_doc);
                            h.bm25_score = total_score;
                            h.base_doc_id = static_cast<int32_t>(pivot_doc);
                            h.delta_row_idx = -1;
                            h.matched_clauses = matched_pos;
                            h.total_clauses = num_pos_clauses;
                            push_hit(h);
                        }
                    }
                }
                // Advance all cursors positioned at pivot_doc
                uint32_t next_target = pivot_doc + 1U;
                for (size_t i = 0; i <= pivot_pos; ++i) {
                    pos_cursors[order[i]].advance_to(next_target, opts.base_allow_bits);
                }
            } else {
                // Block-max skip check before advancing leading cursor to pivot_doc
                double blk_ub = 0.0;
                uint32_t min_blk_end = UINT32_MAX;
                for (size_t i = 0; i <= pivot_pos; ++i) {
                    size_t ci = order[i];
                    blk_ub += pos_cursors[ci].current_block_max(pos_idf_scales[ci]);
                    uint32_t be = pos_cursors[ci].current_block_max_doc();
                    if (be < min_blk_end) min_blk_end = be;
                }
                if (blk_ub <= theta && static_cast<int32_t>(topk.size()) >= opts.top_k && min_blk_end < UINT32_MAX) {
                    uint32_t skip_to = std::max(pivot_doc, min_blk_end + 1U);
                    pos_cursors[order[0]].advance_to(skip_to, opts.base_allow_bits);
                } else {
                    pos_cursors[order[0]].advance_to(pivot_doc, opts.base_allow_bits);
                }
            }
        }
    }

    // Extract sorted descending hits
    res.hits.reserve(topk.size());
    while (!topk.empty()) {
        res.hits.push_back(topk.top());
        topk.pop();
    }
    std::sort(res.hits.begin(), res.hits.end(), [](const FtsHit& a, const FtsHit& b_hit) {
        if (a.bm25_score != b_hit.bm25_score) return a.bm25_score > b_hit.bm25_score;
        return a.encoded_rowid < b_hit.encoded_rowid;
    });

    if (res.hits.size() == 1) {
        res.bm25_margin = 1.0;
        res.lex_cov_1 = (num_pos_clauses > 0)
                            ? (static_cast<double>(res.hits[0].matched_clauses) / static_cast<double>(num_pos_clauses))
                            : 0.0;
    } else if (res.hits.size() >= 2) {
        double s1 = res.hits[0].bm25_score;
        double s2 = res.hits[1].bm25_score;
        res.bm25_margin = (s1 > 1e-9) ? ((s1 - s2) / s1) : 0.0;
        res.lex_cov_1 = (num_pos_clauses > 0)
                            ? (static_cast<double>(res.hits[0].matched_clauses) / static_cast<double>(num_pos_clauses))
                            : 0.0;
    }
    return res;
}

double fts_score_single_doc_fields(
    const FtsMmapView& idx,
    const std::vector<std::string_view>& field_texts,
    std::string_view query,
    const std::vector<std::string>& field_names,
    int64_t n_live_docs) {
    if (!idx.is_open() || query.empty()) return 0.0;
    const auto& hdr = idx.header();
    const uint32_t nf = hdr.num_fields;
    const FtsTokenizer tokenizer = static_cast<FtsTokenizer>(hdr.tokenizer_id);
    const FtsStemmer stemmer = static_cast<FtsStemmer>(hdr.stemmer_id);
    const FtsStopwords stopwords = static_cast<FtsStopwords>(hdr.stopwords_id);
    const double k1 = static_cast<double>(hdr.k1);
    const double b = static_cast<double>(hdr.b);

    auto clauses = parse_fts_query(query, tokenizer, stemmer, stopwords, field_names);
    if (clauses.empty()) return 0.0;

    std::vector<uint32_t> flens(nf, 0U);
    std::unordered_map<std::string, std::vector<uint32_t>> tf_map;
    std::vector<FtsToken> toks;
    for (uint32_t f = 0; f < nf && f < field_texts.size(); ++f) {
        if (field_texts[f].empty()) continue;
        fts_tokenize(field_texts[f], tokenizer, stemmer, stopwords, toks);
        flens[f] = static_cast<uint32_t>(toks.size());
        for (const auto& tk : toks) {
            auto& vec = tf_map[tk.term];
            if (vec.empty()) vec.assign(nf, 0U);
            ++vec[f];
        }
    }

    int64_t n_docs = std::max<int64_t>(1, n_live_docs);
    double total = 0.0;
    for (const auto& cl : clauses) {
        if (cl.excluded) continue;
        for (const auto& t : cl.terms) {
            auto it = tf_map.find(t);
            if (it == tf_map.end()) continue;
            double pseudo_tf = 0.0;
            for (uint32_t f = 0; f < nf; ++f) {
                if (cl.field_filter >= 0 && static_cast<uint32_t>(cl.field_filter) != f) continue;
                uint32_t tf = it->second[f];
                if (tf == 0U) continue;
                double norm = 1.0 - b + b * (static_cast<double>(flens[f]) / static_cast<double>(idx.fields()[f].avg_len));
                if (norm < 1e-6) norm = 1e-6;
                pseudo_tf += static_cast<double>(idx.fields()[f].weight) * (static_cast<double>(tf) / norm);
            }
            if (pseudo_tf > 0.0) {
                int64_t tidx = idx.find_term(t);
                uint64_t df = (tidx >= 0) ? static_cast<uint64_t>(idx.term_entries()[static_cast<uint64_t>(tidx)].df) : 1ULL;
                double idf = bm25_idf(n_docs, df);
                total += idf * (pseudo_tf * (k1 + 1.0)) / (pseudo_tf + k1);
            }
        }
    }
    return total;
}

std::string fts_extract_snippet(
    std::string_view text,
    std::string_view query,
    FtsTokenizer tokenizer,
    FtsStemmer stemmer,
    FtsStopwords stopwords,
    int32_t max_chars) {
    if (text.empty() || max_chars <= 0) return {};
    size_t win_bytes = static_cast<size_t>(max_chars);
    if (text.size() <= win_bytes) return std::string(text);

    // Collect normalized query term set
    std::vector<FtsToken> qtoks;
    fts_tokenize(query, tokenizer, stemmer, stopwords, qtoks);
    std::unordered_set<std::string> qset;
    for (const auto& t : qtoks) qset.insert(t.term);

    if (qset.empty()) {
        size_t lo = 0, hi = 0;
        utf8_left_bounds(text.data(), text.size(), max_chars, lo, hi);
        return std::string(text.substr(lo, hi - lo));
    }

    // Locate byte positions of matching words in text
    struct MatchPos {
        size_t byte_off;
        std::string term;
    };
    std::vector<MatchPos> matches;
    const char* p = text.data();
    const size_t n = text.size();
    std::vector<FtsToken> wtoks;
    size_t i = 0;
    while (i < n) {
        while (i < n && std::isspace(static_cast<unsigned char>(p[i]))) ++i;
        size_t s = i;
        while (i < n && !std::isspace(static_cast<unsigned char>(p[i]))) ++i;
        if (i > s) {
            fts_tokenize(std::string_view(p + s, i - s), tokenizer, stemmer, stopwords, wtoks);
            for (const auto& wt : wtoks) {
                if (qset.contains(wt.term)) {
                    matches.push_back({s, wt.term});
                    break;
                }
            }
        }
    }

    if (matches.empty()) {
        size_t lo = 0, hi = 0;
        utf8_left_bounds(text.data(), text.size(), max_chars, lo, hi);
        return std::string(text.substr(lo, hi - lo));
    }

    // Sliding window over match byte offsets maximizing 4 * unique_terms + total_hits
    size_t best_start = matches[0].byte_off;
    int32_t best_score = -1;
    std::unordered_map<std::string, int32_t> counts;
    int32_t uniq = 0;
    int32_t total_hits = 0;
    size_t r = 0;
    for (size_t l = 0; l < matches.size(); ++l) {
        while (r < matches.size() && matches[r].byte_off - matches[l].byte_off <= win_bytes) {
            if (++counts[matches[r].term] == 1) ++uniq;
            ++total_hits;
            ++r;
        }
        int32_t sc = uniq * 4 + total_hits;
        if (sc > best_score) {
            best_score = sc;
            best_start = matches[l].byte_off;
        }
        if (--counts[matches[l].term] == 0) --uniq;
        --total_hits;
    }

    // Back up ~24 bytes for leading context and snap to UTF-8 codepoint + word boundary
    size_t s_off = (best_start > 24) ? (best_start - 24) : 0;
    while (s_off > 0 && (static_cast<unsigned char>(p[s_off]) & 0xC0U) == 0x80U) --s_off;
    if (s_off > 0) {
        size_t orig_s = s_off;
        while (s_off < best_start && !std::isspace(static_cast<unsigned char>(p[s_off]))) ++s_off;
        while (s_off < best_start && std::isspace(static_cast<unsigned char>(p[s_off]))) ++s_off;
        if (s_off >= best_start) s_off = orig_s;
    }

    size_t lo_rel = 0, hi_rel = 0;
    utf8_left_bounds(p + s_off, n - s_off, max_chars, lo_rel, hi_rel);
    size_t e_off = s_off + hi_rel;
    if (e_off < n) {
        size_t back = e_off;
        while (back > s_off + 32 && !std::isspace(static_cast<unsigned char>(p[back]))) --back;
        if (back > s_off + 32) e_off = back;
    }
    return std::string(p + s_off, e_off - s_off);
}

}  // namespace warpdb
