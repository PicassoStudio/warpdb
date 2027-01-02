#include "warpdb/parser.hpp"

#include <cctype>
#include <cerrno>
#include <cstdlib>
#include <limits>
#include <stdexcept>
#include <vector>

#include "warpdb/types.hpp"

namespace warpdb {

namespace {

enum class TokKind {
    Eof,
    Ident,
    QuotedIdent,
    IntLit,
    FloatLit,
    StrLit,
    DollarBody, // $$ ... $$
    Param,      // $1, $2
    LParen,
    RParen,
    Comma,
    Dot,
    Semicolon,
    Star,
    Plus,
    Minus,
    Slash,
    Percent,
    Eq,
    Neq,
    Lt,
    Le,
    Gt,
    Ge,
    Concat,     // ||
    DoubleColon,// ::
    Arrow,      // ->
    DoubleArrow,// ->>
    Tilde,      // ~
    NotTilde,   // !~
    TildeStar,  // ~*
    NotTildeStar,// !~*
    LtLt,       // <<
    LtLtEq,     // <<=
    GtGt,       // >>
    GtGtEq,     // >>=
    LBracket,   // [
    RBracket,   // ]
    LBrace,     // {
    RBrace,     // }
    Colon,      // :
    ColonEq,    // :=
    FatArrow,   // =>
    Question,   // ?
    AtGt,       // @>
    LtAt,       // <@
    AmpAmp,     // &&
};

struct Token {
    TokKind kind = TokKind::Eof;
    std::string text;
    std::string upper;
    int line = 1;
    int col = 1;
    size_t start_off = 0;
    size_t end_off = 0;
};

class Lexer {
public:
    explicit Lexer(std::string_view src) : s_(src) {}

    std::vector<Token> tokenize() {
        std::vector<Token> toks;
        while (pos_ < s_.size()) {
            skip_ws_and_comments();
            if (pos_ >= s_.size()) break;
            int ln = line_, cl = col_;
            size_t t0 = pos_;
            auto push_tok = [&](TokKind k, std::string txt, std::string up) {
                toks.push_back({k, std::move(txt), std::move(up), ln, cl, t0, pos_});
            };
            char c = s_[pos_];

            if (c == '(') { adv(); push_tok(TokKind::LParen, "(", "("); continue; }
            if (c == ')') { adv(); push_tok(TokKind::RParen, ")", ")"); continue; }
            if (c == '[') { adv(); push_tok(TokKind::LBracket, "[", "["); continue; }
            if (c == ']') { adv(); push_tok(TokKind::RBracket, "]", "]"); continue; }
            if (c == '{') { adv(); push_tok(TokKind::LBrace, "{", "{"); continue; }
            if (c == '}') { adv(); push_tok(TokKind::RBrace, "}", "}"); continue; }
            if (c == ',') { adv(); push_tok(TokKind::Comma, ",", ","); continue; }
            if (c == '.') { adv(); push_tok(TokKind::Dot, ".", "."); continue; }
            if (c == ';') { adv(); push_tok(TokKind::Semicolon, ";", ";"); continue; }
            if (c == '*') { adv(); push_tok(TokKind::Star, "*", "*"); continue; }
            if (c == '+') { adv(); push_tok(TokKind::Plus, "+", "+"); continue; }
            if (c == '-') {
                if (peek(1) == '>') {
                    if (peek(2) == '>') { adv(); adv(); adv(); push_tok(TokKind::DoubleArrow, "->>", "->>"); continue; }
                    adv(); adv(); push_tok(TokKind::Arrow, "->", "->"); continue;
                }
                adv(); push_tok(TokKind::Minus, "-", "-"); continue;
            }
            if (c == '/') { adv(); push_tok(TokKind::Slash, "/", "/"); continue; }
            if (c == '%') { adv(); push_tok(TokKind::Percent, "%", "%"); continue; }
            if (c == '=') {
                if (peek(1) == '>') { adv(); adv(); push_tok(TokKind::FatArrow, "=>", "=>"); continue; }
                adv(); push_tok(TokKind::Eq, "=", "="); continue;
            }
            if (c == '!' && peek(1) == '=') { adv(); adv(); push_tok(TokKind::Neq, "!=", "!="); continue; }
            if (c == '!' && peek(1) == '~') {
                if (peek(2) == '*') { adv(); adv(); adv(); push_tok(TokKind::NotTildeStar, "!~*", "!~*"); continue; }
                adv(); adv(); push_tok(TokKind::NotTilde, "!~", "!~"); continue;
            }
            if (c == '~') {
                if (peek(1) == '*') { adv(); adv(); push_tok(TokKind::TildeStar, "~*", "~*"); continue; }
                adv(); push_tok(TokKind::Tilde, "~", "~"); continue;
            }
            if (c == '<') {
                if (peek(1) == '<') {
                    if (peek(2) == '=') { adv(); adv(); adv(); push_tok(TokKind::LtLtEq, "<<=", "<<="); continue; }
                    adv(); adv(); push_tok(TokKind::LtLt, "<<", "<<"); continue;
                }
                if (peek(1) == '=') { adv(); adv(); push_tok(TokKind::Le, "<=", "<="); continue; }
                if (peek(1) == '>') { adv(); adv(); push_tok(TokKind::Neq, "<>", "<>"); continue; }
                if (peek(1) == '@') { adv(); adv(); push_tok(TokKind::LtAt, "<@", "<@"); continue; }
                adv(); push_tok(TokKind::Lt, "<", "<"); continue;
            }
            if (c == '@') {
                if (peek(1) == '>') { adv(); adv(); push_tok(TokKind::AtGt, "@>", "@>"); continue; }
            }
            if (c == '&' && peek(1) == '&') { adv(); adv(); push_tok(TokKind::AmpAmp, "&&", "&&"); continue; }
            if (c == '?') { adv(); push_tok(TokKind::Question, "?", "?"); continue; }
            if (c == '>') {
                if (peek(1) == '>') {
                    if (peek(2) == '=') { adv(); adv(); adv(); push_tok(TokKind::GtGtEq, ">>=", ">>="); continue; }
                    adv(); adv(); push_tok(TokKind::GtGt, ">>", ">>"); continue;
                }
                if (peek(1) == '=') { adv(); adv(); push_tok(TokKind::Ge, ">=", ">="); continue; }
                adv(); push_tok(TokKind::Gt, ">", ">"); continue;
            }
            if (c == '|' && peek(1) == '|') { adv(); adv(); push_tok(TokKind::Concat, "||", "||"); continue; }
            if (c == ':') {
                if (peek(1) == ':') { adv(); adv(); push_tok(TokKind::DoubleColon, "::", "::"); continue; }
                if (peek(1) == '=') { adv(); adv(); push_tok(TokKind::ColonEq, ":=", ":="); continue; }
                adv(); push_tok(TokKind::Colon, ":", ":"); continue;
            }

            if (c == '$') {
                if (peek(1) == '$') {
                    adv(); adv();
                    size_t start = pos_;
                    while (pos_ + 1 < s_.size() && !(s_[pos_] == '$' && s_[pos_ + 1] == '$')) adv();
                    if (pos_ + 1 >= s_.size()) err(ln, cl, "Unterminated $$ ... $$ body");
                    std::string body(s_.substr(start, pos_ - start));
                    adv(); adv();
                    push_tok(TokKind::DollarBody, body, body);
                    continue;
                }
                if (std::isdigit(static_cast<unsigned char>(peek(1)))) {
                    adv();
                    std::string num;
                    while (pos_ < s_.size() && std::isdigit(static_cast<unsigned char>(s_[pos_]))) num.push_back(adv());
                    push_tok(TokKind::Param, num, num);
                    continue;
                }
            }

            if (c == '\'') {
                adv();
                std::string str;
                bool closed = false;
                while (pos_ < s_.size()) {
                    char ch = adv();
                    if (ch == '\'') {
                        if (pos_ < s_.size() && s_[pos_] == '\'') { str.push_back(adv()); continue; }
                        closed = true;
                        break;
                    }
                    str.push_back(ch);
                }
                if (!closed) err(ln, cl, "Unterminated string literal");
                push_tok(TokKind::StrLit, str, str);
                continue;
            }

            if (c == '"') {
                adv();
                std::string id;
                bool closed = false;
                while (pos_ < s_.size()) {
                    char ch = adv();
                    if (ch == '"') {
                        if (pos_ < s_.size() && s_[pos_] == '"') { id.push_back(adv()); continue; }
                        closed = true;
                        break;
                    }
                    id.push_back(ch);
                }
                if (!closed) err(ln, cl, "Unterminated quoted identifier");
                push_tok(TokKind::QuotedIdent, id, to_upper(id));
                continue;
            }

            if (std::isdigit(static_cast<unsigned char>(c))) {
                std::string num;
                bool is_flt = false;
                while (pos_ < s_.size() && std::isdigit(static_cast<unsigned char>(s_[pos_]))) num.push_back(adv());
                if (pos_ < s_.size() && s_[pos_] == '.' && std::isdigit(static_cast<unsigned char>(peek(1)))) {
                    is_flt = true;
                    num.push_back(adv());
                    while (pos_ < s_.size() && std::isdigit(static_cast<unsigned char>(s_[pos_]))) num.push_back(adv());
                }
                if (pos_ < s_.size() && (s_[pos_] == 'e' || s_[pos_] == 'E')) {
                    is_flt = true;
                    num.push_back(adv());
                    if (pos_ < s_.size() && (s_[pos_] == '+' || s_[pos_] == '-')) num.push_back(adv());
                    bool has_exp_digits = false;
                    while (pos_ < s_.size() && std::isdigit(static_cast<unsigned char>(s_[pos_]))) {
                        has_exp_digits = true;
                        num.push_back(adv());
                    }
                    if (!has_exp_digits) err(ln, cl, "Expected exponent digits in numeric literal");
                }
                push_tok(is_flt ? TokKind::FloatLit : TokKind::IntLit, num, num);
                continue;
            }

            if (std::isalpha(static_cast<unsigned char>(c)) || c == '_') {
                std::string id;
                while (pos_ < s_.size() && (std::isalnum(static_cast<unsigned char>(s_[pos_])) || s_[pos_] == '_')) {
                    id.push_back(adv());
                }
                push_tok(TokKind::Ident, id, to_upper(id));
                continue;
            }

            err(ln, cl, std::string("Unexpected character in SQL: '") + c + "'");
        }
        toks.push_back({TokKind::Eof, "", "", line_, col_, pos_, pos_});
        return toks;
    }

private:
    std::string_view s_;
    size_t pos_ = 0;
    int line_ = 1;
    int col_ = 1;

    char peek(size_t off = 0) const { return (pos_ + off < s_.size()) ? s_[pos_ + off] : '\0'; }
    char adv() {
        char c = s_[pos_++];
        if (c == '\n') { ++line_; col_ = 1; } else { ++col_; }
        return c;
    }
    void skip_ws_and_comments() {
        for (;;) {
            while (pos_ < s_.size() && std::isspace(static_cast<unsigned char>(s_[pos_]))) adv();
            if (peek(0) == '-' && peek(1) == '-') {
                while (pos_ < s_.size() && s_[pos_] != '\n') adv();
                continue;
            }
            if (peek(0) == '/' && peek(1) == '*') {
                int sln = line_, scl = col_;
                adv(); adv();
                while (pos_ + 1 < s_.size() && !(s_[pos_] == '*' && s_[pos_ + 1] == '/')) adv();
                if (pos_ + 1 < s_.size()) { adv(); adv(); }
                else { err(sln, scl, "Unterminated block comment"); }
                continue;
            }
            break;
        }
    }
    [[noreturn]] static void err(int ln, int cl, const std::string& msg) {
        throw std::runtime_error("SQL syntax error at " + std::to_string(ln) + ":" + std::to_string(cl) + ": " + msg);
    }
};

class Parser {
public:
    static constexpr int kMaxSqlDepth = 256;
    struct DepthGuard {
        int& d;
        explicit DepthGuard(int& depth, const Token& tok) : d(depth) {
            if (++d > kMaxSqlDepth) {
                --d;
                throw std::runtime_error(
                    "SQL syntax error at " + std::to_string(tok.line) + ":" + std::to_string(tok.col) +
                    ": maximum SQL nesting depth (256) exceeded");
            }
        }
        ~DepthGuard() { --d; }
    };

    explicit Parser(std::vector<Token> toks, std::string_view raw_sql = "") : toks_(std::move(toks)), raw_sql_(raw_sql) {}

    ParsedStmt parse_stmt() {
        ParsedStmt out;
        if (match_kw("EXPLAIN")) {
            if (match_kw("ANALYZE")) out.kind = ParsedStmt::Kind::ExplainAnalyze;
            else out.kind = ParsedStmt::Kind::Explain;
            out.query = parse_query();
            match(TokKind::Semicolon);
            expect(TokKind::Eof);
            return out;
        }
        if (check_kw("SHOW")) {
            next();
            expect_kw("TABLES");
            out.kind = ParsedStmt::Kind::ShowTables;
            match(TokKind::Semicolon);
            expect(TokKind::Eof);
            return out;
        }
        if (check_kw("DESCRIBE") || check_kw("DESC")) {
            next();
            out.kind = ParsedStmt::Kind::DescribeTable;
            out.target_name = parse_ident_name();
            match(TokKind::Semicolon);
            expect(TokKind::Eof);
            return out;
        }
        if (check_kw("SUMMARIZE")) {
            next();
            out.kind = ParsedStmt::Kind::Summarize;
            if (match(TokKind::LParen)) {
                out.query = parse_query();
                expect(TokKind::RParen, "')'");
            } else if (check_kw("SELECT") || check_kw("WITH") || check_kw("VALUES")) {
                out.query = parse_query();
            } else if (check(TokKind::StrLit) ||
                       ((check_kw("READ_PARQUET") || check_kw("READ_CSV") || check_kw("READ_CSV_AUTO") ||
                         check_kw("READ_JSON") || check_kw("READ_NDJSON") || check_kw("READ_JSON_AUTO") ||
                         check_kw("READ_NDJSON_AUTO") || check_kw("DELTA_SCAN") || check_kw("ICEBERG_SCAN") ||
                         check_kw("GENERATE_SERIES") || check_kw("RANGE")) && cur(1).kind == TokKind::LParen)) {
                auto q = std::make_shared<QueryStmt>();
                auto s = std::make_shared<SelectStmt>();
                auto star = std::make_shared<ExprAst>();
                star->kind = ExprAst::Kind::Star;
                s->items.push_back({star, ""});
                s->has_from = true;
                s->from = parse_table_source();
                q->branches.push_back(std::move(s));
                out.query = std::move(q);
            } else {
                out.target_name = parse_ident_name();
            }
            match(TokKind::Semicolon);
            expect(TokKind::Eof);
            return out;
        }
        if (check_kw("DROP")) {
            next();
            if (match_kw("TABLE")) out.kind = ParsedStmt::Kind::DropTable;
            else if (match_kw("VIEW")) out.kind = ParsedStmt::Kind::DropView;
            else if (match_kw("INDEX")) {
                out.kind = ParsedStmt::Kind::DropIndex;
                if (match_kw("IF")) { expect_kw("EXISTS"); out.drop_index_stmt.if_exists = true; out.if_exists_or_not_exists = true; }
                out.drop_index_stmt.index_name = parse_ident_name();
                out.target_name = out.drop_index_stmt.index_name;
                if (match_kw("ON")) {
                    out.drop_index_stmt.table_name = parse_ident_name();
                }
                match(TokKind::Semicolon);
                expect(TokKind::Eof);
                return out;
            }
            else if (match_kw("SECRET")) out.kind = ParsedStmt::Kind::DropSecret;
            else if (match_kw("AGGREGATE")) out.kind = ParsedStmt::Kind::DropAggregate;
            else err("Expected TABLE, VIEW, INDEX, SECRET, or AGGREGATE after DROP");
            if (match_kw("IF")) { expect_kw("EXISTS"); out.if_exists_or_not_exists = true; }
            out.target_name = parse_ident_name();
            match(TokKind::Semicolon);
            expect(TokKind::Eof);
            return out;
        }
        if (check_kw("COPY")) {
            out.kind = ParsedStmt::Kind::CopyTo;
            out.copy_to = parse_copy_to();
            match(TokKind::Semicolon);
            expect(TokKind::Eof);
            return out;
        }
        if (check_kw("INSERT")) {
            next();
            expect_kw("INTO");
            out.kind = ParsedStmt::Kind::Insert;
            out.insert_stmt.table_name = parse_ident_name();
            if (match(TokKind::LParen)) {
                do {
                    out.insert_stmt.col_names.push_back(parse_ident_name());
                } while (match(TokKind::Comma));
                expect(TokKind::RParen);
            }
            if (match_kw("VALUES")) {
                do {
                    expect(TokKind::LParen);
                    std::vector<ExprAstPtr> row;
                    do {
                        row.push_back(parse_expr());
                    } while (match(TokKind::Comma));
                    expect(TokKind::RParen);
                    out.insert_stmt.values_rows.push_back(std::move(row));
                } while (match(TokKind::Comma));
            } else {
                out.insert_stmt.query = parse_query();
            }
            if (match_kw("ON")) {
                expect_kw("CONFLICT");
                expect(TokKind::LParen, "'('");
                do {
                    out.insert_stmt.on_conflict.target_cols.push_back(parse_ident_name());
                } while (match(TokKind::Comma));
                expect(TokKind::RParen, "')'");
                expect_kw("DO");
                if (match_kw("NOTHING")) {
                    out.insert_stmt.on_conflict.action = OnConflictAst::Action::DoNothing;
                } else if (match_kw("UPDATE")) {
                    out.insert_stmt.on_conflict.action = OnConflictAst::Action::DoUpdate;
                    expect_kw("SET");
                    do {
                        std::string cname = parse_ident_name();
                        expect(TokKind::Eq, "'='");
                        ExprAstPtr val = parse_expr();
                        out.insert_stmt.on_conflict.assignments.emplace_back(std::move(cname), std::move(val));
                    } while (match(TokKind::Comma));
                    if (match_kw("WHERE")) {
                        out.insert_stmt.on_conflict.where_expr = parse_expr();
                    }
                } else {
                    err("Expected NOTHING or UPDATE after ON CONFLICT (...) DO");
                }
            }
            match(TokKind::Semicolon);
            expect(TokKind::Eof);
            return out;
        }
        if (check_kw("DELETE")) {
            next();
            expect_kw("FROM");
            out.kind = ParsedStmt::Kind::Delete;
            out.delete_stmt.table_name = parse_ident_name();
            if (match_kw("WHERE")) {
                out.delete_stmt.where_expr = parse_expr();
            }
            match(TokKind::Semicolon);
            expect(TokKind::Eof);
            return out;
        }
        if (check_kw("UPDATE")) {
            next();
            out.kind = ParsedStmt::Kind::Update;
            out.update_stmt.table_name = parse_ident_name();
            expect_kw("SET");
            do {
                std::string cname = parse_ident_name();
                expect(TokKind::Eq);
                ExprAstPtr val = parse_expr();
                out.update_stmt.assignments.emplace_back(std::move(cname), std::move(val));
            } while (match(TokKind::Comma));
            if (match_kw("WHERE")) {
                out.update_stmt.where_expr = parse_expr();
            }
            match(TokKind::Semicolon);
            expect(TokKind::Eof);
            return out;
        }
        if (check_kw("ALTER")) {
            next();
            expect_kw("TABLE");
            out.kind = ParsedStmt::Kind::AlterTable;
            out.alter_stmt.table_name = parse_ident_name();
            if (match_kw("ADD")) {
                match_kw("COLUMN");
                if (match_kw("IF")) { expect_kw("NOT"); expect_kw("EXISTS"); out.alter_stmt.if_exists_or_not_exists = true; }
                out.alter_stmt.action = AlterTableStmt::Action::AddColumn;
                out.alter_stmt.col_def = parse_column_def();
            } else if (match_kw("DROP")) {
                match_kw("COLUMN");
                if (match_kw("IF")) { expect_kw("EXISTS"); out.alter_stmt.if_exists_or_not_exists = true; }
                out.alter_stmt.action = AlterTableStmt::Action::DropColumn;
                out.alter_stmt.old_name = parse_ident_name();
            } else if (match_kw("RENAME")) {
                if (match_kw("TO")) {
                    out.alter_stmt.action = AlterTableStmt::Action::RenameTable;
                    out.alter_stmt.new_name = parse_ident_name();
                } else {
                    match_kw("COLUMN");
                    out.alter_stmt.action = AlterTableStmt::Action::RenameColumn;
                    out.alter_stmt.old_name = parse_ident_name();
                    expect_kw("TO");
                    out.alter_stmt.new_name = parse_ident_name();
                }
            } else {
                err("Expected ADD, DROP, or RENAME after ALTER TABLE");
            }
            match(TokKind::Semicolon);
            expect(TokKind::Eof);
            return out;
        }
        if (check_kw("TRUNCATE")) {
            next();
            match_kw("TABLE");
            out.kind = ParsedStmt::Kind::TruncateTable;
            out.target_name = parse_ident_name();
            match(TokKind::Semicolon);
            expect(TokKind::Eof);
            return out;
        }
        if (check_kw("REINDEX")) {
            next();
            out.kind = ParsedStmt::Kind::Reindex;
            if (match_kw("TABLE")) {
                out.reindex_stmt.is_table = true;
                out.reindex_stmt.table_name = parse_ident_name();
                out.target_name = out.reindex_stmt.table_name;
            } else {
                match_kw("INDEX");
                out.reindex_stmt.is_table = false;
                out.reindex_stmt.index_name = parse_ident_name();
                out.target_name = out.reindex_stmt.index_name;
                if (match_kw("ON")) {
                    out.reindex_stmt.table_name = parse_ident_name();
                }
            }
            match(TokKind::Semicolon);
            expect(TokKind::Eof);
            return out;
        }
        if (check_kw("VACUUM")) {
            next();
            out.kind = ParsedStmt::Kind::Vacuum;
            if (!check(TokKind::Eof) && !check(TokKind::Semicolon) && !check_kw("ORDER")) {
                out.vacuum_stmt.table_name = parse_ident_name();
            }
            if (match_kw("ORDER")) {
                expect_kw("BY");
                out.vacuum_stmt.order_by_col = parse_ident_name();
                if (match_kw("DESC")) out.vacuum_stmt.desc = true;
                else match_kw("ASC");
            }
            match(TokKind::Semicolon);
            expect(TokKind::Eof);
            return out;
        }
        if (check_kw("CHECKPOINT")) {
            next();
            out.kind = ParsedStmt::Kind::Checkpoint;
            match(TokKind::Semicolon);
            expect(TokKind::Eof);
            return out;
        }
        if (check_kw("BEGIN")) {
            next();
            if (!match_kw("TRANSACTION")) match_kw("WORK");
            out.kind = ParsedStmt::Kind::BeginTx;
            match(TokKind::Semicolon);
            expect(TokKind::Eof);
            return out;
        }
        if (check_kw("START")) {
            next();
            expect_kw("TRANSACTION");
            out.kind = ParsedStmt::Kind::BeginTx;
            match(TokKind::Semicolon);
            expect(TokKind::Eof);
            return out;
        }
        if (check_kw("COMMIT") || check_kw("END")) {
            next();
            if (!match_kw("TRANSACTION")) match_kw("WORK");
            out.kind = ParsedStmt::Kind::CommitTx;
            match(TokKind::Semicolon);
            expect(TokKind::Eof);
            return out;
        }
        if (check_kw("ROLLBACK") || check_kw("ABORT")) {
            next();
            if (!match_kw("TRANSACTION")) match_kw("WORK");
            out.kind = ParsedStmt::Kind::RollbackTx;
            match(TokKind::Semicolon);
            expect(TokKind::Eof);
            return out;
        }
        if (check_kw("SET")) {
            next();
            out.kind = ParsedStmt::Kind::SetVar;
            if (check_kw("TIME") && check_kw("ZONE", 1)) {
                next(); next();
                out.set_stmt.key = "time_zone";
                match(TokKind::Eq);
                match_kw("TO");
            } else {
                out.set_stmt.key = to_lower(parse_ident_name());
                if (!match(TokKind::Eq)) expect_kw("TO");
            }
            if (match(TokKind::Minus)) {
                if (check(TokKind::IntLit) || check(TokKind::FloatLit)) {
                    out.set_stmt.value = "-" + next().text;
                } else {
                    err("Expected numeric value after '-' in SET");
                }
            } else if (check(TokKind::StrLit) || check(TokKind::IntLit) || check(TokKind::FloatLit) || check(TokKind::Ident)) {
                out.set_stmt.value = next().text;
            } else {
                err("Expected value after SET " + out.set_stmt.key);
            }
            match(TokKind::Semicolon);
            expect(TokKind::Eof);
            return out;
        }
        if (check_kw("PRAGMA")) {
            next();
            out.kind = ParsedStmt::Kind::Pragma;
            out.pragma_stmt.name = to_lower(parse_ident_name());
            if (match(TokKind::LParen)) {
                if (check(TokKind::StrLit) || check(TokKind::IntLit) || check(TokKind::Ident)) {
                    out.pragma_stmt.arg = next().text;
                }
                expect(TokKind::RParen);
            } else if (match(TokKind::Eq)) {
                if (check(TokKind::StrLit) || check(TokKind::IntLit) || check(TokKind::Ident)) {
                    out.pragma_stmt.arg = next().text;
                }
            }
            match(TokKind::Semicolon);
            expect(TokKind::Eof);
            return out;
        }
        if (check_kw("CREATE")) {
            size_t save = i_;
            next();
            bool repl = false;
            bool temp = false;
            if (match_kw("OR")) { expect_kw("REPLACE"); repl = true; }
            if (match_kw("TEMP") || match_kw("TEMPORARY")) temp = true;
            if (check_kw("FUNCTION")) {
                i_ = save;
                out.kind = ParsedStmt::Kind::CreateUdf;
                out.replace = repl;
                out.temporary = temp;
                out.udf = parse_create_udf();
                match(TokKind::Semicolon);
                expect(TokKind::Eof);
                return out;
            }
            if (check_kw("AGGREGATE")) {
                i_ = save;
                out.kind = ParsedStmt::Kind::CreateAggregate;
                out.replace = repl;
                out.temporary = temp;
                out.udf = parse_create_udf(true);
                match(TokKind::Semicolon);
                expect(TokKind::Eof);
                return out;
            }
            if (match_kw("SECRET")) {
                out.kind = ParsedStmt::Kind::CreateSecret;
                out.replace = repl;
                out.temporary = temp;
                if (match_kw("IF")) { expect_kw("NOT"); expect_kw("EXISTS"); out.if_exists_or_not_exists = true; }
                if (!check(TokKind::LParen)) {
                    out.secret_stmt.name = parse_ident_name();
                } else {
                    out.secret_stmt.name = "__default_secret";
                }
                expect(TokKind::LParen, "'('");
                if (!check(TokKind::RParen)) {
                    for (;;) {
                        std::string k = to_lower(parse_ident_name());
                        match(TokKind::Eq); // allow optional '='
                        std::string v;
                        if (check(TokKind::StrLit)) {
                            v = next().text;
                        } else if (check(TokKind::IntLit) || check(TokKind::FloatLit)) {
                            v = next().text;
                        } else {
                            v = parse_ident_name();
                        }
                        out.secret_stmt.options.emplace_back(std::move(k), std::move(v));
                        if (!match(TokKind::Comma)) break;
                    }
                }
                expect(TokKind::RParen, "')'");
                match(TokKind::Semicolon);
                expect(TokKind::Eof);
                return out;
            }
            if (match_kw("TABLE")) {
                out.replace = repl;
                out.temporary = temp;
                if (match_kw("IF")) { expect_kw("NOT"); expect_kw("EXISTS"); out.if_exists_or_not_exists = true; }
                out.target_name = parse_ident_name();
                if (match(TokKind::LParen)) {
                    out.kind = ParsedStmt::Kind::CreateTableDef;
                    do {
                        out.table_cols.push_back(parse_column_def());
                    } while (match(TokKind::Comma));
                    expect(TokKind::RParen);
                } else {
                    out.kind = ParsedStmt::Kind::CreateTableAs;
                    expect_kw("AS");
                    out.query = parse_query();
                }
                match(TokKind::Semicolon);
                expect(TokKind::Eof);
                return out;
            }
            if (match_kw("INDEX")) {
                out.kind = ParsedStmt::Kind::CreateIndex;
                if (match_kw("IF")) { expect_kw("NOT"); expect_kw("EXISTS"); out.create_index_stmt.if_not_exists = true; out.if_exists_or_not_exists = true; }
                out.create_index_stmt.index_name = parse_ident_name();
                out.target_name = out.create_index_stmt.index_name;
                expect_kw("ON");
                out.create_index_stmt.table_name = parse_ident_name();
                if (match_kw("USING")) {
                    out.create_index_stmt.using_method = to_lower(parse_ident_name());
                }
                expect(TokKind::LParen, "'('");
                bool had_inline_weight = false;
                std::vector<float> inline_weights;
                for (;;) {
                    std::string cname = parse_ident_name();
                    float w = 1.0f;
                    if (match(TokKind::Colon)) {
                        if (!check(TokKind::IntLit) && !check(TokKind::FloatLit)) {
                            err("Expected numeric field weight after ':'");
                        }
                        w = std::stof(next().text);
                        had_inline_weight = true;
                    }
                    out.create_index_stmt.col_names.push_back(std::move(cname));
                    inline_weights.push_back(w);
                    if (!match(TokKind::Comma)) break;
                }
                expect(TokKind::RParen, "')'");
                if (!out.create_index_stmt.col_names.empty()) {
                    out.create_index_stmt.col_name = out.create_index_stmt.col_names[0];
                }
                if (had_inline_weight) out.create_index_stmt.field_weights = std::move(inline_weights);
                if (match_kw("WITH")) {
                    expect(TokKind::LParen, "'('");
                    if (!check(TokKind::RParen)) {
                        for (;;) {
                            std::string k = to_lower(parse_ident_name());
                            expect(TokKind::Eq, "'='");
                            if (k == "lists" || k == "nlist") {
                                if (!check(TokKind::IntLit)) err("Expected integer for lists");
                                out.create_index_stmt.nlist = static_cast<int32_t>(std::stoll(next().text));
                            } else if (k == "m" || k == "pq_m") {
                                if (!check(TokKind::IntLit)) err("Expected integer for m");
                                out.create_index_stmt.pq_m = static_cast<int32_t>(std::stoll(next().text));
                            } else if (k == "metric") {
                                if (check(TokKind::StrLit)) out.create_index_stmt.metric = to_lower(next().text);
                                else out.create_index_stmt.metric = to_lower(parse_ident_name());
                            } else if (k == "tokenizer") {
                                if (check(TokKind::StrLit)) out.create_index_stmt.tokenizer = to_lower(next().text);
                                else out.create_index_stmt.tokenizer = to_lower(parse_ident_name());
                            } else if (k == "stemmer") {
                                if (check(TokKind::StrLit)) out.create_index_stmt.stemmer = to_lower(next().text);
                                else out.create_index_stmt.stemmer = to_lower(parse_ident_name());
                            } else if (k == "stopwords") {
                                if (check(TokKind::StrLit)) out.create_index_stmt.stopwords = to_lower(next().text);
                                else out.create_index_stmt.stopwords = to_lower(parse_ident_name());
                            } else if (k == "k1" || k == "bm25_k1") {
                                if (!check(TokKind::IntLit) && !check(TokKind::FloatLit)) err("Expected number for k1");
                                out.create_index_stmt.bm25_k1 = std::stof(next().text);
                            } else if (k == "b" || k == "bm25_b") {
                                if (!check(TokKind::IntLit) && !check(TokKind::FloatLit)) err("Expected number for b");
                                out.create_index_stmt.bm25_b = std::stof(next().text);
                            } else if (k == "positions" || k == "store_positions") {
                                if (match_kw("TRUE")) out.create_index_stmt.store_positions = true;
                                else if (match_kw("FALSE")) out.create_index_stmt.store_positions = false;
                                else if (check(TokKind::IntLit)) out.create_index_stmt.store_positions = (std::stoll(next().text) != 0);
                                else err("Expected boolean for positions");
                            } else if (k == "weights" || k == "field_weights") {
                                if (!check(TokKind::StrLit)) err("Expected string for weights (e.g. '3.0,1.0')");
                                std::string ws = next().text;
                                out.create_index_stmt.field_weights.clear();
                                size_t pos = 0;
                                while (pos <= ws.size()) {
                                    size_t comma = ws.find(',', pos);
                                    std::string tok = (comma == std::string::npos) ? ws.substr(pos) : ws.substr(pos, comma - pos);
                                    size_t colon = tok.find(':');
                                    std::string num_s = (colon != std::string::npos) ? tok.substr(colon + 1) : tok;
                                    out.create_index_stmt.field_weights.push_back(std::stof(num_s));
                                    if (comma == std::string::npos) break;
                                    pos = comma + 1;
                                }
                            } else {
                                err("Unknown CREATE INDEX WITH option: " + k);
                            }
                            if (!match(TokKind::Comma)) break;
                        }
                    }
                    expect(TokKind::RParen, "')'");
                }
                match(TokKind::Semicolon);
                expect(TokKind::Eof);
                return out;
            }
            if (match_kw("VIEW")) {
                out.kind = ParsedStmt::Kind::CreateView;
                out.replace = repl;
                out.temporary = temp;
                if (match_kw("IF")) { expect_kw("NOT"); expect_kw("EXISTS"); out.if_exists_or_not_exists = true; }
                out.target_name = parse_ident_name();
                expect_kw("AS");
                // Capture raw SQL slice starting cleanly at the token immediately following AS
                if (i_ > 0 && toks_[i_ - 1].end_off <= raw_sql_.size()) {
                    size_t vs_start = toks_[i_ - 1].end_off;
                    while (vs_start < raw_sql_.size() && std::isspace(static_cast<unsigned char>(raw_sql_[vs_start]))) ++vs_start;
                    std::string vs(raw_sql_.substr(vs_start));
                    while (!vs.empty() && (vs.back() == ';' || std::isspace(static_cast<unsigned char>(vs.back())))) vs.pop_back();
                    out.view_sql = std::move(vs);
                }
                out.query = parse_query();
                match(TokKind::Semicolon);
                expect(TokKind::Eof);
                return out;
            }
            err("Expected FUNCTION, TABLE, or VIEW after CREATE");
        }
        out.kind = ParsedStmt::Kind::Query;
        out.query = parse_query();
        match(TokKind::Semicolon);
        expect(TokKind::Eof);
        return out;
    }

    [[maybe_unused]] QueryStmtPtr parse_only_query() {
        auto q = parse_query();
        expect(TokKind::Eof);
        return q;
    }

private:
    std::vector<Token> toks_;
    int depth_ = 0;
    std::string_view raw_sql_;
    size_t i_ = 0;

    const Token& cur(size_t off = 0) const {
        return (i_ + off < toks_.size()) ? toks_[i_ + off] : toks_.back();
    }
    const Token& next() { return toks_[i_ < toks_.size() - 1 ? i_++ : i_]; }
    bool check(TokKind k) const { return cur().kind == k; }
    bool match(TokKind k) { if (check(k)) { next(); return true; } return false; }
    bool check_kw(const char* kw, size_t off = 0) const {
        const auto& t = cur(off);
        return t.kind == TokKind::Ident && t.upper == kw;
    }
    bool match_kw(const char* kw) {
        if (check_kw(kw)) { next(); return true; }
        return false;
    }
    void expect(TokKind k, const char* what = nullptr) {
        if (!match(k)) {
            err(what ? std::string("Expected ") + what : "Unexpected token '" + cur().text + "'");
        }
    }
    void expect_kw(const char* kw) {
        if (!match_kw(kw)) err(std::string("Expected keyword ") + kw + ", got '" + cur().text + "'");
    }
    [[noreturn]] void err(const std::string& msg) const {
        throw std::runtime_error("SQL syntax error at " + std::to_string(cur().line) + ":" + std::to_string(cur().col) + ": " + msg);
    }

    static bool is_clause_keyword(const std::string& u) {
        return u == "FROM" || u == "WHERE" || u == "GROUP" || u == "HAVING" || u == "QUALIFY" ||
               u == "ORDER" || u == "LIMIT" || u == "OFFSET" || u == "JOIN" || u == "INNER" ||
               u == "LEFT" || u == "RIGHT" || u == "FULL" || u == "SEMI" || u == "ANTI" ||
               u == "CROSS" || u == "ASOF" || u == "ON" || u == "USING" || u == "UNION" ||
               u == "INTERSECT" || u == "EXCEPT" || u == "SET" || u == "VALUES" || u == "INTO" ||
               u == "WHEN" || u == "THEN" || u == "ELSE" || u == "END" || u == "OVER" ||
               u == "PARTITION" || u == "ROWS" || u == "RANGE" || u == "BETWEEN" || u == "AND" ||
               u == "OR" || u == "ASC" || u == "DESC" || u == "NULLS" || u == "EXCLUDE" || u == "WITHIN";
    }

    std::string parse_ident_name() {
        if (check(TokKind::Ident) || check(TokKind::QuotedIdent)) return next().text;
        err("Expected identifier, got '" + cur().text + "'");
    }

    std::string parse_optional_alias() {
        if (match_kw("AS")) return parse_ident_name();
        if (check(TokKind::QuotedIdent)) return next().text;
        if (check(TokKind::Ident) && !is_clause_keyword(cur().upper)) return next().text;
        return "";
    }

    std::string parse_type_name(int32_t* out_prec = nullptr, int32_t* out_scale = nullptr, TypeDesc* out_td = nullptr) {
        DepthGuard dg(depth_, cur());
        auto parse_array_brackets = [&](TypeDesc& cur_td) -> bool {
            bool became = false;
            int bdepth = 0;
            while (match(TokKind::LBracket)) {
                if (depth_ + (++bdepth) > kMaxSqlDepth) {
                    err("maximum SQL nesting depth (256) exceeded");
                }
                expect(TokKind::RBracket, "']'");
                cur_td = TypeDesc::list_of(std::move(cur_td));
                became = true;
            }
            return became;
        };
        std::string t = parse_ident_name();
        std::string u = to_upper(t);
        TypeDesc td;
        if (u == "LIST" || u == "ARRAY") {
            TypeDesc elem = TypeDesc::scalar(WarpType::INT64);
            if (match(TokKind::Lt)) {
                int32_t ep = 0, es = 0;
                parse_type_name(&ep, &es, &elem);
                expect(TokKind::Gt, "'>'");
            } else if (match(TokKind::LParen)) {
                int32_t ep = 0, es = 0;
                parse_type_name(&ep, &es, &elem);
                expect(TokKind::RParen, "')'");
            }
            td = TypeDesc::list_of(std::move(elem));
            (void)parse_array_brackets(td);
            if (out_td) *out_td = std::move(td);
            return "LIST";
        }
        if (u == "STRUCT") {
            std::vector<TypeDesc> fields;
            bool angle = match(TokKind::Lt);
            bool paren = !angle && match(TokKind::LParen);
            if (angle || paren) {
                TokKind end_k = angle ? TokKind::Gt : TokKind::RParen;
                if (!check(end_k)) {
                    for (;;) {
                        std::string fname = parse_ident_name();
                        match(TokKind::Colon);
                        TypeDesc ftd;
                        int32_t fp = 0, fs = 0;
                        parse_type_name(&fp, &fs, &ftd);
                        ftd.field_name = fname;
                        fields.push_back(std::move(ftd));
                        if (!match(TokKind::Comma)) break;
                    }
                }
                expect(end_k, angle ? "'>'" : "')'");
            }
            td = TypeDesc::struct_of(std::move(fields));
            (void)parse_array_brackets(td);
            if (out_td) *out_td = std::move(td);
            return td.dtype == WarpType::LIST ? "LIST" : "STRUCT";
        }
        if (u == "MAP") {
            TypeDesc kt = TypeDesc::scalar(WarpType::GERMAN_STRING);
            TypeDesc vt = TypeDesc::scalar(WarpType::INT64);
            bool angle = match(TokKind::Lt);
            bool paren = !angle && match(TokKind::LParen);
            if (angle || paren) {
                TokKind end_k = angle ? TokKind::Gt : TokKind::RParen;
                int32_t p1 = 0, s1 = 0, p2 = 0, s2 = 0;
                parse_type_name(&p1, &s1, &kt);
                expect(TokKind::Comma, "','");
                parse_type_name(&p2, &s2, &vt);
                expect(end_k, angle ? "'>'" : "')'");
            }
            td = TypeDesc::map_of(std::move(kt), std::move(vt));
            (void)parse_array_brackets(td);
            if (out_td) *out_td = std::move(td);
            return td.dtype == WarpType::LIST ? "LIST" : "MAP";
        }

        if (u == "VECTOR" || u == "VECTOR_F32" || u == "VECTOR_F16" || u == "HALFVEC" ||
            u == "VECTOR_Q8" || u == "VECTOR_Q8_0" || u == "VECTOR_B1" || u == "BITVEC") {
            VecElem ve = VecElem::F32;
            if (u == "VECTOR_F16" || u == "HALFVEC") ve = VecElem::F16;
            else if (u == "VECTOR_Q8" || u == "VECTOR_Q8_0") ve = VecElem::Q8_0;
            else if (u == "VECTOR_B1" || u == "BITVEC") ve = VecElem::B1;
            expect(TokKind::LParen, "'('");
            if (!check(TokKind::IntLit)) err("Expected positive integer dimension for " + u);
            int32_t vdim = static_cast<int32_t>(std::strtol(next().text.c_str(), nullptr, 10));
            if (vdim <= 0 || vdim > kMaxVecDim) err("Vector dimension out of range (1.." + std::to_string(kMaxVecDim) + ")");
            expect(TokKind::RParen, "')'");
            td = TypeDesc::fixed_vec(ve, vdim);
            bool became_list = parse_array_brackets(td);
            if (out_td) *out_td = std::move(td);
            return became_list ? "LIST" : "FIXED_VEC";
        }

        int32_t loc_prec = 0, loc_scale = 0;
        std::string res = t;
        if (u == "DOUBLE" && match_kw("PRECISION")) {
            res = "DOUBLE";
        } else if (u == "TIMESTAMP") {
            if (check_kw("WITH") && check_kw("TIME", 1) && check_kw("ZONE", 2)) {
                next(); next(); next();
                res = "TIMESTAMPTZ";
            } else if (check_kw("WITHOUT") && check_kw("TIME", 1) && check_kw("ZONE", 2)) {
                next(); next(); next();
                res = "TIMESTAMP";
            }
        }
        if (match(TokKind::LParen)) {
            if ((u == "DECIMAL" || u == "NUMERIC") && check(TokKind::IntLit)) {
                loc_prec = static_cast<int32_t>(std::strtol(next().text.c_str(), nullptr, 10));
                if (match(TokKind::Comma) && check(TokKind::IntLit)) {
                    loc_scale = static_cast<int32_t>(std::strtol(next().text.c_str(), nullptr, 10));
                }
            }
            while (!check(TokKind::RParen) && !check(TokKind::Eof)) next();
            expect(TokKind::RParen, "')'");
        } else if (u == "DECIMAL" || u == "NUMERIC") {
            loc_prec = 18;
            loc_scale = 3;
        }
        if (out_prec) *out_prec = loc_prec;
        if (out_scale) *out_scale = loc_scale;

        WarpType base_wt = sql_type_to_warp(res);
        if (base_wt == WarpType::DECIMAL64 && loc_prec > 18) base_wt = WarpType::DECIMAL128;
        td = TypeDesc::scalar(base_wt, loc_prec, loc_scale);
        bool became_list = parse_array_brackets(td);
        if (out_td) *out_td = std::move(td);
        return became_list ? "LIST" : res;
    }

    ColumnDefAst parse_column_def() {
        ColumnDefAst cd;
        cd.name = parse_ident_name();
        TypeDesc td;
        cd.type_name = parse_type_name(&cd.decimal_precision, &cd.decimal_scale, &td);
        if (td.dtype == WarpType::FIXED_VEC) {
            cd.vec_dim = td.vec_dim;
            cd.vec_elem = td.vec_elem;
        }
        for (;;) {
            if (match_kw("NOT")) {
                expect_kw("NULL");
                cd.not_null = true;
            } else if (match_kw("NULL")) {
                cd.not_null = false;
            } else if (match_kw("PRIMARY")) {
                expect_kw("KEY");
                cd.not_null = true;
            } else if (match_kw("DEFAULT")) {
                cd.default_expr = parse_expr();
            } else {
                break;
            }
        }
        return cd;
    }

    CreateUdfStmt parse_create_udf(bool is_aggregate = false) {
        expect_kw("CREATE");
        if (match_kw("OR")) expect_kw("REPLACE");
        if (!match_kw("TEMP")) match_kw("TEMPORARY");
        if (is_aggregate) expect_kw("AGGREGATE");
        else expect_kw("FUNCTION");
        CreateUdfStmt u;
        u.name = parse_ident_name();
        expect(TokKind::LParen, "'('");
        if (!check(TokKind::RParen)) {
            for (;;) {
                std::string aname = parse_ident_name();
                std::string atype = parse_type_name();
                u.args.emplace_back(std::move(aname), std::move(atype));
                if (!match(TokKind::Comma)) break;
            }
        }
        expect(TokKind::RParen, "')'");
        expect_kw("RETURNS");
        u.ret_type = parse_type_name();
        expect_kw("LANGUAGE");
        std::string lang = to_upper(parse_ident_name());
        if (lang != "CPP") err("Only LANGUAGE CPP is supported");
        expect_kw("AS");
        if (check(TokKind::DollarBody) || check(TokKind::StrLit)) {
            u.body = next().text;
        } else {
            err("Expected $$ ... $$ C++ body");
        }
        return u;
    }

    CopyToStmt parse_copy_to() {
        expect_kw("COPY");
        CopyToStmt c;
        if (match(TokKind::LParen)) {
            c.query = parse_query();
            expect(TokKind::RParen, "')'");
        } else {
            c.table_name = parse_ident_name();
        }
        expect_kw("TO");
        if (!check(TokKind::StrLit)) err("Expected output file path string after TO");
        c.path = next().text;
        // Infer default format from extension
        std::string lp = to_lower(c.path);
        if (lp.size() >= 8 && lp.substr(lp.size() - 8) == ".parquet") c.format = "parquet";
        else if (lp.size() >= 4 && lp.substr(lp.size() - 4) == ".csv") c.format = "csv";
        else if ((lp.size() >= 6 && lp.substr(lp.size() - 6) == ".jsonl") ||
                 (lp.size() >= 7 && lp.substr(lp.size() - 7) == ".ndjson") ||
                 (lp.size() >= 5 && lp.substr(lp.size() - 5) == ".json")) c.format = "json";
        else c.format = "csv";
        if (match(TokKind::LParen)) {
            while (!check(TokKind::RParen) && !check(TokKind::Eof)) {
                if (match_kw("FORMAT")) {
                    c.format = to_lower(parse_ident_name());
                } else {
                    next();
                }
                match(TokKind::Comma);
            }
            expect(TokKind::RParen, "')'");
        }
        return c;
    }

    static SelectStmtPtr wrap_query_as_select(QueryStmtPtr subq) {
        auto s = std::make_shared<SelectStmt>();
        auto star = std::make_shared<ExprAst>();
        star->kind = ExprAst::Kind::Star;
        s->items.push_back({star, ""});
        s->has_from = true;
        s->from.subquery = std::move(subq);
        s->from.alias = "_setop";
        return s;
    }

    struct SetOpNode {
        QueryStmtPtr q;
        bool last_paren = false;
    };

    SetOpNode parse_setop_term() {
        DepthGuard dg(depth_, cur());
        if (match(TokKind::LParen)) {
            QueryStmtPtr subq = parse_query();
            expect(TokKind::RParen, "')'");
            return {std::move(subq), true};
        }
        auto single = std::make_shared<QueryStmt>();
        single->branches.push_back(parse_select());
        return {std::move(single), false};
    }

    static SelectStmtPtr materialize_setop_branch(SetOpNode&& node) {
        QueryStmtPtr subq = std::move(node.q);
        if (subq->ctes.empty() && subq->branches.size() == 1 &&
            !subq->pivot.has_value() && !subq->unpivot.has_value() &&
            subq->outer_order_by.empty() && !subq->outer_limit.has_value() && subq->outer_offset == 0) {
            return std::move(subq->branches[0]);
        }
        // Pull trailing unparenthesized ORDER BY / LIMIT / OFFSET off an INTERSECT sub-query
        // onto the wrapper SelectStmt so parse_query attaches them to the outermost set operation.
        std::vector<OrderAst> trail_ord;
        bool trail_ord_all = false;
        bool trail_ord_all_desc = false;
        std::optional<int64_t> trail_lim;
        int64_t trail_off = 0;
        if (!node.last_paren && !subq->branches.empty()) {
            auto& last = subq->branches.back();
            trail_ord = std::move(last->order_by);
            last->order_by.clear();
            trail_ord_all = last->order_by_all;
            trail_ord_all_desc = last->order_by_all_desc;
            last->order_by_all = false;
            last->order_by_all_desc = false;
            trail_lim = last->limit;
            last->limit.reset();
            trail_off = last->offset;
            last->offset = 0;
        }
        SelectStmtPtr wrapped = wrap_query_as_select(std::move(subq));
        wrapped->order_by = std::move(trail_ord);
        wrapped->order_by_all = trail_ord_all;
        wrapped->order_by_all_desc = trail_ord_all_desc;
        wrapped->limit = trail_lim;
        wrapped->offset = trail_off;
        return wrapped;
    }

    SetOpNode parse_setop_intersect() {
        SetOpNode lhs = parse_setop_term();
        if (!check_kw("INTERSECT")) return lhs;
        auto iq = std::make_shared<QueryStmt>();
        iq->branches.push_back(materialize_setop_branch(std::move(lhs)));
        bool last_paren = false;
        while (match_kw("INTERSECT")) {
            bool is_all = match_kw("ALL");
            iq->set_ops.push_back(is_all ? "INTERSECT_ALL" : "INTERSECT");
            SetOpNode rhs = parse_setop_term();
            last_paren = rhs.last_paren;
            iq->branches.push_back(materialize_setop_branch(std::move(rhs)));
        }
        return {std::move(iq), last_paren};
    }

    QueryStmtPtr parse_query() {
        DepthGuard dg(depth_, cur());
        auto q = std::make_shared<QueryStmt>();
        if (match_kw("WITH")) {
            if (match_kw("RECURSIVE")) q->recursive = true;
            for (;;) {
                CteAst cte;
                cte.name = parse_ident_name();
                if (match(TokKind::LParen)) {
                    for (;;) {
                        cte.col_aliases.push_back(parse_ident_name());
                        if (!match(TokKind::Comma)) break;
                    }
                    expect(TokKind::RParen, "')'");
                }
                expect_kw("AS");
                expect(TokKind::LParen, "'('");
                cte.query = parse_query();
                expect(TokKind::RParen, "')'");
                q->ctes.push_back(std::move(cte));
                if (!match(TokKind::Comma)) break;
            }
        }
        if (check_kw("PIVOT")) {
            next();
            PivotAst pv;
            pv.source = parse_table_source();
            expect_kw("ON");
            pv.on_expr = parse_additive();
            if (match_kw("IN")) {
                expect(TokKind::LParen, "'('");
                for (;;) {
                    pv.in_values.push_back(parse_expr());
                    if (!match(TokKind::Comma)) break;
                }
                expect(TokKind::RParen, "')'");
            }
            expect_kw("USING");
            for (;;) {
                SelectItemAst it;
                it.expr = parse_expr();
                it.alias = parse_optional_alias();
                pv.using_aggs.push_back(std::move(it));
                if (!match(TokKind::Comma)) break;
            }
            if (match_kw("GROUP")) {
                expect_kw("BY");
                for (;;) {
                    pv.group_by.push_back(parse_expr());
                    if (!match(TokKind::Comma)) break;
                }
            }
            if (match_kw("ORDER")) {
                expect_kw("BY");
                q->outer_order_by = parse_order_list();
            }
            if (match_kw("LIMIT")) {
                if (!check(TokKind::IntLit)) err("Expected integer after LIMIT");
                q->outer_limit = std::strtoll(next().text.c_str(), nullptr, 10);
            }
            q->pivot = std::move(pv);
            return q;
        }
        if (check_kw("UNPIVOT")) {
            next();
            UnpivotAst up;
            up.source = parse_table_source();
            expect_kw("ON");
            for (;;) {
                up.on_cols.push_back(parse_ident_name());
                if (!match(TokKind::Comma)) break;
            }
            expect_kw("INTO");
            expect_kw("NAME");
            up.name_col = parse_ident_name();
            if (match_kw("VALUE") || match_kw("VALUES")) {
                up.value_col = parse_ident_name();
            } else {
                err("Expected VALUE after UNPIVOT ... INTO NAME <col>");
            }
            if (match_kw("ORDER")) {
                expect_kw("BY");
                q->outer_order_by = parse_order_list();
            }
            if (match_kw("LIMIT")) {
                if (!check(TokKind::IntLit)) err("Expected integer after LIMIT");
                q->outer_limit = std::strtoll(next().text.c_str(), nullptr, 10);
            }
            q->unpivot = std::move(up);
            return q;
        }
        // Standard SQL set-op precedence: INTERSECT binds tighter than UNION / EXCEPT.
        SetOpNode first = parse_setop_intersect();
        bool last_was_paren = first.last_paren;
        if (!check_kw("UNION") && !check_kw("EXCEPT")) {
            // Single term or pure INTERSECT chain: absorb directly without redundant wrapping
            if (first.q->ctes.empty() && !first.q->pivot.has_value() && !first.q->unpivot.has_value()) {
                q->branches = std::move(first.q->branches);
                q->set_ops = std::move(first.q->set_ops);
                q->outer_order_by = std::move(first.q->outer_order_by);
                q->outer_limit = first.q->outer_limit;
                q->outer_offset = first.q->outer_offset;
            } else {
                q->branches.push_back(wrap_query_as_select(std::move(first.q)));
                last_was_paren = true;
            }
        } else {
            q->branches.push_back(materialize_setop_branch(std::move(first)));
            for (;;) {
                if (match_kw("UNION")) {
                    bool is_all = match_kw("ALL");
                    q->set_ops.push_back(is_all ? "UNION_ALL" : "UNION");
                    SetOpNode rhs = parse_setop_intersect();
                    last_was_paren = rhs.last_paren;
                    q->branches.push_back(materialize_setop_branch(std::move(rhs)));
                } else if (match_kw("EXCEPT")) {
                    bool is_all = match_kw("ALL");
                    q->set_ops.push_back(is_all ? "EXCEPT_ALL" : "EXCEPT");
                    SetOpNode rhs = parse_setop_intersect();
                    last_was_paren = rhs.last_paren;
                    q->branches.push_back(materialize_setop_branch(std::move(rhs)));
                } else {
                    break;
                }
            }
        }
        // If set op present and last branch was unparenthesized, move trailing ORDER BY / LIMIT / OFFSET / FETCH to outer query
        if (q->branches.size() > 1 && !last_was_paren) {
            auto& last = q->branches.back();
            q->outer_order_by = std::move(last->order_by);
            last->order_by.clear();
            q->outer_limit = last->limit;
            last->limit.reset();
            q->outer_offset = last->offset;
            last->offset = 0;
            q->outer_with_ties = last->with_ties;
            last->with_ties = false;
        }
        // Handle trailing ORDER BY / LIMIT / OFFSET / FETCH following a parenthesized branch
        if (check_kw("ORDER") || check_kw("LIMIT") || check_kw("OFFSET") || check_kw("FETCH")) {
            std::vector<OrderAst> trail_ord;
            bool trail_ord_all = false;
            bool trail_ord_all_desc = false;
            std::optional<int64_t> trail_lim;
            int64_t trail_off = 0;
            bool has_trail_off = false;
            bool trail_ties = false;
            if (match_kw("ORDER")) {
                expect_kw("BY");
                if (match_kw("ALL")) {
                    trail_ord_all = true;
                    if (match_kw("DESC")) trail_ord_all_desc = true;
                    else match_kw("ASC");
                } else {
                    trail_ord = parse_order_list();
                }
            }
            parse_limit_offset_fetch(trail_lim, trail_off, has_trail_off, trail_ties);
            bool outer_already_has_clauses = !q->outer_order_by.empty() || q->outer_limit.has_value() || q->outer_offset > 0 || q->outer_with_ties;
            if (q->branches.size() > 1 && outer_already_has_clauses) {
                auto inner_q = std::make_shared<QueryStmt>(*q);
                inner_q->ctes.clear();
                q->branches = {wrap_query_as_select(std::move(inner_q))};
                q->set_ops.clear();
                q->outer_order_by.clear();
                q->outer_limit.reset();
                q->outer_offset = 0;
                q->outer_with_ties = false;
            }
            if (q->branches.size() == 1) {
                auto& b0 = q->branches[0];
                bool inner_has_clauses = !b0->order_by.empty() || b0->order_by_all || b0->limit.has_value() || b0->offset > 0 || b0->with_ties;
                if (inner_has_clauses) {
                    auto inner_q = std::make_shared<QueryStmt>();
                    inner_q->branches.push_back(std::move(b0));
                    b0 = wrap_query_as_select(std::move(inner_q));
                }
                if (!trail_ord.empty()) b0->order_by = std::move(trail_ord);
                if (trail_ord_all) { b0->order_by_all = true; b0->order_by_all_desc = trail_ord_all_desc; }
                if (trail_lim.has_value()) b0->limit = trail_lim;
                if (has_trail_off) b0->offset = trail_off;
                if (trail_ties) b0->with_ties = true;
            } else {
                if (!trail_ord.empty()) q->outer_order_by = std::move(trail_ord);
                if (trail_lim.has_value()) q->outer_limit = trail_lim;
                if (has_trail_off) q->outer_offset = trail_off;
                if (trail_ties) q->outer_with_ties = true;
            }
        }
        return q;
    }

    static std::string strip_url_query(const std::string& p) {
        size_t q = p.find_first_of("?#");
        return (q == std::string::npos) ? p : p.substr(0, q);
    }

    static std::string infer_file_format(const std::string& p) {
        std::string lp = to_lower(strip_url_query(p));
        if (lp.size() >= 8 && lp.substr(lp.size() - 8) == ".parquet") return "parquet";
        if (lp.size() >= 3 && lp.substr(lp.size() - 3) == ".pq") return "parquet";
        if ((lp.size() >= 6 && lp.substr(lp.size() - 6) == ".jsonl") ||
            (lp.size() >= 7 && lp.substr(lp.size() - 7) == ".ndjson") ||
            (lp.size() >= 5 && lp.substr(lp.size() - 5) == ".json")) return "json";
        return "csv";
    }

    static std::string file_stem_alias(const std::string& p) {
        std::string clean = strip_url_query(p);
        size_t s = clean.find_last_of("/\\");
        std::string base = (s == std::string::npos) ? clean : clean.substr(s + 1);
        size_t d = base.find_last_of('.');
        if (d != std::string::npos && d > 0) base = base.substr(0, d);
        std::string out;
        for (char c : base) out.push_back(std::isalnum(static_cast<unsigned char>(c)) ? c : '_');
        return out.empty() ? "_file" : out;
    }

    TableSourceAst parse_table_source() {
        TableSourceAst ts;
        if (check_kw("LATERAL") &&
            (cur(1).kind == TokKind::LParen || check_kw("UNNEST", 1) ||
             check_kw("GENERATE_SERIES", 1) || check_kw("RANGE", 1))) {
            next();
            ts.is_lateral = true;
        }
        if (match(TokKind::LParen)) {
            ts.subquery = parse_query();
            expect(TokKind::RParen, "')'");
            ts.alias = parse_optional_alias();
            if (ts.alias.empty()) ts.alias = "_sub";
            if (match(TokKind::LParen)) {
                for (;;) {
                    ts.col_aliases.push_back(parse_ident_name());
                    if (!match(TokKind::Comma)) break;
                }
                expect(TokKind::RParen, "')'");
            }
            return ts;
        }
        if (check(TokKind::StrLit)) {
            ts.file_path = next().text;
            ts.file_format = infer_file_format(ts.file_path);
            ts.alias = parse_optional_alias();
            if (ts.alias.empty()) ts.alias = file_stem_alias(ts.file_path);
            return ts;
        }
        if (check_kw("UNNEST") && cur(1).kind == TokKind::LParen) {
            next();
            expect(TokKind::LParen, "'('");
            ts.unnest_expr = parse_expr();
            expect(TokKind::RParen, "')'");
            ts.alias = parse_optional_alias();
            if (ts.alias.empty()) ts.alias = "_unnest";
            if (match(TokKind::LParen)) {
                for (;;) {
                    ts.col_aliases.push_back(parse_ident_name());
                    if (!match(TokKind::Comma)) break;
                }
                expect(TokKind::RParen, "')'");
            }
            return ts;
        }
        if ((check_kw("READ_PARQUET") || check_kw("READ_CSV") || check_kw("READ_CSV_AUTO") ||
             check_kw("READ_JSON") || check_kw("READ_NDJSON") || check_kw("READ_JSON_AUTO") || check_kw("READ_NDJSON_AUTO") ||
             check_kw("DELTA_SCAN") || check_kw("ICEBERG_SCAN")) &&
            cur(1).kind == TokKind::LParen) {
            std::string fn = next().upper;
            expect(TokKind::LParen, "'('");
            if (!check(TokKind::StrLit)) err("Expected file path string inside " + fn + "(...)");
            ts.file_path = next().text;
            if (fn == "READ_PARQUET") ts.file_format = "parquet";
            else if (fn == "DELTA_SCAN") ts.file_format = "delta";
            else if (fn == "ICEBERG_SCAN") ts.file_format = "iceberg";
            else if (fn == "READ_JSON" || fn == "READ_NDJSON" || fn == "READ_JSON_AUTO" || fn == "READ_NDJSON_AUTO") ts.file_format = "json";
            else ts.file_format = "csv";
            while (match(TokKind::Comma)) {
                std::string k = to_lower(parse_ident_name());
                if (match(TokKind::FatArrow) || match(TokKind::ColonEq) || match(TokKind::Eq)) {
                    if (k == "version" && check(TokKind::IntLit)) {
                        ts.time_travel_version = std::strtoll(next().text.c_str(), nullptr, 10);
                    } else if ((k == "snapshot_id" || k == "snapshot") && check(TokKind::IntLit)) {
                        ts.time_travel_snapshot = std::strtoll(next().text.c_str(), nullptr, 10);
                    } else {
                        (void)parse_expr();
                    }
                }
            }
            while (!check(TokKind::RParen) && !check(TokKind::Eof)) next();
            expect(TokKind::RParen, "')'");
            if (check_kw("VERSION") && check_kw("AS", 1) && check_kw("OF", 2)) {
                next(); next(); next();
                if (!check(TokKind::IntLit)) err("Expected integer version after VERSION AS OF");
                ts.time_travel_version = std::strtoll(next().text.c_str(), nullptr, 10);
            } else if (check_kw("SNAPSHOT") && check_kw("AS", 1) && check_kw("OF", 2)) {
                next(); next(); next();
                if (!check(TokKind::IntLit)) err("Expected integer snapshot id after SNAPSHOT AS OF");
                ts.time_travel_snapshot = std::strtoll(next().text.c_str(), nullptr, 10);
            }
            ts.alias = parse_optional_alias();
            if (ts.alias.empty()) ts.alias = file_stem_alias(ts.file_path);
            return ts;
        }
        if ((check_kw("GENERATE_SERIES") || check_kw("RANGE") ||
             check_kw("FTS_SEARCH") || check_kw("VEC_SEARCH") || check_kw("HYBRID_SEARCH")) &&
            cur(1).kind == TokKind::LParen) {
            ts.tvf_name = to_lower(next().text);
            expect(TokKind::LParen, "'('");
            if (!check(TokKind::RParen)) {
                for (;;) {
                    if ((cur().kind == TokKind::Ident || cur().kind == TokKind::QuotedIdent) &&
                        (cur(1).kind == TokKind::FatArrow || cur(1).kind == TokKind::ColonEq)) {
                        std::string arg_name = to_lower(next().text);
                        next(); // consume '=>' or ':='
                        ExprAstPtr val = parse_expr();
                        ts.tvf_named_args.push_back({std::move(arg_name), std::move(val)});
                    } else {
                        ExprAstPtr val = parse_expr();
                        ts.tvf_args.push_back(val);
                        ts.tvf_named_args.push_back({"", std::move(val)});
                    }
                    if (!match(TokKind::Comma)) break;
                }
            }
            expect(TokKind::RParen, "')'");
            ts.alias = parse_optional_alias();
            if (ts.alias.empty()) ts.alias = ts.tvf_name;
            if (match(TokKind::LParen)) {
                for (;;) {
                    ts.col_aliases.push_back(parse_ident_name());
                    if (!match(TokKind::Comma)) break;
                }
                expect(TokKind::RParen, "')'");
            }
            return ts;
        }
        ts.table_name = parse_ident_name();
        ts.alias = parse_optional_alias();
        if (ts.alias.empty()) ts.alias = ts.table_name;
        return ts;
    }

    SelectStmtPtr parse_select() {
        DepthGuard dg(depth_, cur());
        auto s = std::make_shared<SelectStmt>();
        if (match_kw("VALUES")) {
            TableSourceAst vts;
            vts.alias = "_values";
            for (;;) {
                expect(TokKind::LParen, "'('");
                std::vector<ExprAstPtr> row;
                if (!check(TokKind::RParen)) {
                    for (;;) {
                        row.push_back(parse_expr());
                        if (!match(TokKind::Comma)) break;
                    }
                }
                expect(TokKind::RParen, "')'");
                if (row.empty()) err("Empty VALUES row is not allowed");
                vts.values_rows.push_back(std::move(row));
                if (!match(TokKind::Comma)) break;
            }
            auto star = std::make_shared<ExprAst>();
            star->kind = ExprAst::Kind::Star;
            s->items.push_back({star, ""});
            s->has_from = true;
            s->from = std::move(vts);
            if (match_kw("ORDER")) {
                expect_kw("BY");
                s->order_by = parse_order_list();
            }
            if (match_kw("LIMIT")) {
                if (!check(TokKind::IntLit)) err("Expected integer after LIMIT");
                s->limit = std::strtoll(next().text.c_str(), nullptr, 10);
            }
            if (match_kw("OFFSET")) {
                if (!check(TokKind::IntLit)) err("Expected integer after OFFSET");
                s->offset = std::strtoll(next().text.c_str(), nullptr, 10);
            }
            return s;
        }
        expect_kw("SELECT");
        if (match_kw("DISTINCT")) {
            if (match_kw("ON")) {
                expect(TokKind::LParen, "'('");
                for (;;) {
                    s->distinct_on.push_back(parse_expr());
                    if (!match(TokKind::Comma)) break;
                }
                expect(TokKind::RParen, "')'");
            } else {
                s->distinct = true;
            }
        } else {
            match_kw("ALL");
        }

        for (;;) {
            SelectItemAst item;
            item.expr = parse_expr();
            item.alias = parse_optional_alias();
            s->items.push_back(std::move(item));
            if (!match(TokKind::Comma)) break;
        }

        if (match_kw("FROM")) {
            s->has_from = true;
            s->from = parse_table_source();
            for (;;) {
                std::string jtype;
                if (match_kw("JOIN")) {
                    jtype = "INNER";
                } else if (match_kw("INNER")) {
                    expect_kw("JOIN");
                    jtype = "INNER";
                } else if (match_kw("LEFT")) {
                    if (match_kw("ASOF")) {
                        expect_kw("JOIN");
                        jtype = "LEFT_ASOF";
                    } else if (match_kw("SEMI")) {
                        expect_kw("JOIN");
                        jtype = "SEMI";
                    } else if (match_kw("ANTI")) {
                        expect_kw("JOIN");
                        jtype = "ANTI";
                    } else {
                        match_kw("OUTER");
                        expect_kw("JOIN");
                        jtype = "LEFT";
                    }
                } else if (match_kw("RIGHT")) {
                    match_kw("OUTER");
                    expect_kw("JOIN");
                    jtype = "RIGHT";
                } else if (match_kw("FULL")) {
                    match_kw("OUTER");
                    expect_kw("JOIN");
                    jtype = "FULL";
                } else if (match_kw("SEMI")) {
                    expect_kw("JOIN");
                    jtype = "SEMI";
                } else if (match_kw("ANTI")) {
                    expect_kw("JOIN");
                    jtype = "ANTI";
                } else if (match_kw("CROSS")) {
                    expect_kw("JOIN");
                    jtype = "CROSS";
                } else if (match_kw("ASOF")) {
                    if (match_kw("LEFT")) {
                        match_kw("OUTER");
                        expect_kw("JOIN");
                        jtype = "LEFT_ASOF";
                    } else {
                        match_kw("INNER");
                        expect_kw("JOIN");
                        jtype = "ASOF";
                    }
                } else if (match(TokKind::Comma)) {
                    jtype = "COMMA";
                } else {
                    break;
                }
                JoinAst j;
                j.join_type = jtype;
                j.right = parse_table_source();
                if (match_kw("ON")) {
                    j.on_expr = parse_expr();
                } else if (match_kw("USING")) {
                    expect(TokKind::LParen, "'('");
                    for (;;) {
                        j.using_cols.push_back(parse_ident_name());
                        if (!match(TokKind::Comma)) break;
                    }
                    expect(TokKind::RParen, "')'");
                } else if (jtype != "CROSS" && jtype != "COMMA") {
                    err("Expected ON or USING clause for " + jtype + " JOIN");
                }
                s->joins.push_back(std::move(j));
            }
        }

        if (match_kw("WHERE")) {
            s->where_expr = parse_expr();
        }
        if (match_kw("GROUP")) {
            expect_kw("BY");
            if (match_kw("ALL")) {
                s->group_by_all = true;
            } else {
                static constexpr size_t kMaxGroupingSets = 1024;
                static constexpr size_t kMaxCubeCols = 10;
                std::vector<std::vector<ExprAstPtr>> gsets = {{}};
                bool used_sets = false;
                for (;;) {
                    if (match_kw("ROLLUP")) {
                        used_sets = true;
                        expect(TokKind::LParen, "'('");
                        std::vector<ExprAstPtr> cols;
                        if (!check(TokKind::RParen)) {
                            for (;;) {
                                cols.push_back(parse_expr());
                                if (cols.size() >= kMaxGroupingSets) {
                                    err("GROUP BY ROLLUP exceeds maximum grouping sets limit (1024)");
                                }
                                if (!match(TokKind::Comma)) break;
                            }
                        }
                        expect(TokKind::RParen, "')'");
                        size_t factor = cols.size() + 1;
                        if (factor > kMaxGroupingSets || gsets.size() > kMaxGroupingSets / factor) {
                            err("GROUP BY grouping sets expansion exceeds maximum limit (1024)");
                        }
                        std::vector<std::vector<ExprAstPtr>> next_gs;
                        next_gs.reserve(gsets.size() * factor);
                        for (const auto& base : gsets) {
                            for (size_t k = cols.size() + 1; k-- > 0;) {
                                auto cur_s = base;
                                for (size_t j = 0; j < k; ++j) cur_s.push_back(cols[j]);
                                next_gs.push_back(std::move(cur_s));
                            }
                        }
                        gsets = std::move(next_gs);
                    } else if (match_kw("CUBE")) {
                        used_sets = true;
                        expect(TokKind::LParen, "'('");
                        std::vector<ExprAstPtr> cols;
                        if (!check(TokKind::RParen)) {
                            for (;;) {
                                cols.push_back(parse_expr());
                                if (cols.size() > kMaxCubeCols) {
                                    err("GROUP BY CUBE supports at most 10 columns (maximum 1024 grouping sets)");
                                }
                                if (!match(TokKind::Comma)) break;
                            }
                        }
                        expect(TokKind::RParen, "')'");
                        size_t n_masks = 1ULL << cols.size();
                        if (gsets.size() > kMaxGroupingSets / n_masks) {
                            err("GROUP BY grouping sets expansion exceeds maximum limit (1024)");
                        }
                        std::vector<std::vector<ExprAstPtr>> next_gs;
                        next_gs.reserve(gsets.size() * n_masks);
                        for (const auto& base : gsets) {
                            for (size_t mask = n_masks; mask-- > 0;) {
                                auto cur_s = base;
                                for (size_t j = 0; j < cols.size(); ++j) {
                                    if (mask & (1ULL << j)) cur_s.push_back(cols[j]);
                                }
                                next_gs.push_back(std::move(cur_s));
                            }
                        }
                        gsets = std::move(next_gs);
                    } else if (check_kw("GROUPING") && check_kw("SETS", 1)) {
                        used_sets = true;
                        next(); next();
                        expect(TokKind::LParen, "'('");
                        std::vector<std::vector<ExprAstPtr>> local_sets;
                        for (;;) {
                            if (local_sets.size() >= kMaxGroupingSets) {
                                err("GROUP BY GROUPING SETS exceeds maximum limit (1024)");
                            }
                            std::vector<ExprAstPtr> ls;
                            if (match(TokKind::LParen)) {
                                if (!check(TokKind::RParen)) {
                                    for (;;) { ls.push_back(parse_expr()); if (!match(TokKind::Comma)) break; }
                                }
                                expect(TokKind::RParen, "')'");
                            } else {
                                ls.push_back(parse_expr());
                            }
                            local_sets.push_back(std::move(ls));
                            if (!match(TokKind::Comma)) break;
                        }
                        expect(TokKind::RParen, "')'");
                        if (gsets.size() > kMaxGroupingSets / local_sets.size()) {
                            err("GROUP BY grouping sets expansion exceeds maximum limit (1024)");
                        }
                        std::vector<std::vector<ExprAstPtr>> next_gs;
                        next_gs.reserve(gsets.size() * local_sets.size());
                        for (const auto& base : gsets) {
                            for (const auto& ls : local_sets) {
                                auto cur_s = base;
                                cur_s.insert(cur_s.end(), ls.begin(), ls.end());
                                next_gs.push_back(std::move(cur_s));
                            }
                        }
                        gsets = std::move(next_gs);
                    } else {
                        auto ge = parse_expr();
                        for (auto& gs : gsets) gs.push_back(ge);
                    }
                    if (!match(TokKind::Comma)) break;
                }
                if (used_sets) {
                    s->grouping_sets = std::move(gsets);
                } else if (!gsets.empty()) {
                    s->group_by = std::move(gsets[0]);
                }
            }
        }
        if (match_kw("HAVING")) {
            s->having_expr = parse_expr();
        }
        if (match_kw("QUALIFY")) {
            s->qualify_expr = parse_expr();
        }
        if (match_kw("ORDER")) {
            expect_kw("BY");
            if (match_kw("ALL")) {
                s->order_by_all = true;
                if (match_kw("DESC")) s->order_by_all_desc = true;
                else match_kw("ASC");
            } else {
                s->order_by = parse_order_list();
            }
        }
        bool has_off = false;
        parse_limit_offset_fetch(s->limit, s->offset, has_off, s->with_ties);
        return s;
    }

    void parse_limit_offset_fetch(
        std::optional<int64_t>& lim,
        int64_t& off,
        bool& has_off,
        bool& with_ties) {
        for (int pass = 0; pass < 3; ++pass) {
            if (!lim.has_value() && match_kw("LIMIT")) {
                if (!check(TokKind::IntLit)) err("Expected integer after LIMIT");
                lim = std::strtoll(next().text.c_str(), nullptr, 10);
                if (match_kw("WITH")) {
                    expect_kw("TIES");
                    with_ties = true;
                }
            } else if (!has_off && match_kw("OFFSET")) {
                if (!check(TokKind::IntLit)) err("Expected integer after OFFSET");
                off = std::strtoll(next().text.c_str(), nullptr, 10);
                has_off = true;
                if (!match_kw("ROWS")) match_kw("ROW");
            } else if (!lim.has_value() && match_kw("FETCH")) {
                if (!match_kw("FIRST")) expect_kw("NEXT");
                if (check(TokKind::IntLit)) {
                    lim = std::strtoll(next().text.c_str(), nullptr, 10);
                } else {
                    lim = 1;
                }
                if (!match_kw("ROWS")) expect_kw("ROW");
                if (match_kw("ONLY")) {
                    with_ties = false;
                } else if (match_kw("WITH")) {
                    expect_kw("TIES");
                    with_ties = true;
                } else {
                    err("Expected ONLY or WITH TIES after FETCH ... ROW(S)");
                }
            } else {
                break;
            }
        }
    }

    std::vector<OrderAst> parse_order_list() {
        std::vector<OrderAst> out;
        for (;;) {
            OrderAst o;
            o.expr = parse_expr();
            if (match_kw("DESC")) o.desc = true;
            else match_kw("ASC");
            if (match_kw("NULLS")) {
                o.nulls_specified = true;
                if (match_kw("FIRST")) o.nulls_first = true;
                else if (match_kw("LAST")) o.nulls_first = false;
                else err("Expected FIRST or LAST after NULLS");
            }
            out.push_back(std::move(o));
            if (!match(TokKind::Comma)) break;
        }
        return out;
    }

    ExprAstPtr parse_expr() { DepthGuard dg(depth_, cur()); return parse_or(); }

    ExprAstPtr parse_or() {
        auto lhs = parse_and();
        while (match_kw("OR")) {
            auto n = std::make_shared<ExprAst>();
            n->kind = ExprAst::Kind::Binary;
            n->sval = "OR";
            n->left = lhs;
            n->right = parse_and();
            lhs = n;
        }
        return lhs;
    }

    ExprAstPtr parse_and() {
        auto lhs = parse_not();
        while (match_kw("AND")) {
            auto n = std::make_shared<ExprAst>();
            n->kind = ExprAst::Kind::Binary;
            n->sval = "AND";
            n->left = lhs;
            n->right = parse_not();
            lhs = n;
        }
        return lhs;
    }

    ExprAstPtr parse_not() {
        if (match_kw("NOT")) {
            DepthGuard dg(depth_, cur());
            if (check_kw("EXISTS")) return parse_exists(true);
            auto n = std::make_shared<ExprAst>();
            n->kind = ExprAst::Kind::Unary;
            n->sval = "NOT";
            n->left = parse_not();
            return n;
        }
        if (check_kw("EXISTS")) return parse_exists(false);
        return parse_comparison();
    }

    ExprAstPtr parse_exists(bool neg) {
        expect_kw("EXISTS");
        expect(TokKind::LParen, "'('");
        auto n = std::make_shared<ExprAst>();
        n->kind = ExprAst::Kind::ExistsSubquery;
        n->negated = neg;
        n->subquery = parse_query();
        expect(TokKind::RParen, "')'");
        return n;
    }

    ExprAstPtr parse_comparison() {
        auto lhs = parse_additive();
        for (;;) {
            if (match_kw("IS")) {
                bool neg = match_kw("NOT");
                expect_kw("NULL");
                auto n = std::make_shared<ExprAst>();
                n->kind = ExprAst::Kind::Unary;
                n->sval = neg ? "IS_NOT_NULL" : "IS_NULL";
                n->left = lhs;
                lhs = n;
                continue;
            }
            bool neg = false;
            if (check_kw("NOT") && (check_kw("IN", 1) || check_kw("BETWEEN", 1) || check_kw("LIKE", 1) || check_kw("ILIKE", 1))) {
                next();
                neg = true;
            }
            if (match_kw("BETWEEN")) {
                auto lo = parse_additive();
                expect_kw("AND");
                auto hi = parse_additive();
                auto n = std::make_shared<ExprAst>();
                n->kind = ExprAst::Kind::Between;
                n->negated = neg;
                n->left = lhs;
                n->right = lo;
                n->third = hi;
                lhs = n;
                continue;
            }
            if (match_kw("IN")) {
                expect(TokKind::LParen, "'('");
                if (check_kw("SELECT") || check_kw("WITH")) {
                    auto n = std::make_shared<ExprAst>();
                    n->kind = ExprAst::Kind::InSubquery;
                    n->negated = neg;
                    n->left = lhs;
                    n->subquery = parse_query();
                    expect(TokKind::RParen, "')'");
                    lhs = n;
                } else {
                    auto n = std::make_shared<ExprAst>();
                    n->kind = ExprAst::Kind::InList;
                    n->negated = neg;
                    n->left = lhs;
                    if (!check(TokKind::RParen)) {
                        for (;;) {
                            n->args.push_back(parse_expr());
                            if (!match(TokKind::Comma)) break;
                        }
                    }
                    expect(TokKind::RParen, "')'");
                    lhs = n;
                }
                continue;
            }
            bool is_like = false;
            bool like_ci = false;
            if (match_kw("LIKE")) { is_like = true; like_ci = false; }
            else if (match_kw("ILIKE")) { is_like = true; like_ci = true; }
            if (is_like) {
                auto pat = parse_additive();
                auto n = std::make_shared<ExprAst>();
                n->kind = ExprAst::Kind::Like;
                n->negated = neg;
                n->case_insensitive = like_ci;
                n->left = lhs;
                n->right = pat;
                lhs = n;
                continue;
            }

            if (match(TokKind::Tilde) || match(TokKind::NotTilde) ||
                match(TokKind::TildeStar) || match(TokKind::NotTildeStar)) {
                TokKind tk = toks_[i_ - 1].kind;
                bool is_not = (tk == TokKind::NotTilde || tk == TokKind::NotTildeStar);
                bool is_ci = (tk == TokKind::TildeStar || tk == TokKind::NotTildeStar);
                auto pat = parse_additive();
                auto fn = std::make_shared<ExprAst>();
                fn->kind = ExprAst::Kind::FuncCall;
                fn->sval = "REGEXP_MATCHES";
                fn->args = {lhs, pat};
                if (is_ci) {
                    auto fl = std::make_shared<ExprAst>();
                    fl->kind = ExprAst::Kind::LitString;
                    fl->sval = "i";
                    fn->args.push_back(fl);
                }
                if (is_not) {
                    auto un = std::make_shared<ExprAst>();
                    un->kind = ExprAst::Kind::Unary;
                    un->sval = "NOT";
                    un->left = fn;
                    lhs = un;
                } else {
                    lhs = fn;
                }
                continue;
            }
            if (match(TokKind::Question)) {
                auto rhs = parse_additive();
                auto fn = std::make_shared<ExprAst>();
                fn->kind = ExprAst::Kind::FuncCall;
                fn->sval = "JSONB_HAS_KEY";
                fn->args = {lhs, rhs};
                lhs = fn;
                continue;
            }
            if (match(TokKind::AtGt) || match(TokKind::LtAt) || match(TokKind::AmpAmp) ||
                match(TokKind::LtLt) || match(TokKind::LtLtEq) ||
                match(TokKind::GtGt) || match(TokKind::GtGtEq)) {
                std::string op_s = toks_[i_ - 1].text;
                auto n = std::make_shared<ExprAst>();
                n->kind = ExprAst::Kind::Binary;
                n->sval = op_s;
                n->left = lhs;
                n->right = parse_additive();
                lhs = n;
                continue;
            }
            std::string op;
            if (match(TokKind::Eq)) op = "=";
            else if (match(TokKind::Neq)) op = "!=";
            else if (match(TokKind::Lt)) op = "<";
            else if (match(TokKind::Le)) op = "<=";
            else if (match(TokKind::Gt)) op = ">";
            else if (match(TokKind::Ge)) op = ">=";
            else break;

            if ((check_kw("ANY") || check_kw("SOME") || check_kw("ALL")) && cur(1).kind == TokKind::LParen) {
                bool is_all = check_kw("ALL");
                next();
                expect(TokKind::LParen, "'('");
                auto arr_e = parse_expr();
                expect(TokKind::RParen, "')'");
                auto n = std::make_shared<ExprAst>();
                n->kind = ExprAst::Kind::ScalarArrayOp;
                n->sval = op;
                n->bval = is_all;
                n->left = lhs;
                n->right = arr_e;
                lhs = n;
                continue;
            }

            auto n = std::make_shared<ExprAst>();
            n->kind = ExprAst::Kind::Binary;
            n->sval = op;
            n->left = lhs;
            n->right = parse_additive();
            lhs = n;
        }
        return lhs;
    }

    ExprAstPtr parse_additive() {
        auto lhs = parse_multiplicative();
        for (;;) {
            std::string op;
            if (match(TokKind::Plus)) op = "+";
            else if (match(TokKind::Minus)) op = "-";
            else if (match(TokKind::Concat)) op = "||";
            else break;
            auto n = std::make_shared<ExprAst>();
            n->kind = ExprAst::Kind::Binary;
            n->sval = op;
            n->left = lhs;
            n->right = parse_multiplicative();
            lhs = n;
        }
        return lhs;
    }

    ExprAstPtr parse_multiplicative() {
        auto lhs = parse_unary();
        for (;;) {
            std::string op;
            if (match(TokKind::Star)) op = "*";
            else if (match(TokKind::Slash)) op = "/";
            else if (match(TokKind::Percent)) op = "%";
            else break;
            auto n = std::make_shared<ExprAst>();
            n->kind = ExprAst::Kind::Binary;
            n->sval = op;
            n->left = lhs;
            n->right = parse_unary();
            lhs = n;
        }
        return lhs;
    }

    static ExprAstPtr make_int_or_float_lit(const std::string& raw, bool negated) {
        errno = 0;
        char* endp = nullptr;
        unsigned long long uv = std::strtoull(raw.c_str(), &endp, 10);
        bool u64_ok = (errno == 0 && endp && *endp == '\0');
        constexpr unsigned long long kI64Max = static_cast<unsigned long long>(std::numeric_limits<int64_t>::max());
        constexpr unsigned long long kI64MinMag = kI64Max + 1ULL; // 9223372036854775808ULL
        if (u64_ok) {
            if (!negated && uv <= kI64Max) {
                auto n = std::make_shared<ExprAst>();
                n->kind = ExprAst::Kind::LitInt;
                n->ival = static_cast<int64_t>(uv);
                return n;
            }
            if (negated && uv <= kI64MinMag) {
                auto n = std::make_shared<ExprAst>();
                n->kind = ExprAst::Kind::LitInt;
                n->ival = (uv == kI64MinMag)
                              ? std::numeric_limits<int64_t>::min()
                              : -static_cast<int64_t>(uv);
                return n;
            }
        }
        auto n = std::make_shared<ExprAst>();
        n->kind = ExprAst::Kind::LitFloat;
        n->sval = negated ? ("-" + raw) : raw;
        double dv = std::strtod(raw.c_str(), nullptr);
        n->dval = negated ? -dv : dv;
        return n;
    }

    ExprAstPtr parse_unary() {
        DepthGuard dg(depth_, cur());
        if (match(TokKind::Minus)) {
            if (check(TokKind::IntLit) &&
                cur(1).kind != TokKind::DoubleColon && cur(1).kind != TokKind::LBracket &&
                cur(1).kind != TokKind::Dot && cur(1).kind != TokKind::Arrow &&
                cur(1).kind != TokKind::DoubleArrow) {
                return make_int_or_float_lit(next().text, true);
            }
            auto inner = parse_unary();
            if (inner->kind == ExprAst::Kind::LitInt) {
                if (inner->ival == std::numeric_limits<int64_t>::min()) {
                    auto n = std::make_shared<ExprAst>();
                    n->kind = ExprAst::Kind::LitFloat;
                    n->sval = "9223372036854775808";
                    n->dval = 9223372036854775808.0;
                    return n;
                }
                inner->ival = -inner->ival;
                return inner;
            }
            if (inner->kind == ExprAst::Kind::LitFloat) {
                inner->dval = -inner->dval;
                if (!inner->sval.empty()) inner->sval = (inner->sval[0] == '-') ? inner->sval.substr(1) : ("-" + inner->sval);
                return inner;
            }
            auto n = std::make_shared<ExprAst>();
            n->kind = ExprAst::Kind::Unary;
            n->sval = "NEG";
            n->left = inner;
            return n;
        }
        if (match(TokKind::Plus)) return parse_unary();
        return parse_postfix();
    }

    ExprAstPtr parse_postfix() {
        auto e = parse_primary();
        for (;;) {
            if (match(TokKind::DoubleColon)) {
                auto c = std::make_shared<ExprAst>();
                c->kind = ExprAst::Kind::Cast;
                c->left = e;
                c->sval = parse_type_name(&c->cast_precision, &c->cast_scale, &c->cast_type_desc);
                e = c;
            } else if (match(TokKind::LBracket)) {
                auto idx = parse_expr();
                expect(TokKind::RBracket, "']'");
                auto sub = std::make_shared<ExprAst>();
                sub->kind = ExprAst::Kind::Subscript;
                sub->left = e;
                sub->right = idx;
                e = sub;
            } else if (match(TokKind::Dot)) {
                auto fa = std::make_shared<ExprAst>();
                fa->kind = ExprAst::Kind::FieldAccess;
                fa->left = e;
                fa->sval = parse_ident_name();
                e = fa;
            } else if (match(TokKind::Arrow) || match(TokKind::DoubleArrow)) {
                bool is_str = (toks_[i_ - 1].kind == TokKind::DoubleArrow);
                ExprAstPtr rhs;
                if (match(TokKind::Minus)) {
                    if (check(TokKind::IntLit)) {
                        rhs = make_int_or_float_lit(next().text, true);
                    } else {
                        auto u = std::make_shared<ExprAst>();
                        u->kind = ExprAst::Kind::Unary;
                        u->sval = "NEG";
                        u->left = parse_primary();
                        rhs = u;
                    }
                } else {
                    match(TokKind::Plus);
                    rhs = parse_primary();
                }
                auto fn = std::make_shared<ExprAst>();
                fn->kind = ExprAst::Kind::FuncCall;
                fn->sval = is_str ? "JSON_ARROW_TEXT" : "JSON_ARROW";
                fn->args = {e, rhs};
                e = fn;
            } else {
                break;
            }
        }
        return e;
    }

    WindowSpecAst parse_window_spec() {
        expect_kw("OVER");
        expect(TokKind::LParen, "'('");
        WindowSpecAst ws;
        if (match_kw("PARTITION")) {
            expect_kw("BY");
            for (;;) {
                ws.partition_by.push_back(parse_expr());
                if (!match(TokKind::Comma)) break;
            }
        }
        if (match_kw("ORDER")) {
            expect_kw("BY");
            ws.order_by = parse_order_list();
        }
        bool is_rows = match_kw("ROWS");
        bool is_range = !is_rows && match_kw("RANGE");
        if (is_rows || is_range) {
            ws.has_frame = true;
            ws.is_range = is_range;
            if (match_kw("BETWEEN")) {
                ws.start = parse_frame_bound();
                expect_kw("AND");
                ws.end = parse_frame_bound();
            } else {
                ws.start = parse_frame_bound();
                ws.end = FrameBoundAst{.kind = FrameBoundAst::Kind::CurrentRow};
            }
        }
        expect(TokKind::RParen, "')'");
        return ws;
    }

    FrameBoundAst parse_frame_bound() {
        if (match_kw("UNBOUNDED")) {
            if (match_kw("PRECEDING")) return FrameBoundAst{.kind = FrameBoundAst::Kind::UnboundedPreceding};
            if (match_kw("FOLLOWING")) return FrameBoundAst{.kind = FrameBoundAst::Kind::UnboundedFollowing};
            err("Expected PRECEDING or FOLLOWING after UNBOUNDED");
        }
        if (match_kw("CURRENT")) {
            expect_kw("ROW");
            return FrameBoundAst{.kind = FrameBoundAst::Kind::CurrentRow};
        }
        if (check(TokKind::IntLit)) {
            int64_t off = std::strtoll(next().text.c_str(), nullptr, 10);
            if (match_kw("PRECEDING")) return FrameBoundAst{.offset = off, .kind = FrameBoundAst::Kind::Preceding};
            if (match_kw("FOLLOWING")) return FrameBoundAst{.offset = off, .kind = FrameBoundAst::Kind::Following};
            err("Expected PRECEDING or FOLLOWING");
        }
        if (check_kw("INTERVAL") || check_kw("CAST")) {
            auto ie = parse_expr();
            WarpInterval iv{};
            if (ie && ie->kind == ExprAst::Kind::LitInterval) {
                iv = ie->iv_val;
            } else if (ie && ie->kind == ExprAst::Kind::Cast && to_upper(ie->sval) == "INTERVAL" &&
                       ie->left && ie->left->kind == ExprAst::Kind::LitString) {
                iv = parse_interval_literal(ie->left->sval);
            } else {
                err("Window RANGE interval bound requires a constant INTERVAL literal");
            }
            if (match_kw("PRECEDING")) return FrameBoundAst{.interval_offset = iv, .kind = FrameBoundAst::Kind::Preceding, .is_interval = true};
            if (match_kw("FOLLOWING")) return FrameBoundAst{.interval_offset = iv, .kind = FrameBoundAst::Kind::Following, .is_interval = true};
            err("Expected PRECEDING or FOLLOWING after INTERVAL");
        }
        err("Invalid window frame bound");
    }

    void parse_star_modifiers(const ExprAstPtr& st) {
        for (;;) {
            if (match_kw("EXCLUDE")) {
                expect(TokKind::LParen, "'('");
                for (;;) {
                    st->star_exclude.push_back(parse_ident_name());
                    if (!match(TokKind::Comma)) break;
                }
                expect(TokKind::RParen, "')'");
            } else if (match_kw("REPLACE")) {
                expect(TokKind::LParen, "'('");
                for (;;) {
                    auto re = parse_expr();
                    expect_kw("AS");
                    std::string cn = parse_ident_name();
                    st->star_replace.emplace_back(std::move(re), std::move(cn));
                    if (!match(TokKind::Comma)) break;
                }
                expect(TokKind::RParen, "')'");
            } else {
                break;
            }
        }
    }

    ExprAstPtr parse_primary() {
        DepthGuard dg(depth_, cur());
        if (match(TokKind::LBracket)) {
            auto n = std::make_shared<ExprAst>();
            n->kind = ExprAst::Kind::ListLit;
            if (!check(TokKind::RBracket)) {
                for (;;) {
                    n->args.push_back(parse_expr());
                    if (!match(TokKind::Comma)) break;
                }
            }
            expect(TokKind::RBracket, "']'");
            return n;
        }
        if (match(TokKind::LBrace)) {
            auto n = std::make_shared<ExprAst>();
            n->kind = ExprAst::Kind::StructLit;
            if (!check(TokKind::RBrace)) {
                for (;;) {
                    std::string fname;
                    if (check(TokKind::StrLit)) fname = next().text;
                    else fname = parse_ident_name();
                    expect(TokKind::Colon, "':'");
                    auto val = parse_expr();
                    n->field_names.push_back(std::move(fname));
                    n->args.push_back(std::move(val));
                    if (!match(TokKind::Comma)) break;
                }
            }
            expect(TokKind::RBrace, "'}'");
            return n;
        }
        if (check_kw("ARRAY") && cur(1).kind == TokKind::LBracket) {
            next();
            expect(TokKind::LBracket, "'['");
            auto n = std::make_shared<ExprAst>();
            n->kind = ExprAst::Kind::ListLit;
            if (!check(TokKind::RBracket)) {
                for (;;) {
                    n->args.push_back(parse_expr());
                    if (!match(TokKind::Comma)) break;
                }
            }
            expect(TokKind::RBracket, "']'");
            return n;
        }
        if (check_kw("MAP") && cur(1).kind == TokKind::LBrace) {
            next();
            expect(TokKind::LBrace, "'{'");
            auto n = std::make_shared<ExprAst>();
            n->kind = ExprAst::Kind::MapLit;
            if (!check(TokKind::RBrace)) {
                for (;;) {
                    auto k = parse_expr();
                    expect(TokKind::Colon, "':'");
                    auto v = parse_expr();
                    n->args.push_back(std::move(k));
                    n->args.push_back(std::move(v));
                    if (!match(TokKind::Comma)) break;
                }
            }
            expect(TokKind::RBrace, "'}'");
            return n;
        }
        if (match(TokKind::Star)) {
            auto n = std::make_shared<ExprAst>();
            n->kind = ExprAst::Kind::Star;
            parse_star_modifiers(n);
            return n;
        }
        if (check(TokKind::IntLit)) {
            return make_int_or_float_lit(next().text, false);
        }
        if (check(TokKind::FloatLit)) {
            auto n = std::make_shared<ExprAst>();
            n->kind = ExprAst::Kind::LitFloat;
            std::string raw = next().text;
            n->sval = raw;
            n->dval = std::strtod(raw.c_str(), nullptr);
            return n;
        }
        if (check(TokKind::StrLit)) {
            auto n = std::make_shared<ExprAst>();
            n->kind = ExprAst::Kind::LitString;
            n->sval = next().text;
            return n;
        }
        if (check(TokKind::Param)) {
            auto n = std::make_shared<ExprAst>();
            n->kind = ExprAst::Kind::Param;
            n->ival = std::strtoll(next().text.c_str(), nullptr, 10);
            return n;
        }
        if (match_kw("NULL")) {
            auto n = std::make_shared<ExprAst>();
            n->kind = ExprAst::Kind::LitNull;
            return n;
        }
        if (match_kw("TRUE")) {
            auto n = std::make_shared<ExprAst>();
            n->kind = ExprAst::Kind::LitBool;
            n->bval = true;
            return n;
        }
        if (match_kw("FALSE")) {
            auto n = std::make_shared<ExprAst>();
            n->kind = ExprAst::Kind::LitBool;
            n->bval = false;
            return n;
        }
        if (check_kw("DATE") && cur(1).kind == TokKind::StrLit) {
            next();
            auto n = std::make_shared<ExprAst>();
            n->kind = ExprAst::Kind::LitDate;
            n->sval = next().text;
            n->ival = parse_date_literal(n->sval);
            return n;
        }
        if (check_kw("TIMESTAMP") && cur(1).kind == TokKind::StrLit) {
            next();
            auto n = std::make_shared<ExprAst>();
            n->kind = ExprAst::Kind::LitTimestamp;
            n->sval = next().text;
            n->ival = parse_timestamp_literal(n->sval);
            return n;
        }
        if (check_kw("TIMESTAMP") && check_kw("WITH", 1) && check_kw("TIME", 2) && check_kw("ZONE", 3) && cur(4).kind == TokKind::StrLit) {
            next(); next(); next(); next();
            auto n = std::make_shared<ExprAst>();
            n->kind = ExprAst::Kind::LitTimestamptz;
            n->sval = next().text;
            n->ival = parse_timestamp_literal(n->sval);
            return n;
        }
        if (check_kw("TIMESTAMPTZ") && cur(1).kind == TokKind::StrLit) {
            next();
            auto n = std::make_shared<ExprAst>();
            n->kind = ExprAst::Kind::LitTimestamptz;
            n->sval = next().text;
            n->ival = parse_timestamp_literal(n->sval);
            return n;
        }
        if (check_kw("TIME") && cur(1).kind == TokKind::StrLit) {
            next();
            auto n = std::make_shared<ExprAst>();
            n->kind = ExprAst::Kind::LitTime;
            n->sval = next().text;
            n->ival = parse_time_literal(n->sval);
            return n;
        }
        if (check_kw("UUID") && cur(1).kind == TokKind::StrLit) {
            next();
            auto n = std::make_shared<ExprAst>();
            n->kind = ExprAst::Kind::LitUuid;
            std::string raw = next().text;
            WarpUuid u = parse_uuid_literal(raw);
            n->sval = format_uuid_literal(u);
            return n;
        }
        if (check_kw("BYTEA") && cur(1).kind == TokKind::StrLit) {
            next();
            auto n = std::make_shared<ExprAst>();
            n->kind = ExprAst::Kind::LitBytea;
            std::string raw = next().text;
            std::string decoded;
            if (!try_parse_bytea_hex(raw, decoded)) err("Invalid BYTEA literal: " + raw);
            n->sval = std::move(decoded);
            return n;
        }
        if ((check_kw("INET") || check_kw("CIDR")) && cur(1).kind == TokKind::StrLit) {
            bool is_cidr = check_kw("CIDR");
            next();
            auto n = std::make_shared<ExprAst>();
            n->kind = ExprAst::Kind::LitInet;
            std::string raw = next().text;
            n->inet_val = parse_inet_literal(raw, is_cidr);
            n->sval = format_inet_literal(n->inet_val);
            return n;
        }
        if (match_kw("INTERVAL")) {
            auto make_single_unit_iv = [](int64_t val, const std::string& unit, WarpInterval& out) -> bool {
                out = WarpInterval{};
                if (unit == "YEAR") {
                    int64_t m = 0;
                    if (__builtin_mul_overflow(val, 12LL, &m) || m < INT32_MIN || m > INT32_MAX) return false;
                    out.months = static_cast<int32_t>(m);
                    return true;
                }
                if (unit == "MONTH") {
                    if (val < INT32_MIN || val > INT32_MAX) return false;
                    out.months = static_cast<int32_t>(val);
                    return true;
                }
                if (unit == "WEEK") {
                    int64_t d = 0;
                    if (__builtin_mul_overflow(val, 7LL, &d) || d < INT32_MIN || d > INT32_MAX) return false;
                    out.days = static_cast<int32_t>(d);
                    return true;
                }
                if (unit == "DAY") {
                    if (val < INT32_MIN || val > INT32_MAX) return false;
                    out.days = static_cast<int32_t>(val);
                    return true;
                }
                int64_t mul = 0;
                if (unit == "HOUR") mul = 3600000000LL;
                else if (unit == "MINUTE") mul = 60000000LL;
                else if (unit == "SECOND") mul = 1000000LL;
                else if (unit == "MILLISECOND") mul = 1000LL;
                else if (unit == "MICROSECOND") mul = 1LL;
                else return false;
                return !__builtin_mul_overflow(val, mul, &out.micros);
            };
            auto norm_unit = [](std::string unit) -> std::string {
                if (unit == "US" || unit == "USEC" || unit == "USECS") return "MICROSECOND";
                if (unit == "MS" || unit == "MSEC" || unit == "MSECS") return "MILLISECOND";
                if (!unit.empty() && unit.back() == 'S') unit.pop_back();
                if (unit == "SEC") return "SECOND";
                if (unit == "MIN") return "MINUTE";
                if (unit == "HR") return "HOUR";
                if (unit == "MON") return "MONTH";
                if (unit == "YR") return "YEAR";
                return unit;
            };
            auto is_valid_unit = [](const std::string& u) -> bool {
                return u == "MICROSECOND" || u == "MILLISECOND" || u == "SECOND" ||
                       u == "MINUTE" || u == "HOUR" || u == "DAY" ||
                       u == "WEEK" || u == "MONTH" || u == "YEAR";
            };

            int64_t val = 0;
            std::string unit;
            WarpInterval iv{};
            bool has_single_unit = false;

            if (check(TokKind::StrLit)) {
                std::string raw = next().text;
                // First check classic single-unit integer form: INTERVAL '90' DAY or INTERVAL '90 days'
                const char* p = raw.c_str();
                while (*p && std::isspace(static_cast<unsigned char>(*p))) ++p;
                int psign = 1;
                if (*p == '-' || *p == '+') { psign = (*p == '-') ? -1 : 1; ++p; }
                const char* dstart = p;
                while (*p && std::isdigit(static_cast<unsigned char>(*p))) ++p;
                if (p > dstart) {
                    const char* q = p;
                    while (*q && std::isspace(static_cast<unsigned char>(*q))) ++q;
                    uint64_t mag = 0;
                    int64_t parsed_i = 0;
                    bool parsed_ok = iv_parse_u64_checked(std::string_view(dstart, static_cast<size_t>(p - dstart)), mag) &&
                                     iv_apply_sign_i64(mag, psign, parsed_i);
                    if (*q == '\0') {
                        // Bare integer inside quotes: check if followed by a unit keyword (INTERVAL '90' DAY)
                        if (check(TokKind::Ident)) {
                            std::string cand = norm_unit(to_upper(cur().text));
                            if (is_valid_unit(cand)) {
                                next();
                                if (!parsed_ok) err("INTERVAL overflow: '" + raw + "'");
                                val = parsed_i;
                                unit = cand;
                                if (!make_single_unit_iv(val, unit, iv)) err("INTERVAL overflow: '" + raw + "'");
                                has_single_unit = true;
                            }
                        }
                    } else if (std::isalpha(static_cast<unsigned char>(*q))) {
                        const char* ustart = q;
                        while (*q && std::isalpha(static_cast<unsigned char>(*q))) ++q;
                        std::string cand = norm_unit(to_upper(std::string(ustart, static_cast<size_t>(q - ustart))));
                        while (*q && std::isspace(static_cast<unsigned char>(*q))) ++q;
                        if (*q == '\0') {
                            if (is_valid_unit(cand)) {
                                if (!parsed_ok) err("INTERVAL overflow: '" + raw + "'");
                                val = parsed_i;
                                unit = cand;
                                if (!make_single_unit_iv(val, unit, iv)) err("INTERVAL overflow: '" + raw + "'");
                                has_single_unit = true;
                            } else {
                                err("Unsupported INTERVAL unit: " + cand);
                            }
                        }
                    }
                }
                if (!has_single_unit) {
                    if (!try_parse_interval_literal(raw, iv)) {
                        err("Invalid INTERVAL literal: '" + raw + "'");
                    }
                }
            } else if (check(TokKind::IntLit) || ((check(TokKind::Minus) || check(TokKind::Plus)) && cur(1).kind == TokKind::IntLit)) {
                int sgn = 1;
                if (match(TokKind::Minus)) sgn = -1;
                else match(TokKind::Plus);
                std::string num_txt = next().text;
                uint64_t mag = 0;
                if (!iv_parse_u64_checked(num_txt, mag) || !iv_apply_sign_i64(mag, sgn, val)) {
                    err("INTERVAL integer overflow: " + num_txt);
                }
                unit = norm_unit(to_upper(parse_ident_name()));
                if (!is_valid_unit(unit)) err("Unsupported INTERVAL unit: " + unit);
                if (!make_single_unit_iv(val, unit, iv)) err("INTERVAL overflow");
                has_single_unit = true;
            } else {
                err("Expected interval value");
            }
            auto n = std::make_shared<ExprAst>();
            n->kind = ExprAst::Kind::LitInterval;
            n->ival = has_single_unit ? val : 0;
            n->sval = has_single_unit ? unit : "";
            n->iv_val = iv;
            return n;
        }
        bool is_cast = false;
        bool is_try = false;
        if (match_kw("CAST")) { is_cast = true; is_try = false; }
        else if (match_kw("TRY_CAST")) { is_cast = true; is_try = true; }
        if (is_cast) {
            expect(TokKind::LParen, "'('");
            auto arg = parse_expr();
            expect_kw("AS");
            int32_t prec = 0, scale = 0;
            TypeDesc ctd;
            std::string tname = parse_type_name(&prec, &scale, &ctd);
            expect(TokKind::RParen, "')'");
            auto n = std::make_shared<ExprAst>();
            n->kind = ExprAst::Kind::Cast;
            n->left = arg;
            n->sval = tname;
            n->cast_precision = prec;
            n->cast_scale = scale;
            n->cast_type_desc = std::move(ctd);
            n->bval = is_try;
            return n;
        }
        if (match_kw("EXTRACT")) {
            expect(TokKind::LParen, "'('");
            std::string part = to_upper(parse_ident_name());
            expect_kw("FROM");
            auto arg = parse_expr();
            expect(TokKind::RParen, "')'");
            auto n = std::make_shared<ExprAst>();
            n->kind = ExprAst::Kind::Extract;
            n->sval = part;
            n->left = arg;
            return n;
        }
        if (match_kw("CASE")) {
            auto n = std::make_shared<ExprAst>();
            n->kind = ExprAst::Kind::Case;
            ExprAstPtr operand;
            if (!check_kw("WHEN")) operand = parse_expr();
            while (match_kw("WHEN")) {
                auto w = parse_expr();
                if (operand) {
                    auto eq = std::make_shared<ExprAst>();
                    eq->kind = ExprAst::Kind::Binary;
                    eq->sval = "=";
                    eq->left = operand;
                    eq->right = w;
                    w = eq;
                }
                expect_kw("THEN");
                auto t = parse_expr();
                n->whens.emplace_back(w, t);
            }
            if (match_kw("ELSE")) n->left = parse_expr();
            expect_kw("END");
            return n;
        }
        if (match(TokKind::LParen)) {
            if (check_kw("SELECT") || check_kw("WITH")) {
                auto n = std::make_shared<ExprAst>();
                n->kind = ExprAst::Kind::ScalarSubquery;
                n->subquery = parse_query();
                expect(TokKind::RParen, "')'");
                return n;
            }
            auto e = parse_expr();
            expect(TokKind::RParen, "')'");
            return e;
        }
        if (check(TokKind::Ident) || check(TokKind::QuotedIdent)) {
            std::string name = next().text;
            if (match(TokKind::LParen)) {
                std::string ufn = to_upper(name);
                if (ufn == "STRUCT_PACK") {
                    auto st = std::make_shared<ExprAst>();
                    st->kind = ExprAst::Kind::StructLit;
                    if (!check(TokKind::RParen)) {
                        for (;;) {
                            if ((check(TokKind::Ident) || check(TokKind::QuotedIdent)) &&
                                (cur(1).kind == TokKind::ColonEq || cur(1).kind == TokKind::FatArrow)) {
                                std::string fname = next().text;
                                next(); // := or =>
                                st->field_names.push_back(std::move(fname));
                                st->args.push_back(parse_expr());
                            } else {
                                auto val = parse_expr();
                                std::string fname;
                                if (match_kw("AS")) fname = parse_ident_name();
                                else if (val->kind == ExprAst::Kind::Column) fname = val->sval;
                                else fname = "f" + std::to_string(st->args.size());
                                st->field_names.push_back(std::move(fname));
                                st->args.push_back(std::move(val));
                            }
                            if (!match(TokKind::Comma)) break;
                        }
                    }
                    expect(TokKind::RParen, "')'");
                    return st;
                }
                auto fn = std::make_shared<ExprAst>();
                fn->kind = ExprAst::Kind::FuncCall;
                fn->sval = ufn;
                if (!check(TokKind::RParen)) {
                    if (match_kw("DISTINCT")) fn->distinct = true;
                    if ((fn->sval == "SUBSTRING" || fn->sval == "SUBSTR")) {
                        fn->args.push_back(parse_expr());
                        if (match_kw("FROM")) {
                            fn->args.push_back(parse_expr());
                            if (match_kw("FOR")) {
                                fn->args.push_back(parse_expr());
                                fn->sval = "ANSI_SUBSTRING";
                            }
                        } else if (match(TokKind::Comma)) {
                            for (;;) {
                                fn->args.push_back(parse_expr());
                                if (!match(TokKind::Comma)) break;
                            }
                        }
                    } else if (fn->sval == "POSITION") {
                        // SQL standard POSITION(needle IN haystack) -> STRPOS(haystack, needle)
                        auto first_arg = parse_additive();
                        if (match_kw("IN")) {
                            auto hay_arg = parse_expr();
                            fn->sval = "STRPOS";
                            fn->args.push_back(std::move(hay_arg));
                            fn->args.push_back(std::move(first_arg));
                        } else {
                            fn->args.push_back(std::move(first_arg));
                            while (match(TokKind::Comma)) {
                                fn->args.push_back(parse_expr());
                            }
                        }
                    } else if (fn->sval == "LIST_TRANSFORM" || fn->sval == "ARRAY_TRANSFORM" ||
                               fn->sval == "LIST_FILTER" || fn->sval == "ARRAY_FILTER") {
                        fn->args.push_back(parse_expr());
                        if (match(TokKind::Comma)) {
                            auto parse_lambda_arg = [&]() -> ExprAstPtr {
                                // Support: x -> expr, (x) -> expr, and lambda x: expr
                                if (check_kw("LAMBDA") && (cur(1).kind == TokKind::Ident || cur(1).kind == TokKind::QuotedIdent) &&
                                    cur(2).kind == TokKind::Colon) {
                                    next(); // LAMBDA
                                    std::string pname = next().text;
                                    next(); // ':'
                                    auto lam = std::make_shared<ExprAst>();
                                    lam->kind = ExprAst::Kind::Lambda;
                                    lam->sval = std::move(pname);
                                    lam->left = parse_expr();
                                    return lam;
                                }
                                if ((check(TokKind::Ident) || check(TokKind::QuotedIdent)) &&
                                    cur(1).kind == TokKind::Arrow) {
                                    std::string pname = next().text;
                                    next(); // '->'
                                    auto lam = std::make_shared<ExprAst>();
                                    lam->kind = ExprAst::Kind::Lambda;
                                    lam->sval = std::move(pname);
                                    lam->left = parse_expr();
                                    return lam;
                                }
                                if (check(TokKind::LParen) &&
                                    (cur(1).kind == TokKind::Ident || cur(1).kind == TokKind::QuotedIdent) &&
                                    cur(2).kind == TokKind::RParen &&
                                    cur(3).kind == TokKind::Arrow) {
                                    next(); // '('
                                    std::string pname = next().text;
                                    next(); // ')'
                                    next(); // '->'
                                    auto lam = std::make_shared<ExprAst>();
                                    lam->kind = ExprAst::Kind::Lambda;
                                    lam->sval = std::move(pname);
                                    lam->left = parse_expr();
                                    return lam;
                                }
                                return parse_expr();
                            };
                            fn->args.push_back(parse_lambda_arg());
                        }
                    } else {
                        for (;;) {
                            fn->args.push_back(parse_expr());
                            if (!match(TokKind::Comma)) break;
                        }
                        if (match_kw("ORDER")) {
                            expect_kw("BY");
                            fn->agg_order_by = parse_order_list();
                        }
                    }
                }
                expect(TokKind::RParen, "')'");
                // Ordered-set aggregate: PERCENTILE_CONT(p) WITHIN GROUP (ORDER BY x [ASC|DESC])
                if (check_kw("WITHIN") && check_kw("GROUP", 1)) {
                    next(); next();
                    expect(TokKind::LParen, "'('");
                    expect_kw("ORDER");
                    expect_kw("BY");
                    auto oe = parse_expr();
                    if (match_kw("DESC")) fn->within_group_desc = true;
                    else match_kw("ASC");
                    expect(TokKind::RParen, "')'");
                    fn->args.push_back(oe);
                }
                // Aggregate FILTER (WHERE pred)
                if (check_kw("FILTER") && cur(1).kind == TokKind::LParen) {
                    next();
                    expect(TokKind::LParen, "'('");
                    expect_kw("WHERE");
                    fn->filter_expr = parse_expr();
                    expect(TokKind::RParen, "')'");
                }
                if (check_kw("OVER")) {
                    fn->window = parse_window_spec();
                }
                return fn;
            }
            if (match(TokKind::Dot)) {
                if (match(TokKind::Star)) {
                    auto st = std::make_shared<ExprAst>();
                    st->kind = ExprAst::Kind::Star;
                    st->table_name = name;
                    parse_star_modifiers(st);
                    return st;
                }
                auto col = std::make_shared<ExprAst>();
                col->kind = ExprAst::Kind::Column;
                col->table_name = name;
                col->sval = parse_ident_name();
                return col;
            }
            std::string un = to_upper(name);
            if (un == "CURRENT_DATE" || un == "CURRENT_TIMESTAMP") {
                auto fn = std::make_shared<ExprAst>();
                fn->kind = ExprAst::Kind::FuncCall;
                fn->sval = un;
                return fn;
            }
            auto col = std::make_shared<ExprAst>();
            col->kind = ExprAst::Kind::Column;
            col->sval = name;
            return col;
        }
        err("Unexpected token in expression: '" + cur().text + "'");
    }
};

}  // namespace

ParsedStmt parse_sql(std::string_view sql) {
    Lexer lex(sql);
    auto toks = lex.tokenize();
    Parser p(std::move(toks), sql);
    return p.parse_stmt();
}

QueryStmtPtr parse_query_only(std::string_view sql) {
    Lexer lex(sql);
    auto toks = lex.tokenize();
    Parser p(std::move(toks), sql);
    return p.parse_only_query();
}

}  // namespace warpdb
