#include "tinyxla/hlo_parser.h"

#include <cctype>
#include <cstdint>
#include <memory>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "tinyxla/hlo_computation.h"
#include "tinyxla/hlo_instruction.h"
#include "tinyxla/hlo_module.h"
#include "tinyxla/shape.h"

namespace tinyxla {

namespace {

enum class TokenKind {
    IDENT,
    PERCENT_IDENT,
    NUMBER,
    LBRACE,
    RBRACE,
    LPAREN,
    RPAREN,
    LBRACKET,
    RBRACKET,
    COMMA,
    EQUALS,
    END_OF_FILE
};

struct Token {
    TokenKind kind;
    std::string text;
    int line;
    int col;
};

bool is_ident_start(char c) {
    return std::isalpha(static_cast<unsigned char>(c)) || c == '_';
}

bool is_ident_char(char c) {
    return std::isalnum(static_cast<unsigned char>(c)) || c == '_' || c == '.';
}

std::vector<Token> tokenize(const std::string& text) {
    std::vector<Token> tokens;
    size_t i = 0;
    int line = 1;
    int col = 1;

    auto advance = [&]() {
        if (text[i] == '\n') {
            ++line;
            col = 1;
        } else {
            ++col;
        }
        ++i;
    };

    while (i < text.size()) {
        char c = text[i];

        if (std::isspace(static_cast<unsigned char>(c))) {
            advance();
            continue;
        }

        // Line comment: // ...
        if (c == '/' && i + 1 < text.size() && text[i + 1] == '/') {
            while (i < text.size() && text[i] != '\n') {
                advance();
            }
            continue;
        }

        int start_line = line;
        int start_col = col;

        switch (c) {
            case '{':
                tokens.push_back({TokenKind::LBRACE, "{", start_line, start_col});
                advance();
                continue;
            case '}':
                tokens.push_back({TokenKind::RBRACE, "}", start_line, start_col});
                advance();
                continue;
            case '(':
                tokens.push_back({TokenKind::LPAREN, "(", start_line, start_col});
                advance();
                continue;
            case ')':
                tokens.push_back({TokenKind::RPAREN, ")", start_line, start_col});
                advance();
                continue;
            case '[':
                tokens.push_back({TokenKind::LBRACKET, "[", start_line, start_col});
                advance();
                continue;
            case ']':
                tokens.push_back({TokenKind::RBRACKET, "]", start_line, start_col});
                advance();
                continue;
            case ',':
                tokens.push_back({TokenKind::COMMA, ",", start_line, start_col});
                advance();
                continue;
            case '=':
                tokens.push_back({TokenKind::EQUALS, "=", start_line, start_col});
                advance();
                continue;
            default:
                break;
        }

        // %name
        if (c == '%') {
            advance();
            std::string name;
            while (i < text.size() && is_ident_char(text[i])) {
                name.push_back(text[i]);
                advance();
            }
            if (name.empty()) {
                throw std::invalid_argument("Expected instruction name after '%' at line " +
                                            std::to_string(start_line) + ":" +
                                            std::to_string(start_col));
            }
            tokens.push_back({TokenKind::PERCENT_IDENT, std::move(name), start_line, start_col});
            continue;
        }

        // Identifier / keyword
        if (is_ident_start(c)) {
            std::string ident;
            while (i < text.size() && is_ident_char(text[i])) {
                ident.push_back(text[i]);
                advance();
            }
            tokens.push_back({TokenKind::IDENT, std::move(ident), start_line, start_col});
            continue;
        }

        // Number: optional '-', digits, optional '.digits', optional 'e/E[+-]digits'
        if (std::isdigit(static_cast<unsigned char>(c)) ||
            (c == '-' && i + 1 < text.size() &&
             std::isdigit(static_cast<unsigned char>(text[i + 1])))) {
            std::string num;
            if (c == '-') {
                num.push_back(c);
                advance();
            }
            while (i < text.size() && std::isdigit(static_cast<unsigned char>(text[i]))) {
                num.push_back(text[i]);
                advance();
            }
            if (i < text.size() && text[i] == '.') {
                num.push_back('.');
                advance();
                while (i < text.size() && std::isdigit(static_cast<unsigned char>(text[i]))) {
                    num.push_back(text[i]);
                    advance();
                }
            }
            if (i < text.size() && (text[i] == 'e' || text[i] == 'E')) {
                num.push_back(text[i]);
                advance();
                if (i < text.size() && (text[i] == '+' || text[i] == '-')) {
                    num.push_back(text[i]);
                    advance();
                }
                while (i < text.size() && std::isdigit(static_cast<unsigned char>(text[i]))) {
                    num.push_back(text[i]);
                    advance();
                }
            }
            tokens.push_back({TokenKind::NUMBER, std::move(num), start_line, start_col});
            continue;
        }

        throw std::invalid_argument(std::string("Unexpected character '") + c + "' at line " +
                                    std::to_string(start_line) + ":" + std::to_string(start_col));
    }

    tokens.push_back({TokenKind::END_OF_FILE, "", line, col});
    return tokens;
}

PrimitiveType parse_primitive_type(const Token& tok) {
    if (tok.text == "f32") {
        return PrimitiveType::F32;
    }
    if (tok.text == "i32") {
        return PrimitiveType::I32;
    }
    if (tok.text == "i64") {
        return PrimitiveType::I64;
    }
    if (tok.text == "pred") {
        return PrimitiveType::PRED;
    }
    throw std::invalid_argument("Unknown primitive type '" + tok.text + "' at line " +
                                std::to_string(tok.line) + ":" + std::to_string(tok.col));
}

HloOpcode parse_opcode(const Token& tok) {
    if (tok.text == "parameter") {
        return HloOpcode::PARAMETER;
    }
    if (tok.text == "constant") {
        return HloOpcode::CONSTANT;
    }
    if (tok.text == "add") {
        return HloOpcode::ADD;
    }
    if (tok.text == "sub") {
        return HloOpcode::SUBTRACT;
    }
    if (tok.text == "mul") {
        return HloOpcode::MULTIPLY;
    }
    if (tok.text == "div") {
        return HloOpcode::DIVIDE;
    }
    if (tok.text == "max") {
        return HloOpcode::MAXIMUM;
    }
    if (tok.text == "neg") {
        return HloOpcode::NEGATE;
    }
    if (tok.text == "exp") {
        return HloOpcode::EXP;
    }
    if (tok.text == "dot") {
        return HloOpcode::DOT;
    }
    if (tok.text == "broadcast") {
        return HloOpcode::BROADCAST;
    }
    if (tok.text == "reshape") {
        return HloOpcode::RESHAPE;
    }
    if (tok.text == "transpose") {
        return HloOpcode::TRANSPOSE;
    }
    if (tok.text == "reduce") {
        return HloOpcode::REDUCE;
    }
    throw std::invalid_argument("Unknown opcode '" + tok.text + "' at line " +
                                std::to_string(tok.line) + ":" + std::to_string(tok.col));
}

ReductionKind parse_reduction_kind(const Token& tok) {
    if (tok.text == "sum") {
        return ReductionKind::SUM;
    }
    if (tok.text == "max") {
        return ReductionKind::MAX;
    }
    if (tok.text == "min") {
        return ReductionKind::MIN;
    }
    throw std::invalid_argument("Unknown reduction kind '" + tok.text + "' at line " +
                                std::to_string(tok.line) + ":" + std::to_string(tok.col));
}

class HloParser {
public:
    explicit HloParser(std::vector<Token> tokens) : tokens_(std::move(tokens)) {}

    std::unique_ptr<HloModule> parse_module() {
        expect_keyword("HloModule");
        std::string module_name = expect(TokenKind::IDENT, "module name").text;
        auto module = std::make_unique<HloModule>(std::move(module_name));

        while (peek().kind != TokenKind::END_OF_FILE) {
            bool is_entry = false;
            if (peek().kind == TokenKind::IDENT && peek().text == "ENTRY") {
                is_entry = true;
                consume();
            }
            auto comp = parse_computation();
            if (is_entry) {
                module->add_entry_computation(std::move(comp));
            } else {
                module->add_computation(std::move(comp));
            }
        }
        return module;
    }

private:
    const Token& peek() const { return tokens_[pos_]; }

    const Token& consume() {
        const Token& tok = tokens_[pos_];
        if (pos_ + 1 < tokens_.size()) {
            ++pos_;
        }
        return tok;
    }

    const Token& expect(TokenKind kind, const std::string& description) {
        const Token& tok = peek();
        if (tok.kind != kind) {
            throw std::invalid_argument("Expected " + description + " at line " +
                                        std::to_string(tok.line) + ":" + std::to_string(tok.col) +
                                        ", got '" + tok.text + "'");
        }
        return consume();
    }

    void expect_keyword(const std::string& kw) {
        const Token& tok = expect(TokenKind::IDENT, "'" + kw + "'");
        if (tok.text != kw) {
            throw std::invalid_argument("Expected '" + kw + "' at line " +
                                        std::to_string(tok.line) + ":" + std::to_string(tok.col) +
                                        ", got '" + tok.text + "'");
        }
    }

    int64_t parse_int64() {
        const Token& tok = expect(TokenKind::NUMBER, "integer");
        size_t parsed = 0;
        int64_t value = std::stoll(tok.text, &parsed);
        if (parsed != tok.text.size()) {
            throw std::invalid_argument("Expected integer at line " + std::to_string(tok.line) +
                                        ":" + std::to_string(tok.col) + ", got '" + tok.text + "'");
        }
        return value;
    }

    float parse_float() {
        const Token& tok = expect(TokenKind::NUMBER, "number");
        size_t parsed = 0;
        float value = std::stof(tok.text, &parsed);
        if (parsed != tok.text.size()) {
            throw std::invalid_argument("Invalid number '" + tok.text + "' at line " +
                                        std::to_string(tok.line) + ":" + std::to_string(tok.col));
        }
        return value;
    }

    std::vector<int64_t> parse_int_list(TokenKind open_tok, TokenKind close_tok,
                                        const std::string& open_desc,
                                        const std::string& close_desc) {
        expect(open_tok, open_desc);
        std::vector<int64_t> result;
        if (peek().kind != close_tok) {
            result.push_back(parse_int64());
            while (peek().kind == TokenKind::COMMA) {
                consume();
                result.push_back(parse_int64());
            }
        }
        expect(close_tok, close_desc);
        return result;
    }

    Shape parse_shape() {
        const Token& type_tok = expect(TokenKind::IDENT, "primitive type");
        PrimitiveType ptype = parse_primitive_type(type_tok);
        std::vector<int64_t> dims = parse_int_list(TokenKind::LBRACKET, TokenKind::RBRACKET, "'['", "']'");
        return Shape(ptype, std::move(dims));
    }

    std::vector<HloInstruction*> parse_operand_list(const HloComputation& comp) {
        expect(TokenKind::LPAREN, "'('");
        std::vector<HloInstruction*> operands;
        if (peek().kind != TokenKind::RPAREN) {
            auto lookup_operand = [&]() -> HloInstruction* {
                const Token& tok = expect(TokenKind::PERCENT_IDENT, "operand name");
                HloInstruction* op = comp.find_instruction(tok.text);
                if (op == nullptr) {
                    throw std::invalid_argument("Undefined operand '%" + tok.text + "' at line " +
                                                std::to_string(tok.line) + ":" +
                                                std::to_string(tok.col));
                }
                return op;
            };
            operands.push_back(lookup_operand());
            while (peek().kind == TokenKind::COMMA) {
                consume();
                operands.push_back(lookup_operand());
            }
        }
        expect(TokenKind::RPAREN, "')'");
        return operands;
    }

    std::vector<int64_t> parse_dimensions_attr() {
        expect(TokenKind::COMMA, "',' before dimensions");
        expect_keyword("dimensions");
        expect(TokenKind::EQUALS, "'='");
        return parse_int_list(TokenKind::LBRACE, TokenKind::RBRACE, "'{'", "'}'");
    }

    std::unique_ptr<HloComputation> parse_computation() {
        std::string comp_name = expect(TokenKind::IDENT, "computation name").text;
        expect(TokenKind::LBRACE, "'{'");

        auto comp = std::make_unique<HloComputation>(std::move(comp_name));
        while (peek().kind != TokenKind::RBRACE) {
            if (peek().kind == TokenKind::END_OF_FILE) {
                throw std::invalid_argument("Unexpected end of file inside computation '" +
                                            comp->name() + "'");
            }
            parse_instruction(*comp);
        }
        expect(TokenKind::RBRACE, "'}'");
        return comp;
    }

    void parse_instruction(HloComputation& comp) {
        bool is_root = false;
        if (peek().kind == TokenKind::IDENT && peek().text == "ROOT") {
            is_root = true;
            consume();
        }

        std::string name = expect(TokenKind::PERCENT_IDENT, "instruction name").text;
        expect(TokenKind::EQUALS, "'='");
        Shape shape = parse_shape();
        const Token& op_tok = expect(TokenKind::IDENT, "opcode");
        HloOpcode opcode = parse_opcode(op_tok);

        std::unique_ptr<HloInstruction> inst;

        if (opcode == HloOpcode::PARAMETER) {
            expect(TokenKind::LPAREN, "'('");
            int64_t param_num = parse_int64();
            expect(TokenKind::RPAREN, "')'");
            inst = std::make_unique<HloParameterInstruction>(std::move(shape), std::move(name),
                                                             param_num);
        } else if (opcode == HloOpcode::CONSTANT) {
            expect(TokenKind::LPAREN, "'('");
            std::vector<float> values;
            if (peek().kind == TokenKind::LBRACE) {
                consume();
                if (peek().kind != TokenKind::RBRACE) {
                    values.push_back(parse_float());
                    while (peek().kind == TokenKind::COMMA) {
                        consume();
                        values.push_back(parse_float());
                    }
                }
                expect(TokenKind::RBRACE, "'}'");
            } else {
                values.push_back(parse_float());
            }
            expect(TokenKind::RPAREN, "')'");
            inst = std::make_unique<HloConstantInstruction>(std::move(shape), std::move(name),
                                                            std::move(values));
        } else if (opcode == HloOpcode::BROADCAST) {
            auto operands = parse_operand_list(comp);
            if (operands.size() != 1) {
                throw std::invalid_argument("broadcast expects 1 operand at line " +
                                            std::to_string(op_tok.line));
            }
            auto dims = parse_dimensions_attr();
            inst = std::make_unique<HloBroadcastInstruction>(std::move(shape), std::move(name),
                                                             operands[0], std::move(dims));
        } else if (opcode == HloOpcode::TRANSPOSE) {
            auto operands = parse_operand_list(comp);
            if (operands.size() != 1) {
                throw std::invalid_argument("transpose expects 1 operand at line " +
                                            std::to_string(op_tok.line));
            }
            auto dims = parse_dimensions_attr();
            inst = std::make_unique<HloTransposeInstruction>(std::move(shape), std::move(name),
                                                             operands[0], std::move(dims));
        } else if (opcode == HloOpcode::REDUCE) {
            auto operands = parse_operand_list(comp);
            if (operands.size() != 1) {
                throw std::invalid_argument("reduce expects 1 operand at line " +
                                            std::to_string(op_tok.line));
            }
            auto dims = parse_dimensions_attr();
            expect(TokenKind::COMMA, "',' before kind");
            expect_keyword("kind");
            expect(TokenKind::EQUALS, "'='");
            const Token& kind_tok = expect(TokenKind::IDENT, "reduction kind");
            ReductionKind kind = parse_reduction_kind(kind_tok);
            inst = std::make_unique<HloReduceInstruction>(std::move(shape), std::move(name),
                                                          operands[0], std::move(dims), kind);
        } else {
            auto operands = parse_operand_list(comp);
            inst = std::make_unique<HloInstruction>(opcode, std::move(shape), std::move(name),
                                                    std::move(operands));
        }

        HloInstruction* raw = comp.add_instruction(std::move(inst));
        if (is_root) {
            comp.set_root_instruction(raw);
        }
    }

    std::vector<Token> tokens_;
    size_t pos_ = 0;
};

}  // namespace

std::unique_ptr<HloModule> parse_hlo_module(const std::string& text) {
    HloParser parser(tokenize(text));
    return parser.parse_module();
}

}  // namespace tinyxla
