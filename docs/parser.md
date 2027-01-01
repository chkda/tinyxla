# TinyHLO Text Parser Specification

The parser converts TinyHLO text IR (matching the output of `HloModule::to_string()`) into an `HloModule`. Parsing is purely syntactic and **separate from semantic verification** (`verify_module`).

**Header:** `include/tinyxla/hlo_parser.h`  
**Source:** `src/hlo_parser.cpp`

---

## 1. Public API

```cpp
namespace tinyxla {

// Parses a TinyHLO text module into an HloModule.
// Throws std::invalid_argument on syntax errors or undefined operand references.
std::unique_ptr<HloModule> parse_hlo_module(const std::string& text);

}  // namespace tinyxla
```

---

## 2. Grammar

```ebnf
module       ::= "HloModule" IDENT computation* EOF
computation  ::= ["ENTRY"] IDENT "{" instruction* "}"
instruction  ::= ["ROOT"] PERCENT_IDENT "=" shape IDENT "(" args ")" attr*
shape        ::= ("f32" | "i32" | "i64" | "pred") "[" [INT ("," INT)*] "]"
args         ::= INT                                      // parameter(0)
               | NUMBER | "{" [NUMBER ("," NUMBER)*] "}"  // constant(0) / constant({1,2})
               | [PERCENT_IDENT ("," PERCENT_IDENT)*]     // normal ops
attr         ::= "," "dimensions" "=" "{" [INT ("," INT)*] "}"
               | "," "kind" "=" ("sum" | "max" | "min")
```

- Whitespace (`' '`, `'\t'`, `'\r'`, `'\n'`) and `// ...` line comments are ignored.
- Round-trip property: for any valid `HloModule m`, `parse_hlo_module(m.to_string())->to_string() == m.to_string()`.
