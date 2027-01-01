#pragma once

#include <memory>
#include <string>

#include "tinyxla/hlo_module.h"

namespace tinyxla {

// Parses TinyHLO text IR into an HloModule without running semantic verification.
// Throws std::invalid_argument on lexical/syntax errors or unknown operand references.
std::unique_ptr<HloModule> parse_hlo_module(const std::string& text);

}  // namespace tinyxla
