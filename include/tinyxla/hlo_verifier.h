#pragma once
#include <string>
#include <vector>

#include "tinyxla/hlo_computation.h"
#include "tinyxla/hlo_instruction.h"
#include "tinyxla/hlo_module.h"

namespace tinyxla {

struct VerificationResult {
    std::vector<std::string> errors;

    bool ok() const;
    std::string summary() const;
};

VerificationResult verify_module(const HloModule& module);
VerificationResult verify_computation(const HloComputation& computation);
VerificationResult verify_instruction(const HloInstruction& instruction);

}  // namespace tinyxla