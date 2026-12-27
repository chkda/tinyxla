#include "tinyxla/hlo_verifier.h"

#include <string>
#include <vector>

#include "tinyxla/hlo_computation.h"
#include "tinyxla/hlo_instruction.h"
#include "tinyxla/hlo_module.h"

namespace tinyxla {

bool VerificationResult::ok() const {
    return errors.empty();
}

std::string VerificationResult::summary() const {
    if (ok()) {
        return "OK";
    }
    std::string result;
    for (const std::string& error : errors) {
        result += error + "\n";
    }
    return result;
}

namespace {

void verify_parameter(const HloInstruction& instruction, std::vector<std::string>& errors) {
    if (instruction.operand_count() > 0) {
        errors.push_back(instruction.name() + ": parameter must have 0 operands");
    }
    if (dynamic_cast<const HloParameterInstruction*>(&instruction) == nullptr) {
        errors.push_back(instruction.name() + ": parameter opcode must be HloParameterInstruction");
    }
}

void verify_constant(const HloInstruction& instruction, std::vector<std::string>& errors) {
    if (instruction.operand_count() > 0) {
        errors.push_back(instruction.name() + ": constant must have 0 operands");
    }
    const HloConstantInstruction* constant =
        dynamic_cast<const HloConstantInstruction*>(&instruction);
    if (constant == nullptr) {
        errors.push_back(instruction.name() + ": constant opcode must be HloConstantInstruction");
        return;
    }
    if (constant->shape().element_type() != PrimitiveType::F32) {
        errors.push_back(instruction.name() + ": constant shape must be of type F32");
    }
    if (constant->shape().num_elements() != static_cast<int64_t>(constant->values().size())) {
        std::string msg = instruction.name() + ": shape and const elements in values dont match up";
        errors.push_back(msg);
    }
}

void verify_unary(const HloInstruction& instruction, std::vector<std::string>& errors) {
    if (instruction.operand_count() != 1) {
        errors.push_back(instruction.name() + ": unary must have 1 operand");
        return;
    }
    HloInstruction* x = instruction.operand(0);
    if (instruction.shape().element_type() != x->shape().element_type()) {
        errors.push_back(instruction.name() + ": operand must be of the same element type");
    }
    if (instruction.shape().dimensions() != x->shape().dimensions()) {
        errors.push_back(instruction.name() + ": unary output and operand dimensions must match");
    }
    if (instruction.opcode() == HloOpcode::NEGATE &&
        instruction.shape().element_type() == PrimitiveType::PRED) {
        errors.push_back(instruction.name() + ": negate does not support PRED type");
    }
    if (instruction.opcode() == HloOpcode::EXP &&
        instruction.shape().element_type() != PrimitiveType::F32) {
        errors.push_back(instruction.name() + ": exp requires F32 element type");
    }
}

void verify_binary(const HloInstruction& instruction, std::vector<std::string>& errors) {
    if (instruction.operand_count() != 2) {
        errors.push_back(instruction.name() + ": binary must have 2 operands");
        return;
    }
    HloInstruction* lhs = instruction.operand(0);
    HloInstruction* rhs = instruction.operand(1);
    if (instruction.shape().element_type() != lhs->shape().element_type() ||
        lhs->shape().element_type() != rhs->shape().element_type()) {
        errors.push_back(instruction.name() + ": operand must be of the same element type");
    }
    if (instruction.shape().dimensions() != lhs->shape().dimensions() ||
        lhs->shape().dimensions() != rhs->shape().dimensions()) {
        errors.push_back(instruction.name() + ": operand must have the same dimensions");
    }
}

void verify_dot(const HloInstruction& instruction, std::vector<std::string>& errors) {
    if (instruction.operand_count() != 2) {
        errors.push_back(instruction.name() + ": dot must have 2 operands");
        return;
    }
    HloInstruction* lhs = instruction.operand(0);
    HloInstruction* rhs = instruction.operand(1);
    if (instruction.shape().element_type() != lhs->shape().element_type() ||
        lhs->shape().element_type() != rhs->shape().element_type()) {
        errors.push_back(instruction.name() + ": operand must be of the same element type");
    }
    if (lhs->shape().rank() != 2 || rhs->shape().rank() != 2 || instruction.shape().rank() != 2) {
        errors.push_back(instruction.name() + ": dot operands and output must all have rank 2");
        return;
    }
    if (lhs->shape().dim(1) != rhs->shape().dim(0) ||
        lhs->shape().dim(0) != instruction.shape().dim(0) ||
        rhs->shape().dim(1) != instruction.shape().dim(1)) {
        errors.push_back(instruction.name() + ": dot dimensions are incompatible");
    }
}

void verify_reshape(const HloInstruction& instruction, std::vector<std::string>& errors) {
    if (instruction.operand_count() != 1) {
        errors.push_back(instruction.name() + ": reshape must have 1 operand");
        return;
    }
    HloInstruction* x = instruction.operand(0);
    if (instruction.shape().element_type() != x->shape().element_type()) {
        errors.push_back(instruction.name() + ": operand must be of the same element type");
    }
    if (instruction.shape().num_elements() != x->shape().num_elements()) {
        errors.push_back(instruction.name() + ": reshape must have the same elements");
    }
}

}  // namespace

}  // namespace tinyxla