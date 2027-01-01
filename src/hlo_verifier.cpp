#include "tinyxla/hlo_verifier.h"

#include <cstdint>
#include <stdexcept>
#include <string>
#include <unordered_set>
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

void verify_broadcast(const HloInstruction& instruction, std::vector<std::string>& errors) {
    if (instruction.operand_count() != 1) {
        errors.push_back(instruction.name() + ": broadcast must have 1 operand");
        return;
    }

    const HloBroadcastInstruction* broadcast_instruction =
        dynamic_cast<const HloBroadcastInstruction*>(&instruction);

    if (broadcast_instruction == nullptr) {
        errors.push_back(instruction.name() + ": instruction must be of type broadcast");
        return;
    }

    HloInstruction* x = broadcast_instruction->operand(0);
    if (broadcast_instruction->shape().element_type() != x->shape().element_type()) {
        errors.push_back(instruction.name() + ": operand must be of the same element type");
    }

    const std::vector<int64_t>& dims = broadcast_instruction->dimensions();

    if (static_cast<int64_t>(dims.size()) != x->shape().rank()) {
        errors.push_back(broadcast_instruction->name() + ": dimensions must be the same rank");
        return;
    }
    std::vector<bool> seen(broadcast_instruction->shape().rank(), false);
    for (size_t i = 0; i < dims.size(); ++i) {
        int64_t dim = dims[i];
        if (dim < 0 || dim >= broadcast_instruction->shape().rank()) {
            errors.push_back(broadcast_instruction->name() + ": broadcast dimension out of range");
            return;
        }
        if (seen[dim]) {
            errors.push_back(broadcast_instruction->name() + ": duplicate broadcast dimension");
            return;
        }
        seen[dim] = true;
        if (x->shape().dim(static_cast<int64_t>(i)) != broadcast_instruction->shape().dim(dim)) {
            errors.push_back(broadcast_instruction->name() + ": broadcast dimension mismatch");
        }
    }
}

void verify_transpose(const HloInstruction& instruction, std::vector<std::string>& errors) {
    if (instruction.operand_count() != 1) {
        errors.push_back(instruction.name() + ": transpose must have 1 operand");
        return;
    }

    const HloTransposeInstruction* transpose =
        dynamic_cast<const HloTransposeInstruction*>(&instruction);

    if (transpose == nullptr) {
        errors.push_back(instruction.name() + ": instruction must be of type HloTranspose");
        return;
    }
    HloInstruction* x = transpose->operand(0);
    if (transpose->shape().element_type() != x->shape().element_type()) {
        errors.push_back(instruction.name() + ": operand must be of the same element type");
    }

    const std::vector<int64_t> dims = transpose->dimensions();
    if (transpose->shape().rank() != x->shape().rank() ||
        static_cast<int64_t>(dims.size()) != x->shape().rank()) {
        errors.push_back(instruction.name() + ": dimension mismatch");
        return;
    }

    std::vector<bool> seen(transpose->shape().rank(), false);
    for (size_t i = 0; i < dims.size(); ++i) {
        int64_t dim = dims[i];
        if (dim < 0 || dim >= transpose->shape().rank()) {
            errors.push_back(transpose->name() + ": transpose dimension out of range");
            return;
        }
        if (seen[dim]) {
            errors.push_back(transpose->name() + ": duplicate transpose dimension");
            return;
        }
        seen[dim] = true;
        if (transpose->shape().dim(static_cast<int64_t>(i)) != x->shape().dim(dim)) {
            errors.push_back(transpose->name() + ": transpose dimension mismatch");
        }
    }
}

void verify_reduce(const HloInstruction& instruction, std::vector<std::string>& errors) {
    if (instruction.operand_count() != 1) {
        errors.push_back(instruction.name() + ": reduce must have 1 operand");
        return;
    }

    const HloReduceInstruction* reduce = dynamic_cast<const HloReduceInstruction*>(&instruction);
    if (reduce == nullptr) {
        errors.push_back(instruction.name() + ": instruction must be of type HloReduce");
        return;
    }
    const HloInstruction* x = reduce->operand(0);
    if (reduce->shape().element_type() != x->shape().element_type()) {
        errors.push_back(instruction.name() + ": operand must be of the same element type");
    }
    const std::vector<int64_t> dims = reduce->dimensions();
    if (dims.empty()) {
        errors.push_back(instruction.name() + ": reduce dimension cannot be empty");
        return;
    }
    std::vector<bool> reduced(x->shape().rank(), false);
    for (size_t i = 0; i < dims.size(); ++i) {
        int64_t dim = dims[i];
        if (dim < 0 || dim >= x->shape().rank()) {
            errors.push_back(reduce->name() + ": reduce dimension out of range");
            return;
        }
        if (reduced[dim]) {
            errors.push_back(reduce->name() + ": duplicate reduce dimension");
            return;
        }
        reduced[dim] = true;
    }
    std::vector<int64_t> expected_dims;
    for (int64_t i = 0; i < x->shape().rank(); ++i) {
        if (!reduced[i]) {
            expected_dims.push_back(x->shape().dim(i));
        }
    }
    if (reduce->shape().dimensions() != expected_dims) {
        errors.push_back(instruction.name() + ": reduce output dimensions do not match expected");
    }
}

}  // namespace

VerificationResult verify_instruction(const HloInstruction& instruction) {
    VerificationResult result;
    switch (instruction.opcode()) {
        case HloOpcode::BROADCAST:
            verify_broadcast(instruction, result.errors);
            break;
        case HloOpcode::TRANSPOSE:
            verify_transpose(instruction, result.errors);
            break;
        case HloOpcode::REDUCE:
            verify_reduce(instruction, result.errors);
            break;
        case HloOpcode::PARAMETER:
            verify_parameter(instruction, result.errors);
            break;
        case HloOpcode::RESHAPE:
            verify_reshape(instruction, result.errors);
            break;
        case HloOpcode::CONSTANT:
            verify_constant(instruction, result.errors);
            break;
        case HloOpcode::EXP:
        case HloOpcode::NEGATE:
            verify_unary(instruction, result.errors);
            break;
        case HloOpcode::ADD:
        case HloOpcode::SUBTRACT:
        case HloOpcode::MULTIPLY:
        case HloOpcode::DIVIDE:
        case HloOpcode::MAXIMUM:
            verify_binary(instruction, result.errors);
            break;
        case HloOpcode::DOT:
            verify_dot(instruction, result.errors);
            break;
    }
    return result;
}

VerificationResult verify_computation(const HloComputation& computation) {
    VerificationResult result;
    if (computation.root_instruction() == nullptr) {
        result.errors.push_back(computation.name() + ": computation root instruction is null");
    }
    try {
        computation.make_instructions_topological_sort();
    } catch (const std::logic_error&) {
        result.errors.push_back(computation.name() + ": cycle exists in the computation graph");
    }
    std::unordered_set<const HloInstruction*> owned;
    for (const std::unique_ptr<HloInstruction>& inst : computation.instructions()) {
        owned.insert(inst.get());
    }
    for (const std::unique_ptr<HloInstruction>& inst : computation.instructions()) {
        for (const HloInstruction* operand : inst->operands()) {
            if (!owned.count(operand)) {
                result.errors.push_back(operand->name() +
                                        ": operand does not belong to computation");
            }
        }
    }
    const std::vector<HloParameterInstruction*> params = computation.parameter_instructions();
    for (size_t i = 0; i < params.size(); ++i) {
        if (params[i]->parameter_number() != static_cast<int64_t>(i)) {
            result.errors.push_back(params[i]->name() +
                                    ": parameter number must be contiguous 0..N");
        }
    }
    for (const std::unique_ptr<HloInstruction>& inst : computation.instructions()) {
        VerificationResult inst_result = verify_instruction(*inst);
        result.errors.insert(result.errors.end(), inst_result.errors.begin(),
                             inst_result.errors.end());
    }
    return result;
}

VerificationResult verify_module(const HloModule& module) {
    VerificationResult result;
    if (module.entry_computation() == nullptr) {
        result.errors.push_back(module.name() + ": module entry computation is null");
    }
    for (const std::unique_ptr<HloComputation>& computation : module.computations()) {
        VerificationResult comp_result = verify_computation(*computation);
        result.errors.insert(result.errors.end(), comp_result.errors.begin(),
                             comp_result.errors.end());
    }
    return result;
}

}  // namespace tinyxla