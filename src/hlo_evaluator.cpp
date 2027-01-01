#include "tinyxla/hlo_evaluator.h"

#include <cmath>
#include <memory>
#include <stdexcept>
#include <unordered_map>
#include <utility>
#include <vector>

#include "tinyxla/hlo_module.h"
#include "tinyxla/hlo_verifier.h"
#include "tinyxla/tensor.h"

namespace tinyxla {

namespace {

Tensor eval_add(const HloInstruction& instruction,
                const std::unordered_map<const HloInstruction*, Tensor>& values) {
    const Tensor& lhs = values.at(instruction.operand(0));
    const Tensor& rhs = values.at(instruction.operand(1));
    Tensor out(instruction.shape());
    for (size_t i = 0; i < lhs.data().size(); ++i) {
        out.data()[i] = lhs.data()[i] + rhs.data()[i];
    }
    return out;
}

Tensor eval_sub(const HloInstruction& instruction,
                const std::unordered_map<const HloInstruction*, Tensor>& values) {
    const Tensor& lhs = values.at(instruction.operand(0));
    const Tensor& rhs = values.at(instruction.operand(1));
    Tensor out(instruction.shape());
    for (size_t i = 0; i < lhs.data().size(); ++i) {
        out.data()[i] = lhs.data()[i] - rhs.data()[i];
    }
    return out;
}

Tensor eval_mul(const HloInstruction& instruction,
                const std::unordered_map<const HloInstruction*, Tensor>& values) {
    const Tensor& lhs = values.at(instruction.operand(0));
    const Tensor& rhs = values.at(instruction.operand(1));
    Tensor out(instruction.shape());
    for (size_t i = 0; i < lhs.data().size(); ++i) {
        out.data()[i] = lhs.data()[i] * rhs.data()[i];
    }
    return out;
}

Tensor eval_div(const HloInstruction& instruction,
                const std::unordered_map<const HloInstruction*, Tensor>& values) {
    const Tensor& lhs = values.at(instruction.operand(0));
    const Tensor& rhs = values.at(instruction.operand(1));
    Tensor out(instruction.shape());
    for (size_t i = 0; i < lhs.data().size(); ++i) {
        out.data()[i] = lhs.data()[i] / rhs.data()[i];
    }
    return out;
}

Tensor eval_max(const HloInstruction& instruction,
                const std::unordered_map<const HloInstruction*, Tensor>& values) {
    const Tensor& lhs = values.at(instruction.operand(0));
    const Tensor& rhs = values.at(instruction.operand(1));
    Tensor out(instruction.shape());
    for (size_t i = 0; i < lhs.data().size(); ++i) {
        out.data()[i] = std::max(lhs.data()[i], rhs.data()[i]);
    }
    return out;
}

Tensor eval_exp(const HloInstruction& instruction,
                const std::unordered_map<const HloInstruction*, Tensor>& values) {
    const Tensor& x = values.at(instruction.operand(0));
    Tensor out(instruction.shape());
    for (size_t i = 0; i < x.data().size(); ++i) {
        out.data()[i] = std::exp(x.data()[i]);
    }
    return out;
}

Tensor eval_neg(const HloInstruction& instruction,
                const std::unordered_map<const HloInstruction*, Tensor>& values) {
    const Tensor& x = values.at(instruction.operand(0));
    Tensor out(instruction.shape());
    for (size_t i = 0; i < x.data().size(); ++i) {
        out.data()[i] = -x.data()[i];
    }
    return out;
}

Tensor eval_instruction(const HloInstruction& instruction, const std::vector<Tensor>& args,
                        const std::unordered_map<const HloInstruction*, Tensor>& values) {
    if (instruction.shape().element_type() != PrimitiveType::F32) {
        throw std::invalid_argument("element type FP32 is supported only");
    }
    switch (instruction.opcode()) {
        case HloOpcode::ADD:
            return eval_add(instruction, values);
        case HloOpcode::SUBTRACT:
            return eval_sub(instruction, values);
        case HloOpcode::MULTIPLY:
            return eval_mul(instruction, values);
        case HloOpcode::DIVIDE:
            return eval_div(instruction, values);
        case HloOpcode::MAXIMUM:
            return eval_max(instruction, values);
        case HloOpcode::EXP:
            return eval_exp(instruction, values);
        case HloOpcode::NEGATE:
            return eval_neg(instruction, values);
    }
}

}  // namespace

Tensor evaluate(const HloModule& module, const std::vector<Tensor>& args) {
    VerificationResult result = verify_module(module);
    if (!result.ok()) {
        throw std::invalid_argument(result.summary());
    }

    const HloComputation* entry = module.entry_computation();
    std::vector<HloParameterInstruction*> params = entry->parameter_instructions();
    if (args.size() != params.size()) {
        throw std::invalid_argument("number of parameters do not match");
    }
    for (size_t i = 0; i < args.size(); ++i) {
        if (args[i].shape().element_type() != params[i]->shape().element_type()) {
            throw std::invalid_argument("element type mismatch");
        }
        if (args[i].shape().dimensions() != params[i]->shape().dimensions()) {
            throw std::invalid_argument("dimensions mismatch");
        }
    }
    std::unordered_map<const HloInstruction*, Tensor> values;
    for (HloInstruction* inst : entry->make_instructions_topological_sort()) {
        Tensor out = eval_instruction(*inst, args, values);
        values.emplace(inst, std::move(out));
    }
    return values.at(entry->root_instruction());
}

}  // namespace tinyxla