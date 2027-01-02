#include "tinyxla/hlo_evaluator.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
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

Tensor eval_dot(const HloInstruction& instruction,
                const std::unordered_map<const HloInstruction*, Tensor>& values) {
    const Tensor& lhs = values.at(instruction.operand(0));
    const Tensor& rhs = values.at(instruction.operand(1));
    Tensor out(instruction.shape());
    int64_t m = lhs.shape().dim(0);
    int64_t n = rhs.shape().dim(1);
    int64_t p = lhs.shape().dim(1);
    for (int64_t i = 0; i < m; ++i) {
        for (int64_t j = 0; j < n; ++j) {
            float sum = 0;
            for (int64_t k = 0; k < p; ++k) {
                sum += lhs.at({i, k}) * rhs.at({k, j});
            }
            out.at({i, j}) = sum;
        }
    }
    return out;
}

Tensor eval_param(const HloInstruction& instruction, const std::vector<Tensor>& args) {
    const HloParameterInstruction* param =
        dynamic_cast<const HloParameterInstruction*>(&instruction);
    if (param == nullptr) {
        throw std::invalid_argument("instruction must be parameter");
    }
    int64_t parameter_number = param->parameter_number();
    if (parameter_number < 0 || parameter_number >= static_cast<int64_t>(args.size())) {
        throw std::invalid_argument("parameter number is out of range");
    }
    return args[parameter_number];
}

Tensor eval_constant(const HloInstruction& instruction) {
    const HloConstantInstruction* constant =
        dynamic_cast<const HloConstantInstruction*>(&instruction);
    if (constant == nullptr) {
        throw std::invalid_argument("instruction must be constant");
    }
    return Tensor(constant->shape(), constant->values());
}

Tensor eval_reshape(const HloInstruction& instruction,
                    const std::unordered_map<const HloInstruction*, Tensor>& values) {
    const Tensor& x = values.at(instruction.operand(0));
    return Tensor(instruction.shape(), x.data());
}

Tensor eval_broadcast(const HloInstruction& instruction,
                      const std::unordered_map<const HloInstruction*, Tensor>& values) {
    const Tensor& x = values.at(instruction.operand(0));
    const HloBroadcastInstruction* bcast =
        dynamic_cast<const HloBroadcastInstruction*>(&instruction);
    const std::vector<int64_t>& dims = bcast->dimensions();
    Tensor out(instruction.shape());
    for (int64_t out_idx = 0; out_idx < out.shape().num_elements(); ++out_idx) {
        std::vector<int64_t> out_coords = unravel_index(out_idx, out.shape().dimensions());
        std::vector<int64_t> in_coords(x.shape().rank(), 0);
        for (size_t i = 0; i < dims.size(); ++i) {
            in_coords[i] = out_coords[dims[i]];
        }
        out.data()[out_idx] = x.at(in_coords);
    }
    return out;
}

Tensor eval_transpose(const HloInstruction& instruction,
                      const std::unordered_map<const HloInstruction*, Tensor>& values) {
    const Tensor& x = values.at(instruction.operand(0));
    const HloTransposeInstruction* transpose =
        dynamic_cast<const HloTransposeInstruction*>(&instruction);
    const std::vector<int64_t>& dims = transpose->dimensions();
    Tensor out(instruction.shape());
    for (int64_t out_idx = 0; out_idx < out.shape().num_elements(); ++out_idx) {
        std::vector<int64_t> out_coords = unravel_index(out_idx, out.shape().dimensions());
        std::vector<int64_t> in_coords(x.shape().rank(), 0);
        for (size_t i = 0; i < dims.size(); ++i) {
            in_coords[dims[i]] = out_coords[i];
        }
        out.data()[out_idx] = x.at(in_coords);
    }
    return out;
}

Tensor eval_reduce(const HloInstruction& instruction,
                   const std::unordered_map<const HloInstruction*, Tensor>& values) {
    const Tensor& x = values.at(instruction.operand(0));
    const HloReduceInstruction* reduce = dynamic_cast<const HloReduceInstruction*>(&instruction);
    if (reduce == nullptr) {
        throw std::invalid_argument("instruction must be reduce");
    }
    const float neg_inf = -std::numeric_limits<float>::infinity();
    const float pos_inf = std::numeric_limits<float>::infinity();
    Tensor out(instruction.shape());
    if (reduce->reduction_kind() == ReductionKind::MAX) {
        std::fill(out.data().begin(), out.data().end(), neg_inf);
    } else if (reduce->reduction_kind() == ReductionKind::MIN) {
        std::fill(out.data().begin(), out.data().end(), pos_inf);
    }
    std::vector<bool> reduced(x.shape().rank(), false);
    for (int64_t d : reduce->dimensions()) {
        reduced[d] = true;
    }

    for (int64_t in_idx = 0; in_idx < x.shape().num_elements(); ++in_idx) {
        std::vector<int64_t> in_coords = unravel_index(in_idx, x.shape().dimensions());
        std::vector<int64_t> out_coords;
        for (int64_t i = 0; i < x.shape().rank(); ++i) {
            if (!reduced[i]) {
                out_coords.push_back(in_coords[i]);
            }
        }
        float& acc = out.at(out_coords);
        float val = x.data()[in_idx];
        switch (reduce->reduction_kind()) {
            case ReductionKind::SUM:
                acc += val;
                break;
            case ReductionKind::MAX:
                acc = std::max(acc, val);
                break;
            case ReductionKind::MIN:
                acc = std::min(acc, val);
                break;
        }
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
        case HloOpcode::PARAMETER:
            return eval_param(instruction, args);
        case HloOpcode::CONSTANT:
            return eval_constant(instruction);
        case HloOpcode::RESHAPE:
            return eval_reshape(instruction, values);
        case HloOpcode::DOT:
            return eval_dot(instruction, values);
        case HloOpcode::BROADCAST:
            return eval_broadcast(instruction, values);
        case HloOpcode::TRANSPOSE:
            return eval_transpose(instruction, values);
        case HloOpcode::REDUCE:
            return eval_reduce(instruction, values);
    }
    throw std::invalid_argument("Unsupported HloOpcode");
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