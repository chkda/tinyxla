#include "tinyxla/hlo_computation.h"

#include <algorithm>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "tinyxla/hlo_instruction.h"

namespace tinyxla {

HloComputation::HloComputation(std::string name) : name_(std::move(name)) {
    if (name_.empty()) {
        throw std::invalid_argument("name cannot be empty");
    }
}

const std::string& HloComputation::name() const {
    return name_;
}

HloInstruction* HloComputation::add_instruction(std::unique_ptr<HloInstruction> instruction) {
    HloInstruction* inst = instruction.get();
    instructions_.push_back(std::move(instruction));
    return inst;
}

void HloComputation::remove_instruction(HloInstruction* instruction) {
    if (instruction == nullptr) {
        throw std::invalid_argument("instruction cannot be nullptr");
    }

    if (instruction->user_count() > 0) {
        throw std::invalid_argument("instruction cannot be empty");
    }

    auto it = std::find_if(instructions_.begin(), instructions_.end(),
                           [instruction](const std::unique_ptr<HloInstruction>& ptr) {
                               return ptr.get() == instruction;
                           });

    if (it == instructions_.end()) {
        throw std::invalid_argument("instruction doesn't exist in this computation");
    }

    if (root_ == instruction) {
        root_ = nullptr;
    }

    instructions_.erase(it);
}

HloInstruction* HloComputation::root_instruction() const {
    return root_;
}

void HloComputation::set_root_instruction(HloInstruction* instruction) {
    root_ = instruction;
}

int64_t HloComputation::instruction_count() const {
    return instructions_.size();
}

const std::vector<std::unique_ptr<HloInstruction>>& HloComputation::instructions() const {
    return instructions_;
}

HloInstruction* HloComputation::find_instruction(const std::string& name) const {
    for (const std::unique_ptr<HloInstruction>& inst : instructions_) {
        if (inst->name() == name) {
            return inst.get();
        }
    }
    return nullptr;
}

std::vector<HloParameterInstruction*> HloComputation::parameter_instructions() const {
    std::vector<HloParameterInstruction*> parameter_instructions;
    for (const std::unique_ptr<HloInstruction>& inst : instructions_) {
        if (inst->opcode() == HloOpcode::PARAMETER) {
            parameter_instructions.push_back(static_cast<HloParameterInstruction*>(inst.get()));
        }
    }
    return parameter_instructions;
}

}  // namespace tinyxla