#include "tinyxla/hlo_computation.h"

#include <algorithm>
#include <cstdint>
#include <memory>
#include <sstream>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <utility>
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
    if (instruction == nullptr) {
        throw std::invalid_argument("instruction cannot be nullptr");
    }
    if (find_instruction(instruction->name()) != nullptr) {
        throw std::invalid_argument("instruction already exists");
    }
    HloInstruction* inst = instruction.get();
    instructions_.push_back(std::move(instruction));
    return inst;
}

void HloComputation::remove_instruction(HloInstruction* instruction) {
    if (instruction == nullptr) {
        throw std::invalid_argument("instruction cannot be nullptr");
    }

    if (instruction->user_count() > 0) {
        throw std::invalid_argument("cannot remove instruction that has users > 0");
    }

    if (root_ == instruction) {
        throw std::invalid_argument("cannot remove root instruction");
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
    instruction->detach_from_operands();
    instructions_.erase(it);
}

HloInstruction* HloComputation::root_instruction() const {
    return root_;
}

void HloComputation::set_root_instruction(HloInstruction* instruction) {
    if (instruction == nullptr) {
        throw std::invalid_argument("instruction cannot be nullptr");
    }
    auto it = std::find_if(instructions_.begin(), instructions_.end(),
                           [instruction](const std::unique_ptr<HloInstruction>& ptr) {
                               return ptr.get() == instruction;
                           });

    if (it == instructions_.end()) {
        throw std::invalid_argument("instruction doesn't exist in this computation");
    }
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
    std::sort(parameter_instructions.begin(), parameter_instructions.end(),
              [](const HloParameterInstruction* a, const HloParameterInstruction* b) {
                  return a->parameter_number() < b->parameter_number();
              });
    return parameter_instructions;
}

void dfs_visit(HloInstruction* instruction, std::unordered_map<HloInstruction*, int>& state,
               std::vector<HloInstruction*>& result) {
    if (!state.contains(instruction)) {
        state[instruction] = 0;
    }
    int val = state.at(instruction);
    if (val == 2) {
        return;
    }
    if (val == 1) {
        throw std::logic_error("A cycle exists");
    }
    state[instruction] = 1;
    for (HloInstruction* operand : instruction->operands()) {
        dfs_visit(operand, state, result);
    }
    state[instruction] = 2;
    result.push_back(instruction);
}

std::vector<HloInstruction*> HloComputation::make_instructions_topological_sort() const {
    std::vector<HloInstruction*> result;
    std::unordered_map<HloInstruction*, int> state;
    if (root_ != nullptr) {
        dfs_visit(root_, state, result);
    }
    for (const std::unique_ptr<HloInstruction>& inst : instructions_) {
        dfs_visit(inst.get(), state, result);
    }
    return result;
}

std::string HloComputation::to_string(bool is_entry) const {
    std::ostringstream oss;
    if (is_entry) {
        oss << "ENTRY ";
    }
    oss << name_ << " {\n";
    for (HloInstruction* inst : make_instructions_topological_sort()) {
        oss << "  ";
        if (inst == root_) {
            oss << "ROOT ";
        }
        oss << inst->to_string() << "\n";
    }
    oss << "}";
    return oss.str();
}

}  // namespace tinyxla