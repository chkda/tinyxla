#pragma once

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "tinyxla/hlo_instruction.h"

namespace tinyxla {
class HloComputation {
public:
    explicit HloComputation(std::string name);
    HloComputation(const HloComputation&) = delete;
    HloComputation& operator=(const HloComputation&) = delete;
    const std::string& name() const;
    HloInstruction* add_instruction(std::unique_ptr<HloInstruction> instruction);
    void remove_instruction(HloInstruction* instruction);
    HloInstruction* root_instruction() const;
    void set_root_instruction(HloInstruction* instruction);
    int64_t instruction_count() const;
    const std::vector<std::unique_ptr<HloInstruction>>& instructions() const;
    HloInstruction* find_instruction(const std::string& name) const;
    std::vector<HloParameterInstruction*> parameter_instructions() const;
    std::vector<HloInstruction*> make_instructions_topological_sort() const;
    std::string to_string(bool is_entry = false) const;

private:
    std::string name_;
    std::vector<std::unique_ptr<HloInstruction>> instructions_;
    HloInstruction* root_ = nullptr;
};
}  // namespace tinyxla
