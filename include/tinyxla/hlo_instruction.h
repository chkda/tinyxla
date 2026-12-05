#pragma once

#include <cstdint>
#include <string>
#include <vector>

#include "tinyxla/shape.h"

namespace tinyxla {

enum class HloOpcode {
    PARAMETER,
    CONSTANT,
    ADD,
    SUBTRACT,
    MULTIPLY,
    DIVIDE,
    MAXIMUM,
    NEGATE,
    EXP,
    DOT,
    BROADCAST,
    RESHAPE,
    TRANSPOSE,
    REDUCE
};

std::string hlo_opcode_to_string(HloOpcode opcode);

class HloInstruction {
public:
    HloInstruction(HloOpcode opcode, Shape shape, std::vector<HloInstruction*> operands = {},
                   std::string name = "");
    virtual ~HloInstruction() = default;
    HloInstruction(const HloInstruction& other) = delete;
    HloInstruction& operator=(const HloInstruction& other) = delete;
    HloOpcode opcode() const;
    const Shape& shape() const;
    const std::string& name() const;
    void set_name(std::string name);
    const std::vector<HloInstruction*>& operands() const;
    int64_t operand_count() const;
    HloInstruction* operand(int64_t index) const;
    const std::vector<HloInstruction*>& users() const;
    int64_t user_count() const;
    virtual std::string to_string() const;
    void replace_operand(int64_t index, HloInstruction* new_operand);

protected:
    virtual std::string extra_attributes_to_string() const;

private:
    void add_user(HloInstruction* user);
    void remove_user(HloInstruction* user);

    HloOpcode opcode_;
    Shape shape_;
    std::string name_;
    std::vector<HloInstruction*> operands_;
    std::vector<HloInstruction*> users_;
};

}  // namespace tinyxla