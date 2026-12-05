#include "tinyxla/hlo_instruction.h"

#include <algorithm>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "tinyxla/shape.h"

namespace tinyxla {

std::string hlo_opcode_to_string(HloOpcode opcode) {
    switch (opcode) {
        case HloOpcode::ADD:
            return "add";
        case HloOpcode::BROADCAST:
            return "broadcast";
        case HloOpcode::CONSTANT:
            return "constant";
        case HloOpcode::DIVIDE:
            return "div";
        case HloOpcode::DOT:
            return "dot";
        case HloOpcode::EXP:
            return "exp";
        case HloOpcode::MAXIMUM:
            return "max";
        case HloOpcode::MULTIPLY:
            return "mul";
        case HloOpcode::NEGATE:
            return "neg";
        case HloOpcode::PARAMETER:
            return "parameter";
        case HloOpcode::REDUCE:
            return "reduce";
        case HloOpcode::RESHAPE:
            return "reshape";
        case HloOpcode::SUBTRACT:
            return "sub";
        case HloOpcode::TRANSPOSE:
            return "transpose";
    }
    throw std::invalid_argument("Invalid HloOpcode");
}

HloInstruction::HloInstruction(HloOpcode opcode, Shape shape, std::string name,
                               std::vector<HloInstruction*> operands)
    : opcode_(opcode),
      shape_(std::move(shape)),
      name_(std::move(name)),
      operands_(std::move(operands)) {
    if (name_.empty()) {
        throw std::invalid_argument("Name cant be empty");
    }
    for (HloInstruction* operand : operands_) {
        if (operand == nullptr) {
            throw std::invalid_argument("Operand cannot be null");
        }
    }

    for (HloInstruction* operand : operands_) {
        operand->add_user(this);
    }
}

HloOpcode HloInstruction::opcode() const {
    return opcode_;
}

const Shape& HloInstruction::shape() const {
    return shape_;
}

const std::string& HloInstruction::name() const {
    return name_;
}

void HloInstruction::set_name(std::string name) {
    if (name.empty()) {
        throw std::invalid_argument("Name cant be empty");
    }
    name_ = std::move(name);
}

const std::vector<HloInstruction*>& HloInstruction::operands() const {
    return operands_;
}

int64_t HloInstruction::operand_count() const {
    return static_cast<int64_t>(operands_.size());
}

HloInstruction* HloInstruction::operand(int64_t index) const {
    if (index < 0 || index >= operand_count()) {
        throw std::out_of_range("Index is out of bounds");
    }
    return operands_[index];
}

const std::vector<HloInstruction*>& HloInstruction::users() const {
    return users_;
}

int64_t HloInstruction::user_count() const {
    return static_cast<int64_t>(users_.size());
}

void HloInstruction::replace_operand(int64_t index, HloInstruction* new_operand) {
    if (index < 0 || index >= operand_count()) {
        throw std::out_of_range("Index is out of bounds");
    }
    if (new_operand == nullptr) {
        throw std::invalid_argument("New operand cannot be null");
    }
    HloInstruction* old_operand = operands_[index];
    operands_[index] = new_operand;
    new_operand->add_user(this);
    if (std::find(operands_.begin(), operands_.end(), old_operand) == operands_.end()) {
        old_operand->remove_user(this);
    }
}

void HloInstruction::add_user(HloInstruction* user) {
    if (std::find(users_.begin(), users_.end(), user) == users_.end()) {
        users_.push_back(user);
    }
}

void HloInstruction::remove_user(HloInstruction* user) {
    auto it = std::find(users_.begin(), users_.end(), user);
    if (it != users_.end()) {
        users_.erase(it);
    }
}

std::string HloInstruction::to_string() const {
    std::string inst = "%" + name_ + " = ";
    inst += shape_.to_string() + " " + hlo_opcode_to_string(opcode_) + "(";
    for (int i = 0; i < operand_count(); ++i) {
        if (i > 0) {
            inst += ",";
        }
        inst += "%" + operands_[i]->name();
    }
    inst += ")" + extra_attributes_to_string();
    return inst;
}

std::string HloInstruction::extra_attributes_to_string() const {
    return "";
}

}  // namespace tinyxla