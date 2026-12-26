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

enum class ReductionKind { MAX, MIN, SUM };

std::string hlo_opcode_to_string(HloOpcode opcode);

std::string reduction_kind_to_string(ReductionKind reduction_kind);

class HloInstruction {
public:
    HloInstruction(HloOpcode opcode, Shape shape, std::string name,
                   std::vector<HloInstruction*> operands = {});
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
    void detach_from_operands();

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

class HloParameterInstruction : public HloInstruction {
public:
    HloParameterInstruction(Shape shape, std::string name, int64_t parameter_number);
    int64_t parameter_number() const;
    std::string to_string() const override;

private:
    int64_t parameter_number_;
};

class HloConstantInstruction : public HloInstruction {
public:
    HloConstantInstruction(Shape shape, std::string name, std::vector<float> values);
    const std::vector<float>& values() const;
    std::string to_string() const override;

private:
    std::vector<float> values_;
};

class HloBroadcastInstruction : public HloInstruction {
public:
    HloBroadcastInstruction(Shape shape, std::string name, HloInstruction* operand,
                            std::vector<int64_t> dimensions);
    const std::vector<int64_t>& dimensions() const;

protected:
    std::string extra_attributes_to_string() const override;

private:
    std::vector<int64_t> dimensions_;
};

class HloTransposeInstruction : public HloInstruction {
public:
    HloTransposeInstruction(Shape shape, std::string name, HloInstruction* operand,
                            std::vector<int64_t> dimensions);
    const std::vector<int64_t>& dimensions() const;

protected:
    std::string extra_attributes_to_string() const override;

private:
    std::vector<int64_t> dimensions_;
};

class HloReduceInstruction : public HloInstruction {
public:
    HloReduceInstruction(Shape shape, std::string name, HloInstruction* operand,
                         std::vector<int64_t> dimensions, ReductionKind kind);
    const std::vector<int64_t>& dimensions() const;
    ReductionKind reduction_kind() const;

protected:
    std::string extra_attributes_to_string() const override;

private:
    std::vector<int64_t> dimensions_;
    ReductionKind reduction_kind_;
};
}  // namespace tinyxla