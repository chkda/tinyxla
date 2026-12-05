#include "tinyxla/hlo_instruction.h"

#include <gtest/gtest.h>

#include <stdexcept>
#include <vector>

#include "tinyxla/shape.h"

namespace tinyxla {
namespace {

TEST(HloOpcodeTest, ToString) {
    EXPECT_EQ(hlo_opcode_to_string(HloOpcode::PARAMETER), "parameter");
    EXPECT_EQ(hlo_opcode_to_string(HloOpcode::CONSTANT), "constant");
    EXPECT_EQ(hlo_opcode_to_string(HloOpcode::ADD), "add");
    EXPECT_EQ(hlo_opcode_to_string(HloOpcode::SUBTRACT), "sub");
    EXPECT_EQ(hlo_opcode_to_string(HloOpcode::MULTIPLY), "mul");
    EXPECT_EQ(hlo_opcode_to_string(HloOpcode::DIVIDE), "div");
    EXPECT_EQ(hlo_opcode_to_string(HloOpcode::MAXIMUM), "max");
    EXPECT_EQ(hlo_opcode_to_string(HloOpcode::NEGATE), "neg");
    EXPECT_EQ(hlo_opcode_to_string(HloOpcode::EXP), "exp");
    EXPECT_EQ(hlo_opcode_to_string(HloOpcode::DOT), "dot");
    EXPECT_EQ(hlo_opcode_to_string(HloOpcode::BROADCAST), "broadcast");
    EXPECT_EQ(hlo_opcode_to_string(HloOpcode::RESHAPE), "reshape");
    EXPECT_EQ(hlo_opcode_to_string(HloOpcode::TRANSPOSE), "transpose");
    EXPECT_EQ(hlo_opcode_to_string(HloOpcode::REDUCE), "reduce");
}

TEST(HloInstructionTest, BasicGraphWiringAndToString) {
    HloInstruction x(HloOpcode::PARAMETER, Shape(PrimitiveType::F32, {4, 8}), "x");
    HloInstruction w(HloOpcode::PARAMETER, Shape(PrimitiveType::F32, {8, 16}), "w");
    HloInstruction mm(HloOpcode::DOT, Shape(PrimitiveType::F32, {4, 16}), "mm", {&x, &w});

    EXPECT_EQ(mm.opcode(), HloOpcode::DOT);
    EXPECT_EQ(mm.shape(), Shape(PrimitiveType::F32, {4, 16}));
    EXPECT_EQ(mm.name(), "mm");
    EXPECT_EQ(mm.operand_count(), 2);
    EXPECT_EQ(mm.operand(0), &x);
    EXPECT_EQ(mm.operand(1), &w);
    EXPECT_EQ(mm.operands(), (std::vector<HloInstruction*>{&x, &w}));
    EXPECT_EQ(mm.user_count(), 0);

    EXPECT_EQ(x.user_count(), 1);
    EXPECT_EQ(x.users(), (std::vector<HloInstruction*>{&mm}));
    EXPECT_EQ(w.user_count(), 1);
    EXPECT_EQ(w.users(), (std::vector<HloInstruction*>{&mm}));

    EXPECT_EQ(mm.to_string(), "%mm = f32[4,16] dot(%x,%w)");
}

TEST(HloInstructionTest, RepeatedOperandDoesNotDuplicateUsers) {
    HloInstruction x(HloOpcode::PARAMETER, Shape(PrimitiveType::F32, {4, 8}), "x");
    HloInstruction sum(HloOpcode::ADD, Shape(PrimitiveType::F32, {4, 8}), "sum", {&x, &x});

    EXPECT_EQ(sum.operand_count(), 2);
    EXPECT_EQ(sum.operand(0), &x);
    EXPECT_EQ(sum.operand(1), &x);
    EXPECT_EQ(x.user_count(), 1);
    EXPECT_EQ(x.users(), (std::vector<HloInstruction*>{&sum}));
}

TEST(HloInstructionTest, ReplaceOperandUpdatesDefUseEdges) {
    Shape s(PrimitiveType::F32, {4, 8});
    HloInstruction x(HloOpcode::PARAMETER, s, "x");
    HloInstruction y(HloOpcode::PARAMETER, s, "y");
    HloInstruction z(HloOpcode::PARAMETER, s, "z");
    HloInstruction sum(HloOpcode::ADD, s, "sum", {&x, &z});

    sum.replace_operand(0, &y);

    EXPECT_EQ(sum.operand(0), &y);
    EXPECT_EQ(sum.operand(1), &z);
    EXPECT_EQ(x.user_count(), 0);
    EXPECT_EQ(y.user_count(), 1);
    EXPECT_EQ(y.users(), (std::vector<HloInstruction*>{&sum}));
    EXPECT_EQ(z.user_count(), 1);
}

TEST(HloInstructionTest, ReplaceRepeatedOperandKeepsOldOperandUser) {
    Shape s(PrimitiveType::F32, {4, 8});
    HloInstruction x(HloOpcode::PARAMETER, s, "x");
    HloInstruction y(HloOpcode::PARAMETER, s, "y");
    HloInstruction sum(HloOpcode::ADD, s, "sum", {&x, &x});

    sum.replace_operand(0, &y);

    EXPECT_EQ(sum.operand(0), &y);
    EXPECT_EQ(sum.operand(1), &x);
    EXPECT_EQ(x.user_count(), 1);
    EXPECT_EQ(x.users(), (std::vector<HloInstruction*>{&sum}));
    EXPECT_EQ(y.user_count(), 1);
    EXPECT_EQ(y.users(), (std::vector<HloInstruction*>{&sum}));

    sum.replace_operand(1, &y);
    EXPECT_EQ(x.user_count(), 0);
    EXPECT_EQ(y.user_count(), 1);
}

TEST(HloInstructionTest, SetNameAndValidationErrors) {
    Shape s(PrimitiveType::F32, {4});
    HloInstruction x(HloOpcode::PARAMETER, s, "x");

    x.set_name("input_0");
    EXPECT_EQ(x.name(), "input_0");

    EXPECT_THROW(HloInstruction(HloOpcode::PARAMETER, s, ""), std::invalid_argument);
    EXPECT_THROW(x.set_name(""), std::invalid_argument);

    // Passing a null operand after a valid one must throw without leaving a dangling user on x.
    EXPECT_THROW(HloInstruction(HloOpcode::ADD, s, "bad", {&x, nullptr}), std::invalid_argument);
    EXPECT_EQ(x.user_count(), 0);

    HloInstruction neg(HloOpcode::NEGATE, s, "neg", {&x});
    EXPECT_THROW(neg.operand(-1), std::out_of_range);
    EXPECT_THROW(neg.operand(1), std::out_of_range);
    EXPECT_THROW(neg.replace_operand(-1, &x), std::out_of_range);
    EXPECT_THROW(neg.replace_operand(1, &x), std::out_of_range);
    EXPECT_THROW(neg.replace_operand(0, nullptr), std::invalid_argument);
}

}  // namespace
}  // namespace tinyxla
