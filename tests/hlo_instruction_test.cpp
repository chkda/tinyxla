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

TEST(ReductionKindTest, ToString) {
    EXPECT_EQ(reduction_kind_to_string(ReductionKind::SUM), "sum");
    EXPECT_EQ(reduction_kind_to_string(ReductionKind::MAX), "max");
    EXPECT_EQ(reduction_kind_to_string(ReductionKind::MIN), "min");
}

TEST(HloSubclassesTest, ParameterInstruction) {
    HloParameterInstruction x(Shape(PrimitiveType::F32, {4, 8}), "x", 0);

    EXPECT_EQ(x.opcode(), HloOpcode::PARAMETER);
    EXPECT_EQ(x.parameter_number(), 0);
    EXPECT_EQ(x.operand_count(), 0);
    EXPECT_EQ(x.to_string(), "%x = f32[4,8] parameter(0)");

    // Polymorphic dispatch through base pointer.
    const HloInstruction* base = &x;
    EXPECT_EQ(base->to_string(), "%x = f32[4,8] parameter(0)");

    EXPECT_THROW(HloParameterInstruction(Shape(PrimitiveType::F32, {4}), "bad", -1),
                 std::invalid_argument);
}

TEST(HloSubclassesTest, ConstantInstruction) {
    HloConstantInstruction zero(Shape(PrimitiveType::F32, {}), "zero", {0.0f});
    EXPECT_EQ(zero.opcode(), HloOpcode::CONSTANT);
    EXPECT_EQ(zero.values(), (std::vector<float>{0.0f}));
    EXPECT_EQ(zero.to_string(), "%zero = f32[] constant(0)");

    HloConstantInstruction vec(Shape(PrimitiveType::F32, {3}), "vec", {1.0f, 2.5f, 3.0f});
    EXPECT_EQ(vec.values(), (std::vector<float>{1.0f, 2.5f, 3.0f}));
    EXPECT_EQ(vec.to_string(), "%vec = f32[3] constant({1,2.5,3})");

    HloConstantInstruction empty(Shape(PrimitiveType::F32, {0, 4}), "empty", {});
    EXPECT_EQ(empty.to_string(), "%empty = f32[0,4] constant({})");

    // Non-F32 type and mismatched element count must throw.
    EXPECT_THROW(HloConstantInstruction(Shape(PrimitiveType::I32, {2}), "bad_type", {1.0f, 2.0f}),
                 std::invalid_argument);
    EXPECT_THROW(HloConstantInstruction(Shape(PrimitiveType::F32, {2, 3}), "bad_size", {1.0f}),
                 std::invalid_argument);
    EXPECT_THROW(HloConstantInstruction(Shape(PrimitiveType::F32, {}), "empty_scalar", {}),
                 std::invalid_argument);
}

TEST(HloSubclassesTest, BroadcastInstruction) {
    HloParameterInstruction b(Shape(PrimitiveType::F32, {16}), "b", 0);
    HloBroadcastInstruction bcast(Shape(PrimitiveType::F32, {4, 16}), "bcast", &b, {1});

    EXPECT_EQ(bcast.opcode(), HloOpcode::BROADCAST);
    EXPECT_EQ(bcast.operand_count(), 1);
    EXPECT_EQ(bcast.operand(0), &b);
    EXPECT_EQ(b.user_count(), 1);
    EXPECT_EQ(bcast.dimensions(), (std::vector<int64_t>{1}));

    const HloInstruction* base = &bcast;
    EXPECT_EQ(base->to_string(), "%bcast = f32[4,16] broadcast(%b), dimensions={1}");

    // Scalar broadcast uses empty dimensions={}.
    HloConstantInstruction zero(Shape(PrimitiveType::F32, {}), "zero", {0.0f});
    HloBroadcastInstruction zeros(Shape(PrimitiveType::F32, {4, 16}), "zeros", &zero, {});
    EXPECT_TRUE(zeros.dimensions().empty());
    EXPECT_EQ(zeros.to_string(), "%zeros = f32[4,16] broadcast(%zero), dimensions={}");
}

TEST(HloSubclassesTest, TransposeInstruction) {
    HloParameterInstruction w(Shape(PrimitiveType::F32, {8, 16}), "w", 0);
    HloTransposeInstruction wt(Shape(PrimitiveType::F32, {16, 8}), "wt", &w, {1, 0});

    EXPECT_EQ(wt.opcode(), HloOpcode::TRANSPOSE);
    EXPECT_EQ(wt.operand(0), &w);
    EXPECT_EQ(w.user_count(), 1);
    EXPECT_EQ(wt.dimensions(), (std::vector<int64_t>{1, 0}));

    const HloInstruction* base = &wt;
    EXPECT_EQ(base->to_string(), "%wt = f32[16,8] transpose(%w), dimensions={1,0}");
}

TEST(HloSubclassesTest, ReduceInstruction) {
    HloParameterInstruction x(Shape(PrimitiveType::F32, {4, 16}), "x", 0);
    HloReduceInstruction row_max(Shape(PrimitiveType::F32, {4}), "row_max", &x, {1},
                                 ReductionKind::MAX);
    HloReduceInstruction total(Shape(PrimitiveType::F32, {}), "total", &x, {0, 1},
                               ReductionKind::SUM);

    EXPECT_EQ(row_max.opcode(), HloOpcode::REDUCE);
    EXPECT_EQ(row_max.operand(0), &x);
    EXPECT_EQ(row_max.dimensions(), (std::vector<int64_t>{1}));
    EXPECT_EQ(row_max.reduction_kind(), ReductionKind::MAX);
    EXPECT_EQ(x.user_count(), 2);

    const HloInstruction* base_max = &row_max;
    EXPECT_EQ(base_max->to_string(), "%row_max = f32[4] reduce(%x), dimensions={1}, kind=max");
    EXPECT_EQ(total.to_string(), "%total = f32[] reduce(%x), dimensions={0,1}, kind=sum");
}

}  // namespace
}  // namespace tinyxla
