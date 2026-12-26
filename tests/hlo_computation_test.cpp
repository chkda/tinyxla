#include "tinyxla/hlo_computation.h"

#include <gtest/gtest.h>

#include <algorithm>
#include <memory>
#include <stdexcept>
#include <vector>

#include "tinyxla/hlo_instruction.h"
#include "tinyxla/shape.h"

namespace tinyxla {
namespace {

int64_t index_of(const std::vector<HloInstruction*>& order, const HloInstruction* target) {
    auto it = std::find(order.begin(), order.end(), target);
    if (it == order.end()) {
        return -1;
    }
    return static_cast<int64_t>(it - order.begin());
}

TEST(HloComputationTest, RejectsEmptyName) {
    EXPECT_THROW(HloComputation(""), std::invalid_argument);
}

TEST(HloComputationTest, AddFindAndRejectInvalidInstructions) {
    HloComputation comp("main");
    EXPECT_EQ(comp.name(), "main");
    EXPECT_EQ(comp.instruction_count(), 0);
    EXPECT_EQ(comp.root_instruction(), nullptr);
    EXPECT_EQ(comp.find_instruction("x"), nullptr);

    Shape s(PrimitiveType::F32, {4, 8});
    HloInstruction* x =
        comp.add_instruction(std::make_unique<HloParameterInstruction>(s, "x", 0));

    EXPECT_EQ(comp.instruction_count(), 1);
    EXPECT_EQ(comp.find_instruction("x"), x);
    EXPECT_EQ(comp.find_instruction("missing"), nullptr);

    EXPECT_THROW(comp.add_instruction(nullptr), std::invalid_argument);
    EXPECT_THROW(comp.add_instruction(std::make_unique<HloParameterInstruction>(s, "x", 1)),
                 std::invalid_argument);
}

TEST(HloComputationTest, RootInstructionValidation) {
    HloComputation comp("main");
    HloComputation other("other");
    Shape s(PrimitiveType::F32, {4});

    HloInstruction* x =
        comp.add_instruction(std::make_unique<HloParameterInstruction>(s, "x", 0));
    HloInstruction* foreign =
        other.add_instruction(std::make_unique<HloParameterInstruction>(s, "y", 0));

    comp.set_root_instruction(x);
    EXPECT_EQ(comp.root_instruction(), x);

    EXPECT_THROW(comp.set_root_instruction(nullptr), std::invalid_argument);
    EXPECT_THROW(comp.set_root_instruction(foreign), std::invalid_argument);
}

TEST(HloComputationTest, RemoveInstructionDetachesOperandsAndChecksPreconditions) {
    HloComputation comp("main");
    HloComputation other("other");
    Shape s(PrimitiveType::F32, {4});

    HloInstruction* x =
        comp.add_instruction(std::make_unique<HloParameterInstruction>(s, "x", 0));
    HloInstruction* neg =
        comp.add_instruction(std::make_unique<HloInstruction>(HloOpcode::NEGATE, s, "neg",
                                                              std::vector<HloInstruction*>{x}));
    HloInstruction* dead =
        comp.add_instruction(std::make_unique<HloInstruction>(HloOpcode::EXP, s, "dead",
                                                              std::vector<HloInstruction*>{x}));
    HloInstruction* foreign =
        other.add_instruction(std::make_unique<HloParameterInstruction>(s, "f", 0));

    comp.set_root_instruction(neg);
    EXPECT_EQ(x->user_count(), 2);

    // Invalid removals: null, foreign, still has users, or is root.
    EXPECT_THROW(comp.remove_instruction(nullptr), std::invalid_argument);
    EXPECT_THROW(comp.remove_instruction(foreign), std::invalid_argument);
    EXPECT_THROW(comp.remove_instruction(x), std::invalid_argument);
    EXPECT_THROW(comp.remove_instruction(neg), std::invalid_argument);

    // Removing unused non-root instruction must succeed and detach it from x's users.
    comp.remove_instruction(dead);
    EXPECT_EQ(comp.instruction_count(), 2);
    EXPECT_EQ(comp.find_instruction("dead"), nullptr);
    EXPECT_EQ(x->user_count(), 1);
    EXPECT_EQ(x->users(), (std::vector<HloInstruction*>{neg}));
}

TEST(HloComputationTest, ParameterInstructionsSortedByNumber) {
    HloComputation comp("main");
    Shape s(PrimitiveType::F32, {4});

    HloInstruction* p2 =
        comp.add_instruction(std::make_unique<HloParameterInstruction>(s, "p2", 2));
    HloInstruction* p0 =
        comp.add_instruction(std::make_unique<HloParameterInstruction>(s, "p0", 0));
    comp.add_instruction(std::make_unique<HloConstantInstruction>(Shape(PrimitiveType::F32, {}),
                                                                  "c", std::vector<float>{1.0f}));
    HloInstruction* p1 =
        comp.add_instruction(std::make_unique<HloParameterInstruction>(s, "p1", 1));

    auto params = comp.parameter_instructions();
    ASSERT_EQ(params.size(), 3u);
    EXPECT_EQ(params[0], p0);
    EXPECT_EQ(params[1], p1);
    EXPECT_EQ(params[2], p2);
}

TEST(HloComputationTest, TopologicalSortOrdersOperandsBeforeUsersAndIncludesDeadCode) {
    HloComputation comp("main");
    Shape s(PrimitiveType::F32, {4, 4});

    HloInstruction* x =
        comp.add_instruction(std::make_unique<HloParameterInstruction>(s, "x", 0));
    HloInstruction* dead =
        comp.add_instruction(std::make_unique<HloInstruction>(HloOpcode::NEGATE, s, "dead",
                                                              std::vector<HloInstruction*>{x}));
    HloInstruction* a =
        comp.add_instruction(std::make_unique<HloInstruction>(HloOpcode::EXP, s, "a",
                                                              std::vector<HloInstruction*>{x}));
    HloInstruction* b =
        comp.add_instruction(std::make_unique<HloInstruction>(HloOpcode::ADD, s, "b",
                                                              std::vector<HloInstruction*>{a, x}));
    comp.set_root_instruction(b);

    auto order = comp.make_instructions_topological_sort();
    ASSERT_EQ(order.size(), 4u);

    // Every operand must appear before its user.
    EXPECT_LT(index_of(order, x), index_of(order, a));
    EXPECT_LT(index_of(order, a), index_of(order, b));
    EXPECT_LT(index_of(order, x), index_of(order, b));
    EXPECT_LT(index_of(order, x), index_of(order, dead));
}

TEST(HloComputationTest, TopologicalSortDetectsCycle) {
    HloComputation comp("cyclic");
    Shape s(PrimitiveType::F32, {4});

    HloInstruction* x =
        comp.add_instruction(std::make_unique<HloParameterInstruction>(s, "x", 0));
    HloInstruction* a =
        comp.add_instruction(std::make_unique<HloInstruction>(HloOpcode::NEGATE, s, "a",
                                                              std::vector<HloInstruction*>{x}));
    HloInstruction* b =
        comp.add_instruction(std::make_unique<HloInstruction>(HloOpcode::EXP, s, "b",
                                                              std::vector<HloInstruction*>{a}));
    // Introduce cycle: a -> b -> a
    a->replace_operand(0, b);
    comp.set_root_instruction(b);

    EXPECT_THROW(comp.make_instructions_topological_sort(), std::logic_error);
}

TEST(HloComputationTest, ToStringEntryAndNonEntry) {
    HloComputation comp("main");

    HloInstruction* x = comp.add_instruction(
        std::make_unique<HloParameterInstruction>(Shape(PrimitiveType::F32, {4, 8}), "x", 0));
    HloInstruction* w = comp.add_instruction(
        std::make_unique<HloParameterInstruction>(Shape(PrimitiveType::F32, {8, 16}), "w", 1));
    HloInstruction* mm = comp.add_instruction(std::make_unique<HloInstruction>(
        HloOpcode::DOT, Shape(PrimitiveType::F32, {4, 16}), "mm",
        std::vector<HloInstruction*>{x, w}));
    comp.set_root_instruction(mm);

    const std::string expected_entry =
        "ENTRY main {\n"
        "  %x = f32[4,8] parameter(0)\n"
        "  %w = f32[8,16] parameter(1)\n"
        "  ROOT %mm = f32[4,16] dot(%x,%w)\n"
        "}";
    EXPECT_EQ(comp.to_string(/*is_entry=*/true), expected_entry);

    const std::string expected_non_entry =
        "main {\n"
        "  %x = f32[4,8] parameter(0)\n"
        "  %w = f32[8,16] parameter(1)\n"
        "  ROOT %mm = f32[4,16] dot(%x,%w)\n"
        "}";
    EXPECT_EQ(comp.to_string(/*is_entry=*/false), expected_non_entry);
}

}  // namespace
}  // namespace tinyxla
