#include "tinyxla/hlo_module.h"

#include <gtest/gtest.h>

#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

#include "tinyxla/hlo_computation.h"
#include "tinyxla/hlo_instruction.h"
#include "tinyxla/shape.h"

namespace tinyxla {
namespace {

TEST(HloModuleTest, RejectsEmptyName) {
    EXPECT_THROW(HloModule(""), std::invalid_argument);
}

TEST(HloModuleTest, EmptyModuleStateAndToString) {
    HloModule mod("empty_mod");

    EXPECT_EQ(mod.name(), "empty_mod");
    EXPECT_EQ(mod.computation_count(), 0);
    EXPECT_EQ(mod.entry_computation(), nullptr);
    EXPECT_EQ(mod.find_computation("main"), nullptr);
    EXPECT_EQ(mod.to_string(), "HloModule empty_mod");
}

TEST(HloModuleTest, AddFindAndRejectInvalidComputations) {
    HloModule mod("test_mod");

    HloComputation* helper = mod.add_computation(std::make_unique<HloComputation>("helper"));
    HloComputation* entry = mod.add_entry_computation(std::make_unique<HloComputation>("main"));

    EXPECT_EQ(mod.computation_count(), 2);
    EXPECT_EQ(mod.entry_computation(), entry);
    EXPECT_EQ(mod.find_computation("helper"), helper);
    EXPECT_EQ(mod.find_computation("main"), entry);
    EXPECT_EQ(mod.find_computation("missing"), nullptr);

    EXPECT_THROW(mod.add_computation(nullptr), std::invalid_argument);
    EXPECT_THROW(mod.add_entry_computation(nullptr), std::invalid_argument);
    EXPECT_THROW(mod.add_computation(std::make_unique<HloComputation>("helper")),
                 std::invalid_argument);
    EXPECT_THROW(mod.add_entry_computation(std::make_unique<HloComputation>("main")),
                 std::invalid_argument);
}

TEST(HloModuleTest, MultipleComputationsToString) {
    HloModule mod("two_funcs");
    Shape s(PrimitiveType::F32, {4});

    auto helper = std::make_unique<HloComputation>("helper");
    HloInstruction* a =
        helper->add_instruction(std::make_unique<HloParameterInstruction>(s, "a", 0));
    HloInstruction* n = helper->add_instruction(std::make_unique<HloInstruction>(
        HloOpcode::NEGATE, s, "n", std::vector<HloInstruction*>{a}));
    helper->set_root_instruction(n);
    mod.add_computation(std::move(helper));

    auto main_comp = std::make_unique<HloComputation>("main");
    HloInstruction* x =
        main_comp->add_instruction(std::make_unique<HloParameterInstruction>(s, "x", 0));
    HloInstruction* e = main_comp->add_instruction(std::make_unique<HloInstruction>(
        HloOpcode::EXP, s, "e", std::vector<HloInstruction*>{x}));
    main_comp->set_root_instruction(e);
    mod.add_entry_computation(std::move(main_comp));

    const std::string expected =
        "HloModule two_funcs\n\n"
        "helper {\n"
        "  %a = f32[4] parameter(0)\n"
        "  ROOT %n = f32[4] neg(%a)\n"
        "}\n\n"
        "ENTRY main {\n"
        "  %x = f32[4] parameter(0)\n"
        "  ROOT %e = f32[4] exp(%x)\n"
        "}";
    EXPECT_EQ(mod.to_string(), expected);
}

TEST(HloModuleTest, EndToEndLinearReluModule) {
    HloModule mod("linear_relu");
    auto main_comp = std::make_unique<HloComputation>("main");

    Shape x_shape(PrimitiveType::F32, {4, 8});
    Shape w_shape(PrimitiveType::F32, {8, 16});
    Shape b_shape(PrimitiveType::F32, {16});
    Shape out_shape(PrimitiveType::F32, {4, 16});
    Shape scalar_shape(PrimitiveType::F32, {});

    HloInstruction* x =
        main_comp->add_instruction(std::make_unique<HloParameterInstruction>(x_shape, "x", 0));
    HloInstruction* w =
        main_comp->add_instruction(std::make_unique<HloParameterInstruction>(w_shape, "w", 1));
    HloInstruction* b =
        main_comp->add_instruction(std::make_unique<HloParameterInstruction>(b_shape, "b", 2));
    HloInstruction* mm = main_comp->add_instruction(std::make_unique<HloInstruction>(
        HloOpcode::DOT, out_shape, "mm", std::vector<HloInstruction*>{x, w}));
    HloInstruction* bcast = main_comp->add_instruction(std::make_unique<HloBroadcastInstruction>(
        out_shape, "bcast", b, std::vector<int64_t>{1}));
    HloInstruction* bias = main_comp->add_instruction(std::make_unique<HloInstruction>(
        HloOpcode::ADD, out_shape, "bias", std::vector<HloInstruction*>{mm, bcast}));
    HloInstruction* zero = main_comp->add_instruction(std::make_unique<HloConstantInstruction>(
        scalar_shape, "zero", std::vector<float>{0.0f}));
    HloInstruction* zeros = main_comp->add_instruction(std::make_unique<HloBroadcastInstruction>(
        out_shape, "zeros", zero, std::vector<int64_t>{}));
    HloInstruction* out = main_comp->add_instruction(std::make_unique<HloInstruction>(
        HloOpcode::MAXIMUM, out_shape, "out", std::vector<HloInstruction*>{bias, zeros}));
    main_comp->set_root_instruction(out);

    mod.add_entry_computation(std::move(main_comp));

    const std::string expected =
        "HloModule linear_relu\n\n"
        "ENTRY main {\n"
        "  %x = f32[4,8] parameter(0)\n"
        "  %w = f32[8,16] parameter(1)\n"
        "  %mm = f32[4,16] dot(%x,%w)\n"
        "  %b = f32[16] parameter(2)\n"
        "  %bcast = f32[4,16] broadcast(%b), dimensions={1}\n"
        "  %bias = f32[4,16] add(%mm,%bcast)\n"
        "  %zero = f32[] constant(0)\n"
        "  %zeros = f32[4,16] broadcast(%zero), dimensions={}\n"
        "  ROOT %out = f32[4,16] max(%bias,%zeros)\n"
        "}";
    EXPECT_EQ(mod.to_string(), expected);
}

}  // namespace
}  // namespace tinyxla
