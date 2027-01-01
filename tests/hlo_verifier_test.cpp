#include "tinyxla/hlo_verifier.h"

#include <gtest/gtest.h>

#include <memory>
#include <vector>

#include "tinyxla/hlo_computation.h"
#include "tinyxla/hlo_instruction.h"
#include "tinyxla/hlo_module.h"
#include "tinyxla/shape.h"

namespace tinyxla {
namespace {

TEST(HloVerifierTest, ValidLinearReluModulePasses) {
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

    VerificationResult res = verify_module(mod);
    EXPECT_TRUE(res.ok()) << res.summary();
    EXPECT_EQ(res.summary(), "OK");
}

TEST(HloVerifierTest, ParameterAndConstantChecks) {
    Shape f32_4(PrimitiveType::F32, {4});
    HloParameterInstruction x(f32_4, "x", 0);
    EXPECT_TRUE(verify_instruction(x).ok());

    // Base HloInstruction with PARAMETER opcode (wrong class) and unexpected operand.
    HloInstruction bad_param(HloOpcode::PARAMETER, f32_4, "bad_p", {&x});
    EXPECT_FALSE(verify_instruction(bad_param).ok());

    HloConstantInstruction c(Shape(PrimitiveType::F32, {2}), "c", {1.0f, 2.0f});
    EXPECT_TRUE(verify_instruction(c).ok());

    HloInstruction bad_const(HloOpcode::CONSTANT, f32_4, "bad_c");
    EXPECT_FALSE(verify_instruction(bad_const).ok());
}

TEST(HloVerifierTest, UnaryChecks) {
    Shape f32_4(PrimitiveType::F32, {4});
    Shape i32_4(PrimitiveType::I32, {4});
    Shape pred_4(PrimitiveType::PRED, {4});
    Shape f32_8(PrimitiveType::F32, {8});

    HloParameterInstruction xf(f32_4, "xf", 0);
    HloParameterInstruction xi(i32_4, "xi", 1);
    HloParameterInstruction xp(pred_4, "xp", 2);

    // Valid NEGATE (F32, I32) and EXP (F32).
    EXPECT_TRUE(verify_instruction(HloInstruction(HloOpcode::NEGATE, f32_4, "nf", {&xf})).ok());
    EXPECT_TRUE(verify_instruction(HloInstruction(HloOpcode::NEGATE, i32_4, "ni", {&xi})).ok());
    EXPECT_TRUE(verify_instruction(HloInstruction(HloOpcode::EXP, f32_4, "ef", {&xf})).ok());

    // Invalid: wrong operand count, shape mismatch, NEGATE on PRED, EXP on I32.
    EXPECT_FALSE(verify_instruction(HloInstruction(HloOpcode::NEGATE, f32_4, "no_op", {})).ok());
    EXPECT_FALSE(verify_instruction(HloInstruction(HloOpcode::NEGATE, f32_8, "bad_dim", {&xf})).ok());
    EXPECT_FALSE(verify_instruction(HloInstruction(HloOpcode::NEGATE, pred_4, "bad_pred", {&xp})).ok());
    EXPECT_FALSE(verify_instruction(HloInstruction(HloOpcode::EXP, i32_4, "bad_exp", {&xi})).ok());
}

TEST(HloVerifierTest, BinaryChecks) {
    Shape f32_4(PrimitiveType::F32, {4});
    Shape f32_8(PrimitiveType::F32, {8});
    Shape i32_4(PrimitiveType::I32, {4});

    HloParameterInstruction a(f32_4, "a", 0);
    HloParameterInstruction b(f32_4, "b", 1);
    HloParameterInstruction c(f32_8, "c", 2);
    HloParameterInstruction d(i32_4, "d", 3);

    EXPECT_TRUE(verify_instruction(HloInstruction(HloOpcode::ADD, f32_4, "add", {&a, &b})).ok());
    EXPECT_TRUE(verify_instruction(HloInstruction(HloOpcode::SUBTRACT, f32_4, "sub", {&a, &b})).ok());
    EXPECT_TRUE(verify_instruction(HloInstruction(HloOpcode::MULTIPLY, f32_4, "mul", {&a, &b})).ok());
    EXPECT_TRUE(verify_instruction(HloInstruction(HloOpcode::DIVIDE, f32_4, "div", {&a, &b})).ok());
    EXPECT_TRUE(verify_instruction(HloInstruction(HloOpcode::MAXIMUM, f32_4, "max", {&a, &b})).ok());

    // Invalid: wrong operand count, mismatched dimensions, mismatched element types.
    EXPECT_FALSE(verify_instruction(HloInstruction(HloOpcode::ADD, f32_4, "one_op", {&a})).ok());
    EXPECT_FALSE(verify_instruction(HloInstruction(HloOpcode::ADD, f32_4, "dim_mm", {&a, &c})).ok());
    EXPECT_FALSE(verify_instruction(HloInstruction(HloOpcode::ADD, f32_4, "type_mm", {&a, &d})).ok());
    EXPECT_FALSE(verify_instruction(HloInstruction(HloOpcode::ADD, f32_8, "out_mm", {&a, &b})).ok());
}

TEST(HloVerifierTest, DotChecks) {
    HloParameterInstruction x(Shape(PrimitiveType::F32, {4, 8}), "x", 0);
    HloParameterInstruction w(Shape(PrimitiveType::F32, {8, 16}), "w", 1);
    HloParameterInstruction bad_k(Shape(PrimitiveType::F32, {5, 16}), "bad_k", 2);
    HloParameterInstruction vec(Shape(PrimitiveType::F32, {8}), "vec", 3);

    EXPECT_TRUE(verify_instruction(
                    HloInstruction(HloOpcode::DOT, Shape(PrimitiveType::F32, {4, 16}), "mm", {&x, &w}))
                    .ok());

    // Invalid: contracting dim K mismatch, wrong output shape, non-rank-2 operand, 1 operand.
    EXPECT_FALSE(verify_instruction(
                     HloInstruction(HloOpcode::DOT, Shape(PrimitiveType::F32, {4, 16}), "bad1", {&x, &bad_k}))
                     .ok());
    EXPECT_FALSE(verify_instruction(
                     HloInstruction(HloOpcode::DOT, Shape(PrimitiveType::F32, {4, 12}), "bad2", {&x, &w}))
                     .ok());
    EXPECT_FALSE(verify_instruction(
                     HloInstruction(HloOpcode::DOT, Shape(PrimitiveType::F32, {4, 8}), "bad3", {&x, &vec}))
                     .ok());
    EXPECT_FALSE(verify_instruction(
                     HloInstruction(HloOpcode::DOT, Shape(PrimitiveType::F32, {4, 16}), "bad4", {&x}))
                     .ok());
}

TEST(HloVerifierTest, ReshapeChecks) {
    HloParameterInstruction x(Shape(PrimitiveType::F32, {4, 8}), "x", 0);

    EXPECT_TRUE(verify_instruction(
                    HloInstruction(HloOpcode::RESHAPE, Shape(PrimitiveType::F32, {32}), "flat", {&x}))
                    .ok());
    EXPECT_FALSE(verify_instruction(
                     HloInstruction(HloOpcode::RESHAPE, Shape(PrimitiveType::F32, {16}), "bad_n", {&x}))
                     .ok());
    EXPECT_FALSE(verify_instruction(
                     HloInstruction(HloOpcode::RESHAPE, Shape(PrimitiveType::I32, {32}), "bad_t", {&x}))
                     .ok());
}

TEST(HloVerifierTest, BroadcastChecks) {
    HloParameterInstruction b(Shape(PrimitiveType::F32, {16}), "b", 0);
    HloConstantInstruction zero(Shape(PrimitiveType::F32, {}), "zero", {0.0f});
    HloParameterInstruction mat(Shape(PrimitiveType::F32, {4, 16}), "mat", 1);

    // Valid vector and scalar broadcasts.
    EXPECT_TRUE(verify_instruction(
                    HloBroadcastInstruction(Shape(PrimitiveType::F32, {4, 16}), "ok1", &b, {1}))
                    .ok());
    EXPECT_TRUE(verify_instruction(
                    HloBroadcastInstruction(Shape(PrimitiveType::F32, {4, 16}), "ok2", &zero, {}))
                    .ok());

    // Invalid: wrong dims count, out-of-range axis, duplicate axis, size mismatch.
    EXPECT_FALSE(verify_instruction(
                     HloBroadcastInstruction(Shape(PrimitiveType::F32, {4, 16}), "bad_cnt", &b, {}))
                     .ok());
    EXPECT_FALSE(verify_instruction(
                     HloBroadcastInstruction(Shape(PrimitiveType::F32, {4, 16}), "bad_oob", &b, {2}))
                     .ok());
    EXPECT_FALSE(verify_instruction(
                     HloBroadcastInstruction(Shape(PrimitiveType::F32, {4, 16}), "bad_dup", &mat, {1, 1}))
                     .ok());
    EXPECT_FALSE(verify_instruction(
                     HloBroadcastInstruction(Shape(PrimitiveType::F32, {4, 16}), "bad_sz", &b, {0}))
                     .ok());
}

TEST(HloVerifierTest, TransposeChecks) {
    HloParameterInstruction x(Shape(PrimitiveType::F32, {2, 3, 4}), "x", 0);

    // Valid 3D non-self-inverse permutation: {2, 0, 1} maps [2,3,4] -> [4,2,3].
    EXPECT_TRUE(verify_instruction(
                    HloTransposeInstruction(Shape(PrimitiveType::F32, {4, 2, 3}), "ok", &x, {2, 0, 1}))
                    .ok());

    // Invalid: reversed output shape [3,4,2], duplicate dim, out-of-range dim, rank mismatch.
    EXPECT_FALSE(verify_instruction(
                     HloTransposeInstruction(Shape(PrimitiveType::F32, {3, 4, 2}), "bad_out", &x, {2, 0, 1}))
                     .ok());
    EXPECT_FALSE(verify_instruction(
                     HloTransposeInstruction(Shape(PrimitiveType::F32, {2, 2, 4}), "bad_dup", &x, {0, 0, 2}))
                     .ok());
    EXPECT_FALSE(verify_instruction(
                     HloTransposeInstruction(Shape(PrimitiveType::F32, {4, 2, 3}), "bad_oob", &x, {3, 0, 1}))
                     .ok());
    EXPECT_FALSE(verify_instruction(
                     HloTransposeInstruction(Shape(PrimitiveType::F32, {4, 6}), "bad_rank", &x, {2, 0, 1}))
                     .ok());
}

TEST(HloVerifierTest, ReduceChecks) {
    HloParameterInstruction x(Shape(PrimitiveType::F32, {4, 8, 16}), "x", 0);

    // Valid: reduce dim 1 -> [4, 16], reduce all dims -> scalar [].
    EXPECT_TRUE(verify_instruction(
                    HloReduceInstruction(Shape(PrimitiveType::F32, {4, 16}), "ok1", &x, {1}, ReductionKind::SUM))
                    .ok());
    EXPECT_TRUE(verify_instruction(
                    HloReduceInstruction(Shape(PrimitiveType::F32, {}), "ok2", &x, {0, 1, 2}, ReductionKind::MAX))
                    .ok());

    // Invalid: empty dims, out-of-range dim, duplicate dim, wrong output shape.
    EXPECT_FALSE(verify_instruction(
                     HloReduceInstruction(Shape(PrimitiveType::F32, {4, 8, 16}), "bad_empty", &x, {}, ReductionKind::SUM))
                     .ok());
    EXPECT_FALSE(verify_instruction(
                     HloReduceInstruction(Shape(PrimitiveType::F32, {4, 8}), "bad_oob", &x, {3}, ReductionKind::SUM))
                     .ok());
    EXPECT_FALSE(verify_instruction(
                     HloReduceInstruction(Shape(PrimitiveType::F32, {4, 16}), "bad_dup", &x, {1, 1}, ReductionKind::SUM))
                     .ok());
    EXPECT_FALSE(verify_instruction(
                     HloReduceInstruction(Shape(PrimitiveType::F32, {4, 8}), "bad_out", &x, {1}, ReductionKind::SUM))
                     .ok());
}

TEST(HloVerifierTest, ComputationAndModuleChecks) {
    // Module without entry computation fails.
    HloModule empty_mod("empty");
    EXPECT_FALSE(verify_module(empty_mod).ok());

    // Computation without root fails.
    HloComputation no_root("no_root");
    no_root.add_instruction(std::make_unique<HloParameterInstruction>(Shape(PrimitiveType::F32, {4}), "x", 0));
    EXPECT_FALSE(verify_computation(no_root).ok());

    // Non-contiguous parameter numbers (0 and 2, missing 1) fails.
    HloComputation bad_params("bad_params");
    Shape s(PrimitiveType::F32, {4});
    HloInstruction* p0 = bad_params.add_instruction(std::make_unique<HloParameterInstruction>(s, "p0", 0));
    HloInstruction* p2 = bad_params.add_instruction(std::make_unique<HloParameterInstruction>(s, "p2", 2));
    HloInstruction* sum = bad_params.add_instruction(std::make_unique<HloInstruction>(
        HloOpcode::ADD, s, "sum", std::vector<HloInstruction*>{p0, p2}));
    bad_params.set_root_instruction(sum);
    EXPECT_FALSE(verify_computation(bad_params).ok());

    // Cross-computation operand fails.
    HloComputation other("other");
    HloInstruction* foreign =
        other.add_instruction(std::make_unique<HloParameterInstruction>(s, "foreign", 0));
    HloComputation cross("cross");
    HloInstruction* bad_neg = cross.add_instruction(std::make_unique<HloInstruction>(
        HloOpcode::NEGATE, s, "bad_neg", std::vector<HloInstruction*>{foreign}));
    cross.set_root_instruction(bad_neg);
    EXPECT_FALSE(verify_computation(cross).ok());

    // Cycle in computation fails (caught cleanly as VerificationResult error, not uncaught throw).
    HloComputation cyclic("cyclic");
    HloInstruction* x = cyclic.add_instruction(std::make_unique<HloParameterInstruction>(s, "x", 0));
    HloInstruction* a = cyclic.add_instruction(std::make_unique<HloInstruction>(
        HloOpcode::NEGATE, s, "a", std::vector<HloInstruction*>{x}));
    HloInstruction* b = cyclic.add_instruction(std::make_unique<HloInstruction>(
        HloOpcode::EXP, s, "b", std::vector<HloInstruction*>{a}));
    a->replace_operand(0, b);
    cyclic.set_root_instruction(b);
    EXPECT_FALSE(verify_computation(cyclic).ok());
}

}  // namespace
}  // namespace tinyxla
