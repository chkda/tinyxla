#include "tinyxla/hlo_evaluator.h"

#include <gtest/gtest.h>

#include <cmath>
#include <stdexcept>
#include <string>
#include <vector>

#include "tinyxla/hlo_parser.h"
#include "tinyxla/shape.h"
#include "tinyxla/tensor.h"

namespace tinyxla {
namespace {

void expect_tensor_near(const Tensor& actual, const std::vector<float>& expected,
                        float tol = 1e-5f) {
    ASSERT_EQ(actual.data().size(), expected.size());
    for (size_t i = 0; i < expected.size(); ++i) {
        EXPECT_NEAR(actual.data()[i], expected[i], tol) << "mismatch at flat index " << i;
    }
}

TEST(HloEvaluatorTest, ElementwiseUnaryBinaryAndReshape) {
    const std::string hlo = R"(
        HloModule elem
        ENTRY main {
          %a = f32[2,2] parameter(0)
          %b = f32[2,2] parameter(1)
          %add = f32[2,2] add(%a, %b)
          %sub = f32[2,2] sub(%add, %b)
          %mul = f32[2,2] mul(%sub, %b)
          %div = f32[2,2] div(%mul, %b)
          %neg = f32[2,2] neg(%div)
          %c = f32[2,2] constant({0, 0, 0, 0})
          %mx = f32[2,2] max(%neg, %c)
          %e = f32[2,2] exp(%mx)
          ROOT %flat = f32[4] reshape(%e)
        }
    )";

    auto mod = parse_hlo_module(hlo);
    Tensor a(Shape(PrimitiveType::F32, {2, 2}), {-1.0f, 2.0f, -3.0f, 0.0f});
    Tensor b(Shape(PrimitiveType::F32, {2, 2}), {2.0f, 4.0f, 5.0f, 1.0f});

    // After add/sub/mul/div we get a back; neg gives {1, -2, 3, 0};
    // max with 0 gives {1, 0, 3, 0}; exp gives {e^1, 1, e^3, 1}.
    Tensor out = evaluate(*mod, {a, b});
    EXPECT_EQ(out.shape(), Shape(PrimitiveType::F32, {4}));
    expect_tensor_near(out, {std::exp(1.0f), 1.0f, std::exp(3.0f), 1.0f});
}

TEST(HloEvaluatorTest, DotMatrixMultiplication) {
    const std::string hlo = R"(
        HloModule matmul
        ENTRY main {
          %x = f32[2,3] parameter(0)
          %w = f32[3,2] parameter(1)
          ROOT %mm = f32[2,2] dot(%x, %w)
        }
    )";

    auto mod = parse_hlo_module(hlo);
    // x = [[1, 2, 3], [4, 5, 6]]
    // w = [[7, 8], [9, 10], [11, 12]]
    // x @ w = [[58, 64], [139, 154]]
    Tensor x(Shape(PrimitiveType::F32, {2, 3}), {1, 2, 3, 4, 5, 6});
    Tensor w(Shape(PrimitiveType::F32, {3, 2}), {7, 8, 9, 10, 11, 12});

    Tensor out = evaluate(*mod, {x, w});
    EXPECT_EQ(out.shape(), Shape(PrimitiveType::F32, {2, 2}));
    expect_tensor_near(out, {58.0f, 64.0f, 139.0f, 154.0f});
}

TEST(HloEvaluatorTest, BroadcastVectorAndScalar) {
    const std::string hlo_cols = R"(
        HloModule bcast_cols
        ENTRY main {
          %b = f32[3] parameter(0)
          ROOT %out = f32[2,3] broadcast(%b), dimensions={1}
        }
    )";
    auto mod_cols = parse_hlo_module(hlo_cols);
    Tensor b(Shape(PrimitiveType::F32, {3}), {10.0f, 20.0f, 30.0f});
    expect_tensor_near(evaluate(*mod_cols, {b}), {10, 20, 30, 10, 20, 30});

    const std::string hlo_rows = R"(
        HloModule bcast_rows
        ENTRY main {
          %r = f32[2] parameter(0)
          ROOT %out = f32[2,3] broadcast(%r), dimensions={0}
        }
    )";
    auto mod_rows = parse_hlo_module(hlo_rows);
    Tensor r(Shape(PrimitiveType::F32, {2}), {10.0f, 20.0f});
    expect_tensor_near(evaluate(*mod_rows, {r}), {10, 10, 10, 20, 20, 20});

    const std::string hlo_scalar = R"(
        HloModule bcast_scalar
        ENTRY main {
          %c = f32[] constant(7.5)
          ROOT %out = f32[2,2] broadcast(%c), dimensions={}
        }
    )";
    auto mod_scalar = parse_hlo_module(hlo_scalar);
    expect_tensor_near(evaluate(*mod_scalar), {7.5f, 7.5f, 7.5f, 7.5f});
}

TEST(HloEvaluatorTest, Transpose2DAnd3D) {
    const std::string hlo2d = R"(
        HloModule t2d
        ENTRY main {
          %x = f32[2,3] parameter(0)
          ROOT %t = f32[3,2] transpose(%x), dimensions={1,0}
        }
    )";
    auto mod2d = parse_hlo_module(hlo2d);
    Tensor x2d(Shape(PrimitiveType::F32, {2, 3}), {10, 20, 30, 40, 50, 60});
    expect_tensor_near(evaluate(*mod2d, {x2d}), {10, 40, 20, 50, 30, 60});

    // 3D non-self-inverse permutation: [2, 3, 2] -> [2, 2, 3] with dims={2, 0, 1}
    const std::string hlo3d = R"(
        HloModule t3d
        ENTRY main {
          %x = f32[2,3,2] parameter(0)
          ROOT %t = f32[2,2,3] transpose(%x), dimensions={2,0,1}
        }
    )";
    auto mod3d = parse_hlo_module(hlo3d);
    Tensor x3d(Shape(PrimitiveType::F32, {2, 3, 2}),
               {0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11});
    Tensor out3d = evaluate(*mod3d, {x3d});
    EXPECT_FLOAT_EQ(out3d.at({1, 0, 2}), x3d.at({0, 2, 1}));
    EXPECT_FLOAT_EQ(out3d.at({0, 1, 1}), x3d.at({1, 1, 0}));
}

TEST(HloEvaluatorTest, ReduceSumMaxMinAndFullScalar) {
    const std::string hlo_max = R"(
        HloModule rmax
        ENTRY main {
          %x = f32[2,3] parameter(0)
          ROOT %out = f32[2] reduce(%x), dimensions={1}, kind=max
        }
    )";
    auto mod_max = parse_hlo_module(hlo_max);
    // Use all-negative values to verify -inf initialization (not 0).
    Tensor neg_mat(Shape(PrimitiveType::F32, {2, 3}), {-5, -2, -8, -4, -9, -1});
    expect_tensor_near(evaluate(*mod_max, {neg_mat}), {-2.0f, -1.0f});

    const std::string hlo_min = R"(
        HloModule rmin
        ENTRY main {
          %x = f32[2,3] parameter(0)
          ROOT %out = f32[3] reduce(%x), dimensions={0}, kind=min
        }
    )";
    auto mod_min = parse_hlo_module(hlo_min);
    Tensor pos_mat(Shape(PrimitiveType::F32, {2, 3}), {5, 2, 8, 4, 9, 1});
    expect_tensor_near(evaluate(*mod_min, {pos_mat}), {4.0f, 2.0f, 1.0f});

    const std::string hlo_sum_all = R"(
        HloModule rsum
        ENTRY main {
          %x = f32[2,3] parameter(0)
          ROOT %out = f32[] reduce(%x), dimensions={0,1}, kind=sum
        }
    )";
    auto mod_sum = parse_hlo_module(hlo_sum_all);
    Tensor total = evaluate(*mod_sum, {pos_mat});
    EXPECT_TRUE(total.shape().is_scalar());
    EXPECT_FLOAT_EQ(total.at({}), 29.0f);
}

TEST(HloEvaluatorTest, EndToEndLinearRelu) {
    const std::string hlo = R"(
        HloModule linear_relu
        ENTRY main {
          %x = f32[2,3] parameter(0)
          %w = f32[3,2] parameter(1)
          %b = f32[2] parameter(2)
          %mm = f32[2,2] dot(%x, %w)
          %bcast = f32[2,2] broadcast(%b), dimensions={1}
          %bias = f32[2,2] add(%mm, %bcast)
          %zero = f32[] constant(0)
          %zeros = f32[2,2] broadcast(%zero), dimensions={}
          ROOT %out = f32[2,2] max(%bias, %zeros)
        }
    )";

    auto mod = parse_hlo_module(hlo);
    Tensor x(Shape(PrimitiveType::F32, {2, 3}), {1, -2, 3, -1, 0, 2});
    Tensor w(Shape(PrimitiveType::F32, {3, 2}), {1, -1, 2, 1, -1, 2});
    Tensor b(Shape(PrimitiveType::F32, {2}), {1.0f, -2.0f});

    // x @ w = [[-6, 3], [-3, 5]]
    // + b   = [[-5, 1], [-2, 3]]
    // relu  = [[ 0, 1], [ 0, 3]]
    Tensor out = evaluate(*mod, {x, w, b});
    expect_tensor_near(out, {0.0f, 1.0f, 0.0f, 3.0f});
}

TEST(HloEvaluatorTest, EndToEndSoftmax) {
    const std::string hlo = R"(
        HloModule softmax
        ENTRY main {
          %x = f32[2,3] parameter(0)
          %m = f32[2] reduce(%x), dimensions={1}, kind=max
          %mb = f32[2,3] broadcast(%m), dimensions={0}
          %shifted = f32[2,3] sub(%x, %mb)
          %exps = f32[2,3] exp(%shifted)
          %s = f32[2] reduce(%exps), dimensions={1}, kind=sum
          %sb = f32[2,3] broadcast(%s), dimensions={0}
          ROOT %out = f32[2,3] div(%exps, %sb)
        }
    )";

    auto mod = parse_hlo_module(hlo);
    // Row 0: [1, 2, 3], Row 1: [100, 100, 100] (tests numerical stability!)
    Tensor x(Shape(PrimitiveType::F32, {2, 3}), {1.0f, 2.0f, 3.0f, 100.0f, 100.0f, 100.0f});
    Tensor out = evaluate(*mod, {x});

    float e0 = std::exp(-2.0f);
    float e1 = std::exp(-1.0f);
    float e2 = 1.0f;
    float sum0 = e0 + e1 + e2;
    expect_tensor_near(out, {e0 / sum0, e1 / sum0, e2 / sum0, 1.0f / 3.0f, 1.0f / 3.0f,
                             1.0f / 3.0f});
}

TEST(HloEvaluatorTest, ValidationErrors) {
    auto mod = parse_hlo_module(R"(
        HloModule simple
        ENTRY main {
          %x = f32[2,2] parameter(0)
          ROOT %y = f32[2,2] neg(%x)
        }
    )");

    // Wrong arg count and wrong arg shape.
    EXPECT_THROW(evaluate(*mod, {}), std::invalid_argument);
    EXPECT_THROW(evaluate(*mod, {Tensor(Shape(PrimitiveType::F32, {4}))}), std::invalid_argument);

    // Invalid HLO module (dot inner dim mismatch) rejected via verify_module.
    auto bad_mod = parse_hlo_module(R"(
        HloModule bad
        ENTRY main {
          %x = f32[2,3] parameter(0)
          %w = f32[4,2] parameter(1)
          ROOT %mm = f32[2,2] dot(%x, %w)
        }
    )");
    EXPECT_THROW(evaluate(*bad_mod, {Tensor(Shape(PrimitiveType::F32, {2, 3})),
                                     Tensor(Shape(PrimitiveType::F32, {4, 2}))}),
                 std::invalid_argument);
}

}  // namespace
}  // namespace tinyxla
