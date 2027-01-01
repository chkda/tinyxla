#include "tinyxla/tensor.h"

#include <gtest/gtest.h>

#include <cstdint>
#include <stdexcept>
#include <vector>

#include "tinyxla/shape.h"

namespace tinyxla {
namespace {

TEST(IndexHelperTest, RavelAndUnravelRoundTrip) {
    // Scalar (rank 0)
    EXPECT_EQ(ravel_index({}, {}), 0);
    EXPECT_EQ(unravel_index(0, {}), (std::vector<int64_t>{}));

    // 2D matrix [2, 3]
    const std::vector<int64_t> dims2d = {2, 3};
    EXPECT_EQ(ravel_index({0, 0}, dims2d), 0);
    EXPECT_EQ(ravel_index({1, 2}, dims2d), 5);
    EXPECT_EQ(unravel_index(0, dims2d), (std::vector<int64_t>{0, 0}));
    EXPECT_EQ(unravel_index(5, dims2d), (std::vector<int64_t>{1, 2}));

    // 3D tensor [2, 3, 4]: check all 24 flat indices round-trip cleanly.
    const std::vector<int64_t> dims3d = {2, 3, 4};
    for (int64_t flat = 0; flat < 24; ++flat) {
        auto coords = unravel_index(flat, dims3d);
        EXPECT_EQ(ravel_index(coords, dims3d), flat);
    }
}

TEST(IndexHelperTest, ValidationErrors) {
    EXPECT_THROW(ravel_index({0}, {2, 3}), std::invalid_argument);
    EXPECT_THROW(ravel_index({-1, 0}, {2, 3}), std::out_of_range);
    EXPECT_THROW(ravel_index({2, 0}, {2, 3}), std::out_of_range);
    EXPECT_THROW(unravel_index(-1, {2, 3}), std::out_of_range);
    EXPECT_THROW(unravel_index(6, {2, 3}), std::out_of_range);
    EXPECT_THROW(unravel_index(0, {0, 3}), std::out_of_range);
}

TEST(TensorTest, ZeroInitScalarAndCoordinateAccess) {
    Tensor z(Shape(PrimitiveType::F32, {2, 3}));
    EXPECT_EQ(z.data(), (std::vector<float>{0, 0, 0, 0, 0, 0}));

    z.at({1, 2}) = 7.5f;
    EXPECT_FLOAT_EQ(z.at({1, 2}), 7.5f);
    EXPECT_FLOAT_EQ(z.data()[5], 7.5f);

    const Tensor& cz = z;
    EXPECT_FLOAT_EQ(cz.at({1, 2}), 7.5f);
    EXPECT_EQ(cz.to_string(), "f32[2,3]{0,0,0,0,0,7.5}");

    Tensor s = Tensor::scalar(3.25f);
    EXPECT_TRUE(s.shape().is_scalar());
    EXPECT_FLOAT_EQ(s.at({}), 3.25f);
    EXPECT_EQ(s.to_string(), "f32[]{3.25}");
}

TEST(TensorTest, EqualityAndValidationErrors) {
    Tensor a(Shape(PrimitiveType::F32, {2}), {1.0f, 2.0f});
    Tensor b(Shape(PrimitiveType::F32, {2}), {1.0f, 2.0f});
    Tensor c(Shape(PrimitiveType::F32, {2}), {1.0f, 3.0f});

    EXPECT_EQ(a, b);
    EXPECT_NE(a, c);

    EXPECT_THROW(Tensor(Shape(PrimitiveType::I32, {2})), std::invalid_argument);
    EXPECT_THROW(Tensor(Shape(PrimitiveType::F32, {2, 2}), {1.0f, 2.0f}), std::invalid_argument);
}

}  // namespace
}  // namespace tinyxla
