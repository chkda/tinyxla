#include "tinyxla/shape.h"

#include <gtest/gtest.h>

#include <cstdint>
#include <stdexcept>
#include <vector>

namespace tinyxla {
namespace {

TEST(PrimitiveTypeTest, ToStringAndByteSize) {
    EXPECT_EQ(primitive_type_to_string(PrimitiveType::F32), "f32");
    EXPECT_EQ(primitive_type_to_string(PrimitiveType::I32), "i32");
    EXPECT_EQ(primitive_type_to_string(PrimitiveType::I64), "i64");
    EXPECT_EQ(primitive_type_to_string(PrimitiveType::PRED), "pred");

    EXPECT_EQ(primitive_type_byte_size(PrimitiveType::F32), 4);
    EXPECT_EQ(primitive_type_byte_size(PrimitiveType::I32), 4);
    EXPECT_EQ(primitive_type_byte_size(PrimitiveType::I64), 8);
    EXPECT_EQ(primitive_type_byte_size(PrimitiveType::PRED), 1);
}

TEST(LayoutTest, RowMajorOrder) {
    EXPECT_EQ(Layout::row_major(0).minor_to_major, (std::vector<int64_t>{}));
    EXPECT_EQ(Layout::row_major(1).minor_to_major, (std::vector<int64_t>{0}));
    EXPECT_EQ(Layout::row_major(2).minor_to_major, (std::vector<int64_t>{1, 0}));
    EXPECT_EQ(Layout::row_major(3).minor_to_major, (std::vector<int64_t>{2, 1, 0}));
}

TEST(LayoutTest, RejectsNegativeRank) {
    EXPECT_THROW(Layout::row_major(-1), std::invalid_argument);
}

TEST(ShapeTest, ScalarShape) {
    Shape scalar(PrimitiveType::F32, {});

    EXPECT_EQ(scalar.element_type(), PrimitiveType::F32);
    EXPECT_TRUE(scalar.is_scalar());
    EXPECT_EQ(scalar.rank(), 0);
    EXPECT_EQ(scalar.num_elements(), 1);
    EXPECT_EQ(scalar.byte_size(), 4);
    EXPECT_EQ(scalar.layout(), Layout::row_major(0));
    EXPECT_EQ(scalar.to_string(), "f32[]");
}

TEST(ShapeTest, MatrixShape) {
    Shape mat(PrimitiveType::F32, {4, 16});

    EXPECT_FALSE(mat.is_scalar());
    EXPECT_EQ(mat.rank(), 2);
    EXPECT_EQ(mat.dim(0), 4);
    EXPECT_EQ(mat.dim(1), 16);
    EXPECT_EQ(mat.dimensions(), (std::vector<int64_t>{4, 16}));
    EXPECT_EQ(mat.num_elements(), 64);
    EXPECT_EQ(mat.byte_size(), 256);
    EXPECT_EQ(mat.layout(), Layout::row_major(2));
    EXPECT_EQ(mat.to_string(), "f32[4,16]");
}

TEST(ShapeTest, ZeroSizedDimension) {
    Shape empty(PrimitiveType::I64, {0, 8});

    EXPECT_FALSE(empty.is_scalar());
    EXPECT_EQ(empty.rank(), 2);
    EXPECT_EQ(empty.num_elements(), 0);
    EXPECT_EQ(empty.byte_size(), 0);
    EXPECT_EQ(empty.to_string(), "i64[0,8]");
}

TEST(ShapeTest, LargeElementCountDoesNotOverflowInt32) {
    // 100,000 * 100,000 = 10,000,000,000 (> INT32_MAX ~ 2.14e9)
    Shape huge(PrimitiveType::PRED, {100000, 100000});

    EXPECT_EQ(huge.num_elements(), int64_t{10000000000});
    EXPECT_EQ(huge.byte_size(), int64_t{10000000000});
}

TEST(ShapeTest, EqualityAndCustomLayout) {
    Shape a(PrimitiveType::F32, {4, 8});
    Shape b(PrimitiveType::F32, {4, 8});
    Shape diff_type(PrimitiveType::I32, {4, 8});
    Shape diff_dims(PrimitiveType::F32, {8, 4});
    Shape col_major(PrimitiveType::F32, {4, 8}, Layout{{0, 1}});

    EXPECT_EQ(a, b);
    EXPECT_NE(a, diff_type);
    EXPECT_NE(a, diff_dims);
    EXPECT_NE(a, col_major);
    EXPECT_EQ(col_major.layout().minor_to_major, (std::vector<int64_t>{0, 1}));
}

TEST(ShapeTest, ValidationErrors) {
    EXPECT_THROW(Shape(PrimitiveType::F32, {4, -1}), std::invalid_argument);
    EXPECT_THROW(Shape(PrimitiveType::F32, {4, 8}, Layout{{0}}), std::invalid_argument);

    Shape vec(PrimitiveType::F32, {8});
    EXPECT_THROW(vec.dim(-1), std::out_of_range);
    EXPECT_THROW(vec.dim(1), std::out_of_range);
}

}  // namespace
}  // namespace tinyxla
