#include "tinyxla/shape.h"

#include <cstdint>
#include <functional>
#include <numeric>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace tinyxla {

std::string primitive_type_to_string(PrimitiveType type) {
    switch (type) {
        case PrimitiveType::F32:
            return "f32";
        case PrimitiveType::I32:
            return "i32";
        case PrimitiveType::I64:
            return "i64";
        case PrimitiveType::PRED:
            return "pred";
    }
    throw std::invalid_argument("Unkown PrimitiveType");
}

int64_t primitive_type_byte_size(PrimitiveType type) {
    switch (type) {
        case PrimitiveType::F32:
        case PrimitiveType::I32:
            return 4;
        case PrimitiveType::I64:
            return 8;
        case PrimitiveType::PRED:
            return 1;
    }
    throw std::invalid_argument("Unkown PrimitiveType");
}

Layout Layout::row_major(int64_t rank) {
    if (rank < 0) {
        throw std::invalid_argument("Rank must be non negative");
    }
    std::vector<int64_t> vec;
    vec.reserve(rank);
    for (int64_t i = rank - 1; i >= 0; i--) {
        vec.push_back(i);
    }
    return Layout{std::move(vec)};
}

Shape::Shape(PrimitiveType element_type, std::vector<int64_t> dimensions, Layout layout) {
    element_type_ = element_type;
    for (int64_t dim : dimensions) {
        if (dim < 0) {
            throw std::invalid_argument("dimension cant be less than 0");
        }
    }
    if (layout.minor_to_major.size() != dimensions.size()) {
        throw std::invalid_argument("layout and dimension size dont match");
    }
    // TODO: Validate that layout.minor_to_major is a valid permutation of 0..rank-1
    // (no negative axes, out-of-range axes, or duplicates).
    dimensions_ = std::move(dimensions);
    layout_ = std::move(layout);
}

Shape::Shape(PrimitiveType element_type, std::vector<int64_t> dimensions)
    : Shape(element_type, dimensions, Layout::row_major(static_cast<int64_t>(dimensions.size()))) {}

PrimitiveType Shape::element_type() const {
    return element_type_;
}

const std::vector<int64_t>& Shape::dimensions() const {
    return dimensions_;
}

const Layout& Shape::layout() const {
    return layout_;
}

int64_t Shape::rank() const {
    return static_cast<int64_t>(dimensions_.size());
}

int64_t Shape::dim(int64_t index) const {
    if (index < 0 || index >= rank()) {
        throw std::out_of_range("Dimension index out of range");
    }
    return dimensions_[index];
}

bool Shape::is_scalar() const {
    return dimensions_.empty();
}

int64_t Shape::num_elements() const {
    return std::accumulate(dimensions_.begin(), dimensions_.end(), int64_t{1},
                           std::multiplies<int64_t>());
}

int64_t Shape::byte_size() const {
    return primitive_type_byte_size(element_type_) * num_elements();
}

std::string Shape::to_string() const {
    std::string result = primitive_type_to_string(element_type_) + "[";
    for (int i = 0; i < rank(); ++i) {
        if (i > 0) {
            result += ",";
        }
        result += std::to_string(dimensions_[i]);
    }
    result += "]";
    return result;
}

}  // namespace tinyxla