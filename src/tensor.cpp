#include "tinyxla/tensor.h"

#include <cstdint>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "tinyxla/shape.h"

namespace tinyxla {

int64_t ravel_index(const std::vector<int64_t>& coords, const std::vector<int64_t>& dims) {
    int64_t index = 0;
    if (coords.size() != dims.size()) {
        throw std::invalid_argument("ravel index out of bounds");
    }
    for (size_t i = 0; i < coords.size(); ++i) {
        if (coords[i] < 0 || coords[i] >= dims[i]) {
            throw std::out_of_range("ravel index out of bounds");
        }
        index = index * dims[i] + coords[i];
    }
    return index;
}

std::vector<int64_t> unravel_index(int64_t index, const std::vector<int64_t>& dims) {
    std::vector<int64_t> coords(dims.size(), 0);
    int64_t total_elements = 1;
    for (int64_t dim : dims) {
        total_elements *= dim;
    }
    if (index < 0 || index >= total_elements) {
        throw std::out_of_range("unravel index out of bounds");
    }
    for (int64_t i = static_cast<int64_t>(dims.size()) - 1; i >= 0; --i) {
        coords[i] = index % dims[i];
        index /= dims[i];
    }
    return coords;
}

Tensor::Tensor(Shape shape)
    : Tensor(shape, std::vector<float>(static_cast<size_t>(shape.num_elements()), 0.0f)) {}

Tensor::Tensor(Shape shape, std::vector<float> data)
    : shape_(std::move(shape)), data_(std::move(data)) {
    if (shape_.element_type() != PrimitiveType::F32) {
        throw std::invalid_argument("Tensor  must be of type F32");
    }
    if (shape_.num_elements() != static_cast<int64_t>(data_.size())) {
        throw std::invalid_argument("Tensor  must have the same number of elements");
    }
}

Tensor Tensor::scalar(float value) {
    return Tensor(Shape(PrimitiveType::F32, {}), {value});
}

const Shape& Tensor::shape() const {
    return shape_;
}

const std::vector<float>& Tensor::data() const {
    return data_;
}

std::vector<float>& Tensor::data() {
    return data_;
}

float Tensor::at(const std::vector<int64_t>& coords) const {
    return data_[ravel_index(coords, shape_.dimensions())];
}

float& Tensor::at(const std::vector<int64_t>& coords) {
    return data_[ravel_index(coords, shape_.dimensions())];
}

std::string Tensor::to_string() const {
    std::ostringstream oss;
    oss << shape_.to_string() << "{";
    for (size_t i = 0; i < data_.size(); ++i) {
        if (i > 0) {
            oss << ",";
        }
        oss << data_[i];
    }
    oss << "}";
    return oss.str();
}

}  // namespace tinyxla