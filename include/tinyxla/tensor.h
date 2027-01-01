#pragma once
#include <cstdint>
#include <string>
#include <vector>

#include "tinyxla/shape.h"
namespace tinyxla {

int64_t ravel_index(const std::vector<int64_t>& coords, const std::vector<int64_t>& dims);
std::vector<int64_t> unravel_index(int64_t flat_coords, const std::vector<int64_t>& dims);

class Tensor {
public:
    explicit Tensor(Shape shape);

    Tensor(Shape shape, std::vector<float> data);
    static Tensor scalar(float value);

    const Shape& shape() const;
    const std::vector<float>& data() const;
    std::vector<float>& data();

    float at(const std::vector<int64_t>& coords) const;
    float& at(const std::vector<int64_t>& coords);

    std::string to_string() const;
    bool operator==(const Tensor& other) const = default;

private:
    Shape shape_;
    std::vector<float> data_;
};

}  // namespace tinyxla