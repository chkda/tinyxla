#pragma once

#include <cstdint>
#include <string>
#include <vector>

namespace tinyxla {

enum class PrimitiveType { F32, I32, I64, PRED };

std::string primitive_type_to_string(PrimitiveType type);
int64_t primitive_type_byte_size(PrimitiveType type);

struct Layout {
    std::vector<int64_t> minor_to_major;
    static Layout row_major(int64_t rank);
    bool operator==(const Layout& other) const = default;
};

class Shape {
public:
    Shape(PrimitiveType element_type, std::vector<int64_t> dimensions);
    Shape(PrimitiveType element_type, std::vector<int64_t> dimensions, Layout layout);

    PrimitiveType element_type() const;
    const std::vector<int64_t>& dimensions() const;
    const Layout& layout() const;
    int64_t rank() const;
    int64_t dim(int64_t index) const;
    bool is_scalar() const;
    int64_t num_elements() const;
    int64_t byte_size() const;
    std::string to_string() const;
    bool operator==(const Shape& other) const = default;

private:
    PrimitiveType element_type_;
    std::vector<int64_t> dimensions_;
    Layout layout_;
};

}  // namespace tinyxla

