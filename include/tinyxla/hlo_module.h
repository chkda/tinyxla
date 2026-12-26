#pragma once
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "tinyxla/hlo_computation.h"

namespace tinyxla {

class HloModule {
public:
    explicit HloModule(std::string name);
    HloModule(const HloModule&) = delete;
    HloModule& operator=(const HloModule&) = delete;
    const std::string& name() const;
    HloComputation* add_computation(std::unique_ptr<HloComputation> computation);
    HloComputation* add_entry_computation(std::unique_ptr<HloComputation> computation);
    HloComputation* entry_computation() const;
    int64_t computation_count() const;
    const std::vector<std::unique_ptr<HloComputation>>& computations() const;
    HloComputation* find_computation(const std::string& name) const;
    std::string to_string() const;

private:
    std::string name_;
    std::vector<std::unique_ptr<HloComputation>> computations_;
    HloComputation* entry_computation_ = nullptr;
};

}  // namespace tinyxla