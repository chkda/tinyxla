#include "tinyxla/hlo_module.h"

#include <cstdint>
#include <memory>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "tinyxla/hlo_computation.h"

namespace tinyxla {

HloModule::HloModule(std::string name) : name_(std::move(name)) {
    if (name_.empty()) {
        throw std::invalid_argument("name cannot be empty");
    }
}

const std::string& HloModule::name() const {
    return name_;
}

HloComputation* HloModule::add_computation(std::unique_ptr<HloComputation> computation) {
    if (computation == nullptr) {
        throw std::invalid_argument("computation cannot be null");
    }
    if (find_computation(computation->name()) != nullptr) {
        throw std::invalid_argument("computation already exists");
    }
    HloComputation* raw_ptr = computation.get();
    computations_.push_back(std::move(computation));
    return raw_ptr;
}
HloComputation* HloModule::add_entry_computation(std::unique_ptr<HloComputation> computation) {
    HloComputation* raw_ptr = add_computation(std::move(computation));
    entry_computation_ = raw_ptr;
    return raw_ptr;
}

HloComputation* HloModule::entry_computation() const {
    return entry_computation_;
}

int64_t HloModule::computation_count() const {
    return computations_.size();
}

const std::vector<std::unique_ptr<HloComputation>>& HloModule::computations() const {
    return computations_;
}

HloComputation* HloModule::find_computation(const std::string& name) const {
    for (const std::unique_ptr<HloComputation>& computation : computations_) {
        if (computation->name() == name) {
            return computation.get();
        }
    }
    return nullptr;
}

std::string HloModule::to_string() const {
    std::ostringstream oss;
    oss << "HloModule " << name_;
    for (const std::unique_ptr<HloComputation>& computation : computations_) {
        bool is_entry = (computation.get() == entry_computation_);
        oss << "\n\n" << computation->to_string(is_entry);
    }
    return oss.str();
}

}  // namespace tinyxla