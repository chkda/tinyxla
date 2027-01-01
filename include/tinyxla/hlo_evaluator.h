#pragma once

#include <vector>

#include "tinyxla/hlo_module.h"
#include "tinyxla/tensor.h"

namespace tinyxla {

Tensor evaluate(const HloModule& module, const std::vector<Tensor>& args = {});

}