#pragma once

#include "axiom/core/tensor.hpp"

#include <cstdint>
#include <optional>

namespace axiom {
    Tensor full(Shape shape, double value, DType dtype = DType::Float32, Device device = Device::cpu());
    Tensor ones(Shape shape, DType dtype = DType::Float32, Device device = Device::cpu());
    Tensor randn(Shape shape, DType dtype = DType::Float32, Device device = Device::cpu(), std::optional<std::uint64_t> seed = std::nullopt);
}