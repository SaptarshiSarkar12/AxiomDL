#pragma once

#include "axiom/core/tensor.hpp"

#include <cstdint>
#include <optional>

namespace axiom::cpu {
    void fill(Tensor& out, double value);
    void randn(Tensor& out, std::optional<std::uint64_t> seed);
}