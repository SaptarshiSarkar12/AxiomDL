#pragma once

#include "axiom/core/tensor.hpp"

#include <cstdint>

namespace axiom {
    Tensor sum(const Tensor& x);
    Tensor sum(const Tensor& x, std::int64_t dim, bool keepdim = false);

    Tensor mean(const Tensor& x);
    Tensor mean(const Tensor& x, std::int64_t dim, bool keepdim = false);

    Tensor max(const Tensor& x, std::int64_t dim, bool keepdim = false);
}