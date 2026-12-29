#pragma once

#include "axiom/core/tensor.hpp"

namespace axiom::cpu {
    void matmul(const Tensor& a, const Tensor& b, Tensor& out);
}