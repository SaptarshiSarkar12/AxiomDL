#pragma once

#include "axiom/core/tensor.hpp"

namespace axiom::cpu {
    void add(const Tensor& a, const Tensor& b, Tensor& out);
    void sub(const Tensor& a, const Tensor& b, Tensor& out);
    void mul(const Tensor& a, const Tensor& b, Tensor& out);
    void div(const Tensor& a, const Tensor& b, Tensor& out);
}