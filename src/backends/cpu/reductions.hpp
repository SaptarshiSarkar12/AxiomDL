#pragma once

#include "axiom/core/tensor.hpp"

#include <cstddef>

namespace axiom::cpu {
    void sum_all(const Tensor& x, Tensor& out);
    void sum_dim(const Tensor& x, std::size_t axis, Tensor& out);

    void mean_all(const Tensor& x, Tensor& out);
    void mean_dim(const Tensor& x, std::size_t axis, Tensor& out);

    void max_dim(const Tensor& x, std::size_t axis, Tensor& out);
}