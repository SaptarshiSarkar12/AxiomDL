#pragma once

#include "axiom/core/tensor.hpp"

namespace axiom {
    Tensor add(const Tensor& a, const Tensor& b);
    Tensor sub(const Tensor& a, const Tensor& b);
    Tensor mul(const Tensor& a, const Tensor& b);
    Tensor div(const Tensor& a, const Tensor& b);

    inline Tensor operator+(const Tensor& a, const Tensor& b) {
        return add(a, b);
    }

    inline Tensor operator-(const Tensor& a, const Tensor& b) {
        return sub(a, b);
    }

    inline Tensor operator*(const Tensor& a, const Tensor& b) {
        return mul(a, b);
    }

    inline Tensor operator/(const Tensor& a, const Tensor& b) {
        return div(a, b);
    }
}