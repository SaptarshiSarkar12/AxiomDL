#pragma once

#include <cstdint>
#include <stdexcept>
#include <vector>

namespace axiom {
    using Shape = std::vector<std::int64_t>;
    using Strides = std::vector<std::int64_t>;

    inline std::int64_t compute_numel(const Shape &shape) {
        std::int64_t numel = 1;
        for (const std::int64_t dim : shape) {
            if (dim < 0) {
                throw std::invalid_argument("Shape dimensions must be non-negative");
            }
            if (dim == 0) {
                return 0;
            }
            if (numel > std::numeric_limits<std::int64_t>::max() / dim) {
                throw std::overflow_error("Shape is too large, causing overflow");
            }
            numel *= dim;
        }
        return numel;
    }

    inline Strides compute_contiguous_strides(const Shape &shape) {
        Strides strides(shape.size(), 1);
        for (std::size_t axis = shape.size(); axis-- > 0;) {
            if (axis + 1 < shape.size()) {
                strides[axis] = strides[axis + 1] * shape[axis + 1];
            }
        }
        return strides;
    }

    inline bool is_contiguous(const Shape &shape, const Strides &strides) {
        if (shape.size() != strides.size()) {
            throw std::invalid_argument("Shape and strides must have the same number of dimensions");
        }
        if (compute_numel(shape) == 0) {
            return true; // Empty tensors are considered contiguous
        }
        std::int64_t expected = 1;
        for (std::size_t i = shape.size(); i-- > 0;) {
            if (shape[i] == 1) {
                continue; // Size-1 axes do not break memory contiguity
            }
            if (strides[i] != expected) {
                return false;
            }
            expected *= shape[i];
        }
        return true;
    }
}