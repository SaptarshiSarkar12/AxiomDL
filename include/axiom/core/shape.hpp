#pragma once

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

    inline Shape broadcast_shape(const Shape& a, const Shape& b) {
        const std::size_t rank_a = a.size();
        const std::size_t rank_b = b.size();
        const std::size_t out_rank = rank_a > rank_b ? rank_a : rank_b;

        Shape out(out_rank, 0);
        for (std::size_t i = 0; i < out_rank; ++i) {
            const std::int64_t dim_a = (i < rank_a) ? a[rank_a - 1 - i] : 1;
            const std::int64_t dim_b = (i < rank_b) ? b[rank_b - 1 - i] : 1;

            if (dim_a == dim_b) {
                out[out_rank - 1 - i] = dim_a;
            } else if (dim_a == 1) {
                out[out_rank - 1 - i] = dim_b;
            } else if (dim_b == 1) {
                out[out_rank - 1 - i] = dim_a;
            } else {
                throw std::invalid_argument("Shapes are not broadcast-compatible");
            }
        }
        return out;
    }

    inline Strides broadcast_strides(const Shape& in_shape, const Strides& in_strides, const Shape& out_shape) {
        const std::size_t in_rank = in_shape.size();
        const std::size_t out_rank = out_shape.size();
        if (in_rank > out_rank || in_shape.size() != in_strides.size()) {
            throw std::invalid_argument("Invalid input shape/strides for broadcast");
        }

        const std::size_t pad = out_rank - in_rank;
        Strides out_strides(out_rank, 0);
        for (std::size_t i = 0; i < in_rank; ++i) {
            const std::int64_t in_dim = in_shape[i];
            const std::int64_t out_dim = out_shape[pad + i];
            if (in_dim == out_dim) {
                out_strides[pad + i] = in_strides[i];
            } else if (in_dim == 1) {
                out_strides[pad + i] = 0;
            } else {
                throw std::invalid_argument("Shape is not broadcastable to target shape");
            }
        }
        return out_strides;
    }
}