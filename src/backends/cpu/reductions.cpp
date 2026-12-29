#include "backends/cpu/reductions.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <type_traits>
#include <vector>

namespace axiom::cpu {
    namespace {
        template <typename T>
        T sum_all_value(const Tensor& x) {
            const std::int64_t n = x.numel();
            if (n == 0) {
                return T{0};
            }
            const T* data = x.data_ptr<T>();
            if (x.is_contiguous()) {
                T acc{0};
                for (std::int64_t i = 0; i < n; ++i) {
                    acc += data[i];
                }
                return acc;
            }

            const Shape& shape = x.shape();
            const Strides& strides = x.strides();
            const std::size_t rank = shape.size();
            std::vector<std::int64_t> coords(rank, 0);
            std::int64_t off = 0;
            T acc{0};

            for (std::int64_t i = 0; i < n; ++i) {
                acc += data[off];
                for (std::size_t d = rank; d-- > 0;) {
                    ++coords[d];
                    off += strides[d];
                    if (coords[d] < shape[d]) {
                        break;
                    }
                    off -= coords[d] * strides[d];
                    coords[d] = 0;
                }
            }
            return acc;
        }

        template <typename T, typename ReduceFn>
        void reduce_dim_kernel(const Tensor& x, const std::size_t axis, Tensor& out, ReduceFn reduce_fn) {
            const std::int64_t out_n = out.numel();
            if (out_n == 0) {
                return;
            }
            const Shape& in_shape = x.shape();
            const Strides& in_strides = x.strides();
            const std::int64_t reduce_len = in_shape[axis];
            const std::int64_t reduce_stride = in_strides[axis];
            const T* in_data = x.data_ptr<T>();
            T* out_data = out.data_ptr<T>();
            // Non-reduced axes match flat row-major order whether keepdim is true or false.
            Shape other_dims;
            Strides other_strides;
            other_dims.reserve(in_shape.size() - 1);
            other_strides.reserve(in_shape.size() - 1);
            for (std::size_t d = 0; d < in_shape.size(); ++d) {
                if (d == axis) continue;
                other_dims.push_back(in_shape[d]);
                other_strides.push_back(in_strides[d]);
            }
            const std::size_t other_rank = other_dims.size();
            std::vector<std::int64_t> coords(other_rank, 0);
            std::int64_t base_off = 0;
            for (std::int64_t out_idx = 0; out_idx < out_n; ++out_idx) {
                out_data[out_idx] = reduce_fn(in_data + base_off, reduce_len, reduce_stride);
                for (std::size_t d = other_rank; d-- > 0;) {
                    ++coords[d];
                    base_off += other_strides[d];
                    if (coords[d] < other_dims[d]) {
                        break;
                    }
                    base_off -= coords[d] * other_strides[d];
                    coords[d] = 0;
                }
            }
        }

        template <typename T>
        void sum_dim_kernel(const Tensor& x, std::size_t axis, Tensor& out) {
            if (x.shape()[axis] == 0) {
                if (out.numel() > 0) {
                    std::fill_n(out.data_ptr<T>(), out.numel(), T{0});
                }
                return;
            }
            reduce_dim_kernel<T>(x, axis, out, [](const T* ptr, const std::int64_t len, const std::int64_t stride) {
                T acc{0};
                for (std::int64_t r = 0; r < len; ++r) {
                    acc += ptr[r * stride];
                }
                return acc;
            });
        }

        template <typename T>
        void mean_dim_kernel(const Tensor& x, std::size_t axis, Tensor& out) {
            reduce_dim_kernel<T>(x, axis, out, [](const T* ptr, std::int64_t len, const std::int64_t stride) {
                T acc{0};
                for (std::int64_t r = 0; r < len; ++r) {
                    acc += ptr[r * stride];
                }
                return acc / static_cast<T>(len);
            });
        }

        template <typename T>
        void max_dim_kernel(const Tensor& x, std::size_t axis, Tensor& out) {
            reduce_dim_kernel<T>(x, axis, out, [](const T* ptr, const std::int64_t len, const std::int64_t stride) {
                T best = ptr[0];
                for (std::int64_t r = 1; r < len; ++r) {
                    const T v = ptr[r * stride];
                    if constexpr (std::is_floating_point_v<T>) {
                        if (std::isnan(v) || v > best) {
                            best = v;
                        }
                    } else {
                        if (v > best) {
                            best = v;
                        }
                    }
                }
                return best;
            });
        }
    }

    void sum_all(const Tensor& x, Tensor& out) {
        switch (x.dtype()) {
            case DType::Float32: out.data_ptr<float>()[0] = sum_all_value<float>(x); return;
            case DType::Float64: out.data_ptr<double>()[0] = sum_all_value<double>(x); return;
            case DType::Int32: out.data_ptr<std::int32_t>()[0] = sum_all_value<std::int32_t>(x); return;
        }
        throw std::invalid_argument("Unsupported DType in cpu::sum_all");
    }

    void sum_dim(const Tensor& x, const std::size_t axis, Tensor& out) {
        switch (x.dtype()) {
            case DType::Float32: sum_dim_kernel<float>(x, axis, out); return;
            case DType::Float64: sum_dim_kernel<double>(x, axis, out); return;
            case DType::Int32: sum_dim_kernel<std::int32_t>(x, axis, out); return;
        }
        throw std::invalid_argument("Unsupported DType in cpu::sum_dim");
    }

    void mean_all(const Tensor& x, Tensor& out) {
        const std::int64_t n = x.numel();
        switch (x.dtype()) {
            case DType::Float32:
                out.data_ptr<float>()[0] = sum_all_value<float>(x) / static_cast<float>(n);
                return;
            case DType::Float64:
                out.data_ptr<double>()[0] = sum_all_value<double>(x) / static_cast<double>(n);
                return;
            case DType::Int32:
                throw std::invalid_argument("mean only supports floating-point dtypes");
        }
        throw std::invalid_argument("Unsupported DType in cpu::mean_all");
    }

    void mean_dim(const Tensor& x, const std::size_t axis, Tensor& out) {
        switch (x.dtype()) {
            case DType::Float32: mean_dim_kernel<float>(x, axis, out); return;
            case DType::Float64: mean_dim_kernel<double>(x, axis, out); return;
            case DType::Int32: throw std::invalid_argument("mean only supports floating-point dtypes");
        }
        throw std::invalid_argument("Unsupported DType in cpu::mean_dim");
    }

    void max_dim(const Tensor& x, const std::size_t axis, Tensor& out) {
        switch (x.dtype()) {
            case DType::Float32: max_dim_kernel<float>(x, axis, out); return;
            case DType::Float64: max_dim_kernel<double>(x, axis, out); return;
            case DType::Int32: max_dim_kernel<std::int32_t>(x, axis, out); return;
        }
        throw std::invalid_argument("Unsupported DType in cpu::max_dim");
    }
}