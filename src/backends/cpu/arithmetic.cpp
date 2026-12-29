#include "backends/cpu/arithmetic.hpp"

#include "axiom/core/shape.hpp"

#include <cstddef>
#include <cstdint>
#include <functional>
#include <stdexcept>
#include <vector>

namespace axiom::cpu {
    namespace {
        template <typename T, typename Op>
        void binary_op_kernel(const Tensor& a, const Tensor& b, Tensor& out, Op op) {
            const std::int64_t n = out.numel();
            if (n == 0) {
                return;
            }

            const T* a_data = a.data_ptr<T>();
            const T* b_data = b.data_ptr<T>();
            T* out_data = out.data_ptr<T>();

            const Shape& out_shape = out.shape();

            // Fast path: same-shape contiguous inputs let the compiler auto-vectorize.
            if (a.shape() == out_shape && b.shape() == out_shape && a.is_contiguous() && b.is_contiguous()) {
                for (std::int64_t i = 0; i < n; ++i) {
                    out_data[i] = op(a_data[i], b_data[i]);
                }
                return;
            }

            const std::size_t out_rank = out_shape.size();
            if (out_rank == 0) {
                out_data[0] = op(a_data[0], b_data[0]);
                return;
            }

            const Strides a_strides = broadcast_strides(a.shape(), a.strides(), out_shape);
            const Strides b_strides = broadcast_strides(b.shape(), b.strides(), out_shape);

            std::vector<std::int64_t> coords(out_rank, 0);
            std::int64_t off_a = 0;
            std::int64_t off_b = 0;

            for (std::int64_t idx = 0; idx < n; ++idx) {
                out_data[idx] = op(a_data[off_a], b_data[off_b]);

                for (std::size_t d = out_rank; d-- > 0;) {
                    ++coords[d];
                    off_a += a_strides[d];
                    off_b += b_strides[d];
                    if (coords[d] < out_shape[d]) {
                        break;
                    }
                    off_a -= coords[d] * a_strides[d];
                    off_b -= coords[d] * b_strides[d];
                    coords[d] = 0;
                }
            }
        }

        template <typename Op>
        void dispatch_binary(const Tensor& a, const Tensor& b, Tensor& out, Op op) {
            switch (a.dtype()) {
                case DType::Float32: binary_op_kernel<float>(a, b, out, op); return;
                case DType::Float64: binary_op_kernel<double>(a, b, out, op); return;
                case DType::Int32: binary_op_kernel<std::int32_t>(a, b, out, op); return;
            }
            throw std::invalid_argument("Unsupported DType in CPU binary op");
        }
    }

    void add(const Tensor& a, const Tensor& b, Tensor& out) {
        dispatch_binary(a, b, out, std::plus{});
    }
    void sub(const Tensor& a, const Tensor& b, Tensor& out) {
        dispatch_binary(a, b, out, std::minus{});
    }
    void mul(const Tensor& a, const Tensor& b, Tensor& out) {
        dispatch_binary(a, b, out, std::multiplies{});
    }
    void div(const Tensor& a, const Tensor& b, Tensor& out) {
        dispatch_binary(a, b, out, std::divides{});
    }
}