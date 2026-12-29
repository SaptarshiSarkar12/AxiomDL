#include "backends/cpu/linalg.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <stdexcept>

namespace axiom::cpu {
    namespace {
        template <typename T>
        void matmul_kernel(const Tensor& a, const Tensor& b, Tensor& out) {
            const std::int64_t M = a.shape()[0];
            const std::int64_t K = a.shape()[1];
            const std::int64_t N = b.shape()[1];

            if (M == 0 || N == 0) {
                return;
            }

            T* c_data = out.data_ptr<T>();
            std::fill_n(c_data, static_cast<std::size_t>(out.numel()), T{0});

            if (K == 0) {
                return;
            }

            const T* a_data = a.data_ptr<T>();
            const T* b_data = b.data_ptr<T>();

            const std::int64_t a_rs = a.strides()[0];
            const std::int64_t a_cs = a.strides()[1];
            const std::int64_t b_rs = b.strides()[0];
            const std::int64_t b_cs = b.strides()[1];

            // i-k-j order keeps B[k, j] and C[i, j] sequential for row-major inputs.
            for (std::int64_t i = 0; i < M; ++i) {
                T* c_row = c_data + i * N;
                for (std::int64_t k = 0; k < K; ++k) {
                    const T a_ik = a_data[i * a_rs + k * a_cs];
                    const T* b_row = b_data + k * b_rs;
                    if (b_cs == 1) {
                        // Separate unit-stride branch aids SIMD auto-vectorization.
                        for (std::int64_t j = 0; j < N; ++j) {
                            c_row[j] += a_ik * b_row[j];
                        }
                    } else {
                        for (std::int64_t j = 0; j < N; ++j) {
                            c_row[j] += a_ik * b_row[j * b_cs];
                        }
                    }
                }
            }
        }
    }

    void matmul(const Tensor& a, const Tensor& b, Tensor& out) {
        switch (a.dtype()) {
            case DType::Float32: matmul_kernel<float>(a, b, out); return;
            case DType::Float64: matmul_kernel<double>(a, b, out); return;
            case DType::Int32: matmul_kernel<std::int32_t>(a, b, out); return;
        }
        throw std::invalid_argument("Unsupported DType in cpu::matmul");
    }
}