#include "backends/cpu/creation.hpp"

#include <algorithm>
#include <cstdint>
#include <random>
#include <stdexcept>

namespace axiom::cpu {
    namespace {
        template <typename T>
        void fill_kernel(Tensor& out, double value) {
            const std::int64_t n = out.numel();
            if (n == 0) {
                return;
            }
            std::fill_n(out.data_ptr<T>(), n, static_cast<T>(value));
        }

        template <typename T>
        void randn_kernel(Tensor& out, std::optional<std::uint64_t> seed) {
            const std::int64_t n = out.numel();
            if (n == 0) {
                return;
            }
            T* data = out.data_ptr<T>();
            std::normal_distribution<T> dist(T{0}, T{1});
            if (seed.has_value()) {
                std::mt19937_64 rng(*seed);
                for (std::int64_t i = 0; i < n; ++i) {
                    data[i] = dist(rng);
                }
            } else {
                thread_local std::mt19937_64 rng(std::random_device{}());
                for (std::int64_t i = 0; i < n; ++i) {
                    data[i] = dist(rng);
                }
            }
        }
    }

    void fill(Tensor &out, const double value) {
        switch (out.dtype()) {
            case DType::Float32: fill_kernel<float>(out, value); return;
            case DType::Float64: fill_kernel<double>(out, value); return;
            case DType::Int32: fill_kernel<std::int32_t>(out, value); return;
        }
        throw std::invalid_argument("Unsupported DType in cpu::fill");
    }

    void randn(Tensor &out, const std::optional<std::uint64_t> seed) {
        switch (out.dtype()) {
            case DType::Float32: randn_kernel<float>(out, seed); return;
            case DType::Float64: randn_kernel<double>(out, seed); return;
            case DType::Int32: throw std::invalid_argument("randn only supports floating-point dtypes");
        }
        throw std::invalid_argument("Unsupported DType in cpu::randn");
    }
}
