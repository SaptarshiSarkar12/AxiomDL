#pragma once

#include <cstdint>
#include <stdexcept>

namespace axiom {
    enum class DType : std::uint8_t {
        Float32,
        Float64,
        Int32,
    };

    constexpr std::size_t dtype_size(const DType dtype) {
        switch (dtype) {
            case DType::Float32:
                return sizeof(float);
            case DType::Float64:
                return sizeof(double);
            case DType::Int32:
                return sizeof(std::int32_t);
        }
        throw std::invalid_argument("Unsupported DType");
    }

    template<typename T>
    constexpr bool is_dtype(const DType dtype) {
        if constexpr (std::is_same_v<T, float>) {
            return dtype == DType::Float32;
        } else if constexpr (std::is_same_v<T, double>) {
            return dtype == DType::Float64;
        } else if constexpr (std::is_same_v<T, std::int32_t>) {
            return dtype == DType::Int32;
        }
        return false;
    }
}
