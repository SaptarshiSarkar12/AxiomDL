#pragma once

#include <cstdint>

namespace axiom {
    enum class DeviceType : uint8_t {
        CPU,
        CUDA,
    };

    struct Device {
        DeviceType type = DeviceType::CPU;
        std::int32_t index = 0;

        static constexpr Device cpu() noexcept {
            return Device{.type = DeviceType::CPU, .index = 0};
        }
        static constexpr Device cuda(const std::int32_t idx = 0) noexcept {
            return Device{.type = DeviceType::CUDA, .index = idx};
        }

        [[nodiscard]]
        constexpr bool is_cpu() const noexcept {
            return type == DeviceType::CPU;
        }
        [[nodiscard]]
        constexpr bool is_cuda() const noexcept {
            return type == DeviceType::CUDA;
        }

        constexpr bool operator==(const Device &) const noexcept = default;
    };
}