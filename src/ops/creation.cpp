#include "axiom/ops/creation.hpp"

#include "backends/cpu/creation.hpp"

#include <stdexcept>
#include <utility>

namespace axiom {
    Tensor full(Shape shape, const double value, const DType dtype, const Device device) {
        Tensor out = Tensor::empty(std::move(shape), dtype, device);
        switch (device.type) {
            case DeviceType::CPU:
                cpu::fill(out, value);
                break;
            default:
                throw std::runtime_error("full not implemented for this device type");
        }
        return out;
    }

    Tensor ones(Shape shape, const DType dtype, const Device device) {
        return full(std::move(shape), 1.0, dtype, device);
    }

    Tensor randn(Shape shape, const DType dtype, const Device device, const std::optional<std::uint64_t> seed) {
        Tensor out = Tensor::empty(std::move(shape), dtype, device);
        switch (device.type) {
            case DeviceType::CPU:
                cpu::randn(out, seed);
                break;
            default:
                throw std::runtime_error("randn not implemented for this device type");
        }
        return out;
    }
}