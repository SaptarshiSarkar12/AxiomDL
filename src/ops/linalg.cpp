#include "axiom/ops/linalg.hpp"

#include "backends/cpu/linalg.hpp"

#include <stdexcept>

namespace axiom {
    Tensor matmul(const Tensor& a, const Tensor& b) {
        if (a.device() != b.device()) {
            throw std::invalid_argument("matmul operands must be on the same device");
        }
        if (a.dtype() != b.dtype()) {
            throw std::invalid_argument("matmul operands must have the same dtype");
        }
        if (a.ndim() != 2 || b.ndim() != 2) {
            throw std::invalid_argument("matmul currently supports only 2-D tensors");
        }
        if (a.shape()[1] != b.shape()[0]) {
            throw std::invalid_argument("matmul inner dimensions do not match");
        }

        Tensor out = Tensor::empty({a.shape()[0], b.shape()[1]}, a.dtype(), a.device());
        switch (a.device().type) {
            case DeviceType::CPU:
                cpu::matmul(a, b, out);
                break;
            default:
                throw std::runtime_error("matmul is not implemented for this device type");
        }
        return out;
    }
}