#include "axiom/ops/arithmetic.hpp"

#include "axiom/core/shape.hpp"
#include "backends/cpu/arithmetic.hpp"

#include <stdexcept>

namespace axiom {
    namespace {
        using CpuBinaryFn = void(*)(const Tensor&, const Tensor&, Tensor&);

        Tensor dispatch_binary(const Tensor& a, const Tensor& b, const CpuBinaryFn cpu_fn, const char* op_name) {
            if (a.device() != b.device()) {
                throw std::invalid_argument(std::string(op_name) + " operands must be on the same device");
            }
            if (a.dtype() != b.dtype()) {
                throw std::invalid_argument(std::string(op_name) + " operands must have the same dtype");
            }

            Shape out_shape = broadcast_shape(a.shape(), b.shape());
            Tensor out = Tensor::empty(std::move(out_shape), a.dtype(), a.device());

            switch (a.device().type) {
                case DeviceType::CPU:
                    cpu_fn(a, b, out);
                    break;
                default:
                    throw std::runtime_error(std::string(op_name) + " not implemented for this device type");
            }
            return out;
        }
    }

    Tensor add(const Tensor& a, const Tensor& b) {
        return dispatch_binary(a, b, &cpu::add, "add");
    }

    Tensor sub(const Tensor& a, const Tensor& b) {
        return dispatch_binary(a, b, &cpu::sub, "sub");
    }

    Tensor mul(const Tensor& a, const Tensor& b) {
        return dispatch_binary(a, b, &cpu::mul, "mul");
    }

    Tensor div(const Tensor& a, const Tensor& b) {
        return dispatch_binary(a, b, &cpu::div, "div");
    }
}