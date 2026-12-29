#include "axiom/ops/reductions.hpp"

#include "backends/cpu/reductions.hpp"

#include <cstddef>
#include <stdexcept>
#include <utility>

namespace axiom {
    namespace {
        struct ReductionPlan {
            std::size_t axis;
            Shape out_shape;
        };

        ReductionPlan plan_reduction(const Tensor& x, std::int64_t dim, bool keepdim) {
            const std::int64_t rank = x.ndim();
            if (rank == 0) {
                throw std::invalid_argument("Cannot reduce a scalar tensor");
            }
            if (dim < 0) {
                dim += rank;
            }
            if (dim < 0 || dim >= rank) {
                throw std::out_of_range("Reduction dimension is out of range");
            }

            const std::size_t axis = static_cast<std::size_t>(dim);
            Shape out_shape = x.shape();
            if (keepdim) {
                out_shape[axis] = 1;
            } else {
                out_shape.erase(out_shape.begin() + static_cast<std::ptrdiff_t>(axis));
            }
            return {.axis = axis, .out_shape = std::move(out_shape)};
        }
    }

    Tensor sum(const Tensor& x) {
        Tensor out = Tensor::empty({}, x.dtype(), x.device());
        switch (x.device().type) {
            case DeviceType::CPU:
                cpu::sum_all(x, out);
                break;
            default:
                throw std::runtime_error("sum is not implemented for this device type");
        }
        return out;
    }

    Tensor sum(const Tensor& x, const std::int64_t dim, const bool keepdim) {
        auto [axis, out_shape] = plan_reduction(x, dim, keepdim);
        Tensor out = Tensor::empty(std::move(out_shape), x.dtype(), x.device());
        switch (x.device().type) {
            case DeviceType::CPU:
                cpu::sum_dim(x, axis, out);
                break;
            default:
                throw std::runtime_error("sum is not implemented for this device type");
        }
        return out;
    }

    Tensor mean(const Tensor& x) {
        if (x.numel() == 0) {
            throw std::invalid_argument("Cannot compute mean of an empty tensor");
        }
        Tensor out = Tensor::empty({}, x.dtype(), x.device());
        switch (x.device().type) {
            case DeviceType::CPU:
                cpu::mean_all(x, out);
                break;
            default:
                throw std::runtime_error("mean is not implemented for this device type");
        }
        return out;
    }

    Tensor mean(const Tensor& x, const std::int64_t dim, const bool keepdim) {
        auto [axis, out_shape] = plan_reduction(x, dim, keepdim);
        if (x.shape()[axis] == 0) {
            throw std::invalid_argument("Cannot compute mean over an empty dimension");
        }
        Tensor out = Tensor::empty(std::move(out_shape), x.dtype(), x.device());
        switch (x.device().type) {
            case DeviceType::CPU:
                cpu::mean_dim(x, axis, out);
                break;
            default:
                throw std::runtime_error("mean is not implemented for this device type");
        }
        return out;
    }

    Tensor max(const Tensor& x, const std::int64_t dim, const bool keepdim) {
        auto [axis, out_shape] = plan_reduction(x, dim, keepdim);
        if (x.shape()[axis] == 0) {
            throw std::invalid_argument("Cannot compute max over an empty dimension");
        }
        Tensor out = Tensor::empty(std::move(out_shape), x.dtype(), x.device());
        switch (x.device().type) {
            case DeviceType::CPU:
                cpu::max_dim(x, axis, out);
                break;
            default:
                throw std::runtime_error("max is not implemented for this device type");
        }
        return out;
    }
}
