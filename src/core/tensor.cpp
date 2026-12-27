#include "axiom/core/tensor.hpp"

#include <cstring>

namespace axiom {
    Tensor Tensor::empty(Shape shape, const DType dtype, const Device device) {
        const std::int64_t n = compute_numel(shape);
        const std::size_t element_size = dtype_size(dtype);
        if (static_cast<std::uint64_t>(n) > std::numeric_limits<std::size_t>::max() / element_size) {
            throw std::overflow_error("Tensor byte size overflows size_t");
        }
        const std::size_t nbytes = static_cast<std::size_t>(n) * element_size;
        auto impl = std::make_shared<TensorImpl>();
        impl->storage = Storage::allocate(nbytes, device);
        impl->strides = compute_contiguous_strides(shape);
        impl->shape = std::move(shape);
        impl->dtype = dtype;
        impl->device = device;
        return Tensor(std::move(impl));
    }

    Tensor Tensor::zeros(Shape shape, const DType dtype, const Device device) {
        Tensor t = empty(std::move(shape), dtype, device);
        if (!device.is_cpu()) {
            throw std::runtime_error("Tensor::zeros only supports CPU for now");
        }
        if (t.storage()->size_bytes() > 0) {
            std::memset(t.raw_data(), 0, t.storage()->size_bytes());
        }
        return t;
    }

    Tensor Tensor::from_vector(std::span<const float> values, Shape shape, const Device device) {
        if (!device.is_cpu()) {
            throw std::runtime_error("Tensor::from_vector only supports CPU for now");
        }
        const std::int64_t n = compute_numel(shape);
        if (static_cast<std::size_t>(n) != values.size()) {
            throw std::invalid_argument("Shape does not match the number of values");
        }
        Tensor t = empty(std::move(shape), DType::Float32, device);
        if (!values.empty()) {
            std::memcpy(t.raw_data(), values.data(), values.size_bytes());
        }
        return t;
    }

    Tensor Tensor::transpose(std::int64_t dim0, std::int64_t dim1) const {
        std::int64_t rank = ndim();
        auto normalise = [rank](std::int64_t dim) -> std::size_t {
            if (dim < 0) {
                dim += rank;
            }
            if (dim < 0 || dim >= rank) {
                throw std::out_of_range("Dimension index out of range");
            }
            return static_cast<std::size_t>(dim);
        };
        const std::size_t d0 = normalise(dim0);
        const std::size_t d1 = normalise(dim1);

        auto impl = std::make_shared<TensorImpl>(*impl_);
        std::swap(impl->shape[d0], impl->shape[d1]);
        std::swap(impl->strides[d0], impl->strides[d1]);
        return Tensor(std::move(impl));
    }

    Tensor Tensor::contiguous() const {
        if (is_contiguous()) {
            return *this;
        }
        if (!device().is_cpu()) {
            throw std::runtime_error("Tensor::contiguous only supports CPU for now");
        }

        Tensor out = empty(impl_->shape, impl_->dtype, impl_->device);
        const std::int64_t n = numel();
        const std::size_t element_size = dtype_size(impl_->dtype);
        const auto* src_bytes = static_cast<const std::byte*>(impl_->storage->data());
        auto* dst_bytes = static_cast<std::byte*>(out.raw_data());

        for (std::int64_t dst_idx = 0; dst_idx < n; ++dst_idx) {
            std::int64_t rem = dst_idx;
            std::int64_t src_element = impl_->storage_offset;
            for (std::size_t d = impl_->shape.size(); d-- > 0;) {
                std::int64_t coord = rem % impl_->shape[d];
                rem /= impl_->shape[d];
                src_element += coord * impl_->strides[d];
            }
            std::memcpy(dst_bytes + static_cast<std::size_t>(dst_idx) * element_size,
                        src_bytes + static_cast<std::size_t>(src_element) * element_size,
                        element_size);
        }
        return out;
    }
}
