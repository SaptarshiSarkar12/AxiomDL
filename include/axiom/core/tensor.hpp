#pragma once
#include <memory>
#include <span>

#include "axiom/core/device.hpp"
#include "axiom/core/dtype.hpp"
#include "axiom/core/shape.hpp"
#include "axiom/core/storage.hpp"

namespace axiom {
    struct TensorImpl {
        std::shared_ptr<Storage> storage;
        Shape shape;
        Strides strides;
        std::int64_t storage_offset = 0;
        DType dtype = DType::Float32;
        Device device = Device::cpu();
    };

    class Tensor {
    public:
        explicit Tensor(std::shared_ptr<TensorImpl> impl) noexcept : impl_(std::move(impl)) {}

        static Tensor empty(Shape shape, DType dtype = DType::Float32, Device device = Device::cpu());
        static Tensor zeros(Shape shape, DType dtype = DType::Float32, Device device = Device::cpu());
        static Tensor from_vector(std::span<const float> values, Shape shape, Device device = Device::cpu());
        static Tensor from_vector(std::initializer_list<float> values, Shape shape, Device device = Device::cpu());

        [[nodiscard]]
        const Shape& shape() const noexcept {
            return impl_->shape;
        }
        [[nodiscard]]
        const Strides& strides() const noexcept {
            return impl_->strides;
        }
        [[nodiscard]]
        std::int64_t storage_offset() const noexcept {
            return impl_->storage_offset;
        }
        [[nodiscard]]
        std::int64_t ndim() const noexcept {
            return static_cast<std::int64_t>(impl_->shape.size());
        }
        [[nodiscard]]
        std::int64_t numel() const noexcept {
            return compute_numel(impl_->shape);
        }
        [[nodiscard]]
        DType dtype() const noexcept {
            return impl_->dtype;
        }
        [[nodiscard]]
        Device device() const noexcept {
            return impl_->device;
        }
        [[nodiscard]]
        const std::shared_ptr<Storage>& storage() const noexcept {
            return impl_->storage;
        }
        [[nodiscard]]
        bool is_contiguous() const noexcept {
            return axiom::is_contiguous(impl_->shape, impl_->strides);
        }

        [[nodiscard]] Tensor transpose(std::int64_t dim0, std::int64_t dim1) const;
        [[nodiscard]] Tensor reshape(Shape new_shape) const;
        [[nodiscard]] Tensor contiguous() const;

        void* raw_data() noexcept {
            return impl_->storage->data();
        }
        [[nodiscard]]
        const void* raw_data() const noexcept {
            return impl_->storage->data();
        }

        template<typename T>
        T* data_ptr() {
            check_dtype<T>();
            if (impl_->storage->data() == nullptr) {
                return nullptr;
            }
            return static_cast<T*>(impl_->storage->data()) + impl_->storage_offset;
        }

        template<typename T>
        const T* data_ptr() const {
            check_dtype<T>();
            if (impl_->storage->data() == nullptr) {
                return nullptr;
            }
            return static_cast<const T*>(impl_->storage->data()) + impl_->storage_offset;
        }

    private:
        template<typename T>
        void check_dtype() const {
            using Base = std::remove_const_t<T>;
            if (!is_dtype<Base>(impl_->dtype)) {
                throw std::runtime_error("Requested data_ptr<T> does not match Tensor DType");
            }
        }

        std::shared_ptr<TensorImpl> impl_;
    };
}
