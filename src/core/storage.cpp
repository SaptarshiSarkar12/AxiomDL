#include "axiom/core/storage.hpp"

#include <cstddef>
#include <memory>
#include <utility>

namespace axiom {
    Storage::Storage(void* data, std::size_t size_bytes, Device device, Deleter deleter) noexcept
        : data_(data), size_bytes_(size_bytes), device_(device), deleter_(deleter) {}

    Storage::~Storage() noexcept {
        reset();
    }

    Storage::Storage(Storage&& other) noexcept
        : data_(std::exchange(other.data_, nullptr)),
          size_bytes_(std::exchange(other.size_bytes_, 0)),
          device_(other.device_),
          deleter_(std::exchange(other.deleter_, nullptr)) {}

    Storage& Storage::operator=(Storage&& other) noexcept {
        if (this != &other) {
            reset();
            data_ = std::exchange(other.data_, nullptr);
            size_bytes_ = std::exchange(other.size_bytes_, 0);
            device_ = other.device_;
            deleter_ = std::exchange(other.deleter_, nullptr);
        }
        return *this;
    }

    void Storage::reset() noexcept {
        if (data_ != nullptr && deleter_ != nullptr) {
            deleter_(data_);
        }
        data_ = nullptr;
        size_bytes_ = 0;
        deleter_ = nullptr;
    }

    std::shared_ptr<Storage> Storage::allocate(std::size_t size_bytes, Device device) {
        if (device.is_cpu()) {
            Storage raw(cpu::allocate_bytes(size_bytes), size_bytes, device, &cpu::free_bytes);
            return std::make_shared<Storage>(std::move(raw));
        }
        throw std::runtime_error("Storage allocation for the specified device is not implemented");
    }
}
