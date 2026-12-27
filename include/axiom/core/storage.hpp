#pragma once

#include "axiom/core/device.hpp"
#include <cstddef>
#include <memory>

namespace axiom {
    using Deleter = void (*)(void *);

    class Storage {
    public:
        Storage(void* data, std::size_t size_bytes, Device device, Deleter deleter) noexcept;
        ~Storage() noexcept;

        Storage(const Storage&) = delete;
        Storage& operator=(const Storage&) = delete;

        Storage(Storage&& other) noexcept;
        Storage& operator=(Storage&& other) noexcept;

        void* data() noexcept {
            return data_;
        }
        const void* data() const noexcept {
            return data_;
        }
        std::size_t size_bytes() const noexcept {
            return size_bytes_;
        }
        Device device() const noexcept {
            return device_;
        }

        static std::shared_ptr<Storage> allocate(std::size_t size_bytes, Device device);

    private:
        void reset() noexcept;

        void* data_ = nullptr;
        std::size_t size_bytes_ = 0;
        Device device_{};
        Deleter deleter_ = nullptr;
    };

    namespace cpu {
        void* allocate_bytes(std::size_t size_bytes);
        void free_bytes(void* ptr) noexcept;
    }
}
