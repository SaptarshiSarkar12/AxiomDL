#include "axiom/core/storage.hpp"

#include <new>

namespace axiom::cpu {
    namespace {
        constexpr std::align_val_t kCpuAlignment{64}; // 64-byte alignment for CPU allocations
    }

    void* allocate_bytes(const std::size_t size_bytes) {
        if (size_bytes == 0) {
            return nullptr;
        }
        return ::operator new(size_bytes, kCpuAlignment);
    }

    void free_bytes(void* ptr) noexcept {
        if (ptr != nullptr) {
            ::operator delete(ptr, kCpuAlignment);
        }
    }
}