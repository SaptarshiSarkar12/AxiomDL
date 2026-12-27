#include "axiom/core/tensor.hpp"

#include <cassert>
#include <cstdint>
#include <vector>

int main() {
    using axiom::Device;
    using axiom::DType;
    using axiom::Tensor;

    // Contiguous 2x3 tensor
    Tensor x = Tensor::from_vector(std::vector{1.f, 2.f, 3.f, 4.f, 5.f, 6.f}, {2, 3});
    assert(x.numel() == 6);
    assert(x.is_contiguous());
    assert((x.strides() == axiom::Strides{3, 1}));
    assert(x.data_ptr<float>()[5] == 6.f);

    // Zero-copy transpose shares storage
    Tensor xt = x.transpose(0, 1);
    assert(xt.storage().get() == x.storage().get());
    assert((xt.shape() == axiom::Shape{3, 2}));
    assert((xt.strides() == axiom::Strides{1, 3}));
    assert(!xt.is_contiguous());

    // Contiguous copy materializes transposed layout: [1, 4, 2, 5, 3, 6]
    Tensor xc = xt.contiguous();
    assert(xc.storage().get() != x.storage().get());
    assert(xc.is_contiguous());
    const float* p = xc.data_ptr<float>();
    assert(p[0] == 1.f && p[1] == 4.f && p[2] == 2.f &&
           p[3] == 5.f && p[4] == 3.f && p[5] == 6.f);

    // Zero-element and zeros check
    Tensor empty = Tensor::empty({2, 0, 3});
    assert(empty.numel() == 0);
    assert(empty.data_ptr<float>() == nullptr);
    assert(empty.is_contiguous());

    Tensor z = Tensor::zeros({4}, DType::Int32, Device::cpu());
    assert(z.data_ptr<std::int32_t>()[3] == 0);

    // Dtype mismatch throws
    bool threw = false;
    try {
        (void)z.data_ptr<float>();
    } catch (const std::runtime_error&) {
        threw = true;
    }
    assert(threw);

    return 0;
}