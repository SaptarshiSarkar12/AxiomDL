#include "axiom/core/tensor.hpp"
#include "test_utils.hpp"

#include <cstdint>
#include <stdexcept>

int main() {
    using axiom::Device;
    using axiom::DType;
    using axiom::Shape;
    using axiom::Strides;
    using axiom::Tensor;

    // Contiguous 2x3 tensor
    Tensor x = Tensor::from_vector({1.f, 2.f, 3.f, 4.f, 5.f, 6.f}, {2, 3});
    EXPECT(x.numel() == 6);
    EXPECT(x.ndim() == 2);
    EXPECT(x.is_contiguous());
    EXPECT((x.strides() == Strides{3, 1}));
    EXPECT(x.data_ptr<float>()[5] == 6.f);

    // Zero-copy transpose (positive and negative dims)
    const Tensor xt = x.transpose(0, 1);
    EXPECT(xt.storage().get() == x.storage().get());
    EXPECT((xt.shape() == Shape{3, 2}));
    EXPECT((xt.strides() == Strides{1, 3}));
    EXPECT(!xt.is_contiguous());

    const Tensor xt_neg = x.transpose(-1, -2);
    EXPECT((xt_neg.shape() == Shape{3, 2}));
    EXPECT((xt_neg.strides() == Strides{1, 3}));

    // contiguous() materializes transposed layout: [1, 4, 2, 5, 3, 6]
    Tensor xc = xt.contiguous();
    EXPECT(xc.storage().get() != x.storage().get());
    EXPECT(xc.is_contiguous());
    const float* xcp = xc.data_ptr<float>();
    EXPECT(xcp[0] == 1.f && xcp[1] == 4.f && xcp[2] == 2.f &&
           xcp[3] == 5.f && xcp[4] == 3.f && xcp[5] == 6.f);

    // reshape: zero-copy when contiguous, copies when non-contiguous
    const Tensor r1 = x.reshape({3, -1});
    EXPECT((r1.shape() == Shape{3, 2}));
    EXPECT((r1.strides() == Strides{2, 1}));
    EXPECT(r1.storage().get() == x.storage().get());

    const Tensor r2 = x.reshape({-1});
    EXPECT(r2.shape() == Shape{6});
    EXPECT(r2.storage().get() == x.storage().get());

    const Tensor r3 = x.reshape({2, 1, 3});
    EXPECT((r3.shape() == Shape{2, 1, 3}));
    EXPECT(r3.storage().get() == x.storage().get());

    Tensor r4 = xt.reshape({6});
    EXPECT(r4.storage().get() != x.storage().get());
    EXPECT(r4.is_contiguous());
    const float* r4p = r4.data_ptr<float>();
    EXPECT(r4p[0] == 1.f && r4p[1] == 4.f && r4p[2] == 2.f &&
           r4p[3] == 5.f && r4p[4] == 3.f && r4p[5] == 6.f);

    const Tensor empty_r = Tensor::empty({2, 0}).reshape({0, 5});
    EXPECT((empty_r.shape() == Shape{0, 5}));
    EXPECT(empty_r.numel() == 0);

    // reshape error contracts
    EXPECT_THROWS(std::invalid_argument, Tensor::empty({2, 0}).reshape({0, -1}));
    EXPECT_THROWS(std::invalid_argument, x.reshape({-1, -1}));
    EXPECT_THROWS(std::invalid_argument, x.reshape({4, -1}));
    EXPECT_THROWS(std::invalid_argument, x.reshape({5}));

    // Empty and zero-initialized tensors
    Tensor empty = Tensor::empty({2, 0, 3});
    EXPECT(empty.numel() == 0);
    EXPECT(empty.data_ptr<float>() == nullptr);
    EXPECT(empty.is_contiguous());

    Tensor z = Tensor::zeros({4}, DType::Int32, Device::cpu());
    EXPECT(z.data_ptr<std::int32_t>()[0] == 0 && z.data_ptr<std::int32_t>()[3] == 0);
    EXPECT_THROWS(std::runtime_error, z.data_ptr<float>());

    // Broadcast shape and stride helpers
    EXPECT((axiom::broadcast_shape({2, 3}, {3}) == Shape{2, 3}));
    EXPECT((axiom::broadcast_shape({2, 1, 4}, {3, 1}) == Shape{2, 3, 4}));
    EXPECT((axiom::broadcast_shape({}, {2, 3}) == Shape{2, 3}));
    EXPECT_THROWS(std::invalid_argument, axiom::broadcast_shape({2, 3}, {2, 2}));

    EXPECT((axiom::broadcast_strides({3}, {1}, {2, 3}) == Strides{0, 1}));
    EXPECT((axiom::broadcast_strides({1, 3}, {3, 1}, {2, 3}) == Strides{0, 1}));
    EXPECT_THROWS(std::invalid_argument, axiom::broadcast_strides({2, 3}, {3, 1}, {2, 2}));

    return 0;
}