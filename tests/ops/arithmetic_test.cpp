#include "axiom/ops/arithmetic.hpp"
#include "test_utils.hpp"

#include <cstdint>
#include <memory>
#include <stdexcept>

int main() {
    using axiom::Device;
    using axiom::DType;
    using axiom::Shape;
    using axiom::Tensor;

    // Same-shape contiguous fast path (+, -, *, /)
    Tensor a = Tensor::from_vector({1.f, 2.f, 3.f, 4.f, 5.f, 6.f}, {2, 3});
    Tensor b = Tensor::from_vector({10.f, 20.f, 30.f, 40.f, 50.f, 60.f}, {2, 3});

    Tensor sum = a + b;
    EXPECT((sum.shape() == Shape{2, 3}));
    EXPECT(sum.data_ptr<float>()[0] == 11.f && sum.data_ptr<float>()[5] == 66.f);

    Tensor diff = b - a;
    EXPECT(diff.data_ptr<float>()[0] == 9.f && diff.data_ptr<float>()[5] == 54.f);

    Tensor prod = a * b;
    EXPECT(prod.data_ptr<float>()[0] == 10.f && prod.data_ptr<float>()[5] == 360.f);

    Tensor quot = b / a;
    EXPECT_NEAR(quot.data_ptr<float>()[0], 10.f, 1e-6);
    EXPECT_NEAR(quot.data_ptr<float>()[5], 10.f, 1e-6);

    // Bias / scale broadcasting: {2, 3} op {3}
    Tensor bias = Tensor::from_vector({10.f, 20.f, 30.f}, {3});
    Tensor yb = a + bias;
    const float* ybp = yb.data_ptr<float>();
    EXPECT((yb.shape() == Shape{2, 3}));
    EXPECT(ybp[0] == 11.f && ybp[1] == 22.f && ybp[2] == 33.f);
    EXPECT(ybp[3] == 14.f && ybp[4] == 25.f && ybp[5] == 36.f);

    Tensor scale = Tensor::from_vector({2.f, 3.f, 4.f}, {3});
    Tensor ys = a * scale;
    const float* ysp = ys.data_ptr<float>();
    EXPECT(ysp[0] == 2.f && ysp[1] == 6.f && ysp[2] == 12.f);
    EXPECT(ysp[3] == 8.f && ysp[4] == 15.f && ysp[5] == 24.f);

    // Cross-broadcasting: {2, 1} + {1, 3} -> {2, 3} and 3-D broadcast
    Tensor col = Tensor::from_vector({1.f, 2.f}, {2, 1});
    Tensor row = Tensor::from_vector({10.f, 20.f, 30.f}, {1, 3});
    Tensor grid = col + row;
    EXPECT((grid.shape() == Shape{2, 3}));
    EXPECT(grid.data_ptr<float>()[0] == 11.f && grid.data_ptr<float>()[5] == 32.f);

    Tensor t3a = Tensor::from_vector({1.f, 2.f, 3.f, 4.f, 5.f, 6.f}, {2, 1, 3});
    Tensor t3b = Tensor::from_vector({10.f, 20.f, 30.f, 40.f}, {4, 1});
    Tensor t3o = t3a + t3b;
    EXPECT((t3o.shape() == Shape{2, 4, 3}));
    EXPECT(t3o.data_ptr<float>()[0] == 11.f && t3o.data_ptr<float>()[23] == 46.f);

    // 0-D scalar broadcast and scalar-scalar op
    Tensor s = Tensor::from_vector({10.f}, {});
    Tensor as = a + s;
    EXPECT((as.shape() == Shape{2, 3}));
    EXPECT(as.data_ptr<float>()[0] == 11.f && as.data_ptr<float>()[5] == 16.f);

    Tensor ss = s * s;
    EXPECT(ss.shape().empty() && ss.numel() == 1);
    EXPECT(ss.data_ptr<float>()[0] == 100.f);

    // Non-contiguous transposed operand
    Tensor at = a.transpose(0, 1); // logical {3, 2}: [[1,4],[2,5],[3,6]]
    Tensor d = Tensor::from_vector({1.f, 1.f, 2.f, 2.f, 3.f, 3.f}, {3, 2});
    Tensor dt = at + d;
    const float* dtp = dt.data_ptr<float>();
    EXPECT(dt.is_contiguous());
    EXPECT(dtp[0] == 2.f && dtp[1] == 5.f && dtp[2] == 4.f &&
           dtp[3] == 7.f && dtp[4] == 6.f && dtp[5] == 9.f);

    // Float64 and Int32 dtypes
    Tensor f64_a = Tensor::empty({2, 2}, DType::Float64);
    Tensor f64_b = Tensor::empty({2}, DType::Float64);
    auto* fa = f64_a.data_ptr<double>();
    auto* fb = f64_b.data_ptr<double>();
    fa[0] = 1.5; fa[1] = 2.5; fa[2] = 3.5; fa[3] = 4.5;
    fb[0] = 0.5; fb[1] = 1.5;
    Tensor f64_c = f64_a + f64_b;
    EXPECT_NEAR(f64_c.data_ptr<double>()[0], 2.0, 1e-12);
    EXPECT_NEAR(f64_c.data_ptr<double>()[3], 6.0, 1e-12);

    Tensor i_a = Tensor::empty({3}, DType::Int32);
    Tensor i_b = Tensor::empty({3}, DType::Int32);
    for (int i = 0; i < 3; ++i) {
        i_a.data_ptr<std::int32_t>()[i] = i + 2;
        i_b.data_ptr<std::int32_t>()[i] = 10;
    }
    Tensor i_c = i_a * i_b;
    EXPECT(i_c.data_ptr<std::int32_t>()[0] == 20 && i_c.data_ptr<std::int32_t>()[2] == 40);

    // Zero-element broadcast
    Tensor empty_out = Tensor::empty({2, 0, 3}) + Tensor::empty({1, 3});
    EXPECT((empty_out.shape() == Shape{2, 0, 3}));
    EXPECT(empty_out.numel() == 0);

    // Error contracts: shape, dtype, and device mismatches
    EXPECT_THROWS(std::invalid_argument, a + Tensor::empty({2, 2}));
    EXPECT_THROWS(std::invalid_argument, a + Tensor::zeros({2, 3}, DType::Float64, Device::cpu()));
    return 0;
}