#include "axiom/ops/linalg.hpp"
#include "test_utils.hpp"

#include <cstdint>
#include <memory>
#include <stdexcept>

int main() {
    using axiom::Device;
    using axiom::DType;
    using axiom::Shape;
    using axiom::Tensor;

    // Reference: [[1,2,3],[4,5,6]] @ [[1,-1],[0,2],[-1,1]] = [[-2,6],[-2,12]]
    const Tensor x = Tensor::from_vector({1.f, 2.f, 3.f, 4.f, 5.f, 6.f}, {2, 3});
    const Tensor b = Tensor::from_vector({1.f, -1.f, 0.f, 2.f, -1.f, 1.f}, {3, 2});
    const Tensor x_col = Tensor::from_vector({1.f, 4.f, 2.f, 5.f, 3.f, 6.f}, {3, 2});
    const Tensor w = Tensor::from_vector({1.f, 0.f, -1.f, -1.f, 2.f, 1.f}, {2, 3});

    auto check_ref = [](const Tensor& y) {
        EXPECT((y.shape() == Shape{2, 2}));
        const auto* p = y.data_ptr<float>();
        EXPECT_NEAR(p[0], -2.f, 1e-6);
        EXPECT_NEAR(p[1], 6.f, 1e-6);
        EXPECT_NEAR(p[2], -2.f, 1e-6);
        EXPECT_NEAR(p[3], 12.f, 1e-6);
    };

    // Contiguous, right-transposed (Linear::forward), left-transposed, both-transposed
    check_ref(axiom::matmul(x, b));
    check_ref(axiom::matmul(x, w.transpose(0, 1)));
    check_ref(axiom::matmul(x_col.transpose(0, 1), b));
    check_ref(axiom::matmul(x_col.transpose(0, 1), w.transpose(0, 1)));

    // Float64 and Int32 dtypes
    Tensor a64 = Tensor::empty({2, 2}, DType::Float64);
    Tensor b64 = Tensor::empty({2, 2}, DType::Float64);
    a64.data_ptr<double>()[0] = 1.5;  a64.data_ptr<double>()[1] = 2.0;
    a64.data_ptr<double>()[2] = 3.0;  a64.data_ptr<double>()[3] = -0.5;
    b64.data_ptr<double>()[0] = 2.0;  b64.data_ptr<double>()[1] = 0.0;
    b64.data_ptr<double>()[2] = 1.0;  b64.data_ptr<double>()[3] = 4.0;
    Tensor c64 = axiom::matmul(a64, b64);
    EXPECT_NEAR(c64.data_ptr<double>()[0], 5.0, 1e-12);
    EXPECT_NEAR(c64.data_ptr<double>()[1], 8.0, 1e-12);
    EXPECT_NEAR(c64.data_ptr<double>()[2], 5.5, 1e-12);
    EXPECT_NEAR(c64.data_ptr<double>()[3], -2.0, 1e-12);

    Tensor ai = Tensor::empty({2, 2}, DType::Int32);
    Tensor bi = Tensor::empty({2, 2}, DType::Int32);
    for (int i = 0; i < 4; ++i) {
        ai.data_ptr<std::int32_t>()[i] = i + 1;
        bi.data_ptr<std::int32_t>()[i] = i + 5;
    }
    Tensor ci = axiom::matmul(ai, bi);
    const std::int32_t* cip = ci.data_ptr<std::int32_t>();
    EXPECT(cip[0] == 19 && cip[1] == 22 && cip[2] == 43 && cip[3] == 50);

    // Zero-sized dimensions
    Tensor zk = axiom::matmul(Tensor::empty({2, 0}), Tensor::empty({0, 3}));
    EXPECT((zk.shape() == Shape{2, 3}));
    EXPECT(zk.data_ptr<float>()[0] == 0.f && zk.data_ptr<float>()[5] == 0.f);

    const Tensor zm = axiom::matmul(Tensor::empty({0, 3}), Tensor::empty({3, 2}));
    EXPECT((zm.shape() == Shape{0, 2}) && zm.numel() == 0);

    const Tensor zn = axiom::matmul(Tensor::empty({2, 3}), Tensor::empty({3, 0}));
    EXPECT((zn.shape() == Shape{2, 0}) && zn.numel() == 0);

    // Error contracts: rank, inner dim, dtype, device
    EXPECT_THROWS(std::invalid_argument, axiom::matmul(Tensor::empty({3}), Tensor::empty({3})));
    EXPECT_THROWS(std::invalid_argument, axiom::matmul(Tensor::empty({1, 2, 3}), Tensor::empty({3, 2})));
    EXPECT_THROWS(std::invalid_argument, axiom::matmul(x, x));
    EXPECT_THROWS(std::invalid_argument, axiom::matmul(x, Tensor::zeros({3, 2}, DType::Float64)));
    return 0;
}