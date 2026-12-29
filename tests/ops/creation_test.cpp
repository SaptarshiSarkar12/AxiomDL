#include "axiom/ops/creation.hpp"
#include "test_utils.hpp"

#include <cmath>
#include <cstdint>
#include <stdexcept>

int main() {
    using axiom::Device;
    using axiom::DType;
    using axiom::Shape;
    using axiom::Tensor;

    // ones and full across dtypes
    Tensor o32 = axiom::ones({2, 3});
    EXPECT((o32.shape() == Shape{2, 3}));
    EXPECT(o32.is_contiguous());
    EXPECT(o32.data_ptr<float>()[0] == 1.f && o32.data_ptr<float>()[5] == 1.f);

    Tensor o64 = axiom::ones({2, 2}, DType::Float64);
    EXPECT(o64.data_ptr<double>()[0] == 1.0 && o64.data_ptr<double>()[3] == 1.0);

    Tensor fi = axiom::full({2, 2}, 7.0, DType::Int32, Device::cpu());
    EXPECT(fi.data_ptr<std::int32_t>()[0] == 7 && fi.data_ptr<std::int32_t>()[3] == 7);

    // 0-D scalar and empty creation
    Tensor scalar = axiom::full({}, -3.5);
    EXPECT(scalar.shape().empty() && scalar.numel() == 1);
    EXPECT(scalar.data_ptr<float>()[0] == -3.5f);

    Tensor empty_f = axiom::full({2, 0, 3}, 5.0);
    EXPECT(empty_f.numel() == 0 && empty_f.data_ptr<float>() == nullptr);

    // randn determinism, distinct seeds, dtypes, and empty/scalar shapes
    Tensor n1 = axiom::randn({4, 4}, DType::Float32, Device::cpu(), 42);
    Tensor n2 = axiom::randn({4, 4}, DType::Float32, Device::cpu(), 42);
    Tensor n3 = axiom::randn({4, 4}, DType::Float32, Device::cpu(), 43);
    bool any_diff = false;
    for (int i = 0; i < 16; ++i) {
        EXPECT(std::isfinite(n1.data_ptr<float>()[i]));
        EXPECT(n1.data_ptr<float>()[i] == n2.data_ptr<float>()[i]);
        if (n1.data_ptr<float>()[i] != n3.data_ptr<float>()[i]) {
            any_diff = true;
        }
    }
    EXPECT(any_diff);

    Tensor n64 = axiom::randn({4}, DType::Float64, Device::cpu(), 7);
    EXPECT(std::isfinite(n64.data_ptr<double>()[3]));

    Tensor ns = axiom::randn({}, DType::Float32, Device::cpu(), 9);
    EXPECT(ns.shape().empty() && std::isfinite(ns.data_ptr<float>()[0]));

    Tensor ne = axiom::randn({2, 0, 3}, DType::Float32, Device::cpu(), 9);
    EXPECT(ne.numel() == 0 && ne.data_ptr<float>() == nullptr);

    // Error contracts
    EXPECT_THROWS(std::invalid_argument, axiom::randn({4}, DType::Int32));
    EXPECT_THROWS(std::runtime_error, axiom::full({2, 2}, 1.0, DType::Float32, Device::cuda(0)));
    return 0;
}