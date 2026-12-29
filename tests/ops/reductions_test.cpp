#include "axiom/ops/reductions.hpp"
#include "test_utils.hpp"

#include <cmath>
#include <cstdint>
#include <limits>
#include <stdexcept>

int main() {
    using axiom::DType;
    using axiom::Shape;
    using axiom::Tensor;

    Tensor x = Tensor::from_vector({1.f, 2.f, 3.f, 4.f, 5.f, 6.f}, {2, 3});

    // sum (full, axis, keepdim, negative axis)
    Tensor s_all = axiom::sum(x);
    EXPECT(s_all.shape().empty() && s_all.numel() == 1);
    EXPECT(s_all.data_ptr<float>()[0] == 21.f);

    Tensor s0 = axiom::sum(x, 0);
    EXPECT((s0.shape() == Shape{3}));
    EXPECT(s0.data_ptr<float>()[0] == 5.f &&
           s0.data_ptr<float>()[1] == 7.f &&
           s0.data_ptr<float>()[2] == 9.f);

    Tensor s1k = axiom::sum(x, 1, /*keepdim=*/true);
    EXPECT((s1k.shape() == Shape{2, 1}));
    EXPECT(s1k.data_ptr<float>()[0] == 6.f && s1k.data_ptr<float>()[1] == 15.f);

    Tensor s_neg = axiom::sum(x, -1);
    EXPECT((s_neg.shape() == Shape{2}));
    EXPECT(s_neg.data_ptr<float>()[0] == 6.f && s_neg.data_ptr<float>()[1] == 15.f);

    // 1-D reduction to 0-D scalar vs keepdim {1}
    Tensor v1 = Tensor::from_vector({2.f, 4.f, 6.f}, {3});
    Tensor sv = axiom::sum(v1, 0, false);
    EXPECT(sv.shape().empty() && sv.data_ptr<float>()[0] == 12.f);
    Tensor svk = axiom::sum(v1, 0, true);
    EXPECT((svk.shape() == Shape{1}) && svk.data_ptr<float>()[0] == 12.f);

    // mean
    EXPECT_NEAR(axiom::mean(x).data_ptr<float>()[0], 3.5f, 1e-6);
    Tensor m0 = axiom::mean(x, 0);
    EXPECT_NEAR(m0.data_ptr<float>()[0], 2.5f, 1e-6);
    EXPECT_NEAR(m0.data_ptr<float>()[1], 3.5f, 1e-6);
    EXPECT_NEAR(m0.data_ptr<float>()[2], 4.5f, 1e-6);

    Tensor m1k = axiom::mean(x, 1, /*keepdim=*/true);
    EXPECT((m1k.shape() == Shape{2, 1}));
    EXPECT_NEAR(m1k.data_ptr<float>()[0], 2.f, 1e-6);
    EXPECT_NEAR(m1k.data_ptr<float>()[1], 5.f, 1e-6);

    // max (including all-negative values and NaN propagation)
    Tensor mx0 = axiom::max(x, 0);
    EXPECT(mx0.data_ptr<float>()[0] == 4.f &&
           mx0.data_ptr<float>()[1] == 5.f &&
           mx0.data_ptr<float>()[2] == 6.f);

    Tensor mx1k = axiom::max(x, 1, /*keepdim=*/true);
    EXPECT((mx1k.shape() == Shape{2, 1}));
    EXPECT(mx1k.data_ptr<float>()[0] == 3.f && mx1k.data_ptr<float>()[1] == 6.f);

    Tensor neg = Tensor::from_vector({-5.f, -2.f, -9.f}, {3});
    EXPECT(axiom::max(neg, 0).data_ptr<float>()[0] == -2.f);

    constexpr float qnan = std::numeric_limits<float>::quiet_NaN();
    Tensor nan_mid = Tensor::from_vector({1.f, qnan, 3.f}, {3});
    Tensor nan_first = Tensor::from_vector({qnan, 1.f, 3.f}, {3});
    EXPECT(std::isnan(axiom::max(nan_mid, 0).data_ptr<float>()[0]));
    EXPECT(std::isnan(axiom::max(nan_first, 0).data_ptr<float>()[0]));

    // Non-contiguous transposed reductions: [[1,4],[2,5],[3,6]]
    Tensor xt = x.transpose(0, 1);
    EXPECT(axiom::sum(xt).data_ptr<float>()[0] == 21.f);
    EXPECT_NEAR(axiom::mean(xt).data_ptr<float>()[0], 3.5f, 1e-6);

    Tensor sxt = axiom::sum(xt, 1);
    EXPECT(sxt.shape() == Shape{3});
    EXPECT(sxt.data_ptr<float>()[0] == 5.f &&
           sxt.data_ptr<float>()[1] == 7.f &&
           sxt.data_ptr<float>()[2] == 9.f);

    Tensor mxt0 = axiom::mean(xt, 0);
    EXPECT_NEAR(mxt0.data_ptr<float>()[0], 2.f, 1e-6);
    EXPECT_NEAR(mxt0.data_ptr<float>()[1], 5.f, 1e-6);

    Tensor mxxt = axiom::max(xt, 1);
    EXPECT(mxxt.data_ptr<float>()[0] == 4.f &&
           mxxt.data_ptr<float>()[1] == 5.f &&
           mxxt.data_ptr<float>()[2] == 6.f);

    // Int32 and Float64 dtypes
    Tensor ti = Tensor::empty({3}, DType::Int32);
    ti.data_ptr<std::int32_t>()[0] = -10;
    ti.data_ptr<std::int32_t>()[1] = -3;
    ti.data_ptr<std::int32_t>()[2] = -7;
    EXPECT(axiom::sum(ti).data_ptr<std::int32_t>()[0] == -20);
    EXPECT(axiom::max(ti, 0).data_ptr<std::int32_t>()[0] == -3);
    EXPECT_THROWS(std::invalid_argument, axiom::mean(ti));
    EXPECT_THROWS(std::invalid_argument, axiom::mean(ti, 0));

    Tensor td = Tensor::empty({2}, DType::Float64);
    td.data_ptr<double>()[0] = 1.5;
    td.data_ptr<double>()[1] = 2.5;
    EXPECT_NEAR(axiom::mean(td).data_ptr<double>()[0], 2.0, 1e-12);

    // Empty tensor and error contracts
    Tensor empty_mid = Tensor::empty({2, 0, 3});
    EXPECT(axiom::sum(empty_mid).data_ptr<float>()[0] == 0.f);
    Tensor es1 = axiom::sum(empty_mid, 1);
    EXPECT((es1.shape() == Shape{2, 3}));
    EXPECT(es1.data_ptr<float>()[0] == 0.f && es1.data_ptr<float>()[5] == 0.f);
    Tensor es0 = axiom::sum(empty_mid, 0);
    EXPECT((es0.shape() == Shape{0, 3}) && es0.numel() == 0);

    EXPECT_THROWS(std::invalid_argument, axiom::mean(empty_mid));
    EXPECT_THROWS(std::invalid_argument, axiom::mean(empty_mid, 1));
    EXPECT_THROWS(std::invalid_argument, axiom::max(empty_mid, 1));

    Tensor scalar = Tensor::from_vector({5.f}, {});
    EXPECT_THROWS(std::invalid_argument, axiom::sum(scalar, 0));
    EXPECT_THROWS(std::invalid_argument, axiom::mean(scalar, 0));
    EXPECT_THROWS(std::invalid_argument, axiom::max(scalar, 0));
    EXPECT_THROWS(std::out_of_range, axiom::sum(x, 2));
    EXPECT_THROWS(std::out_of_range, axiom::sum(x, -3));
    EXPECT_THROWS(std::out_of_range, axiom::max(x, 2));
    EXPECT_THROWS(std::out_of_range, axiom::mean(x, -3));
    return 0;
}