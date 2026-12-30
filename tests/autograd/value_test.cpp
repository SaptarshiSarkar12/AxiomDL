#include "axiom/autograd/value.hpp"
#include "test_utils.hpp"

#include <cmath>
#include <memory>
#include <tuple>

int main() {
    using axiom::Value;
    using axiom::ValueImpl;

    // Basic chain rule: L = (a * b + c) * f
    {
        Value a(2.0, "a");
        Value b(-3.0, "b");
        Value c(10.0, "c");
        Value f(-2.0, "f");

        Value e = a * b;
        Value d = e + c;
        Value L = d * f;
        L.backward();

        EXPECT_NEAR(L.data(), -8.0, 1e-12);
        EXPECT_NEAR(L.grad(), 1.0, 1e-12);
        EXPECT_NEAR(f.grad(), 4.0, 1e-12);
        EXPECT_NEAR(d.grad(), -2.0, 1e-12);
        EXPECT_NEAR(e.grad(), -2.0, 1e-12);
        EXPECT_NEAR(c.grad(), -2.0, 1e-12);
        EXPECT_NEAR(a.grad(), 6.0, 1e-12);
        EXPECT_NEAR(b.grad(), -4.0, 1e-12);
    }

    // Neuron example with primitive tanh
    {
        Value x1(2.0, "x1"), x2(0.0, "x2");
        Value w1(-3.0, "w1"), w2(1.0, "w2");
        Value b(6.8813735870195432, "b");

        Value n = x1 * w1 + x2 * w2 + b;
        Value o = axiom::tanh(n);
        o.backward();

        EXPECT_NEAR(o.data(), 0.7071067811865476, 1e-12);
        EXPECT_NEAR(x1.grad(), -1.5, 1e-12);
        EXPECT_NEAR(w1.grad(), 1.0, 1e-12);
        EXPECT_NEAR(x2.grad(), 0.5, 1e-12);
        EXPECT_NEAR(w2.grad(), 0.0, 1e-12);
        EXPECT_NEAR(b.grad(), 0.5, 1e-12);
    }

    // Same neuron with decomposed tanh: (exp(2n) - 1) / (exp(2n) + 1)
    {
        Value x1(2.0, "x1"), x2(0.0, "x2");
        Value w1(-3.0, "w1"), w2(1.0, "w2");
        Value b(6.8813735870195432, "b");

        Value n = x1 * w1 + x2 * w2 + b;
        Value e = axiom::exp(2.0 * n);
        Value o = (e - 1.0) / (e + 1.0);
        o.backward();

        EXPECT_NEAR(o.data(), 0.7071067811865476, 1e-12);
        EXPECT_NEAR(x1.grad(), -1.5, 1e-12);
        EXPECT_NEAR(w1.grad(), 1.0, 1e-12);
        EXPECT_NEAR(x2.grad(), 0.5, 1e-12);
        EXPECT_NEAR(w2.grad(), 0.0, 1e-12);
        EXPECT_NEAR(b.grad(), 0.5, 1e-12);
    }

    // Multi-use variable accumulation (verifies += rather than =)
    {
        Value a(3.0, "a");
        Value b = a + a;
        b.backward();
        EXPECT_NEAR(a.grad(), 2.0, 1e-12);

        // Calling backward() again accumulates; zero_grad() resets
        b.backward();
        EXPECT_NEAR(a.grad(), 4.0, 1e-12);
        a.zero_grad();
        b.backward();
        EXPECT_NEAR(a.grad(), 2.0, 1e-12);

        Value x(-2.0, "x"), y(3.0, "y");
        Value f = (x * y) * (x + y); // x^2*y + x*y^2
        f.backward();
        EXPECT_NEAR(x.grad(), -3.0, 1e-12); // 2xy + y^2
        EXPECT_NEAR(y.grad(), -8.0, 1e-12); // x^2 + 2xy
    }

    // Central finite-difference check across sub, neg, div, pow, exp, log, sigmoid
    {
        auto build_expr = [](const double u_val, const double v_val) {
            Value u(u_val), v(v_val);
            Value y = (axiom::pow(u, 3.0) - axiom::log(v) + axiom::exp(-u) / v)
                      * axiom::sigmoid(u - v);
            return std::tuple{u, v, y};
        };

        constexpr double u0 = 1.7, v0 = 2.3, h = 1e-6;
        auto [u, v, y] = build_expr(u0, v0);
        y.backward();

        const double num_du = (std::get<2>(build_expr(u0 + h, v0)).data() -
                               std::get<2>(build_expr(u0 - h, v0)).data()) / (2.0 * h);
        const double num_dv = (std::get<2>(build_expr(u0, v0 + h)).data() -
                               std::get<2>(build_expr(u0, v0 - h)).data()) / (2.0 * h);

        EXPECT_NEAR(u.grad(), num_du, 1e-6);
        EXPECT_NEAR(v.grad(), num_dv, 1e-6);
    }

    // ReLU boundary and extreme negative sigmoid stability
    {
        Value xp(2.0), xm(-2.0), xz(0.0);
        axiom::relu(xp).backward();
        axiom::relu(xm).backward();
        axiom::relu(xz).backward();
        EXPECT_NEAR(xp.grad(), 1.0, 1e-12);
        EXPECT_NEAR(xm.grad(), 0.0, 1e-12);
        EXPECT_NEAR(xz.grad(), 0.0, 1e-12);

        Value neg_big(-100.0);
        Value s = axiom::sigmoid(neg_big);
        s.backward();
        EXPECT(std::isfinite(s.data()) && std::isfinite(neg_big.grad()));
        EXPECT_NEAR(s.data(), 0.0, 1e-12);
        EXPECT_NEAR(neg_big.grad(), 0.0, 1e-12);
    }

    // No reference cycles: all ValueImpl nodes free when handles leave scope
    {
        std::weak_ptr<ValueImpl> weak_a;
        std::weak_ptr<ValueImpl> weak_out;
        {
            Value a(2.0), b(-1.5), c(0.5);
            Value out = axiom::tanh(a * b + c);
            out.backward();
            weak_a = a.impl();
            weak_out = out.impl();
        }
        EXPECT(weak_a.expired());
        EXPECT(weak_out.expired());
    }

    return 0;
}