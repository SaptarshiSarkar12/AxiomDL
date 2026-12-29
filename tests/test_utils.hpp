#pragma once

#include <cmath>
#include <cstdlib>
#include <iostream>
#include <string>
#include <string_view>

namespace axiom::test {
    inline void fail(const std::string_view expr, const char* file, const int line, const std::string_view detail = {}) {
        std::cerr << file << ':' << line << ": test failed: " << expr;
        if (!detail.empty()) {
            std::cerr << " (" << detail << ')';
        }
        std::cerr << std::endl;
        std::exit(1);
    }

    template <typename A, typename B>
    void expect_near(A actual, B expected, const double tol, const char* file, const int line, const std::string_view label) {
        const double diff = std::fabs(static_cast<double>(actual) - static_cast<double>(expected));
        if (std::isnan(diff) || diff > tol) {
            fail(label, file, line,
                 "actual=" + std::to_string(actual) + ", expected=" + std::to_string(expected));
        }
    }

    template <typename Ex, typename Fn>
    void expect_throws(Fn&& fn, const char* file, const int line, const std::string_view expr) {
        try {
            fn();
        } catch (const Ex&) {
            return;
        } catch (...) {
            fail(expr, file, line, "threw unexpected exception type");
        }
        fail(expr, file, line, "did not throw expected exception");
    }
}

#define EXPECT(cond) \
    do { if (!(cond)) ::axiom::test::fail(#cond, __FILE__, __LINE__); } while (0)

#define EXPECT_NEAR(actual, expected, tol) \
    ::axiom::test::expect_near((actual), (expected), (tol), __FILE__, __LINE__, #actual " ~= " #expected)

#define EXPECT_THROWS(ex_type, ...) \
    ::axiom::test::expect_throws<ex_type>([&]() { (void)(__VA_ARGS__); }, __FILE__, __LINE__, #__VA_ARGS__)