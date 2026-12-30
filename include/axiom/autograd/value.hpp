#pragma once

#include <functional>
#include <memory>
#include <string>
#include <vector>

namespace axiom {
    struct ValueImpl {
        double data = 0.0;
        double grad = 0.0;
        std::string label;
        std::string op;
        std::vector<std::shared_ptr<ValueImpl> > prev;
        std::function<void(double)> backward_fn;
    };

    class Value {
    public:
        explicit Value(const double data = 0.0, std::string label = {})
            : impl_(std::make_shared<ValueImpl>()) {
            impl_->data = data;
            impl_->label = std::move(label);
        }

        explicit Value(std::shared_ptr<ValueImpl> impl) noexcept
            : impl_(std::move(impl)) {
        }

        double data() const noexcept {
            return impl_->data;
        }

        double grad() const noexcept {
            return impl_->grad;
        }

        const std::string &label() const noexcept {
            return impl_->label;
        }

        const std::string &op() const noexcept {
            return impl_->op;
        }

        const std::vector<std::shared_ptr<ValueImpl> > &prev() const noexcept {
            return impl_->prev;
        }

        const std::shared_ptr<ValueImpl> &impl() const noexcept {
            return impl_;
        }

        void set_data(const double value) const noexcept { impl_->data = value; }
        void zero_grad() const noexcept { impl_->grad = 0.0; }

        void backward() const;

    private:
        std::shared_ptr<ValueImpl> impl_;
    };

    // Binary arithmetic
    Value operator+(const Value &lhs, const Value &rhs);

    Value operator-(const Value &lhs, const Value &rhs);

    Value operator*(const Value &lhs, const Value &rhs);

    Value operator/(const Value &lhs, const Value &rhs);

    Value operator-(const Value &x);


    inline Value operator+(const Value &lhs, const double rhs) { return lhs + Value(rhs); }
    inline Value operator+(const double lhs, const Value &rhs) { return Value(lhs) + rhs; }
    inline Value operator-(const Value &lhs, const double rhs) { return lhs - Value(rhs); }
    inline Value operator-(const double lhs, const Value &rhs) { return Value(lhs) - rhs; }
    inline Value operator*(const Value &lhs, const double rhs) { return lhs * Value(rhs); }
    inline Value operator*(const double lhs, const Value &rhs) { return Value(lhs) * rhs; }
    inline Value operator/(const Value &lhs, const double rhs) { return lhs / Value(rhs); }
    inline Value operator/(const double lhs, const Value &rhs) { return Value(lhs) / rhs; }

    // Elementary and activation ops
    Value pow(const Value &base, double exponent);

    Value exp(const Value &x);

    Value log(const Value &x);

    Value tanh(const Value &x);

    Value relu(const Value &x);

    Value sigmoid(const Value &x);
}
