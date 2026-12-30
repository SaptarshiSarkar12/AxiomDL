#include "axiom/autograd/value.hpp"

#include <cmath>
#include <unordered_set>
#include <utility>

namespace axiom {
    namespace {
        std::shared_ptr<ValueImpl> make_node(const double data, std::string op,
                                             std::vector<std::shared_ptr<ValueImpl> > prev,
                                             std::function<void(double)> backward_fn) {
            auto node = std::make_shared<ValueImpl>();
            node->data = data;
            node->op = std::move(op);
            node->prev = std::move(prev);
            node->backward_fn = std::move(backward_fn);
            return node;
        }

        void build_topo(const std::shared_ptr<ValueImpl> &node, std::unordered_set<const ValueImpl *> &visited,
                        std::vector<ValueImpl *> &topo) {
            if (!node || visited.contains(node.get())) {
                return;
            }
            visited.insert(node.get());
            for (const auto &child: node->prev) {
                build_topo(child, visited, topo);
            }
            topo.push_back(node.get());
        }
    }

    void Value::backward() const {
        std::unordered_set<const ValueImpl *> visited;
        std::vector<ValueImpl *> topo;
        build_topo(impl_, visited, topo);

        impl_->grad = 1.0;

        for (auto it = topo.rbegin(); it != topo.rend(); ++it) {
            ValueImpl *node = *it;
            if (node->backward_fn) {
                node->backward_fn(node->grad);
            }
        }
    }

    Value operator+(const Value &lhs, const Value &rhs) {
        auto a = lhs.impl();
        auto b = rhs.impl();
        return Value(make_node(
            a->data + b->data, "+", {a, b},
            [a, b](const double grad_out) {
                a->grad += grad_out;
                b->grad += grad_out;
            }));
    }

    Value operator-(const Value &lhs, const Value &rhs) {
        auto a = lhs.impl();
        auto b = rhs.impl();
        return Value(make_node(
            a->data - b->data, "-", {a, b},
            [a, b](const double grad_out) {
                a->grad += grad_out;
                b->grad -= grad_out;
            }));
    }

    Value operator*(const Value &lhs, const Value &rhs) {
        auto a = lhs.impl();
        auto b = rhs.impl();
        return Value(make_node(
            a->data * b->data, "*", {a, b},
            [a, b](const double grad_out) {
                a->grad += b->data * grad_out;
                b->grad += a->data * grad_out;
            }));
    }

    Value operator/(const Value &lhs, const Value &rhs) {
        auto a = lhs.impl();
        auto b = rhs.impl();
        return Value(make_node(
            a->data / b->data, "/", {a, b},
            [a, b](const double grad_out) {
                a->grad += (1.0 / b->data) * grad_out;
                b->grad += (-a->data / (b->data * b->data)) * grad_out;
            }));
    }

    Value operator-(const Value &x) {
        auto a = x.impl();
        return Value(make_node(
            -a->data, "neg", {a},
            [a](const double grad_out) {
                a->grad -= grad_out;
            }));
    }

    Value pow(const Value &base, double exponent) {
        auto a = base.impl();
        return Value(make_node(
            std::pow(a->data, exponent), "pow", {a},
            [a, exponent](const double grad_out) {
                a->grad += exponent * std::pow(a->data, exponent - 1.0) * grad_out;
            }));
    }

    Value exp(const Value &x) {
        auto a = x.impl();
        const double e = std::exp(a->data);
        return Value(make_node(
            e, "exp", {a},
            [a, e](const double grad_out) {
                a->grad += e * grad_out;
            }));
    }

    Value log(const Value &x) {
        auto a = x.impl();
        return Value(make_node(
            std::log(a->data), "log", {a},
            [a](const double grad_out) {
                a->grad += (1.0 / a->data) * grad_out;
            }));
    }

    Value tanh(const Value &x) {
        auto a = x.impl();
        const double t = std::tanh(a->data);
        return Value(make_node(
            t, "tanh", {a},
            [a, t](const double grad_out) {
                a->grad += (1.0 - t * t) * grad_out;
            }));
    }

    Value relu(const Value &x) {
        auto a = x.impl();
        const double out = a->data > 0.0 ? a->data : 0.0;
        return Value(make_node(
            out, "relu", {a},
            [a](const double grad_out) {
                if (a->data > 0.0) {
                    a->grad += grad_out;
                }
            }));
    }

    Value sigmoid(const Value &x) {
        auto a = x.impl();
        double s;
        if (a->data >= 0.0) {
            s = 1.0 / (1.0 + std::exp(-a->data));
        } else {
            const double z = std::exp(a->data);
            s = z / (1.0 + z);
        }
        return Value(make_node(
            s, "sigmoid", {a},
            [a, s](const double grad_out) {
                a->grad += s * (1.0 - s) * grad_out;
            }));
    }
}
