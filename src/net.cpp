#include "nbp/nbp.hpp"
#include <algorithm>
#include <cmath>
#include <fstream>
#include <random>

namespace nbp {
namespace {
struct Layer { int in, out, dil, off; };
constexpr int kIn = 6, kH = 12;
constexpr std::array<Layer, 4> kL{{
    {kIn, kH, 1, 0},
    {kH, kH, 2, (kIn * 9 + 1) * kH},
    {kH, kH, 4, (kIn * 9 + 1) * kH + (kH * 9 + 1) * kH},
    {kH, 3, 1, (kIn * 9 + 1) * kH + 2 * (kH * 9 + 1) * kH}}};
constexpr int kParams = kL[3].off + (kH * 9 + 1) * 3;

// RGB, local detail (sharpness cue), x and y position
Image features(const Image& rgb) {
    Image f(rgb.w, rgb.h, kIn);
    auto lum = [&](int x, int y) {
        x = std::clamp(x, 0, rgb.w - 1); y = std::clamp(y, 0, rgb.h - 1);
        return .2126f * rgb.at(x, y, 0) + .7152f * rgb.at(x, y, 1) + .0722f * rgb.at(x, y, 2);
    };
    for (int y = 0; y < rgb.h; ++y)
        for (int x = 0; x < rgb.w; ++x) {
            for (int k = 0; k < 3; ++k) f.at(x, y, k) = rgb.at(x, y, k) - .5f;
            f.at(x, y, 3) = 4.f * std::abs(4 * lum(x, y) - lum(x - 1, y) - lum(x + 1, y) - lum(x, y - 1) - lum(x, y + 1));
            f.at(x, y, 4) = float(x) / rgb.w - .5f;
            f.at(x, y, 5) = float(y) / rgb.h - .5f;
        }
    return f;
}

void forward(const std::vector<float>& p, const Layer& l, const Image& in, Image& out) {
    out = Image(in.w, in.h, l.out);
    for (int o = 0; o < l.out; ++o) {
        const float* w = &p[l.off + o * (l.in * 9 + 1)];
        for (int y = 0; y < in.h; ++y)
            for (int x = 0; x < in.w; ++x) out.at(x, y, o) = w[l.in * 9];
        for (int i = 0; i < l.in; ++i)
            for (int k = 0; k < 9; ++k) {
                int dx = (k % 3 - 1) * l.dil, dy = (k / 3 - 1) * l.dil;
                float wk = w[i * 9 + k];
                for (int y = std::max(0, -dy); y < std::min(in.h, in.h - dy); ++y)
                    for (int x = std::max(0, -dx); x < std::min(in.w, in.w - dx); ++x)
                        out.at(x, y, o) += wk * in.at(x + dx, y + dy, i);
            }
    }
}

void softmax(Image& z) {
    for (int y = 0; y < z.h; ++y)
        for (int x = 0; x < z.w; ++x) {
            float m = std::max({z.at(x, y, 0), z.at(x, y, 1), z.at(x, y, 2)}), s = 0;
            for (int k = 0; k < 3; ++k) s += z.at(x, y, k) = std::exp(z.at(x, y, k) - m);
            for (int k = 0; k < 3; ++k) z.at(x, y, k) /= s;
        }
}
}

LayerNet::LayerNet() : p_(kParams), m_(kParams), v_(kParams) {
    std::mt19937 rng(7);
    for (const auto& l : kL) {
        std::normal_distribution<float> n(0.f, std::sqrt(2.f / (l.in * 9)));
        for (int o = 0; o < l.out; ++o)
            for (int i = 0; i < l.in * 9; ++i) p_[l.off + o * (l.in * 9 + 1) + i] = n(rng);
    }
}

Image LayerNet::predict(const Image& rgb) const {
    Image a = features(rgb), b;
    for (std::size_t n = 0; n < kL.size(); ++n) {
        forward(p_, kL[n], a, b);
        if (n + 1 < kL.size()) for (float& v : b.d) v = v > 0 ? v : .1f * v;
        a = std::move(b);
    }
    softmax(a);
    return a;
}

float LayerNet::train_step(const Image& rgb, const std::vector<int>& lab, float lr) {
    std::array<Image, 5> act;
    act[0] = features(rgb);
    for (std::size_t n = 0; n < kL.size(); ++n) {
        forward(p_, kL[n], act[n], act[n + 1]);
        if (n + 1 < kL.size()) for (float& v : act[n + 1].d) v = v > 0 ? v : .1f * v;
    }
    Image d = act[4];
    softmax(d);
    float loss = 0, inv = 1.f / (d.w * d.h);
    for (int y = 0; y < d.h; ++y)
        for (int x = 0; x < d.w; ++x) {
            int t = lab[std::size_t(y) * d.w + x];
            loss -= std::log(d.at(x, y, t) + 1e-7f) * inv;
            d.at(x, y, t) -= 1.f;
            for (int k = 0; k < 3; ++k) d.at(x, y, k) *= inv;
        }
    std::vector<float> g(kParams, 0.f);
    for (int n = 3; n >= 0; --n) {
        const Layer& l = kL[n];
        const Image& in = act[n];
        Image di(in.w, in.h, l.in);
        for (int o = 0; o < l.out; ++o) {
            const int base = l.off + o * (l.in * 9 + 1);
            for (int y = 0; y < in.h; ++y)
                for (int x = 0; x < in.w; ++x) g[base + l.in * 9] += d.at(x, y, o);
            for (int i = 0; i < l.in; ++i)
                for (int k = 0; k < 9; ++k) {
                    int dx = (k % 3 - 1) * l.dil, dy = (k / 3 - 1) * l.dil;
                    float wk = p_[base + i * 9 + k], acc = 0;
                    for (int y = std::max(0, -dy); y < std::min(in.h, in.h - dy); ++y)
                        for (int x = std::max(0, -dx); x < std::min(in.w, in.w - dx); ++x) {
                            acc += d.at(x, y, o) * in.at(x + dx, y + dy, i);
                            di.at(x + dx, y + dy, i) += d.at(x, y, o) * wk;
                        }
                    g[base + i * 9 + k] += acc;
                }
        }
        if (n > 0)
            for (std::size_t j = 0; j < di.d.size(); ++j) if (act[n].d[j] <= 0) di.d[j] *= .1f;
        d = std::move(di);
    }
    ++t_;
    float c1 = 1 - std::pow(.9f, float(t_)), c2 = 1 - std::pow(.999f, float(t_));
    for (int i = 0; i < kParams; ++i) {
        m_[i] = .9f * m_[i] + .1f * g[i];
        v_[i] = .999f * v_[i] + .001f * g[i] * g[i];
        p_[i] -= lr * (m_[i] / c1) / (std::sqrt(v_[i] / c2) + 1e-8f);
    }
    return loss;
}

std::expected<void, std::string> LayerNet::save(const std::string& path) const {
    std::ofstream f(path, std::ios::binary);
    f.write(reinterpret_cast<const char*>(p_.data()), p_.size() * sizeof(float));
    if (!f) return std::unexpected("cannot write " + path);
    return {};
}
std::expected<void, std::string> LayerNet::load(const std::string& path) {
    std::ifstream f(path, std::ios::binary | std::ios::ate);
    if (!f || f.tellg() != std::streamoff(p_.size() * sizeof(float)))
        return std::unexpected("missing or wrong-size weights: " + path);
    f.seekg(0);
    f.read(reinterpret_cast<char*>(p_.data()), p_.size() * sizeof(float));
    return {};
}
}
