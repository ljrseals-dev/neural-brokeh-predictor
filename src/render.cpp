#include "nbp/nbp.hpp"
#include <algorithm>
#include <cmath>

namespace nbp {
namespace {
float to_lin(float v) { return v <= .04045f ? v / 12.92f : std::pow((v + .055f) / 1.055f, 2.4f); }
float to_srgb(float v) { return v <= .0031308f ? v * 12.92f : 1.055f * std::pow(v, 1 / 2.4f) - .055f; }

Image disc_blur(const Image& in, float radius) {
    if (radius < .5f) return in;
    int r = int(std::ceil(radius));
    std::vector<int> half(2 * r + 1);
    float area = 0;
    for (int dy = -r; dy <= r; ++dy) {
        half[dy + r] = int(std::sqrt(std::max(0.f, (radius + .5f) * (radius + .5f) - float(dy) * dy)));
        area += 2 * half[dy + r] + 1;
    }
    Image out(in.w, in.h, in.c);
    std::vector<double> pre(std::size_t(in.w + 1) * in.h);
    for (int k = 0; k < in.c; ++k) {
        for (int y = 0; y < in.h; ++y) {
            double* row = &pre[std::size_t(y) * (in.w + 1)];
            row[0] = 0;
            for (int x = 0; x < in.w; ++x) row[x + 1] = row[x] + in.at(x, y, k);
        }
        for (int y = 0; y < in.h; ++y)
            for (int dy = -r; dy <= r; ++dy) {
                int sy = std::clamp(y + dy, 0, in.h - 1), hw = half[dy + r];
                const double* row = &pre[std::size_t(sy) * (in.w + 1)];
                for (int x = 0; x < in.w; ++x) {
                    int a = x - hw, b = x + hw;
                    double s = row[std::min(b, in.w - 1) + 1] - row[std::max(a, 0)];
                    if (a < 0) s += -a * in.at(0, sy, k);              // clamp edges
                    if (b >= in.w) s += (b - in.w + 1) * in.at(in.w - 1, sy, k);
                    out.at(x, y, k) += float(s / area);
                }
            }
    }
    return out;
}
}

float coc_pixels(const Lens& l, float dist, float focus, int width) {
    float f = l.focal_mm / 1000.f;
    if (dist <= f || focus <= f) return 0;
    float c = (f * f / l.f_number) * std::abs(dist - focus) / (dist * (focus - f));
    return c / (l.sensor_mm / 1000.f) * width;
}

Image render(const Image& rgb, const Image& disp, float focus, const Lens& lens, float max_r) {
    constexpr int kSlices = 16;
    auto [lo_it, hi_it] = std::minmax_element(disp.d.begin(), disp.d.end());
    float lo = *lo_it, span = std::max(*hi_it - lo, 1e-6f);
    Image acc(rgb.w, rgb.h, 4);
    for (int s = 0; s < kSlices; ++s) {                        // far to near
        Image layer(rgb.w, rgb.h, 5);                          // premult RGB, alpha, weight
        double sum = 0;
        std::size_t n = 0;
        for (int y = 0; y < rgb.h; ++y)
            for (int x = 0; x < rgb.w; ++x) {
                float dv = disp.at(x, y, 0);
                if (std::min(int((dv - lo) / span * kSlices), kSlices - 1) != s) continue;
                std::array<float, 3> c{to_lin(rgb.at(x, y, 0)), to_lin(rgb.at(x, y, 1)), to_lin(rgb.at(x, y, 2))};
                float peak = std::max({c[0], c[1], c[2]});
                float w = 1.f + lens.highlight * std::pow(peak, 8.f);
                for (int k = 0; k < 3; ++k) layer.at(x, y, k) = c[k] * w;
                layer.at(x, y, 3) = 1.f;
                layer.at(x, y, 4) = w;
                sum += dv; ++n;
            }
        if (!n) continue;
        float dist = 1.f / std::max(float(sum / n), 1e-3f);
        float radius = std::min(coc_pixels(lens, dist, focus, rgb.w) * .5f, max_r);
        Image b = disc_blur(layer, radius);
        for (int y = 0; y < rgb.h; ++y)
            for (int x = 0; x < rgb.w; ++x) {
                float a = std::clamp(b.at(x, y, 3), 0.f, 1.f), w = b.at(x, y, 4);
                for (int k = 0; k < 3; ++k)
                    acc.at(x, y, k) = (w > 1e-6f ? b.at(x, y, k) / w * a : 0.f) + acc.at(x, y, k) * (1 - a);
                acc.at(x, y, 3) = a + acc.at(x, y, 3) * (1 - a);
            }
    }
    Image out(rgb.w, rgb.h, 3);
    for (int y = 0; y < rgb.h; ++y)
        for (int x = 0; x < rgb.w; ++x)
            for (int k = 0; k < 3; ++k) {
                float a = acc.at(x, y, 3);
                out.at(x, y, k) = a > 1e-4f ? to_srgb(std::clamp(acc.at(x, y, k) / a, 0.f, 1.f)) : rgb.at(x, y, k);
            }
    return out;
}

Track forecast_next(const Track& p, float x, float y, float disp) {
    if (!p.valid) return {x, y, disp, 0, 0, 0, true};
    constexpr float al = .7f, be = .3f;
    auto step = [](float pos, float vel, float z) {
        float pred = pos + vel, r = z - pred;
        return std::pair{pred + al * r, vel + be * r};
    };
    auto [nx, vx] = step(p.x, p.vx, x);
    auto [ny, vy] = step(p.y, p.vy, y);
    auto [nd, vd] = step(p.disp, p.vd, disp);
    return {nx, ny, nd, vx, vy, vd, true};
}
}
