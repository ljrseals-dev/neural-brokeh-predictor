#pragma once
#include <array>
#include <cstdint>
#include <expected>
#include <string>
#include <vector>

namespace nbp {

struct Image {                       // planar, linear or sRGB depending on stage
    int w = 0, h = 0, c = 0;
    std::vector<float> d;
    Image() = default;
    Image(int w_, int h_, int c_) : w(w_), h(h_), c(c_), d(std::size_t(w_) * h_ * c_, 0.f) {}
    float& at(int x, int y, int k) { return d[(std::size_t(k) * h + y) * w + x]; }
    float at(int x, int y, int k) const { return d[(std::size_t(k) * h + y) * w + x]; }
};

std::expected<Image, std::string> load(const std::string& path);      // PNG, PPM, PGM
std::expected<void, std::string> save_png(const std::string& path, const Image& rgb);
Image resize(const Image& in, int w, int h);

// Layer network: classes 0 = foreground, 1 = subject, 2 = background
class LayerNet {
public:
    LayerNet();
    Image predict(const Image& rgb) const;                 // 3-channel probabilities
    float train_step(const Image& rgb, const std::vector<int>& labels, float lr);
    std::expected<void, std::string> save(const std::string& path) const;
    std::expected<void, std::string> load(const std::string& path);
private:
    std::vector<float> p_, m_, v_;
    long t_ = 0;
};

struct Lens {
    float focal_mm = 85.f, f_number = 1.4f, sensor_mm = 36.f;
    float highlight = 2.0f;          // bloom weight for bright discs
};

float coc_pixels(const Lens& lens, float dist_m, float focus_m, int width_px);
// disparity: 1 channel, 1/metres. rgb: sRGB 0..1
Image render(const Image& rgb, const Image& disparity, float focus_m, const Lens& lens,
             float max_radius_px);

struct Track { float x = 0, y = 0, disp = 0.5f, vx = 0, vy = 0, vd = 0; bool valid = false; };
Track forecast_next(const Track& prev, float x, float y, float disp);  // alpha-beta filter
}
