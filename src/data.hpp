#pragma once
#include "nbp/nbp.hpp"
#include <algorithm>
#include <filesystem>
#include <random>

// Dataset folder: NAME.png (or .ppm) plus NAME.mask.pgm
// Mask values: 0 = foreground, 128 = subject, 255 = background
struct Sample { nbp::Image img; std::vector<int> lab; };

inline std::expected<std::vector<Sample>, std::string> load_dataset(const std::string& dir) {
    namespace fs = std::filesystem;
    if (!fs::is_directory(dir)) return std::unexpected("not a folder: " + dir);
    std::vector<fs::path> files;
    for (const auto& e : fs::directory_iterator(dir))
        if (e.path().extension() == ".png" || e.path().extension() == ".ppm") files.push_back(e.path());
    std::sort(files.begin(), files.end());
    std::vector<Sample> out;
    for (const auto& p : files) {
        auto img = nbp::load(p.string());
        auto mp = p; mp.replace_extension(".mask.pgm");
        auto m = nbp::load(mp.string());
        if (!img) return std::unexpected(img.error());
        if (!m) return std::unexpected(m.error());
        if (img->c != 3 || m->c != 1 || m->w != img->w || m->h != img->h)
            return std::unexpected("need RGB image and same-size gray mask: " + p.string());
        float sc = 96.f / std::max(img->w, img->h);
        int w = std::max(48, int(img->w * sc)), h = std::max(48, int(img->h * sc));
        Sample s{nbp::resize(*img, w, h), std::vector<int>(std::size_t(w) * h)};
        for (int y = 0; y < h; ++y)              // nearest neighbour keeps labels exact
            for (int x = 0; x < w; ++x) {
                float v = m->at(x * m->w / w, y * m->h / h, 0);
                s.lab[std::size_t(y) * w + x] = v < .25f ? 0 : v < .75f ? 1 : 2;
            }
        out.push_back(std::move(s));
    }
    if (out.size() < 5) return std::unexpected("need at least 5 image/mask pairs");
    return out;
}

inline Sample crop48(const Sample& s, std::mt19937& rng) {
    int x0 = std::uniform_int_distribution<int>(0, s.img.w - 48)(rng);
    int y0 = std::uniform_int_distribution<int>(0, s.img.h - 48)(rng);
    bool flip = rng() & 1;
    Sample c{nbp::Image(48, 48, 3), std::vector<int>(48 * 48)};
    for (int y = 0; y < 48; ++y)
        for (int x = 0; x < 48; ++x) {
            int sx = x0 + (flip ? 47 - x : x), sy = y0 + y;
            for (int k = 0; k < 3; ++k) c.img.at(x, y, k) = s.img.at(sx, sy, k);
            c.lab[y * 48 + x] = s.lab[std::size_t(sy) * s.img.w + sx];
        }
    return c;
}
