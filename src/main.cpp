#include "nbp/nbp.hpp"
#include "data.hpp"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <format>
#include <fstream>
#include <map>
#include <random>
using namespace nbp;

static void say(const std::string& s) { std::puts(s.c_str()); }

// Synthetic layered scene: soft background, sharp textured subject, soft near shapes
static void scene(std::mt19937& rng, int n, Image& img, std::vector<int>& lab) {
    std::uniform_real_distribution<float> u(0, 1);
    img = Image(n, n, 3);
    lab.assign(std::size_t(n) * n, 2);
    std::array<float, 3> a{u(rng), u(rng), u(rng)}, b{u(rng), u(rng), u(rng)},
        s{u(rng), u(rng), u(rng)}, f{u(rng), u(rng), u(rng)};
    float cx = n * (.3f + .4f * u(rng)), cy = n * (.4f + .3f * u(rng)),
          rx = n * (.14f + .14f * u(rng)), ry = n * (.2f + .18f * u(rng));
    float fx = u(rng) < .5f ? 0.f : float(n), fy = n * (.5f + .5f * u(rng)), fr = n * (.2f + .2f * u(rng));
    bool has_f = u(rng) < .8f;
    for (int y = 0; y < n; ++y)
        for (int x = 0; x < n; ++x) {
            float t = float(y) / n;
            std::array<float, 3> c;
            for (int k = 0; k < 3; ++k) c[k] = std::lerp(a[k], b[k], t) + .02f * (u(rng) - .5f);
            float ex = (x - cx) / rx, ey = (y - cy) / ry;
            if (ex * ex + ey * ey < 1) {
                for (int k = 0; k < 3; ++k) c[k] = s[k] + .5f * (u(rng) - .5f);
                lab[y * n + x] = 1;
            }
            float d = std::hypot(x - fx, y - fy);
            if (has_f && d < fr) {
                float al = std::min(1.f, (fr - d) / (n * .08f));
                for (int k = 0; k < 3; ++k) c[k] = std::lerp(c[k], f[k], al);
                if (al > .5f) lab[y * n + x] = 0;
            }
            for (int k = 0; k < 3; ++k) img.at(x, y, k) = std::clamp(c[k], 0.f, 1.f);
        }
}

static int usage() {
    say("nbp train  <weights.bin> [steps] [--data dir] [--resume w.bin]\n"
        "nbp synth  <dir> [count]\n"
        "nbp render <in> <out.png> [--weights w.bin | --depth d.pgm] [--fnum 1.4] [--focal 85]\n"
        "           [--highlight 2] [--maxr 24] [--track state.txt]");
    return 2;
}

int main(int argc, char** argv) try {
    if (argc < 3) return usage();
    std::string cmd = argv[1];
    if (cmd == "synth") {                          // example dataset in the expected format
        std::string dir = argv[2];
        std::filesystem::create_directories(dir);
        std::mt19937 rng(5);
        int count = argc > 3 ? std::stoi(argv[3]) : 20;
        for (int i = 0; i < count; ++i) {
            Image im; std::vector<int> lab;
            scene(rng, 96, im, lab);
            auto stem = std::format("{}/{:05}", dir, i);
            if (auto r = save_png(stem + ".png", im); !r) { say(r.error()); return 1; }
            std::ofstream m(stem + ".mask.pgm", std::ios::binary);
            m << "P5\n96 96\n255\n";
            for (int v : lab) m.put(char(v == 0 ? 0 : v == 1 ? 128 : 255));
        }
        return 0;
    }
    if (cmd == "train") {
        std::map<std::string, std::string> o;
        int first = argc > 3 && argv[3][0] != '-' ? 4 : 3;
        if ((argc - first) % 2) return usage();
        for (int i = first; i + 1 < argc; i += 2) o[argv[i]] = argv[i + 1];
        int steps = first == 4 ? std::stoi(argv[3]) : 1500;
        LayerNet net;
        if (o.contains("--resume"))
            if (auto r = net.load(o["--resume"]); !r) { say(r.error()); return 1; }
        std::vector<Sample> train, val;
        if (o.contains("--data")) {
            auto d = load_dataset(o["--data"]);
            if (!d) { say(d.error()); return 1; }
            for (std::size_t i = 0; i < d->size(); ++i)    // every 5th pair is held out
                (i % 5 == 4 ? val : train).push_back(std::move((*d)[i]));
        } else {
            std::mt19937 held(999);
            for (int i = 0; i < 100; ++i) { Sample s; scene(held, 48, s.img, s.lab); val.push_back(std::move(s)); }
        }
        auto score = [&] {
            std::array<double, 3> inter{}, uni{};
            for (const auto& s : val) {
                Image p = net.predict(s.img);
                for (int y = 0; y < p.h; ++y)
                    for (int x = 0; x < p.w; ++x) {
                        int best = 0, t = s.lab[std::size_t(y) * p.w + x];
                        for (int k = 1; k < 3; ++k) if (p.at(x, y, k) > p.at(x, y, best)) best = k;
                        if (best == t) { ++inter[t]; ++uni[t]; } else { ++uni[t]; ++uni[best]; }
                    }
            }
            std::array<double, 3> r{};
            for (int k = 0; k < 3; ++k) r[k] = uni[k] > 0 ? inter[k] / uni[k] : 1.0;
            return r;
        };
        std::mt19937 rng(1);
        float avg = 0;
        double best = -1;
        for (int i = 1; i <= steps; ++i) {
            Sample s;
            if (train.empty()) scene(rng, 48, s.img, s.lab);
            else s = crop48(train[rng() % train.size()], rng);
            avg += net.train_step(s.img, s.lab, .004f);
            if (i % 250 == 0 || i == steps) {
                auto q = score();
                double mean = (q[0] + q[1] + q[2]) / 3;
                say(std::format("step {} loss {:.4f} held-out IoU fg {:.3f} subject {:.3f} bg {:.3f}",
                                i, avg / ((i - 1) % 250 + 1), q[0], q[1], q[2]));
                avg = 0;
                if (mean > best) {                         // keep the best checkpoint
                    best = mean;
                    if (auto r = net.save(argv[2]); !r) { say(r.error()); return 1; }
                }
            }
        }
        say(std::format("saved {} (mean IoU {:.3f})", argv[2], best));
        return 0;
    }
    if (cmd != "render" || argc < 4 || argc % 2 != 0) return usage();
    std::map<std::string, std::string> opt;
    for (int i = 4; i + 1 < argc; i += 2) opt[argv[i]] = argv[i + 1];
    auto num = [&](const char* k, float d) { return opt.contains(k) ? std::stof(opt[k]) : d; };
    auto in = load(argv[2]);
    if (!in || in->c != 3) { say(in ? "input must be colour" : in.error()); return 1; }
    Image disp(in->w, in->h, 1);
    if (opt.contains("--depth")) {                 // white = near, e.g. from Depth Anything
        auto d = load(opt["--depth"]);
        if (!d) { say(d.error()); return 1; }
        Image r = resize(*d, in->w, in->h);
        for (int y = 0; y < in->h; ++y)
            for (int x = 0; x < in->w; ++x) disp.at(x, y, 0) = .125f + 1.125f * r.at(x, y, 0);
    } else {
        LayerNet net;
        if (auto r = net.load(opt.contains("--weights") ? opt["--weights"] : "weights.bin"); !r) { say(r.error()); return 1; }
        float sc = 96.f / std::max(in->w, in->h);
        Image small = resize(*in, std::max(8, int(in->w * sc)), std::max(8, int(in->h * sc)));
        Image p = resize(net.predict(small), in->w, in->h);
        for (int y = 0; y < in->h; ++y)
            for (int x = 0; x < in->w; ++x)
                disp.at(x, y, 0) = p.at(x, y, 0) * 1.25f + p.at(x, y, 1) * .5f + p.at(x, y, 2) * .125f;
    }
    // Focus on the near-centre region: median disparity of the middle third
    std::vector<float> mid;
    for (int y = in->h / 3; y < std::max(in->h * 2 / 3, in->h / 3 + 1); ++y)
        for (int x = in->w / 3; x < std::max(in->w * 2 / 3, in->w / 3 + 1); ++x) mid.push_back(disp.at(x, y, 0));
    std::nth_element(mid.begin(), mid.begin() + mid.size() / 2, mid.end());
    float fd = mid[mid.size() / 2];
    if (opt.contains("--track")) {                 // frame sequences: forecast next focus
        Track t;
        std::ifstream f(opt["--track"]);
        if (f >> t.x >> t.y >> t.disp >> t.vx >> t.vy >> t.vd) t.valid = true;
        double sx = 0, sy = 0, n = 0;
        for (int y = 0; y < in->h; ++y)
            for (int x = 0; x < in->w; ++x)
                if (std::abs(disp.at(x, y, 0) - fd) < .1f) { sx += double(x) / in->w; sy += double(y) / in->h; ++n; }
        if (n > 0) t = forecast_next(t, float(sx / n), float(sy / n), fd);
        std::ofstream(opt["--track"]) << std::format("{} {} {} {} {} {}\n", t.x, t.y, t.disp, t.vx, t.vy, t.vd);
        say(std::format("next frame forecast: x={:.3f} y={:.3f} focus={:.2f} m", t.x + t.vx, t.y + t.vy,
                        1.f / std::max(t.disp + t.vd, .05f)));
        fd = t.disp;
    }
    Lens lens{num("--focal", 85), num("--fnum", 1.4f), 36, num("--highlight", 2)};
    if (lens.f_number <= 0 || lens.focal_mm <= 0) return usage();
    Image out = render(*in, disp, 1.f / std::max(fd, .05f), lens, std::clamp(num("--maxr", 24), 0.f, 96.f));
    if (auto r = save_png(argv[3], out); !r) { say(r.error()); return 1; }
    say(std::format("wrote {}", argv[3]));
} catch (const std::exception& e) {
    std::fprintf(stderr, "error: %s\n", e.what());
    return 1;
}
