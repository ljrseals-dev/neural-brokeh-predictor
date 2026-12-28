#include "nbp/nbp.hpp"
#include <zlib.h>
#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <fstream>
#include <iterator>

namespace nbp {
namespace {
std::uint32_t be32(const unsigned char* p) {
    return std::uint32_t(p[0]) << 24 | p[1] << 16 | p[2] << 8 | p[3];
}
constexpr std::uint32_t kMaxSide = 8192;
}

std::expected<Image, std::string> load(const std::string& path) {
    std::ifstream f(path, std::ios::binary);
    if (!f) return std::unexpected("cannot open " + path);
    std::vector<unsigned char> b{std::istreambuf_iterator<char>(f), {}};
    if (b.size() > 3 && b[0] == 'P' && (b[1] == '5' || b[1] == '6')) {
        std::size_t i = 2;
        auto num = [&]() -> long {
            while (i < b.size() && (std::isspace(b[i]) || b[i] == '#')) {
                if (b[i] == '#') while (i < b.size() && b[i] != '\n') ++i;
                else ++i;
            }
            long v = 0;
            while (i < b.size() && std::isdigit(b[i]) && v < 100000) v = v * 10 + b[i++] - '0';
            return v;
        };
        long w = num(), h = num(), mx = num();
        ++i;
        int c = b[1] == '6' ? 3 : 1;
        if (w <= 0 || h <= 0 || w > kMaxSide || h > kMaxSide || mx != 255 ||
            b.size() < i + std::size_t(w) * h * c)
            return std::unexpected("bad or unsupported PNM (8-bit only)");
        Image im(int(w), int(h), c);
        for (int y = 0; y < h; ++y)
            for (int x = 0; x < w; ++x)
                for (int k = 0; k < c; ++k) im.at(x, y, k) = b[i++] / 255.f;
        return im;
    }
    static const unsigned char sig[8] = {137, 80, 78, 71, 13, 10, 26, 10};
    if (b.size() < 33 || !std::equal(sig, sig + 8, b.begin()))
        return std::unexpected("not a PNG/PPM/PGM");
    std::uint32_t w = 0, h = 0;
    int ch = 0;
    std::vector<unsigned char> idat;
    for (std::size_t i = 8; i + 12 <= b.size();) {
        std::size_t n = be32(&b[i]);
        if (n > b.size() - i - 12) return std::unexpected("truncated PNG");
        std::string type(&b[i + 4], &b[i + 8]);
        const unsigned char* p = b.data() + i + 8;
        if (type == "IHDR") {
            if (n != 13) return std::unexpected("bad IHDR");
            w = be32(p); h = be32(p + 4);
            ch = p[9] == 2 ? 3 : p[9] == 6 ? 4 : p[9] == 0 ? 1 : 0;
            if (p[8] != 8 || !ch || p[12] != 0)
                return std::unexpected("PNG must be 8-bit gray/RGB/RGBA, non-interlaced");
        } else if (type == "IDAT") idat.insert(idat.end(), p, p + n);
        i += n + 12;
    }
    if (!w || !h || !ch || w > kMaxSide || h > kMaxSide) return std::unexpected("bad PNG size");
    std::size_t stride = std::size_t(w) * ch;
    std::vector<unsigned char> raw((stride + 1) * h);
    uLongf len = raw.size();
    if (uncompress(raw.data(), &len, idat.data(), idat.size()) != Z_OK || len != raw.size())
        return std::unexpected("PNG decompression failed");
    std::vector<unsigned char> prev(stride, 0), cur(stride);
    Image im(int(w), int(h), ch == 1 ? 1 : 3);
    for (std::size_t y = 0; y < h; ++y) {
        const unsigned char* r = &raw[y * (stride + 1)];
        int filt = r[0];
        if (filt > 4) return std::unexpected("bad PNG filter");
        for (std::size_t x = 0; x < stride; ++x) {
            int a = x >= std::size_t(ch) ? cur[x - ch] : 0, up = prev[x],
                ul = x >= std::size_t(ch) ? prev[x - ch] : 0, pred = 0;
            if (filt == 1) pred = a;
            else if (filt == 2) pred = up;
            else if (filt == 3) pred = (a + up) / 2;
            else if (filt == 4) {
                int q = a + up - ul, pa = std::abs(q - a), pb = std::abs(q - up), pc = std::abs(q - ul);
                pred = pa <= pb && pa <= pc ? a : pb <= pc ? up : ul;
            }
            cur[x] = static_cast<unsigned char>(r[x + 1] + pred);
        }
        for (std::size_t x = 0; x < w; ++x)
            for (int k = 0; k < im.c; ++k) im.at(int(x), int(y), k) = cur[x * ch + k] / 255.f;
        prev = cur;
    }
    return im;
}

std::expected<void, std::string> save_png(const std::string& path, const Image& im) {
    if (im.c != 3) return std::unexpected("save_png needs RGB");
    std::vector<unsigned char> raw;
    for (int y = 0; y < im.h; ++y) {
        raw.push_back(0);
        for (int x = 0; x < im.w; ++x)
            for (int k = 0; k < 3; ++k)
                raw.push_back(static_cast<unsigned char>(std::clamp(im.at(x, y, k), 0.f, 1.f) * 255.f + .5f));
    }
    uLongf n = compressBound(raw.size());
    std::vector<unsigned char> z(n);
    if (compress2(z.data(), &n, raw.data(), raw.size(), 6) != Z_OK)
        return std::unexpected("compression failed");
    z.resize(n);
    std::ofstream f(path, std::ios::binary);
    auto put32 = [&](std::uint32_t v) { for (int s = 24; s >= 0; s -= 8) f.put(char(v >> s & 255)); };
    auto chunk = [&](const char* t, const std::vector<unsigned char>& d) {
        put32(std::uint32_t(d.size()));
        std::vector<unsigned char> body(t, t + 4);
        body.insert(body.end(), d.begin(), d.end());
        f.write(reinterpret_cast<const char*>(body.data()), body.size());
        put32(std::uint32_t(crc32(0, body.data(), uInt(body.size()))));
    };
    f.write("\x89PNG\r\n\x1a\n", 8);
    std::vector<unsigned char> hd;
    for (int v : {im.w, im.h})
        for (int s = 24; s >= 0; s -= 8) hd.push_back(v >> s & 255);
    hd.insert(hd.end(), {8, 2, 0, 0, 0});
    chunk("IHDR", hd); chunk("IDAT", z); chunk("IEND", {});
    if (!f) return std::unexpected("write failed: " + path);
    return {};
}

Image resize(const Image& in, int w, int h) {
    Image o(w, h, in.c);
    for (int k = 0; k < in.c; ++k)
        for (int y = 0; y < h; ++y)
            for (int x = 0; x < w; ++x) {
                float sx = std::clamp((x + .5f) * in.w / w - .5f, 0.f, in.w - 1.f);
                float sy = std::clamp((y + .5f) * in.h / h - .5f, 0.f, in.h - 1.f);
                int x0 = int(sx), y0 = int(sy), x1 = std::min(x0 + 1, in.w - 1), y1 = std::min(y0 + 1, in.h - 1);
                float fx = sx - x0, fy = sy - y0;
                o.at(x, y, k) = std::lerp(std::lerp(in.at(x0, y0, k), in.at(x1, y0, k), fx),
                                          std::lerp(in.at(x0, y1, k), in.at(x1, y1, k), fx), fy);
            }
    return o;
}
}
