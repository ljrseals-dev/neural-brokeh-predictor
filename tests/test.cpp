#include "nbp/nbp.hpp"
#include <cmath>
#include <cstdio>
#include <cstdlib>
#define CHECK(x) do { if (!(x)) { std::fprintf(stderr, "FAIL line %d: %s\n", __LINE__, #x); return EXIT_FAILURE; } } while (0)
int main() {
    using namespace nbp;
    Lens l;
    CHECK(coc_pixels(l, 2, 2, 1024) == 0);
    CHECK(coc_pixels(l, 8, 2, 1024) > coc_pixels(l, 3, 2, 1024));
    Image im(32, 24, 3), disp(32, 24, 1);
    for (std::size_t i = 0; i < im.d.size(); ++i) im.d[i] = float(i % 7) / 7;
    for (float& v : disp.d) v = .5f;
    Image out = render(im, disp, 2.f, l, 12);
    for (std::size_t i = 0; i < im.d.size(); ++i) CHECK(std::abs(out.d[i] - im.d[i]) < .002f);
    CHECK(save_png("t.png", im).has_value());
    auto back = load("t.png");
    CHECK(back && back->w == 32 && back->h == 24);
    for (std::size_t i = 0; i < im.d.size(); ++i) CHECK(std::abs(back->d[i] - im.d[i]) < .003f);
    Track t = forecast_next({}, 0, 0, .5f);
    for (int i = 1; i < 20; ++i) t = forecast_next(t, i * .01f, 0, .5f);
    CHECK(std::abs(t.x + t.vx - .20f) < .005f);
    CHECK(!load("does-not-exist").has_value());
    std::puts("all tests passed");
}
