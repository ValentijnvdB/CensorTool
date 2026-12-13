// Example custom censor style for the cpp backend: frosted glass (pixels scattered at random, then softened).
// The same style as style.py next to it, which the python backend runs. Options:
//     radius: 12      how far pixels are scattered (default 12)
//     blur: 9         softening afterwards, 0 for none (default 9)
// CensorTool compiles this file when a profile with backend: cpp uses the style.

#include "censor_style_plugin.h"

#include <algorithm>
#include <random>
#include <vector>

namespace {

struct Options {
    int radius;
    int blur;
};

Options readOptions(const cs_options* options) {
    return {cs_option_int(options, "radius", 12), cs_option_int(options, "blur", 9)};
}

int reflect(int i, int n) {
    if (n == 1) return 0;
    while (i < 0 || i >= n) i = i < 0 ? -i - 1 : 2 * n - i - 1;
    return i;
}

// Box blur with a k x k kernel (separable: rows, then columns), edges reflected.
void boxBlur(cs_image* image, int k) {
    const int w = image->width, h = image->height, c = image->channels, r = k / 2;
    std::vector<int> tmp(static_cast<size_t>(w) * h * c);
    for (int y = 0; y < h; ++y)
        for (int x = 0; x < w; ++x)
            for (int ch = 0; ch < c; ++ch) {
                int sum = 0;
                for (int d = -r; d <= r; ++d)
                    sum += image->data[y * image->stride + reflect(x + d, w) * c + ch];
                tmp[(static_cast<size_t>(y) * w + x) * c + ch] = sum;
            }
    for (int y = 0; y < h; ++y)
        for (int x = 0; x < w; ++x)
            for (int ch = 0; ch < c; ++ch) {
                int sum = 0;
                for (int d = -r; d <= r; ++d)
                    sum += tmp[(static_cast<size_t>(reflect(y + d, h)) * w + x) * c + ch];
                image->data[y * image->stride + x * c + ch] = static_cast<unsigned char>(sum / (k * k));
            }
}

void frost(cs_image* image, Options o) {
    const int w = image->width, h = image->height, c = image->channels;
    const std::vector<unsigned char> src(image->data, image->data + static_cast<size_t>(image->stride) * h);
    // One generator per call: censoring may run in several threads at once.
    std::mt19937 rng(std::random_device{}());
    std::uniform_int_distribution<int> offset(-o.radius, o.radius);
    for (int y = 0; y < h; ++y)
        for (int x = 0; x < w; ++x) {
            const int sx = reflect(x + offset(rng), w), sy = reflect(y + offset(rng), h);
            std::copy_n(&src[sy * image->stride + sx * c], c, &image->data[y * image->stride + x * c]);
        }
    if (o.blur > 0)
        boxBlur(image, o.blur % 2 ? o.blur : o.blur + 1);
}

} // namespace

extern "C" int cs_priority(void) { return 8; }  // after blur (5), before pixel (10)

extern "C" int cs_validate(const cs_options* options, char* error, int error_size) {
    for (int i = 0; i < options->count; ++i) {
        const char* key = options->keys[i];
        if (strcmp(key, "radius") != 0 && strcmp(key, "blur") != 0)
            return cs_set_error(error, error_size, "unknown options: %s", key);
        if (!cs_option_is_number(options, key))
            return cs_set_error(error, error_size, "%s must be a number", key);
    }
    const Options o = readOptions(options);
    if (o.radius < 1) return cs_set_error(error, error_size, "radius must be at least 1");
    if (o.blur < 0) return cs_set_error(error, error_size, "blur must be 0 or more");
    return 0;
}

extern "C" int cs_censor(cs_image* region, const cs_mask*, const cs_options* options, const cs_context*,
                         char*, int) {
    frost(region, readOptions(options));  // only the pixels inside the mask are used
    return 0;
}

extern "C" int cs_inverse(cs_image* image, const cs_options* options, char*, int) {
    frost(image, readOptions(options));
    return 0;
}
