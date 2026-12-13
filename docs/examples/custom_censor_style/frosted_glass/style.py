"""
Example custom censor style: frosted glass (pixels scattered at random, then softened).

Copy this folder to data/custom_censor_style/ and use it in a censor config (style.cpp is the same style for
the cpp backend):

    censor_style:
      type: custom
      name: frosted_glass
      radius: 12      # how far pixels are scattered (default 12)
      blur: 9         # softening afterwards, 0 for none (default 9)

It can also be the inverse_censor_style, since it defines inverse().
"""
import cv2
import numpy as np

PRIORITY = 8  # after blur (5), before pixel (10)


def _options(options):
    radius = int(options.get('radius', 12))
    blur = int(options.get('blur', 9))
    return radius, blur


def validate(options):
    unknown = set(options) - {'radius', 'blur'}
    if unknown:
        raise ValueError(f"unknown options: {', '.join(sorted(unknown))}")
    radius, blur = _options(options)
    if radius < 1:
        raise ValueError("radius must be at least 1")
    if blur < 0:
        raise ValueError("blur must be 0 or more")


def _frost(image, radius, blur):
    h, w = image.shape[:2]
    rng = np.random.default_rng()  # one generator per call: censor() may run in several threads at once
    grid_x, grid_y = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))
    map_x = grid_x + rng.uniform(-radius, radius, (h, w)).astype(np.float32)
    map_y = grid_y + rng.uniform(-radius, radius, (h, w)).astype(np.float32)
    out = cv2.remap(image, map_x, map_y, cv2.INTER_NEAREST, borderMode=cv2.BORDER_REFLECT)
    if blur > 0:
        k = blur if blur % 2 else blur + 1
        out = cv2.GaussianBlur(out, (k, k), 0)
    return out


def censor(region, mask, options, context):
    """region: the area's bounding rectangle (a copy, BGR). Only pixels inside mask are used."""
    radius, blur = _options(options)
    return _frost(region, radius, blur)


def inverse(image, options):
    radius, blur = _options(options)
    return _frost(image, radius, blur)
