# censor_config.yml

What is censored and how. Every profile has one; `--censor-config` overrides it for a single run. The HTTP API
accepts the same structure as JSON (see [http_api.md](http_api.md)).

The censor config can be changed without reloading the models: during live and webcam censoring it is reloaded as
soon as it is saved (press `r` in the window to force a reload). Unknown labels and misspelled keys are reported as
warnings when the file is loaded; an invalid file is reported and the previous config is kept.

```yaml
features_to_censor: [
    "face",
    "female_breast_exposed",
    "vagina_exposed",
]

default_censor_config:
    censor_style:
        type: bar
        color: [0, 0, 0]
    min_probability: 0.25
    width_area_safety: 0.1
    height_area_safety: 0.1

feature_overrides:
    face:
        censor_style:
            type: pixel
            factor: 20
```

## Labels

`features_to_censor` lists the labels to censor. These are the labels the models in
[pipeline.yml](pipeline_config.md) produce. `python main.py get labels -p <profile>` prints them, one per line after an `ALL VALID LABELS:` line. `get label_models` prints them as JSON, with whether each is a segmentation label (only those can be a `clip_to` target or use shape `mask`). A model only runs when the censor config needs one of its labels.

**Nevermore** (the default model):

| Label                   | Label                   | Label             |
|-------------------------|-------------------------|-------------------|
| `face`                  | `male_breast_exposed`   | `vagina_covered`  |
| `person`                | `male_breast_covered`   | `buttocks_exposed`|
| `female_breast_exposed` | `penis_exposed`         | `buttocks_covered`|
| `female_breast_covered` | `penis_covered`         | `foot_exposed`    |
| `nipple_exposed`        | `vagina_exposed`        | `foot_covered`    |

`person` is the box around a whole person.

**Optional stages** (they have to be enabled in `pipeline.yml`):

| Label  | Comes from | Description |
|--------|------------|-------------|
| `BODY` | the body segmentation model | The outline of a person. Censor it to cover the whole body, or use it in `clip_to`. |
| `eyes` | the landmark model | An eye bar over both eyes, for every detected face. |

**NudeNet** (if you use it instead of Nevermore): `FACE_FEMALE`, `FACE_MALE`, `FEMALE_BREAST_EXPOSED`,
`FEMALE_BREAST_COVERED`, `MALE_BREAST_EXPOSED`, `FEMALE_GENITALIA_EXPOSED`, `FEMALE_GENITALIA_COVERED`,
`MALE_GENITALIA_EXPOSED`, `BUTTOCKS_EXPOSED`, `BUTTOCKS_COVERED`, `ANUS_EXPOSED`, `ANUS_COVERED`, `BELLY_EXPOSED`,
`BELLY_COVERED`, `FEET_EXPOSED`, `FEET_COVERED`, `ARMPITS_EXPOSED`, `ARMPITS_COVERED`, and with landmarks
`EYES_FEMALE`/`EYES_MALE`.

## Top-level settings

| Key                         | Default            | Description |
|-----------------------------|--------------------|-------------|
| `features_to_censor`        | -                  | The labels to censor. Required. |
| `default_censor_config`     | -                  | The [censor box](#censor-box) used for every feature. Required. |
| `feature_overrides`         | -                  | Per label, the censor box settings that differ from the default. See [Overrides](#overrides). |
| `inverse_censor_style`      | `blur` (31)        | The [style](#censor-styles) used for [inverse censoring](#inverse-censoring): `blur`, `pixel`, `bar` or a `custom` style that has `inverse()`. |
| `force_inverse_censor`      | `false`            | Apply the inverse censor even when no inverse feature is found (the whole image is censored). |
| `merge_overlapping_borders` | `false`            | Draw one border around overlapping censored areas instead of one per area. With different colors or thicknesses, one is picked. |
| `merge_overlapping_areas`   | `{}` (all `true`)  | Per style, whether overlapping areas are censored as one. See [Overlapping areas](#overlapping-areas). |
| `enable_overlays`           | `true`             | Master switch for [overlays](#overlays). |
| `enable_watermark`          | `false`            | Add a small "Censored using CensorTool" watermark. |
| `stickers_dir`              | `./data/stickers`  | Folder with the sticker images. Must be `data/stickers` or one of its subfolders; a relative path is relative to the working directory. |
| `custom_styles_dir`         | `./data/custom_censor_style` | Folder with [custom censor styles](#custom-censor-styles); a relative path is relative to the instance folder. Without it, `CENSORTOOL_CUSTOM_STYLES_DIR` (environment or `.env`) is used if set. Only from the profile's `censor_config.yml`: the server replaces a value sent by a client. |

## Overlapping areas

Areas are drawn one at a time, from the lowest style priority to the highest (`blur` 5, `pixel` 10,
custom styles 15 unless they set their own, `bar` 20, `debug` 100); areas with the same priority are drawn in the
order they were found. Each area is censored on the image as it is at that moment, so where two areas overlap, the
second one would censor the overlap a second time: more blur, or a custom style drawn over its own result with
a visible seam.

To avoid that, overlapping areas with the same style and the same options are merged into one area and censored once.
The merged area takes its other settings (label, overlay, border, ...) from the area with the highest score. Areas
with different styles, or the same style with different options (`blur` 15 and `blur` 31), are never merged.

`merge_overlapping_areas` turns this off per style. Styles not listed are merged:

```yaml
merge_overlapping_areas:
  blur: false                     # overlapping blur areas are blurred twice, as before
  "custom, frosted_glass": true   # custom styles are written as in `censortool get censor_styles`
```

A style that does not exist (a typo, or a custom style that is no longer in `custom_styles_dir`) gives a warning and
is ignored; so does a value that is not `true` or `false`.

## Censor box

A censor box describes how one feature is censored. `default_censor_config` must contain at least `censor_style`.

| Key                  | Default   | Description |
|----------------------|-----------|-------------|
| `censor_style`       | -         | How the area is hidden, see [Censor styles](#censor-styles). Required in the default. |
| `min_probability`    | `0.5`     | Minimum score a detection needs to be censored. Lower censors more (including things that aren't there), higher misses more. It can't go below the model's `min_confidence` in `pipeline.yml`. |
| `shape`              | `default` | The shape of the censored area, see [Shapes](#shapes). |
| `width_area_safety`  | `0.1`     | Extra width, as a fraction: `0.1` makes the area 10% wider. |
| `height_area_safety` | `0.1`     | Extra height, as a fraction. |
| `time_safety`        | `0.0`     | Videos only: keep the censor on screen this many seconds after the feature was last detected. Covers frames the model misses and the frames between analysed frames (`video_censor_fps` in [config.yml](config.md)). |
| `border`             | `null`    | A colored outline around the area: `{color: [R, G, B], thickness: <int>}`. |
| `overlay`            | `null`    | Text or a sticker on top of the area, see [Overlays](#overlays). |
| `inverse`            | `false`   | Keep this feature visible and censor everything else, see [Inverse censoring](#inverse-censoring). |
| `clip_to`            | `[]`      | Clip the area to the outline of one or more segmentation labels, see [clip_to](#clip_to). |

## Censor styles

```yaml
censor_style:
    type: <type>
    <settings>
```

| Type        | Settings                    | Description |
|-------------|-----------------------------|-------------|
| `bar`       | `color: [R, G, B]`          | A solid color. |
| `blur`      | `strength: <int>` (31)      | Blurs the area; higher is stronger. |
| `pixel`     | `factor: <int>` (20)        | Pixelates the area. `20` turns a 200x400 region into 10x20 blocks. |
| `debug`     | `color: [R, G, B]`          | Draws the outline, label and score instead of censoring. For tuning configs. |
| `custom`    | `name: <folder>`, any others | Your own code: `style.py` (python backend) and/or `style.cpp` (cpp backend). Also written as `type: "custom, <folder>"`. See [Custom censor styles](#custom-censor-styles). |

Overlapping areas are drawn in the order `blur`, `pixel`, `bar`, so bars always end up on top. A
custom style is drawn at its `PRIORITY` (default 15: after `pixel`, before `bar`).

Inpainting the area with ComfyUI (e.g. to add clothing), formerly the built-in `ai_remove` style, is now the
example custom style [ai_remove](examples/custom_censor_style/ai_remove/).

### Custom censor styles

Put a folder in `data/custom_censor_style/` (or the folder set in `custom_styles_dir` or `CENSORTOOL_CUSTOM_STYLES_DIR`) and use the folder name in a
censor config. The folder holds a `style.py` for the python backend, a `style.cpp` for the cpp backend, or both
(the same style written twice, so a config works with either backend). `python main.py get censor_styles -p <profile>` lists the styles the profile can use,
custom ones as `custom, <name>`. Every other key is handed to the style as its options:

```yaml
censor_style:
    type: custom
    name: frosted_glass
    radius: 12
```

`type: "custom, frosted_glass"` (as printed by `get censor_styles`) is the same as `type: custom` with
`name: frosted_glass`.

#### style.py (python backend)

`style.py` defines:

| Name                                  | Required | Description |
|---------------------------------------|----------|-------------|
| `censor(region, mask, options, context)` | yes   | `region`: a copy of the image inside the area's bounding rectangle, grown by `margin()` (H x W x 3, `uint8`, BGR). `mask`: H x W `uint8`, 255 inside the area's outline. `options`: a dict of the other keys. `context`: `image` (the whole image, read-only), `rect` (`x, y, w, h` of the region), `polygon`, `label` and `score`. Return the censored region (same shape), or `None` after changing `region` in place. Only the pixels inside the mask end up in the image, unless `censor()` returns `(region, mask)`: then also the pixels where that H x W mask is non-zero (always together with the area's outline, so a style can censor more but never less). |
| `margin(options, rect)`               | no       | Extra pixels around the area's bounding rectangle `rect` (`x, y, w, h`) that `censor()` gets in its `region`, so it can draw past the outline (with a returned mask): a whole number for every side, or `(left, top, right, bottom)`. The grown region is clipped to the image, and `context.rect` is the grown region. |
| `validate(options)`                   | no       | Called when the config is loaded; raise (e.g. `ValueError`) to reject the options. |
| `inverse(image, options)`             | no       | Censors a copy of the whole image, so the style can be the `inverse_censor_style`. Return it or change it in place. |
| `PRIORITY`                            | no       | Draw order, lower first (`blur` 5, `pixel` 10, `bar` 20, `debug` 100). Default 15. |

`style.py` is reloaded when it changes. Helper modules it imports from its folder are not.

#### style.cpp (cpp backend)

With `backend: cpp`, CensorTool compiles `style.cpp` into a plugin that censor_core (2.3 or newer) loads. This
needs a C++ compiler (`c++`, `g++` or `clang++` on the `PATH`, or the one in `CXX`), and works on Linux and macOS.
The interface is plain C, in `censor_style_plugin.h` (shipped with censor_core, which documents every field):

| Function | Required | Description |
|----------|----------|-------------|
| `int cs_censor(cs_image* region, const cs_mask* mask, const cs_options* options, const cs_context* context, char* error, int error_size)` | yes (or `cs_censor_ex`) | Censor `region` in place: a copy of the area's bounding rectangle (BGR, rows `stride` bytes apart). Only the pixels inside `mask` end up in the image. `context` has the whole image (read-only), the rectangle, polygon, label and score. |
| `int cs_censor_ex(cs_image* region, const cs_mask* mask, cs_mask_out* out_mask, const cs_options* options, const cs_context* context, char* error, int error_size)` | no | Used instead of `cs_censor` when defined (censor_core 2.6 or newer): the same, plus `out_mask` (the size of `region`, all 0) to mark more pixels to copy back, like a mask returned by `censor()` above. The outline is always copied back too. |
| `int cs_margin(const cs_options* options, int x, int y, int width, int height, int margin[4], char* error, int error_size)` | no | As `margin()` above (censor_core 2.6 or newer): set `margin[0..3]` (left, top, right, bottom) for the area's bounding rectangle `x, y, width, height`. |
| `int cs_validate(const cs_options* options, char* error, int error_size)` | no | Called when the config is loaded; return non-zero to reject the options. |
| `int cs_inverse(cs_image* image, const cs_options* options, char* error, int error_size)` | no | Censor a copy of the whole image, so the style can be the `inverse_censor_style`. |
| `int cs_priority(void)` | no | Draw order, as `PRIORITY` above. Default 15. |

Declare them `extern "C"` and return 0 on success. On failure, write a message with
`cs_set_error(error, error_size, "...")` and return non-zero. Read options with `cs_option_int`,
`cs_option_double`, `cs_option_bool` or `cs_option` (the value as text); `options->keys` lists every key, for
example to reject unknown ones. CensorTool defines `CS_STYLE_DIR` as the style's folder (a string literal), so
the plugin can read files next to `style.cpp` at run time.

- The build is cached in `cache/custom_styles/`. It is rebuilt when `style.cpp`, a header or source file in its
  folder, `build.yml`, the compiler or censor_core's plugin header changes. Compile errors are shown as a config
  error.
- When a build is used: configs read from a file are built when they are read, at startup and when
  `censor_config.yml` changes. The HTTP server checks for changed sources on every request.
- An optional `build.yml` in the folder adds compiler flags, for example to link a library:

  ```yaml
  cxxflags: [-O3, -march=native]   # before the source file
  ldflags: [-lm]                   # after it
  ```

- A crash in a plugin (for example a write outside `region`) takes the whole program down. Python styles only
  fail the image.
- The Docker image doesn't include a compiler.

#### For both

Examples to copy, each with both files:

- [frosted_glass](examples/custom_censor_style/frosted_glass/): a simple style with options and `inverse`.
- [ai_remove](examples/custom_censor_style/ai_remove/): inpaints the area with a ComfyUI workflow (e.g. to add
  clothing). Its ComfyUI host and workflow are in a `settings.yml` in its folder, so HTTP clients can't change
  them. See its [README](examples/custom_censor_style/ai_remove/README.md).

- A missing style, a broken style or options that the style rejects make the config invalid. Unlike an unknown
  built-in type, a custom style never falls back to `blur`. If censoring fails, the image or video fails, so
  nothing is left uncensored.
- A style without the file for the profile's backend is rejected. `get censor_styles` only lists the styles the
  profile's backend can run.
- Several images are censored at the same time, so the code must be thread-safe.
- A style is code that the program runs with your permissions: only put styles you trust in the folder. HTTP
  clients can pick a style by name, but they can't change the folder or the plugin that is loaded.

#### options.yml (optional, for the GUI)

The GUI builds a settings form for a custom style from an `options.yml` next to `style.py` / `style.cpp`. Without
one it shows a plain key/value editor. The backends don't read it. Each key is an option:

```yaml
radius:
  type: int          # int, float, bool, str, color ([R, G, B]), choice or list (of strings)
  default: 12
  min: 1             # optional, int and float
  max: 50            # optional, int and float
  label: Radius      # optional, default: the key with '_' as spaces, capitalized
  description: How far pixels are scattered.   # optional, shown as a tooltip
mode:
  type: choice
  choices: [fine, coarse]   # default: the first choice
blocks:
  type: int
  min: 1
  default: 14        # with auto: the value the field starts at once it is set
  auto: from strength
```

`auto` (optional, for int, float, bool, str and choice) marks an option the style can pick itself, e.g. from a
`strength` preset: the GUI leaves it out of the config until it is set, shows it as `auto (from strength)` and can
set it back. `auto: true` shows just `auto`. Without `auto`, the GUI writes the option's default when a feature picks
the style, which would override such a preset.

An entry the GUI can't use is skipped with a warning.

#### settings.yml (optional)

A style can keep settings of its own in a `settings.yml` in its folder, which it reads itself (like the
[ai_remove](examples/custom_censor_style/ai_remove/) example). Unlike options they are the same for every profile, and
a censor config can't change them, so they suit anything HTTP clients must not choose: hosts, ports, files. The GUI
edits them under the gear › **Custom styles**: each value's type comes from the value in the file, its description
from the comment after it, and the comment at the top of the file describes the file. Comments are kept when it
saves.

#### icon.svg or icon.png (optional, for the GUI)

The GUI shows a small picture of each feature's style on its tile, and on the style's own tile. For a custom style
that is an `icon.svg` or `icon.png` in its folder (the SVG if there are both). It is shown at about 30×18 pixels,
filled and cropped in the middle, so draw it about 5:3 wide, e.g. 60×36. Without an icon the tile shows the style's
first letter. The backends don't read it. The [example style](examples/custom_censor_style/frosted_glass/) has one.

## Shapes

| Shape       | Description |
|-------------|-------------|
| `default`   | The detection's own shape: the outline for `BODY` and `eyes`, the box for everything else. |
| `rectangle` | The box. |
| `ellipse`   | An ellipse filling the box. |
| `circle`    | A circle in the middle of the box. |
| `mask`      | The segmentation outline. Only for labels from segmentation models, such as `BODY`. |

## clip_to

`clip_to` intersects the censored area with the outline of other (segmentation) labels, so a censor doesn't spill
over the background:

```yaml
feature_overrides:
    face:
        shape: circle
        clip_to: [BODY]
```

The listed labels are detected even when they are not in `features_to_censor`. Their `min_probability` (from
`feature_overrides`, otherwise the default) decides which outlines count. If no outline overlaps a detection, the
detection is censored unclipped. `BODY` requires the body segmentation model in `pipeline.yml`.

## Overlays

Overlays are drawn on top of the censored area. `enable_overlays` must be `true`.

**Text**: one of the values, picked at random:

```yaml
overlay:
    type: text
    values: ['Hidden', 'Censored']
    probability: 1.0      # chance the overlay is placed (0-1)
    color: [255, 255, 255]
    thickness: 1
    font_scale: 1.0
```

**Sticker**: a random image from the `stickers` list:

```yaml
overlay:
    type: sticker
    probability: 0.5
    stickers: ['plants', 'misc', 'animals/cat.png']   # [] or left out picks from all stickers
```

Each entry is relative to `stickers_dir` and is either a folder (a category: every image in it, subfolders
included) or a single image. All of them form one pool, and each box gets a random image from it (every image is
equally likely; an image listed twice counts once). An entry that does not exist or is not an image is skipped.

The older `categories: [...]` list still works but is deprecated: its folders are added to `stickers`.

Stickers are scaled to fit the censored area; PNGs with transparency work best. Only images (`.png`, `.jpg`,
`.jpeg`, `.webp`, `.bmp`, `.tif`, `.tiff`) are picked; other files in the folder are skipped. A server client can
list the available categories and stickers with [`GET /stickers`](http_api.md#get-stickers).

Stickers are only read from `data/stickers`: a `stickers_dir` or `stickers` entry that points outside it (an absolute path
elsewhere, `..`, or a symlink out of the folder) is an error.

## Inverse censoring

A feature with `inverse: true` stays visible while the rest of the image is censored with `inverse_censor_style`.
Other (normal) features are censored on top of that. Use `force_inverse_censor: true` to censor the whole image
when no inverse feature is found.

```yaml
inverse_censor_style:
    type: blur
    strength: 51

feature_overrides:
    face:
        inverse: true
```

## Overrides

`feature_overrides` changes the censor box for specific labels. Missing settings come from
`default_censor_config`; nested settings such as `censor_style` are replaced as a whole.

```yaml
feature_overrides:
    female_breast_exposed:
        shape: ellipse
        width_area_safety: 0.2

    BODY:
        min_probability: 0.5     # also used when BODY is only a clip_to target
        censor_style:
            type: pixel
            factor: 30
        border:
            color: [200, 0, 150]
            thickness: 8
```
