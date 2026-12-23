# The GUI (`ui`)

```
pip install -r requirements-ui.txt   # once: PySide6 and ruamel.yaml
python main.py                       # or: python main.py ui / python main.py gui
python main.py ui --profile privacy  # start with this profile selected
```

The GUI is an optional window on top of the command line: pick a mode and a profile, change the settings and start
and stop the mode. Every mode runs as a separate `main.py` process, exactly as from the command line, so everything
in the other docs applies.

The GUI keeps its own censor config per profile (see [What the GUI changes](#what-the-gui-changes)); it does not use
or change the profile's `censor_config.yml`.

## The main window

- **Modes**: click a tile (Files, Overlay, HTTP, Live, Webcam) to show its settings, then press **Start**. The settings
  are the mode's [command line arguments](../README.md#usage) and are remembered.
  - Files shows its progress and has a **Cancel** button; the other modes run until **Stop** is pressed.
  - **Output** (at the bottom) shows what the mode prints, including errors.
  - One mode runs at a time.
  - **Overlay**'s **Windows to censor** chooses open windows to censor as soon as it starts (its `--window`). The
    choice is not remembered. Windows closed before **Start** are left out, with a message saying so. It can't be
    combined with **Start program**.
  - While **Overlay** runs, its page lists the censored windows instead of its settings (those are folded below the
    list and used at the next start). **Add window…** lets you click a window to censor, **Choose from list…** shows
    the open windows to pick from, **Stop** stops censoring a window, and the **⋯** menu has *Always censor
    <program>*. **Auto mode** switches auto mode on and off. Windows over the limit of censored windows (Max
    windows in Profile settings › Advanced) are covered but not censored: **Censor** or **Show uncensored** them.
    Overlay keeps running without windows until you stop it; its tray icon works as well.
- **Profile**: the profile the modes use.
  - **Profile settings** edits the profile's models and settings, see [below](#profile-settings).
  - **Duplicate** copies the profile, with the GUI's censor config for it, under a new name. Use it to try other
    models or settings without changing the original.
  - When the instance has no profiles yet, **Copy the included profiles** copies `nudity` and `privacy` into its
    `configs/` folder (see [Instances](profiles.md#instances)).
  - The profile and its settings cannot be changed while a mode runs.
- **Censor config** opens the censor config window.

## The censor config window

What is censored and how. Changes are saved right away; a running live, webcam, overlay or HTTP mode uses them within
half a second, without a restart.

- **Features**: a tile for every label the profile's models produce, with its censor style (a small picture and its
  name). When the window has room, the feature tiles get taller first (roomier for a background picture), then all
  tiles larger. The switch turns censoring of that label on or off; switched-off tiles are grey.
  - Click a tile to select it: its censor style is shown below, its settings in the sidebar.
  - Right-click a tile to give it another name (only shown in the GUI), show the label again, or move it to the
    start or end.
  - Right-click › **Upload background…** puts a picture behind a tile, to find it at a glance. In the editor you see
    the tile as it will look (its name, style and switch) with the rest of the picture faded around it: drag the
    picture to move it, scroll or use **Zoom** to zoom, turn it with **Rotation** or the 90° buttons, and set its
    **Opacity** and **Darken** (a dark fade behind the text, so it stays readable). The picture always covers the
    whole tile. It is copied to `configs/_gui/<profile>/backgrounds/` (Duplicate copies it too) and deleted when
    no tile uses it any more. **Edit background…** and **Remove background** are in the same menu.
  - Drag a tile to put it somewhere else. The tiles keep their place, also when switched on or off; features that
    are new (from a model added later) come last. **Sort** arranges them once: switched on first then by name, or
    only by name. **Hide disabled** hides the switched-off ones.
  - The labels are read from the models the first time a profile is opened, which takes a moment. They are read
    again when the profile's `pipeline.yml` changes.
- **Censor style**: click a style to use it for the selected feature. Each style remembers its own settings, so
  switching back restores them. Custom styles ([custom censor styles](censor_config.md#custom-censor-styles)) are
  listed too; an `options.yml` next to the style describes its settings, without one the sidebar shows a simple
  key/value editor. Options a style can pick itself (e.g. from its `strength`) show as **auto** until they are set;
  **↺** sets one back to auto ([details](censor_config.md#optionsyml-optional-for-the-gui)). An `icon.svg` or
  `icon.png` next to it is its picture on the tiles
  ([details](censor_config.md#iconsvg-or-iconpng-optional-for-the-gui)).
- **Border**, **Overlay** (a sticker or text) and **Inverse**: switches for the selected feature, with their settings
  in the sidebar when they are on.
- The style tiles and the Border, Overlay and Inverse tiles can have a background picture too: right-click ›
  **Upload background…**, with the same editor as the feature tiles. Like the feature tiles' pictures, they belong
  to the profile.
- **Sidebar**: the settings of the selected feature's style; under **Shape**, the shape of the censored area and
  **Clip to**; the border and overlay settings; and under **Advanced** the minimum probability and the safety
  margins. Clip to lists the labels of segmentation models (such as `BODY`); without a segmentation model in the
  profile it is not available. The sidebar can be collapsed, and made wider or narrower by dragging its left
  edge; it keeps that width when the window is resized.
- **Copy**: copies settings from the selected feature to another one. Select the source, press **Copy**, then click
  the target. **Esc** or pressing Copy again cancels. By default everything is copied; right-click Copy to choose
  what (style, border, overlay, inverse, shape and advanced settings). The choice is remembered.
- **Copy from profile…** (**⇊** when there is little room): copies settings from another profile to this one, once;
  the profiles stay independent.
  - Choose what to copy: which features are censored, how they are censored (off by default), the names you gave the
    features, the background pictures of the features, and those of the style, Border, Overlay and Inverse tiles. The
    choice is remembered.
  - Only features with exactly the same label in both profiles change (the models' label, not the name you gave it).
    A shared feature that is off in the other profile is switched off here too. A censor style this profile can't use
    is not copied. A feature without its own name or picture in the other profile keeps the one it has here.
  - **What changes** lists everything before you press **Apply**, including the skipped features.
  - **Undo last copy**, in the same window, puts back the settings and pictures from before the last copy. Changes
    made after that copy are lost too.
  - Only profiles that have been opened in the GUI can be copied from.
- **⚙** (gear): settings, in three tabs.
  - **Censoring**: settings for all features of the profile: the inverse censor style, forced inverse censoring,
    merging overlapping areas and borders, the watermark, and the stickers and custom styles folders.
  - **General**: what the tiles show, for every profile: **Feature background pictures**, **Style background
    pictures** (on the style, Border, Overlay and Inverse tiles), and on the feature tiles the **Censor style
    picture** and **Censor style name**. Hidden background pictures are kept, and
    come back when switched on again.
  - **Custom styles**: the `settings.yml` of each custom style that has one, such as the ComfyUI host and workflow
    of `ai_remove` ([details](censor_config.md#settingsyml-optional)). These are the style's own settings, for every
    profile. Changes are saved straight away, keeping the file's comments.

A bar between the feature tiles and the censor style tiles divides the height between them: drag it to give one
more room. Until it is dragged, the style tiles get the height they need and the feature tiles the rest. In each
part the tiles grow to fill it, spread over as many rows as gives the largest tiles without making them much taller
than wide; a part that is too small scrolls on its own. The Border, Overlay and Inverse tiles stay on one row and are
as tall as the style tiles, up to a maximum: any height beyond that goes to the style tiles. The sidebar's width and
the bar's place are remembered.

### Preview

**Preview** (in the Features row) shows your own pictures censored with the settings as you change them.

- **Add pictures…**, or drop pictures on the preview. They are copied into `configs/_gui/<profile>/preview/`, so
  each profile has its own; the same picture is only added once. Right-click a picture › **Remove from the
  preview** deletes its copy. Images only, no videos or GIFs.
- **All** shows every picture; double-click one (or **‹ ›**, or the arrow keys) to see one at a time. **Esc**
  goes back to all of them.
- The pictures are censored by a separate process with the profile's models and backend. The models run once per
  picture; after that a change only redraws the censoring, shortly after you make it. **Pause** stops updating
  (useful for slow styles such as `ai_remove`); switching it off shows the latest settings. A picture is never
  shown uncensored: until it is censored, or when the censor config can't be used, it shows a note instead.
- **Bbox** shows the original pictures with the detected areas, their label and score, instead of the censoring:
  the enabled features, or with **All labels** every label the models find.
- Clicking an area selects its feature (the smallest area under the pointer), so you can change its style right
  away.
- **⧉** puts the preview in its own window and back. Closing its window puts it back in the censor config window;
  **✕** closes the preview, which stops its process. Where it was and how wide it was are remembered.

## Profile settings

Edits the profile's `config.yml` and `pipeline.yml`. Changes are written when **Save** is pressed; Cancel discards
them. Your comments and the layout of the files are kept, and the previous version of a saved file is kept in
`configs/_gui/<profile>/backup/`. Model and backend changes are used the next time a mode starts.

- **Simple**: the backend and device; the models; the eye bars; the video frame rate and the live capture area.
  - **Add model…** adds an `.onnx` file. **Remove** takes a model out of `pipeline.yml`. The switch turns a model off
    without removing it: it gets `enabled: false` (see [pipeline.yml](pipeline_config.md#models)) and its labels are
    not available while it is off.
  - **Add eye bars…** adds the [eye detection](pipeline_config.md#landmarks-eye-bars) model, for the face labels of
    the profile's models.
- **Advanced**: every other setting of both files: threads and workers, every model setting, the live, overlay, HTTP
  server and ComfyUI settings. Hover over a setting for its description.

Problems that would stop the profile from working (an invalid value, no models switched on, two models with the same
name, ...) are shown in red and must be fixed before saving. Warnings, such as a model file that does not exist yet,
are shown in yellow and do not stop saving.

### Recommended model settings

Different models need different settings, e.g. Nevermore works best with class-agnostic NMS and a low score floor,
and a body segmentation model needs its `person` class renamed to `BODY`. When you choose a model file, the GUI fills
in the settings from [`gui/model_presets.yml`](../gui/model_presets.yml): the first preset whose pattern matches the
file. A new model gets all of the preset's settings; for an existing model only the ones it does not have yet are
filled in. Models that match nothing get a generic default. Add your own models to that file to get their settings
filled in.

## Changing the censor config of a mode started from the command line

```
python main.py live --profile nudity --ui      # also: webcam, overlay and http; --gui works too
```

`--ui` opens only the censor config window next to the mode, so you can change what is censored while it runs. The
mode then uses the GUI's censor config of the profile (`configs/_gui/<profile>/censor_config.yml`, made from the
defaults when the GUI has none yet), the same one the GUI uses: changes made here are there the next time you open
the GUI, and the other way around. Changes apply within half a second.

Don't edit the same profile in this window and in the GUI at the same time: each window saves its own copy, so the
last change wins.

- Stopping the mode (Ctrl+C) closes the window; closing the window leaves the mode running.
- To open the window again after closing it: click its tray icon (*Censor config: <profile>*), press `c` in the
  live or webcam window, or choose *Open censor config* in the overlay's tray menu (overlay mode has no separate tray
  icon for it).
- `--ui` cannot be combined with `--censor-config`: the window can only edit the GUI's censor config. Leave out one
  of them.
- The profile must be one of the profiles in `configs/`.
- It needs the GUI's requirements (`pip install -r requirements-ui.txt`); without them the mode does not start.

## What the GUI changes

| File | What |
|------|------|
| `configs/<profile>/config.yml`, `pipeline.yml` | Only when Save is pressed in Profile settings. |
| `configs/_gui/gui.yml` | The GUI's own state: last mode and profile, mode settings, what Copy and Copy from profile copy, Hide disabled, the General settings, and the sidebar, split bar and preview layout. |
| `configs/_gui/<profile>/gui_censor.yml` | The GUI's censor settings for the profile, including each style's remembered settings. |
| `configs/_gui/<profile>/censor_config.yml` | A normal [censor config](censor_config.md), made from `gui_censor.yml`; the modes get it with `--censor-config`. |
| `configs/_gui/<profile>/cache.yml` | The labels of the profile's models, until `pipeline.yml` changes. |
| `configs/_gui/<profile>/backgrounds/` | The background pictures of the tiles; a picture is deleted when no tile uses it any more. |
| `configs/_gui/<profile>/preview/` | Copies of the pictures in the preview, with `pictures.yml` (their order and names). |
| `configs/_gui/<profile>/backup/` | The previous `config.yml` / `pipeline.yml`, from the last save in Profile settings; in `before_copy/`, the censor settings and pictures from before the last Copy from profile. |
| a custom style's `settings.yml` | Only when changed on the ⚙ › **Custom styles** tab. |

Folders in `configs/` whose name starts with `_` are not profiles. The profile's own `censor_config.yml` is never
changed by the GUI and is still used from the command line. To use the GUI's censor config there too:

```
python main.py live --profile nudity --censor-config "configs/_gui/nudity/censor_config.yml"
```

A new GUI censor config starts with the labels in the profile's `features_to_censor` switched on, censored with a blur,
and the defaults for everything else.

## Known limitations

- One mode runs at a time. To run another mode as well, start it from the command line (with `--ui` to change its
  censor config).
- The preview takes images only, no videos or GIFs.
- Don't edit the same profile's censor config in the GUI and in a `--ui` window at the same time: the last change
  wins.
