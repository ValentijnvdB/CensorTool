# ai_remove (custom censor style)

Inpaints the censored area with a [ComfyUI](https://github.com/comfyanonymous/ComfyUI) workflow, for example to
add clothing. Until CensorTool's custom styles existed this was the built-in `ai_remove` style.

## Setup

1. Copy this folder to `data/custom_censor_style/ai_remove` (or into your `custom_styles_dir`).
2. Put your workflow next to it as `workflow.json` (not included). Export it from ComfyUI in the API format. It
   needs two image loader nodes titled `IMAGE` and `MASK`: the whole image and the mask of the area (white inside)
   are uploaded and put in those. The first image output of the workflow is the result.
3. Check `settings.yml`: the ComfyUI host and port, the workflow file and how long to wait.
4. Use it in a censor config:

   ```yaml
   censor_style:
     type: custom
     name: ai_remove
   ```

`python main.py validate` checks that the style loads and the workflow has both nodes; it doesn't contact ComfyUI.

## Notes

- `style.py` runs on the python backend, `style.cpp` on the cpp backend (built by CensorTool, with zlib: see
  `build.yml`). `style.cpp` speaks plain `http://` only.
- The style has no options. Its settings are in `settings.yml` instead, so an HTTP client sending a censor config
  can't make the server connect to another host or read another file. `settings.yml` and the workflow are read
  every time the style is used, so edits apply at once.
- Each area is a full ComfyUI run on the whole image, so it is slow. Only the area is taken from ComfyUI's output
  (resized to the image if the workflow changed its size); the rest of the image stays as it was.
- `PRIORITY` is 0: these areas are drawn first and other styles censor on top of them.
- If ComfyUI fails, can't be reached or takes longer than `timeout_seconds`, the image fails. Nothing is left
  uncensored.
