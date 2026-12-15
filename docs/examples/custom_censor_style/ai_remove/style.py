"""
Example custom censor style: ai_remove, which inpaints the area with a ComfyUI workflow (e.g. to add clothing).

Copy this folder to data/custom_censor_style/, put your workflow next to it (workflow.json, see README.md) and use
it in a censor config (style.cpp is the same style for the cpp backend):

    censor_style:
      type: custom
      name: ai_remove

It has no options: the ComfyUI host, port and workflow are in settings.yml in this folder, so a censor config
sent to the HTTP server can't make the server connect to another host or read another file.

Slow: every area is a full ComfyUI run on the whole image.
"""
import json
import time
import uuid
from pathlib import Path

import cv2
import numpy as np
import requests
import yaml

PRIORITY = 0  # first, before blur (5): the other styles censor on top of the inpainted image

FOLDER = Path(__file__).resolve().parent
SETTINGS_FILE = FOLDER / 'settings.yml'
SETTINGS_KEYS = {'comfy_host', 'comfy_port', 'comfy_workflow', 'timeout_seconds'}
CONNECT_TIMEOUT, READ_TIMEOUT = 10, 60  # seconds, per HTTP request


def _settings():
    """(base URL, workflow path, timeout in seconds) from settings.yml. Read on every use, so edits apply at once."""
    try:
        with open(SETTINGS_FILE, 'r') as f:
            settings = yaml.safe_load(f) or {}
    except OSError as e:
        raise ValueError(f"can't read {SETTINGS_FILE}: {e}") from None
    if not isinstance(settings, dict):
        raise ValueError(f"{SETTINGS_FILE} must be a mapping")
    unknown = set(settings) - SETTINGS_KEYS
    if unknown:
        raise ValueError(f"unknown key(s) in {SETTINGS_FILE}: {', '.join(sorted(unknown))}")
    host = str(settings.get('comfy_host', 'localhost'))
    port = settings.get('comfy_port', 8188)
    timeout = settings.get('timeout_seconds', 300)
    if not isinstance(port, int) or isinstance(port, bool) or not 0 < port < 65536:
        raise ValueError(f"comfy_port in {SETTINGS_FILE} must be a port number, got {port!r}")
    if not isinstance(timeout, (int, float)) or isinstance(timeout, bool) or timeout <= 0:
        raise ValueError(f"timeout_seconds in {SETTINGS_FILE} must be a number above 0, got {timeout!r}")
    base = host if '://' in host else f"http://{host}"
    return f"{base.rstrip('/')}:{port}", FOLDER / str(settings.get('comfy_workflow', 'workflow.json')), timeout


def _load_workflow(path):
    try:
        with open(path, 'r') as f:
            workflow = json.load(f)
    except OSError as e:
        raise ValueError(f"can't read the workflow {path}: {e}") from None
    except json.JSONDecodeError as e:
        raise ValueError(f"the workflow {path} is not valid JSON: {e}") from None
    if not isinstance(workflow, dict):
        raise ValueError(f"the workflow {path} must be a JSON object (ComfyUI's API format)")
    for title in ('IMAGE', 'MASK'):
        _node(workflow, title, path)
    return workflow


def _node(workflow, title, path):
    for node in workflow.values():
        if isinstance(node, dict) and isinstance(node.get('_meta'), dict) and node['_meta'].get('title') == title:
            if not isinstance(node.get('inputs'), dict):
                raise ValueError(f"the node titled '{title}' in {path} has no inputs")
            return node
    raise ValueError(f"the workflow {path} has no node titled '{title}' (an image loader)")


def validate(options):
    if options:
        raise ValueError(f"ai_remove has no options (got {', '.join(sorted(options))}); its ComfyUI settings are "
                         f"in {SETTINGS_FILE}")
    _, workflow, _ = _settings()
    _load_workflow(workflow)


def _upload(base, image, filename):
    ok, buf = cv2.imencode('.png', image)
    if not ok:
        raise RuntimeError(f"failed to encode image '{filename}' as PNG")
    res = requests.post(f"{base}/upload/image", files={'image': (filename, buf.tobytes(), 'image/png')},
                        data={'type': 'input', 'overwrite': 'true'}, timeout=(CONNECT_TIMEOUT, READ_TIMEOUT))
    if res.status_code != 200:
        raise RuntimeError(f"failed to upload '{filename}' to ComfyUI (HTTP {res.status_code})")
    return res.json()['name']


def _inpaint(image, mask):
    """ComfyUI's output for the whole image and mask, as a BGR image of the same size."""
    base, workflow_path, timeout = _settings()
    workflow = _load_workflow(workflow_path)
    name = str(uuid.uuid4())
    _node(workflow, 'IMAGE', workflow_path)['inputs']['image'] = _upload(base, image, f"{name}.png")
    _node(workflow, 'MASK', workflow_path)['inputs']['image'] = _upload(base, mask, f"{name}_mask.png")

    res = requests.post(f"{base}/prompt", json={'prompt': workflow, 'client_id': 'censortool'},
                        timeout=(CONNECT_TIMEOUT, READ_TIMEOUT))
    if res.status_code != 200:
        raise RuntimeError(f"ComfyUI refused the workflow (HTTP {res.status_code}): {res.text[:500]}")
    prompt_id = res.json()['prompt_id']

    deadline = time.monotonic() + timeout
    while True:
        res = requests.get(f"{base}/history/{prompt_id}", timeout=(CONNECT_TIMEOUT, READ_TIMEOUT))
        if res.status_code != 200:
            raise RuntimeError(f"failed to poll ComfyUI's history (HTTP {res.status_code})")
        history = res.json()
        if prompt_id in history:
            entry = history[prompt_id]
            break
        if time.monotonic() > deadline:
            raise RuntimeError(f"ComfyUI did not finish within {timeout} s (timeout_seconds in {SETTINGS_FILE})")
        time.sleep(1.0)

    if (entry.get('status') or {}).get('status_str') == 'error':
        raise RuntimeError("the ComfyUI workflow failed (see ComfyUI's log)")
    for output in (entry.get('outputs') or {}).values():
        for info in output.get('images', []):
            params = {'filename': info['filename'], 'type': info.get('type', 'output')}
            if info.get('subfolder'):
                params['subfolder'] = info['subfolder']
            res = requests.get(f"{base}/view", params=params, timeout=(CONNECT_TIMEOUT, READ_TIMEOUT))
            if res.status_code != 200:
                raise RuntimeError(f"failed to fetch the output image from ComfyUI (HTTP {res.status_code})")
            result = cv2.imdecode(np.frombuffer(res.content, np.uint8), cv2.IMREAD_COLOR)
            if result is None:
                raise RuntimeError("failed to decode the output image from ComfyUI")
            if result.shape[:2] != image.shape[:2]:
                result = cv2.resize(result, (image.shape[1], image.shape[0]), interpolation=cv2.INTER_LINEAR)
            return result
    raise RuntimeError("the ComfyUI workflow has no image output")


def censor(region, mask, options, context):
    """Sends the whole image and the area's mask to ComfyUI; only the area is taken from its output."""
    x, y, w, h = context.rect
    full_mask = np.zeros(context.image.shape[:2], dtype=np.uint8)
    full_mask[y:y + h, x:x + w] = mask
    result = _inpaint(np.ascontiguousarray(context.image), full_mask)
    return result[y:y + h, x:x + w].copy()
