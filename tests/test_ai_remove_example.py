"""The ai_remove example style (docs/examples/custom_censor_style/ai_remove) against a fake ComfyUI server."""
import ctypes
import json
import shutil
import threading
from email.parser import BytesParser
from email.policy import HTTP
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

import cv2
import numpy as np
import pytest

from core import custom_styles
from core.boxes import create_box
from core.censor_config import Shape, censor_config_from_dict, censor_style_priority
from core.draw import apply_censor_boxes
from core.geometry import as_polygon

EXAMPLE = Path(__file__).resolve().parents[1] / 'docs' / 'examples' / 'custom_censor_style' / 'ai_remove'
COLOR = (10, 200, 30)  # BGR the fake ComfyUI paints the mask with
WORKFLOW = {
    '1': {'class_type': 'LoadImage', 'inputs': {'image': 'x.png'}, '_meta': {'title': 'IMAGE'}},
    '2': {'class_type': 'LoadImageMask', 'inputs': {'image': 'y.png', 'channel': 'red'}, '_meta': {'title': 'MASK'}},
    '3': {'class_type': 'SaveImage', 'inputs': {'images': ['1', 0], 'note': 'quote " and \\ and é'},
          '_meta': {'title': 'Save'}},
}


class FakeComfy:
    """Paints the uploaded mask with COLOR. output: 'same', 'double' (2x size), 'rgba' or 'gray16' (PNG kind)."""

    def __init__(self):
        self.uploads, self.prompts, self.output, self.fail = {}, [], 'same', False
        self.polls = 0
        comfy = self

        class Handler(BaseHTTPRequestHandler):
            protocol_version = 'HTTP/1.1'

            def log_message(self, *args):
                pass

            def reply(self, status, body: bytes, kind='application/json', chunked=False):
                self.send_response(status)
                self.send_header('Content-Type', kind)
                self.send_header('Connection', 'close')
                if chunked:
                    self.send_header('Transfer-Encoding', 'chunked')
                    self.end_headers()
                    for i in range(0, len(body), 7):
                        part = body[i:i + 7]
                        self.wfile.write(f"{len(part):x}\r\n".encode() + part + b"\r\n")
                    self.wfile.write(b"0\r\n\r\n")
                else:
                    self.send_header('Content-Length', str(len(body)))
                    self.end_headers()
                    self.wfile.write(body)
                self.close_connection = True

            def do_POST(self):
                body = self.rfile.read(int(self.headers['Content-Length']))
                if self.path == '/upload/image':
                    message = BytesParser(policy=HTTP).parsebytes(
                        f"Content-Type: {self.headers['Content-Type']}\r\n\r\n".encode() + body)
                    fields = {part.get_param('name', header='content-disposition'): part for part in message.iter_parts()}
                    assert fields['type'].get_content() == 'input'
                    image = fields['image']
                    name = 'up_' + image.get_filename()
                    comfy.uploads[name] = cv2.imdecode(np.frombuffer(image.get_content(), np.uint8),
                                                       cv2.IMREAD_UNCHANGED)
                    self.reply(200, json.dumps({'name': name, 'subfolder': '', 'type': 'input'}).encode())
                elif self.path == '/prompt':
                    comfy.prompts.append(json.loads(body))
                    self.reply(200, json.dumps({'prompt_id': f"p{len(comfy.prompts)}", 'number': 0}).encode())
                else:
                    self.reply(404, b'{}')

            def do_GET(self):
                url = urlparse(self.path)
                if url.path.startswith('/history/'):
                    comfy.polls += 1
                    prompt_id = url.path.rsplit('/', 1)[1]
                    if comfy.polls % 2:  # not done on the first poll
                        self.reply(200, b'{}', chunked=True)
                        return
                    status = {'status_str': 'error' if comfy.fail else 'success', 'completed': not comfy.fail}
                    entry = {prompt_id: {'status': status, 'outputs': {} if comfy.fail else {
                        '3': {'images': [{'filename': f"{prompt_id} out.png", 'subfolder': 'sub', 'type': 'output'}]}}}}
                    self.reply(200, json.dumps(entry).encode(), chunked=True)
                elif url.path == '/view':
                    query = parse_qs(url.query)
                    assert query['subfolder'] == ['sub'] and query['type'] == ['output']
                    assert query['filename'][0].endswith(' out.png')
                    self.reply(200, comfy.render(), kind='image/png')
                else:
                    self.reply(404, b'{}')

        self.server = ThreadingHTTPServer(('127.0.0.1', 0), Handler)
        self.port = self.server.server_address[1]
        threading.Thread(target=self.server.serve_forever, daemon=True).start()

    def last(self, title):
        workflow = self.prompts[-1]['prompt']
        node = next(n for n in workflow.values() if n['_meta']['title'] == title)
        return self.uploads[node['inputs']['image']]

    def render(self) -> bytes:
        image, mask = self.last('IMAGE'), self.last('MASK')
        out = image.copy()
        out[mask > 0] = COLOR
        if self.output == 'double':
            out = cv2.resize(out, (out.shape[1] * 2, out.shape[0] * 2), interpolation=cv2.INTER_NEAREST)
        elif self.output == 'rgba':
            out = cv2.cvtColor(out, cv2.COLOR_BGR2BGRA)
        elif self.output == 'gray16':
            out = cv2.cvtColor(out, cv2.COLOR_BGR2GRAY).astype(np.uint16) * 257
        return cv2.imencode('.png', out)[1].tobytes()

    def close(self):
        self.server.shutdown()
        self.server.server_close()


@pytest.fixture
def comfy():
    server = FakeComfy()
    yield server
    server.close()


@pytest.fixture
def styles(tmp_path, comfy):
    root = tmp_path / 'custom_censor_style'
    shutil.copytree(EXAMPLE, root / 'ai_remove')
    (root / 'ai_remove' / 'workflow.json').write_text(json.dumps(WORKFLOW))
    (root / 'ai_remove' / 'settings.yml').write_text(
        f"comfy_host: 127.0.0.1\ncomfy_port: {comfy.port}  # fake\ncomfy_workflow: workflow.json\n"
        f"timeout_seconds: 20\n")
    custom_styles.clear_cache()
    yield root
    custom_styles.clear_cache()


def censor_config(root, style=None):
    return {'features_to_censor': ['face'], 'custom_styles_dir': str(root),
            'default_censor_config': {'censor_style': style or {'type': 'custom', 'name': 'ai_remove'}}}


def sample_image():
    rng = np.random.default_rng(1)
    return rng.integers(0, 255, (40, 60, 3), dtype=np.uint8)


POLYGON = [[10, 5], [30, 5], [30, 25], [10, 25]]


# -------------------------------- style.py --------------------------------
def test_python_style_inpaints_only_the_area(styles, comfy):
    parsed = censor_config_from_dict(censor_config(styles))
    style = parsed.features_to_censor['face'].style
    assert censor_style_priority(style) == 0
    image = sample_image()
    original = image.copy()
    box = create_box(0.0, 1.0, style, 'face', '', None, None, False, as_polygon(POLYGON), Shape.DEFAULT, 0.9)
    apply_censor_boxes(image, [box], parsed)

    sent_image, sent_mask = comfy.last('IMAGE'), comfy.last('MASK')
    assert np.array_equal(sent_image, original)  # the whole image
    assert sent_mask.shape == original.shape[:2] and sent_mask[15, 20] == 255 and sent_mask[0, 0] == 0
    assert tuple(image[15, 20]) == COLOR
    outside = np.ones(original.shape[:2], bool)
    outside[5:26, 10:31] = False
    assert np.array_equal(image[outside], original[outside])
    assert comfy.prompts[-1]['prompt']['3']['inputs']['note'] == WORKFLOW['3']['inputs']['note']


def test_python_style_resizes_a_differently_sized_output(styles, comfy):
    comfy.output = 'double'
    parsed = censor_config_from_dict(censor_config(styles))
    image = sample_image()
    box = create_box(0.0, 1.0, parsed.features_to_censor['face'].style, 'face', '', None, None, False,
                     as_polygon(POLYGON), Shape.DEFAULT, 0.9)
    apply_censor_boxes(image, [box], parsed)
    assert tuple(image[15, 20]) == COLOR


def test_python_style_rejects_options_and_a_missing_workflow(styles):
    with pytest.raises(RuntimeError, match='ai_remove has no options'):
        censor_config_from_dict(censor_config(styles, {'type': 'custom', 'name': 'ai_remove', 'comfy_host': 'x'}))
    (styles / 'ai_remove' / 'workflow.json').unlink()
    with pytest.raises(RuntimeError, match="can't read the workflow"):
        censor_config_from_dict(censor_config(styles))


def test_python_style_reports_a_failed_workflow(styles, comfy):
    comfy.fail = True
    parsed = censor_config_from_dict(censor_config(styles))
    box = create_box(0.0, 1.0, parsed.features_to_censor['face'].style, 'face', '', None, None, False,
                     as_polygon(POLYGON), Shape.DEFAULT, 0.9)
    with pytest.raises(RuntimeError, match='ComfyUI workflow failed'):
        apply_censor_boxes(sample_image(), [box], parsed)


# -------------------------------- style.cpp --------------------------------
class CsImage(ctypes.Structure):
    _fields_ = [('data', ctypes.POINTER(ctypes.c_ubyte)), ('width', ctypes.c_int), ('height', ctypes.c_int),
                ('stride', ctypes.c_int), ('channels', ctypes.c_int)]


class CsMask(ctypes.Structure):
    _fields_ = [('data', ctypes.POINTER(ctypes.c_ubyte)), ('width', ctypes.c_int), ('height', ctypes.c_int),
                ('stride', ctypes.c_int)]


class CsContext(ctypes.Structure):
    _fields_ = [('image', ctypes.POINTER(CsImage)), ('x', ctypes.c_int), ('y', ctypes.c_int),
                ('width', ctypes.c_int), ('height', ctypes.c_int), ('polygon', ctypes.POINTER(ctypes.c_int)),
                ('polygon_points', ctypes.c_int), ('label', ctypes.c_char_p), ('score', ctypes.c_float)]


class CsOptions(ctypes.Structure):
    _fields_ = [('count', ctypes.c_int), ('keys', ctypes.POINTER(ctypes.c_char_p)),
                ('values', ctypes.POINTER(ctypes.c_char_p)), ('json', ctypes.c_char_p)]


def ubytes(array):
    return array.ctypes.data_as(ctypes.POINTER(ctypes.c_ubyte))


@pytest.fixture
def plugin(styles, tmp_path, monkeypatch):
    if not (shutil.which('c++') or shutil.which('g++') or shutil.which('clang++')):
        pytest.skip('needs a C++ compiler')
    censor_core = pytest.importorskip('censor_core')
    if not hasattr(censor_core, 'plugin_include_dir'):
        pytest.skip('needs censor_core 2.3 or newer')
    from app import cpp_styles
    monkeypatch.setattr(cpp_styles.constants, 'custom_styles_build_path', tmp_path / 'build')
    cpp_styles.clear_cache()
    path = cpp_styles.build_style(styles, 'ai_remove')
    lib = ctypes.CDLL(str(path))
    lib.cs_priority.restype = ctypes.c_int
    yield lib, path, censor_core
    cpp_styles.clear_cache()


def cpp_censor(lib, image):
    x, y, w, h = 10, 5, 21, 21
    region = np.ascontiguousarray(image[y:y + h, x:x + w])
    mask = np.zeros((h, w), np.uint8)
    cv2.fillPoly(mask, [np.array(POLYGON, np.int32).reshape(-1, 1, 2) - [x, y]], 255)
    whole = CsImage(ubytes(image), image.shape[1], image.shape[0], image.strides[0], 3)
    polygon = (ctypes.c_int * 8)(*[v for point in POLYGON for v in point])
    context = CsContext(ctypes.pointer(whole), x, y, w, h, polygon, 4, b'face', 0.9)
    options = CsOptions(0, None, None, b'{}')
    error = ctypes.create_string_buffer(512)
    rc = lib.cs_censor(ctypes.byref(CsImage(ubytes(region), w, h, region.strides[0], 3)),
                       ctypes.byref(CsMask(ubytes(mask), w, h, w)), ctypes.byref(options), ctypes.byref(context),
                       error, 512)
    return rc, error.value.decode(), region, mask


@pytest.mark.parametrize('output', ['same', 'double', 'rgba', 'gray16'])
def test_cpp_style_inpaints_the_region(plugin, comfy, output):
    lib, _, _ = plugin
    comfy.output = output
    assert lib.cs_priority() == 0
    image = sample_image()
    rc, error, region, mask = cpp_censor(lib, image)
    assert rc == 0, error

    assert np.array_equal(comfy.last('IMAGE'), image)
    sent_mask = comfy.last('MASK')
    assert sent_mask.shape == image.shape[:2] and sent_mask[15, 20] == 255 and sent_mask[0, 0] == 0
    assert np.array_equal(sent_mask[5:26, 10:31], mask)
    expected = COLOR if output != 'gray16' else (cv2.cvtColor(np.uint8([[COLOR]]), cv2.COLOR_BGR2GRAY)[0, 0],) * 3
    assert tuple(region[10, 10]) == tuple(expected)
    assert comfy.prompts[-1]['prompt']['3']['inputs']['note'] == WORKFLOW['3']['inputs']['note']


def test_cpp_style_reports_errors(plugin, comfy, styles):
    lib, _, _ = plugin
    comfy.fail = True
    rc, error, _, _ = cpp_censor(lib, sample_image())
    assert rc != 0 and 'ComfyUI workflow failed' in error
    (styles / 'ai_remove' / 'settings.yml').write_text("comfy_host: https://example.com\n")
    rc, error, _, _ = cpp_censor(lib, sample_image())
    assert rc != 0 and 'only http' in error


def test_cpp_style_validation_in_censor_core(plugin, styles):
    _, path, censor_core = plugin
    style = {'type': 'custom', 'name': 'ai_remove', 'plugin_path': str(path)}
    config = {'features_to_censor': ['face'], 'default_censor_config': {'censor_style': style}}
    censor_core.Job(config=config)
    with pytest.raises(RuntimeError, match='ai_remove has no options'):
        censor_core.Job(config={**config, 'default_censor_config': {'censor_style': {**style, 'x': 1}}})
    (styles / 'ai_remove' / 'workflow.json').write_text(json.dumps({'1': {'_meta': {'title': 'IMAGE'}, 'inputs': {}}}))
    with pytest.raises(RuntimeError, match="no node titled 'MASK'"):
        censor_core.Job(config=config)
