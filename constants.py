import os
from pathlib import Path

from dotenv import load_dotenv

global_min_prob = 0.30
picture_saved_box_version = 2

ptb_hash_len = 4

IMAGE_EXT = (".jpg", ".jpeg", ".png", ".bmp", ".tiff", ".webp", ".avif")
VID_EXT = (".mp4", ".avi", ".gif")

# Where the program is installed. Only files that ship with the program are read from here.
install_dir = Path(__file__).parent.absolute().resolve()

# The instance: all user data and user-editable files (data, configs, models, cache, certs) are relative to the
# working directory, so running from another directory gives a separate instance with the same install.
# CENSORTOOL_HOME overrides it, so the same instance is used wherever the program is run from.
# A .env in the working directory, then one in the instance folder, can set these variables; a variable that is
# already set in the environment is not overridden.
load_dotenv(Path.cwd() / '.env')
instance_dir = Path(os.environ.get('CENSORTOOL_HOME') or Path.cwd()).expanduser().absolute().resolve()
load_dotenv(instance_dir / '.env')

data_root = instance_dir / 'data'
uncensored_path = data_root / 'uncensored'
censored_path = data_root / 'censored'
stickers_root_path = data_root / 'stickers'
# Default custom_styles_dir: CENSORTOOL_CUSTOM_STYLES_DIR (relative to the instance folder) or data/custom_censor_style.
custom_styles_root_path = (instance_dir / Path(os.environ['CENSORTOOL_CUSTOM_STYLES_DIR']).expanduser()
                           if os.environ.get('CENSORTOOL_CUSTOM_STYLES_DIR') else data_root / 'custom_censor_style')
debug_path = data_root / 'debug'
assets_path = install_dir / 'data' / 'assets'  # ships with the program
temp_path = data_root / 'temp'
log_path = data_root / 'logs'

init_screen_image = assets_path / 'init_screen.png'
failed_screen = assets_path / 'failed_screen.png'
app_icon = assets_path / 'app_icon.svg'  # 128 px and up
app_icon_small = assets_path / 'app_icon_small.svg'  # 64 px and below: bolder strokes

cache_root = instance_dir / 'cache'
image_cache_path = cache_root / 'images'
video_cache_path = cache_root / 'videos'
trash_bin_cache_path = cache_root / 'trashbin'
custom_styles_build_path = cache_root / 'custom_styles'  # compiled style.cpp plugins (cpp backend)

model_root = instance_dir / 'models'

certs_path = instance_dir / 'certs'

# Each subdirectory is a profile with a pipeline.yml, censor_config.yml and optionally a config.yml
profiles_path = instance_dir / 'configs'


# includes the RGB debug square color
classes = [
    [ 'exposed_anus',     ( 47,  79,  79), ],  # darkslategray
    [ 'exposed_armpits',  (139,  69,  19), ],  # saddlebrown
    [ 'covered_belly',    (  0, 100,   0), ],  # darkgreen
    [ 'exposed_belly',    (  0,   0, 139), ],  # darkblue
    [ 'covered_buttocks', (255,   0,   0), ],  # red
    [ 'exposed_buttocks', (255, 165,   0), ],  # orange
    [ 'face_femme',       (255, 255,   0), ],  # yellow
    [ 'face_masc',        (199,  21, 133), ],  # mediumvioletred
    [ 'covered_feet',     (  0, 255,   0), ],  # lime
    [ 'exposed_feet',     (  0, 250, 154), ],  # mediumspringgreen
    [ 'covered_breast',   (  0, 255, 255), ],  # aqua
    [ 'exposed_breast',   (  0,   0, 255), ],  # blue
    [ 'covered_vulva',    (216, 191, 216), ],  # thistle
    [ 'exposed_vulva',    (255,   0, 255), ],  # fuchsia
    [ 'exposed_chest',    ( 30, 144, 255), ],  # dodgerblue
    [ 'exposed_penis',    (240, 230, 140), ],  # khaki
    [ 'eyes_femme',       (255, 100, 255)  ],
    [ 'eyes_masc',        (255, 255, 100)  ],
]

bv_ss_timestamp1_name = 'bv_ss_timestamp1_name'
bv_ss_timestamp2_name = 'bv_ss_timestamp2_name'
bv_detect_timestamp1_name = 'bv_detect_timestamp1_name'
bv_detect_timestamp2_name = 'bv_detects_timestamp2_name'

bv_detect_shm_0_name = "bv_detect_shm_0_name"
bv_detect_shm_1_name = "bv_detect_shm_1_name"
bv_detect_shm_2_name = "bv_detect_shm_2_name"
