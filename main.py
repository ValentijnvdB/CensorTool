import argparse
import sys
import time
from pathlib import Path
from typing import Literal

from loguru import logger, _defaults

import constants
import init
from app import init_app
from app.config import ProfileError
from app.progress import FORMATS as PROGRESS_FORMATS, stop_with_gui


def format_time(total_ms: float) -> str:
    # Convert total_ms to hours, minutes, seconds, and milliseconds
    hours = int(total_ms // 3600000)
    remaining_ms = total_ms % 3600000
    minutes = int(remaining_ms // 60000)
    remaining_ms = remaining_ms % 60000
    seconds = int(remaining_ms // 1000)
    milliseconds = int(remaining_ms % 1000)

    time_str = ""
    if hours > 0:
        time_str += f"{hours} hour{'s' if hours != 1 else ''}, "
    if minutes > 0:
        time_str += f"{minutes} min, "
    if seconds > 0 or not time_str:
        time_str += f"{seconds} sec, "
    if milliseconds > 0 or not time_str:
        time_str += f"{milliseconds} ms"

    # Remove trailing comma and space if any
    if time_str.endswith(', '):
        time_str = time_str[:-2]
    return time_str


def is_image(file: Path) -> bool:
    return file.suffix in constants.IMAGE_EXT

def is_video(file: Path) -> bool:
    return file.suffix in constants.VID_EXT


def parse_input_path(input_path: Path, recursive: bool) -> dict[Literal['imgs', 'videos'], list[Path]]:
    """
    Checks the input_path, if it is a file return a list with that file.
    Otherwise, return all files with the correct extension.
    """
    logger.info(f"Using input path: '{input_path}'")

    if input_path is None:
        raise ValueError("Input path is required!")
    if not input_path.exists():
        raise ValueError(f"Input path '{input_path}' does not exist!")

    files: dict[Literal['imgs', 'videos'], list[Path]] = {
        'imgs': [],
        'videos': []
    }
    if input_path.is_dir():
        glob_arg = "**/*" if recursive else "*"
        for f in input_path.glob(glob_arg):
            if not f.is_file(): continue
            if is_image(f):
                files['imgs'].append(f)
            elif is_video(f):
                files['videos'].append(f)

    else:
        if is_image(input_path):
            files['imgs'].append(input_path)
        elif is_video(input_path):
            files['videos'].append(input_path)

    total_files = len(files['imgs']) + len(files['videos'])
    if total_files == 0:
        raise ValueError(f"No input files in '{input_path}'.")

    logger.info(f"Found {total_files} input files ({len(files['imgs'])} images and {len(files['videos'])} videos).")
    return files


def censor_files(input_path: Path, output_path: Path, recursive: bool, skip_videos: bool = False,
                 progress_format: str = 'bar', **kwargs):
    """Censor the images and videos (and GIFs) in input_path. skip_videos: censor only the images."""
    from app.image import censor_images
    from app.progress import Progress
    from app.video import censor_videos

    if skip_videos and input_path is not None and input_path.is_file() and is_video(input_path):
        logger.warning(f"'{input_path}' is a video or GIF, which --skip-videos skips: nothing to censor.")
        return

    try:
        input_files = parse_input_path(input_path, recursive)
    except Exception as e:
        logger.error(e)
        if progress_format == 'json':
            sys.exit(1)  # a program reading the progress must not mistake this for an empty run
        return

    if skip_videos and input_files['videos']:
        logger.info(f"Skipping {len(input_files['videos'])} videos and GIFs (--skip-videos).")
        input_files['videos'] = []
        if not input_files['imgs']:
            logger.info(f"No images in '{input_path}', nothing to censor.")
            return

    start_time = time.perf_counter_ns()
    images = input_files['imgs']
    videos = input_files['videos']
    progress = Progress(enabled=progress_format == 'json')
    progress.start(len(images), len(videos))
    kwargs['progress'] = progress

    if len(images) > 0:
        logger.info("Censoring images...")
        censor_images(input_files['imgs'], output_path, **kwargs)
        logger.info(f"Done with images.")
    if len(videos) > 0:
        logger.info("Censoring videos...")
        censor_videos(input_files['videos'], output_path, **kwargs)
        logger.info("Done with videos.")
    progress.done()

    stop_time = time.perf_counter_ns()
    total_ms = (stop_time - start_time) / 1000000
    time_str = format_time(total_ms)
    logger.info(f"Took {time_str} to censor {len(images) + len(videos)} files.")


def start_live_censor(device_id: int, use_vcam: bool, vcam_width: int, vcam_height, vcam_fps:int, censor_config: Path|str):
    from app.live import start_live_censor
    start_live_censor(device_id, use_vcam, vcam_width, vcam_height, vcam_fps, censor_config)


def start_overlay_censor(window_ids: list[int] | None, censor_config: Path | str, command: list[str] | None,
                         curtain: bool, auto: list[str] | None, focused: float | None = None,
                         control: bool = False):
    from app.live.overlay import start_overlay_censor
    try:
        start_overlay_censor(window_ids, censor_config, command=command, curtain=curtain, auto=auto,
                             focused=focused, control=control)
    except (RuntimeError, ValueError) as e:
        logger.error(str(e))
        sys.exit(1)


def window_id_arg(value: str) -> int:
    """An X11 window id, in hex (0x...) or decimal."""
    try:
        return int(value, 0)
    except ValueError:
        raise argparse.ArgumentTypeError(f"not a window id: {value!r} (use e.g. 0x3a00007)") from None


def delay_arg(value: str) -> float:
    """A delay in seconds, 0 or more."""
    try:
        seconds = float(value)
    except ValueError:
        seconds = -1
    if not seconds >= 0 or seconds == float('inf'):
        raise argparse.ArgumentTypeError(f"not a delay in seconds: {value!r}")
    return seconds


def modes_arg(value: str) -> tuple[str, ...]:
    """A comma separated list of modes for validate --only."""
    from validate import MODES
    modes = tuple(dict.fromkeys(m.strip() for m in value.split(',') if m.strip()))
    unknown = [m for m in modes if m not in MODES]
    if unknown or not modes:
        raise argparse.ArgumentTypeError(f"unknown mode(s) {', '.join(unknown) or value!r}; "
                                         f"choose from {', '.join(MODES)}")
    return modes


def setup_logging(debug: bool):
    # Remove the default stderr handler
    logger.remove()
    log_format = "{time} | {level} | {message}"

    # Console handler - level depends on debug flag
    console_level = "DEBUG" if debug else "INFO"
    logger.add(sys.stderr, level=console_level, format=_defaults.LOGURU_FORMAT)

    # File handler - always logs DEBUG
    logger.add(constants.log_path / 'log.txt', format=log_format, level='DEBUG', rotation='10 MB')


def run_validate(args, argv: list[str]):
    """The validate mode. It loads the profile itself, so a broken profile is reported instead of stopping it."""
    import validate
    setup_logging(args.debug)
    init.init_dirs(Path(args.input), Path(args.output))
    if args.all_profiles:
        sys.exit(validate.validate_all_profiles(argv))
    profile = args.profile if args.profile is not None else select_profile()
    sys.exit(validate.validate_install(
        profile=profile, modes=args.only or validate.MODES, quick=args.quick,
        config_file=args.config, censor_config_file=args.censor_config, pipeline_file=args.pipeline,
        camera=max(args.device, 0), host=args.host, port=args.port, use_ssl=args.ssl,
        ssl_cert=args.ssl_cert, ssl_key=args.ssl_key))


def split_command(argv: list[str]) -> tuple[list[str], list[str] | None]:
    """Split the arguments at the first '--': (CensorTool's arguments, the command after it or None)."""
    if '--' not in argv:
        return argv, None
    index = argv.index('--')
    return argv[:index], argv[index + 1:]


def serve_http(host, port, ssl_file, ssl_key, use_ssl, debug):
    from server import http_server
    http_server.start_server(host=host, port=port, use_https=use_ssl, cert_file=ssl_file, key_file=ssl_key, debug=debug)


def select_profile() -> str:
    """
    Let the user pick a profile in the terminal. A single profile is used without asking.
    Returns None when there is nothing to pick from or no terminal to ask in: the first profile alphabetically is
    then used (with a warning).
    """
    from app.config import list_profiles
    from utils import cli_select

    profiles = list_profiles()
    if len(profiles) == 1:
        return profiles[0]
    if not profiles or not cli_select.is_interactive():
        return None

    try:
        return cli_select.select("Select a profile:", profiles)
    except KeyboardInterrupt:
        sys.exit(130)


GET_TARGETS = ('labels', 'label_models', 'profiles', 'censor_styles', 'censor_config', 'config', 'pipeline')
GET_FILE_TARGETS = ('censor_config', 'config', 'pipeline')


def print_profiles():
    """Print the names of the profiles in the configs directory, one per line after a header line."""
    from app.config import list_profiles
    print('ALL PROFILES:')
    print('\n'.join(list_profiles()), flush=True)


def print_config_file(target: str, profile: str | None, config_file: str | None, censor_config_file: str | None,
                      pipeline_file: str | None):
    """Print the contents of one of the profile's config files (or the file given to override it), as is."""
    from app.config import resolve_profile_files
    config_path, censor_config_path, pipeline_path = resolve_profile_files(
        profile, config_file=config_file, censor_config_file=censor_config_file, pipeline_file=pipeline_file)
    path = {'config': config_path, 'censor_config': censor_config_path, 'pipeline': pipeline_path}[target]
    sys.stdout.write(path.read_text())
    sys.stdout.flush()


def print_censor_styles(profile: str | None, censor_config_file: str | None, pipeline_file: str | None):
    """Print the censor styles the profile's backend can use, as written in a censor config, one per line after a
    header line. Custom styles that only the other backend can run are mentioned on stderr."""
    from app.config import list_censor_styles, resolve_profile_files
    _, censor_config_path, pipeline_path = resolve_profile_files(
        profile, censor_config_file=censor_config_file, pipeline_file=pipeline_file)
    styles, unusable = list_censor_styles(pipeline_path, censor_config_path)
    print('ALL CENSOR STYLES:')
    print('\n'.join(styles), flush=True)
    if unusable:
        print(f"Not available with this profile's backend (they only have the other backend's file: style.py for "
              f"python, style.cpp for cpp): {'; '.join(unusable)}", file=sys.stderr, flush=True)


def print_labels(as_json: bool = False):
    """Print every label the profile's models can produce (the labels usable in censor_config.yml), one per line
    after a header line. as_json (get label_models): one JSON object instead, label -> {"model": the model that
    produces it, "segmentation": whether it has outlines, so it can be a clip_to target or use shape mask}."""
    import json
    import os
    from app.config import make_image_pipeline

    # Loading the models prints to stdout (also from the C++ backend): send it to stderr so stdout holds only labels.
    sys.stdout.flush()
    stdout_fd = os.dup(1)
    os.dup2(2, 1)
    try:
        pipeline = make_image_pipeline(max_workers=1)
    finally:
        sys.stdout.flush()
        os.dup2(stdout_fd, 1)
        os.close(stdout_fd)
    if as_json:
        labels = pipeline.labels
        print(json.dumps({label: {'model': model, 'segmentation': bool(pipeline.graph.stage(model).polygons)}
                          for label, model in sorted(labels.items())}), flush=True)
        return
    print('ALL VALID LABELS:')
    print('\n'.join(sorted(pipeline.labels)), flush=True)


def get_mode_overview():
    return (
        "'file': censor images and videos from file. "
        "'live': real time censoring. "
        "'webcam': real time webcam censoring. "
        "'overlay': censor windows in place (Linux/X11; Windows untested). "
        "'http': start the http server. "
        "'ui' (or 'gui'): open the GUI (needs requirements-ui.txt); the default when no mode is given. "
        "'init': create the data folders. "
        "'validate': check which modes work on this machine. "
        "'get': print something and exit: 'get labels' (the labels of the profile's models, usable in the censor "
        "config), 'get label_models' (the same as JSON, with the model of each label and whether it is a "
        "segmentation label), 'get profiles' (the available profiles), 'get censor_styles' (the censor styles the profile's "
        "backend can use, custom ones as 'custom, <name>'), or 'get censor_config', 'get config' or 'get pipeline' "
        "(the contents of the profile's censor_config.yml, config.yml or pipeline.yml)."
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", nargs='?', default='gui',
                        help=f"The mode to use; without one the GUI opens. {get_mode_overview()}")
    parser.add_argument("target", nargs='?', default=None, metavar='WHAT',
                        help=f"For get mode: what to print, one of {', '.join(GET_TARGETS)}.")
    parser.add_argument('-i', '--input', default=constants.uncensored_path, help='Path to input file or directory.')
    parser.add_argument('-o', '--output', default=constants.censored_path, help='Path to output directory.')

    parser.add_argument('-p', '--profile', default=None,
                        help="Config profile: a name of a directory in './configs/' or a path to a profile directory. "
                             "If not given, you are asked to select one (or the first one alphabetically is used when not run in a terminal).")
    parser.add_argument('--config', default=None, help="Path to the main config file. Overrides the profile's one.")
    parser.add_argument('-cc', '--censor-config', default=None,
                        help="Path to the censor config file. Overrides the profile's one.")
    parser.add_argument('-pl', '--pipeline', default=None,
                        help="Path to the pipeline config file (the backend and the models it loads). "
                             "Overrides the profile's one.")

    # live & webcam mode
    lw_parser = parser.add_argument_group(title='Live & Webcam arguments')
    lw_parser.add_argument('--device', default=-1, type=int, help='Device to use (only used for live webcam censor).')
    lw_parser.add_argument('--vcam', action='store_true', help='Whether to output to a virtual camera or not.')
    lw_parser.add_argument('--vcam-w', default=1920, type=int, help='Virtual camera width.')
    lw_parser.add_argument('--vcam-h', default=1080, type=int, help='Virtual camera height.')
    lw_parser.add_argument('--vcam-fps', default=10, type=int, help='Virtual camera target fps.')

    # overlay mode
    overlay_parser = parser.add_argument_group(title='Overlay arguments')
    overlay_parser.add_argument('--window', default=None, type=window_id_arg, action='append',
                                help='Id of a window to censor (X11: from xwininfo or wmctrl -l; Windows: HWND); repeat it '
                                     'for more windows. If not given, you click the window.')
    overlay_parser.add_argument('--auto', nargs='*', action='extend', default=None, metavar='PROGRAM',
                                help='Auto mode: censor every window of the programs in overlay_auto_programs '
                                     '(config.yml) and of the programs given here (e.g. --auto celluloid mpv).')
    overlay_parser.add_argument('--focused', nargs='?', const=0.0, default=None, type=delay_arg, metavar='SECONDS',
                                help='Censor the window that has the focus, after waiting SECONDS (default 0). For '
                                     'starting overlay mode from a shortcut or another program.')
    # internal: commands on stdin and the windows reported on stdout, for the GUI (app/live/overlay_control.py)
    overlay_parser.add_argument('--overlay-control', action='store_true', help=argparse.SUPPRESS)
    overlay_parser.add_argument('--curtain', action='store_true',
                                help='With a command after --: cover the screens while the program starts, so its '
                                     'window is never visible uncensored.')

    # flags
    flags_parser = parser.add_argument_group(title='General flags')
    flags_parser.add_argument('--override-cache', action='store_true', help='Recompute features by overriding the cache.')
    flags_parser.add_argument('--skip-existing', action='store_true',
                        help='Whether to skip files that already exist in the output directory.')
    flags_parser.add_argument('--skip-videos', action='store_true',
                        help='File mode: censor only the images, skip videos and GIFs.')
    flags_parser.add_argument('--only-analyze', action='store_true',
                        help='Whether to only analyze the images and videos (does not apply censoring).')
    flags_parser.add_argument("-r", "--recursive", action='store_true', help="Recursively censor all files subdirectories of the input directory.")
    flags_parser.add_argument('--debug', action='store_true', help='Whether to enable debug mode.')
    flags_parser.add_argument('--ui', '--gui', dest='ui', action='store_true',
                              help="Live, webcam, overlay and http: also open the GUI's censor config window, to "
                                   "change what is censored while the mode runs. The mode uses the GUI's censor "
                                   "config of the profile (configs/_gui/<profile>/censor_config.yml), so it cannot be "
                                   "combined with --censor-config. Needs requirements-ui.txt.")
    # internal: 'ui --censor-window <pid>' is the censor config window of a mode started with --ui
    flags_parser.add_argument('--censor-window', type=int, default=None, help=argparse.SUPPRESS)
    flags_parser.add_argument('--censor-window-no-tray', action='store_true', help=argparse.SUPPRESS)
    flags_parser.add_argument('--progress', default='bar', choices=PROGRESS_FORMATS,
                              help="File mode: 'bar' shows a progress bar, 'json' prints one machine-readable line "
                                   "per finished file instead (for programs that run CensorTool, see "
                                   "app/progress.py).")

    # server arguments
    server_parser = parser.add_argument_group(title='Server arguments')
    server_parser.add_argument('--ssl', action='store_true', help='Whether to enable https.')
    server_parser.add_argument('--port', default=8443, type=int, help='Port to run the server on.')
    server_parser.add_argument('--host', default='localhost', type=str, help='Host to run the server on.')
    server_parser.add_argument('--ssl-cert', default=str(constants.certs_path / 'cert.pem'), type=str,
                               help='Path to certificate file.')
    server_parser.add_argument('--ssl-key', default=str(constants.certs_path / 'key.pem'), type=str,
                               help='Path to key file.')

    # validate mode
    validate_parser = parser.add_argument_group(title='Validate arguments')
    validate_parser.add_argument('--only', default=None, type=modes_arg, metavar='MODES',
                                 help="Only check these modes, comma separated: file, live, webcam, overlay, http "
                                      "(the profile, models and pipeline are always checked).")
    validate_parser.add_argument('--quick', action='store_true',
                                 help='Skip the slow checks (videos, GIFs and starting the HTTP server).')
    validate_parser.add_argument('--all-profiles', action='store_true',
                                 help='Check every profile in configs/ instead of one.')

    parser.usage = '%(prog)s [mode [WHAT]] [options] [-- command ...]'
    parser.epilog = ("overlay mode: everything after -- is a program to start and censor, e.g. "
                     "'python main.py overlay -- celluloid --new-window video.mp4'.")
    argv, command = split_command(sys.argv[1:])
    args = parser.parse_args(argv)
    stop_with_gui()
    if command is not None:
        if args.mode != 'overlay':
            parser.error("a command after -- can only be used with overlay mode")
        if not command:
            parser.error("no command after --")
        if args.window is not None:
            parser.error("use either --window or a command after --, not both")
        if args.focused is not None:
            parser.error("use either --focused or a command after --, not both")
    elif args.curtain:
        parser.error("--curtain needs a command after --")
    if args.overlay_control and args.mode != 'overlay':
        parser.error("--overlay-control can only be used with overlay mode")
    if args.auto is not None and args.mode != 'overlay':
        parser.error("--auto can only be used with overlay mode")
    if args.focused is not None:
        if args.mode != 'overlay':
            parser.error("--focused can only be used with overlay mode")
        if args.window is not None:
            parser.error("use either --window or --focused, not both")
    if args.mode != 'validate' and (args.only is not None or args.quick or args.all_profiles):
        parser.error("--only, --quick and --all-profiles can only be used with validate mode")
    if args.all_profiles and args.profile is not None:
        parser.error("use either --profile or --all-profiles, not both")

    if args.mode == 'get':
        if args.target not in GET_TARGETS:
            parser.error(f"get mode needs what to get: one of {', '.join(GET_TARGETS)}")
    elif args.target is not None:
        parser.error(f"unexpected argument {args.target!r} (only get mode takes one)")

    if args.ui:
        from gui import companion
        if args.mode not in companion.UI_MODES:
            parser.error("--ui can only be used with live, webcam, overlay and http mode")
        if args.censor_config is not None:
            parser.error("--ui edits the GUI's censor config of the profile, so it cannot be combined with "
                         "--censor-config. Leave out one of them.")
        problem = companion.missing_requirements()
        if problem:
            parser.error(problem)
    if args.censor_window is not None and args.mode not in ('ui', 'gui'):
        parser.error("--censor-window is only used by the GUI")

    if args.mode == 'validate':
        run_validate(args, argv)

    if args.mode == 'get' and args.target == 'profiles':
        print_profiles()
        return

    if args.mode in ('ui', 'gui'):
        # the GUI runs every mode in its own process; it does not load a profile itself
        from gui.app import run
        sys.exit(run(args.profile, censor_window_for=args.censor_window, tray=not args.censor_window_no_tray))

    # Initialize the censor app
    profile = args.profile if args.profile is not None else select_profile()

    ui_window = None
    if args.ui:
        from gui import companion
        try:
            profile = companion.profile_name(profile)
            args.censor_config = str(companion.prepare_censor_config(profile))
        except (ProfileError, ValueError, OSError) as e:
            parser.error(str(e))

    if args.mode == 'get' and args.target == 'censor_styles':
        try:
            print_censor_styles(profile, args.censor_config, args.pipeline)
        except (ProfileError, ValueError) as e:
            parser.error(str(e))
        return

    if args.mode == 'get' and args.target in GET_FILE_TARGETS:
        try:
            print_config_file(args.target, profile, args.config, args.censor_config, args.pipeline)
        except ProfileError as e:
            parser.error(str(e))
        return

    try:
        init_app(profile=profile, config_file=args.config, default_censor_config=args.censor_config,
                 pipeline_file=args.pipeline, debug=args.debug)
    except ProfileError as e:
        parser.error(str(e))

    setup_logging(args.debug)

    if args.mode == 'get':
        print_labels(as_json=args.target == 'label_models')
        return

    input_path = Path(args.input)
    output_path = Path(args.output)

    init.init_dirs(input_path, output_path)

    if args.ui:
        logger.info(f"Using the GUI's censor config: {args.censor_config}")
        # overlay mode has its own tray icon, with 'Open censor config'
        ui_window = companion.start_window(profile, tray=args.mode != 'overlay')
    try:
        run_mode(args, input_path, output_path, command)
    finally:
        if ui_window is not None:
            companion.stop_window(ui_window)

    logger.info("Done")


def run_mode(args, input_path: Path, output_path: Path, command: list[str] | None) -> None:
    ############ Start the correct mode ############
    if args.mode in ['init']:
        pass  # already created all dirs above

    elif args.mode in ['live']:
        if args.device != -1:
            logger.warning(f"Device id was given, but is not used with live mode. Using 'webcam' mode if you want to censor a camera.")
        start_live_censor(
            device_id=-1,
            use_vcam=args.vcam,
            vcam_width=args.vcam_w,
            vcam_height=args.vcam_h,
            vcam_fps=args.vcam_fps,
            censor_config=args.censor_config
        )

    elif args.mode in ['webcam']:
        if args.device == -1:
            logger.warning(f"No device id provided, using default (0).")
        start_live_censor(
            device_id=max(args.device, 0),
            use_vcam=args.vcam,
            vcam_width=args.vcam_w,
            vcam_height=args.vcam_h,
            vcam_fps=args.vcam_fps,
            censor_config=args.censor_config
        )

    elif args.mode in ['overlay']:
        start_overlay_censor(window_ids=args.window, censor_config=args.censor_config, command=command,
                             curtain=args.curtain, auto=args.auto, focused=args.focused,
                             control=args.overlay_control)

    elif args.mode in ['f', 'file', 'files']:
        censor_files(
            input_path, output_path,
            recursive=args.recursive,
            skip_videos=args.skip_videos,
            override_cache=args.override_cache,
            skip_existing=args.skip_existing,
            only_analyze=args.only_analyze,
            censor_config=args.censor_config,
            progress_format=args.progress,
        )

    elif args.mode in ['http', 'https']:
        serve_http(args.host, args.port, args.ssl_cert, args.ssl_key, args.ssl, args.debug)

    elif args.mode == 'preview':  # internal: the GUI's preview (app/preview.py), commands on stdin
        from app.preview import run_preview
        run_preview(args.censor_config)

    else:
        raise ValueError(f'Unknown mode: {args.mode}')


if __name__ == '__main__':
    main()



