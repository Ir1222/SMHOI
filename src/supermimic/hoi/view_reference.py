"""View the fixed reference motion in a desktop or local browser viewer."""

import argparse
import os
from pathlib import Path
from supermimic.hoi.assets import REFERENCE


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--browser", action="store_true")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--headless", action="store_true")
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--frames", type=int, nargs="+", default=[0, 298, 550, 839])
    parser.add_argument("--video", action="store_true")
    parser.add_argument("--autoplay", action="store_true")
    args = parser.parse_args()
    if args.browser and args.headless:
        parser.error("--browser and --headless are mutually exclusive")
    if args.headless and args.output_dir is None:
        parser.error("--headless requires --output-dir")
    if (args.video or args.output_dir) and not args.headless:
        parser.error("--video and --output-dir require --headless")
    if args.browser or args.headless:
        os.environ.setdefault("MUJOCO_GL", "egl")
    from supermimic.hoi.reference import ReferenceClip
    from supermimic.hoi.reference_viewer import ReferenceScene, render_headless, run_interactive

    scene = ReferenceScene(ReferenceClip(REFERENCE), display_only=True)
    print(scene.status_text(), flush=True)
    if args.browser:
        from supermimic.hoi.reference_browser import run_browser

        run_browser(scene, args.port)
    elif args.headless:
        print(render_headless(scene, args.output_dir, args.frames, video=args.video))
    else:
        run_interactive(scene, autoplay=args.autoplay)


if __name__ == "__main__":
    main()
