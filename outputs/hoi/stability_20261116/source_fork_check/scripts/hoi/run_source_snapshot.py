"""Run an immutable source tree while retaining verified physical asset paths."""

import argparse
import hashlib
import runpy
import sys
from pathlib import Path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--source', type=Path, required=True)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument('--module')
    group.add_argument('--script', type=Path)
    args, rest = parser.parse_known_args()
    source = args.source.resolve()
    root = Path(__file__).resolve().parents[2]
    # The physical manifest pins this file and records its original absolute path.
    # Require equal content at both locations before canonicalizing that path.
    relative = Path('src/supermimic/envs/tracking_env_cfg.py')
    digest = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()
    if digest(source / relative) != digest(root / relative):
        raise ValueError('Snapshot physical configuration differs from pinned project file')
    sys.path.insert(0, str(source / 'src'))
    from supermimic.hoi import reference
    reference.REPO = root
    sys.argv = [args.module or str(args.script)] + rest
    if args.module:
        runpy.run_module(args.module, run_name='__main__')
    else:
        runpy.run_path(str(args.script), run_name='__main__')


if __name__ == '__main__':
    main()
