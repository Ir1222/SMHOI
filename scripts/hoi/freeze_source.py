"""Save runnable source/configuration snapshots without copying large assets."""

import argparse
import hashlib
import json
import shutil
from pathlib import Path


def freeze(destination):
    root = Path(__file__).resolve().parents[2]
    destination = destination.resolve()
    destination.mkdir(parents=True, exist_ok=False)
    for name in ('src', 'scripts', 'configs', 'tests'):
        shutil.copytree(root / name, destination / name, symlinks=True,
                        ignore=shutil.ignore_patterns('__pycache__', '.pytest_cache', '.artifacts'))
    for name in ('data', 'assets', 'docs', 'outputs', 'logs', '.venv', 'third_party', 'vendor'):
        if (root / name).exists():
            (destination / name).symlink_to(root / name, target_is_directory=True)
    for path in root.iterdir():
        if path.is_file() and (path.suffix in ('.toml', '.lock') or path.name in ('README.md', 'README_HOI.md')):
            shutil.copy2(path, destination / path.name)
    files = {str(p.relative_to(destination)): hashlib.sha256(p.read_bytes()).hexdigest()
             for p in sorted((destination / 'src/supermimic').rglob('*.py'))}
    code_sha = hashlib.sha256(json.dumps(files, sort_keys=True).encode()).hexdigest()
    manifest = {'source_root': str(root), 'snapshot': str(destination), 'code_sha256': code_sha, 'files': files}
    (destination / 'source_manifest.json').write_text(json.dumps(manifest, indent=2) + '\n')
    print(json.dumps({'snapshot': str(destination), 'code_sha256': code_sha}), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('destination', type=Path)
    freeze(parser.parse_args().destination)
