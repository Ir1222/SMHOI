"""The bounded runner reserves shutdown time and preserves a cooperative save."""

import json
import subprocess
import sys
from pathlib import Path


def test_timeout_grace_is_inside_budget_and_allows_save(tmp_path):
    root = Path(__file__).resolve().parents[2]
    saved = tmp_path/'saved.txt'
    code = (
        "import signal,time,sys; from pathlib import Path\n"
        "def stop(*args):\n"
        " time.sleep(.2); Path(sys.argv[1]).write_text('saved'); sys.exit(0)\n"
        "signal.signal(signal.SIGINT,stop)\n"
        "while True: time.sleep(.05)\n"
    )
    result = subprocess.run([
        sys.executable, str(root/'scripts/hoi/validation_command.py'),
        '--root', str(tmp_path), '--label', 'grace', '--budget-seconds', '30',
        '--limit-seconds', '1', '--grace-seconds', '2', '--',
        sys.executable, '-u', '-c', code, str(saved)
    ], capture_output=True, text=True, timeout=15, check=False)
    assert result.returncode == 124, result.stderr
    assert saved.read_text() == 'saved'
    record = json.loads((tmp_path/'grace.json').read_text())
    assert record['returncode'] == 0 and record['timed_out']
    assert record['charged_seconds'] < 30
    assert record['limit_seconds'] + record['grace_seconds'] + 5 <= 30
