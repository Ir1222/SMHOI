"""The bounded runner reserves shutdown time and preserves a cooperative save."""

import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

import pytest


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


@pytest.mark.parametrize("stop_signal", [signal.SIGTERM, signal.SIGINT, signal.SIGHUP])
def test_monitor_signal_saves_child_and_accounts_budget(tmp_path, stop_signal):
    root = Path(__file__).resolve().parents[2]
    ready, saved = tmp_path / "ready", tmp_path / "saved"
    code = (
        "import signal,time,sys; from pathlib import Path\n"
        "def stop(*args):\n"
        " time.sleep(.2); Path(sys.argv[2]).write_text('saved'); sys.exit(0)\n"
        "signal.signal(signal.SIGINT,stop)\n"
        "Path(sys.argv[1]).write_text('ready')\n"
        "while True: time.sleep(.05)\n"
    )
    command = [
        sys.executable, str(root / "scripts/hoi/validation_command.py"),
        "--root", str(tmp_path), "--label", "signal", "--budget-seconds", "30",
        "--limit-seconds", "20", "--grace-seconds", "2", "--",
        sys.executable, "-u", "-c", code, str(ready), str(saved),
    ]
    with subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                          text=True) as monitor:
        deadline = time.monotonic() + 10
        while not ready.exists() and time.monotonic() < deadline:
            assert monitor.poll() is None
            time.sleep(.02)
        assert ready.exists()
        monitor.send_signal(stop_signal)
        output, error = monitor.communicate(timeout=10)
        assert monitor.returncode == 128 + stop_signal, (output, error)
    assert saved.read_text() == "saved"
    record = json.loads((tmp_path / "signal.json").read_text())
    entries = [json.loads(x) for x in (tmp_path / "autoresearch.jsonl").read_text().splitlines()]
    assert len(entries) == 1 and entries[0]["charged_seconds"] == record["charged_seconds"]
    assert record["stop_signal"] == stop_signal
    assert record["returncode"] == 0 and not record["timed_out"]
    assert 0 < record["charged_seconds"] < 30
    with pytest.raises(ProcessLookupError):
        os.kill(record["child_pid"], 0)


def test_monitor_sigkill_stops_child_and_blocks_unaccounted_relaunch(tmp_path):
    root = Path(__file__).resolve().parents[2]
    ready, saved = tmp_path / "ready", tmp_path / "saved"
    code = (
        "import signal,time,sys; from pathlib import Path\n"
        "def stop(*args):\n"
        " time.sleep(.2); Path(sys.argv[2]).write_text('saved'); sys.exit(0)\n"
        "signal.signal(signal.SIGINT,stop)\n"
        "Path(sys.argv[1]).write_text('ready')\n"
        "while True: time.sleep(.05)\n"
    )
    command = [sys.executable, str(root / "scripts/hoi/validation_command.py"),
               "--root", str(tmp_path), "--label", "killed", "--budget-seconds", "30",
               "--limit-seconds", "20", "--grace-seconds", "2", "--"]
    with subprocess.Popen(command + [sys.executable, "-u", "-c", code, str(ready), str(saved)],
                          stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True) as monitor:
        deadline = time.monotonic() + 10
        while not ready.exists() and time.monotonic() < deadline:
            assert monitor.poll() is None
            time.sleep(.02)
        assert ready.exists()
        monitor.kill()
        monitor.communicate(timeout=10)
        assert monitor.returncode == -signal.SIGKILL
    deadline = time.monotonic() + 5
    while not saved.exists() and time.monotonic() < deadline:
        time.sleep(.02)
    assert saved.read_text() == "saved"
    record = json.loads((tmp_path / "killed.json").read_text())
    assert record["parent_exit_signal"] == signal.SIGINT
    assert "charged_seconds" not in record  # SIGKILL cannot run Python cleanup.
    command[command.index("killed")] = "next"
    result = subprocess.run(command + [sys.executable, "-c", "print('unexpected-child')"],
                            capture_output=True, text=True, timeout=10, check=False)
    assert result.returncode != 0 and "Unaccounted previous GPU command" in result.stderr
    assert not (tmp_path / "next.json").exists()
