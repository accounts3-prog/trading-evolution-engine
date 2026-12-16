"""One engine per bot, and the start scripts must retry only connection problems."""
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from engine.single_instance import AlreadyRunning, hold_lock

ROOT = Path(__file__).resolve().parents[1]


def test_lock_blocks_a_second_copy_and_is_released_when_the_process_dies(tmp_path):
    path = tmp_path / "engine.lock"
    code = ("import sys, pathlib; from engine.single_instance import hold_lock; "
            "h = hold_lock(pathlib.Path(sys.argv[1])); print('held', flush=True); sys.stdin.read()")
    p = subprocess.Popen([sys.executable, "-c", code, str(path)], cwd=ROOT, stdin=subprocess.PIPE,
                         stdout=subprocess.PIPE, text=True)
    assert p.stdout.readline().strip() == "held"
    with pytest.raises(AlreadyRunning):
        hold_lock(path)
    p.kill()
    p.wait()
    hold_lock(path).close()


def test_run_refuses_when_already_running(monkeypatch, tmp_path, capsys):
    import main
    monkeypatch.setattr(main, "DATA_DIR", tmp_path)
    monkeypatch.setattr(main, "_db", lambda *a: pytest.fail("a second copy must not touch the database"))
    held = hold_lock(tmp_path / "engine.lock")
    assert main.main(["run"]) == 4
    assert "already running" in capsys.readouterr().out
    held.close()


@pytest.mark.skipif(os.name != "nt", reason="Windows scripts")
@pytest.mark.parametrize("codes, starts", [([3, 3, 0], 3), ([2], 1), ([4], 1), ([0], 1)])
def test_start_script_retries_only_connection_problems(tmp_path, codes, starts):
    scripts = tmp_path / "scripts"
    scripts.mkdir()
    text = (ROOT / "scripts" / "start_bot_when_online.bat").read_text()
    assert "ping -n 61" in text
    (scripts / "start_bot_when_online.bat").write_text(text.replace("ping -n 61", "ping -n 1"))
    (tmp_path / "codes.txt").write_text("\n".join(map(str, codes)))
    (tmp_path / "fake.py").write_text(
        "import os,pathlib,sys\nb=pathlib.Path(__file__).parent\nc=(b/'codes.txt').read_text().split()\n"
        "n=len((b/'n').read_text()) if (b/'n').exists() else 0\n(b/'n').write_text('x'*(n+1))\n"
        "assert os.environ['TEE_MARKET']=='crypto'\nsys.exit(int(c[n]))\n")
    (scripts / "start_engine.bat").write_text(f'@echo off\n"{sys.executable}" "{tmp_path / "fake.py"}"\nexit /b %ERRORLEVEL%\n')
    subprocess.run([shutil.which("cmd"), "/c", str(scripts / "start_bot_when_online.bat"), "crypto"], timeout=60,
                   check=False, capture_output=True)
    assert len((tmp_path / "n").read_text()) == starts
