import subprocess
import sys

from layered_engine import __version__
from layered_engine.cli import main


def test_help_lists_commands(capsys):
    assert main([]) == 0
    out = capsys.readouterr().out
    for cmd in ("workspace", "project", "synth", "intake"):
        assert cmd in out


def test_module_entry_point_version():
    res = subprocess.run([sys.executable, "-m", "layered_engine", "--version"], capture_output=True, text=True)
    assert res.returncode == 0 and __version__ in res.stdout


def test_user_error_is_clean(capsys):
    assert main(["workspace", "show"]) == 2
    assert "lve workspace init" in capsys.readouterr().err
