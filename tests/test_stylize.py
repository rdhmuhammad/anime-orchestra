"""TASK-022: stylize a live-action storyboard frame (the generator is a plug-in; the plumbing is tested here)."""

import json
import sys
import textwrap

import cv2
import numpy as np
import pytest

from layered_engine.errors import UserError
from layered_engine.intake.shots import read_shots
from layered_engine.look import stylize


def _shot(project):
    return next(s for s in read_shots(project)["shots"] if s.get("storyboard"))["id"]


def test_sizes_fit_768_and_are_multiples_of_8():
    assert stylize.fit_size(1920, 1080) == (768, 432)
    assert stylize.fit_size(1080, 1920) == (432, 768)
    assert stylize.fit_size(500, 300) == (496, 296)             # never scaled up, only trimmed to a multiple of 8
    for w, h in [(1281, 721), (3000, 777), (640, 480)]:
        fw, fh = stylize.fit_size(w, h)
        assert fw % 8 == 0 and fh % 8 == 0 and max(fw, fh) <= 768


def test_lineart_is_white_lines_on_black():
    img = np.full((200, 200, 3), 200, np.uint8)
    cv2.rectangle(img, (50, 50), (150, 150), (40, 40, 60), -1)
    line = stylize.lineart(img)
    assert line.shape == img.shape and set(np.unique(line)) <= {0, 255}
    assert line[100, 100, 0] == 0 and line[10, 10, 0] == 0                     # flat areas are black
    assert (line[44:58, 50:150, 0] == 255).any()                               # the rectangle's edge is a line


def test_a_generator_without_checkpoint_and_licence_is_refused(proj_copy):
    class Gen:
        name, generative = "gen", True

        def run(self, *a):
            raise AssertionError("must not run")

    with pytest.raises(UserError, match="licence"):
        stylize.stylize_shot(proj_copy, _shot(proj_copy), Gen())
    with pytest.raises(UserError, match="licence"):
        stylize.stylize_shot(proj_copy, _shot(proj_copy), Gen(), checkpoint="some-model")


def test_the_cartoon_stand_in_writes_frame_control_and_a_record(proj_copy):
    res = stylize.stylize_shot(proj_copy, _shot(proj_copy), stylize.CartoonBackend())
    folder = proj_copy / res["folder"]
    assert (folder / "first_frame.png").is_file() and (folder / "control_lineart.png").is_file()
    rec = json.loads((folder / "stylize.json").read_text())
    assert rec["generative"] is False and "not the anime look" in rec["note"]
    out = cv2.imread(str(folder / "first_frame.png"))
    assert out.shape[1] == rec["size"][0] and max(out.shape[:2]) <= 768
    again = stylize.stylize_shot(proj_copy, _shot(proj_copy), stylize.CartoonBackend())
    assert again["folder"].endswith("stylized_v002")


def test_a_command_backend_gets_the_frame_control_and_settings_and_records_the_licence(proj_copy, tmp_path):
    script = tmp_path / "fake_fastsd.py"
    script.write_text(textwrap.dedent("""
        import sys, json, cv2
        inp, control, out, prompt, strength, steps, w, h = sys.argv[1:9]
        img = cv2.imread(inp); ctl = cv2.imread(control)
        assert img.shape[:2] == ctl.shape[:2] == (int(h), int(w)), (img.shape, w, h)
        cv2.imwrite(out, 255 - img)
        open(out + '.args', 'w').write(json.dumps([prompt, strength, steps]))
    """))
    template = f'"{sys.executable}" "{script.as_posix()}" {{input}} {{control}} {{output}} "{{prompt}}" {{strength}} {{steps}} {{width}} {{height}}'
    backend = stylize.CommandBackend(template)
    res = stylize.stylize_shot(proj_copy, _shot(proj_copy), backend, checkpoint="demo-checkpoint", license_text="MIT",
                               license_url="https://example.invalid/license", prompt="a test prompt", strength=0.5, steps=3)
    rec = json.loads((proj_copy / res["folder"] / "stylize.json").read_text())
    assert rec["checkpoint"] == "demo-checkpoint" and rec["license"] == "MIT" and rec["generative"] is True
    assert rec["prompt"] == "a test prompt" and rec["within_budget"] is True and rec["seconds"] >= 0
    src = cv2.imread(str(proj_copy / rec["source"]))
    out = cv2.imread(str(proj_copy / res["folder"] / "first_frame.png"))
    assert out.shape[:2] == (rec["size"][1], rec["size"][0])
    assert not np.array_equal(out, cv2.resize(src, tuple(rec["size"])))          # the generator's output, not a copy


def test_a_failing_or_silent_command_is_a_readable_error(proj_copy, tmp_path):
    fail = tmp_path / "fail.py"
    fail.write_text("import sys\nsys.stderr.write('out of memory')\nsys.exit(3)\n")
    silent = tmp_path / "silent.py"
    silent.write_text("pass\n")
    for script, expect in [(fail, "out of memory"), (silent, "no readable image")]:
        backend = stylize.CommandBackend(f'"{sys.executable}" "{script.as_posix()}" {{output}}')
        with pytest.raises(UserError, match=expect):
            stylize.stylize_shot(proj_copy, _shot(proj_copy), backend, checkpoint="m", license_text="MIT")
    with pytest.raises(UserError, match="cannot run"):
        stylize.stylize_shot(proj_copy, _shot(proj_copy), stylize.CommandBackend("no-such-program-xyz {input}"),
                             checkpoint="m", license_text="MIT")


def test_no_command_says_how_to_set_one_up(monkeypatch):
    monkeypatch.delenv(stylize.ENV_COMMAND, raising=False)
    with pytest.raises(UserError, match="FastSD CPU"):
        stylize.make_backend("fastsd")
    monkeypatch.setenv(stylize.ENV_COMMAND, "tool {input} {output}")
    assert stylize.make_backend("fastsd").template == "tool {input} {output}"


def test_strength_is_validated(proj_copy):
    with pytest.raises(UserError, match="strength"):
        stylize.stylize_frame(np.zeros((64, 64, 3), np.uint8), stylize.CartoonBackend(), strength=0)
