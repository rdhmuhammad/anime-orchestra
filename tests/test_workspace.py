import json
import os
import stat

import pytest

from layered_engine import project, workspace
from layered_engine.errors import UserError


def test_init_creates_layout_and_pointer(tmp_path):
    root = workspace.init_workspace(tmp_path / "AnimeEngine")
    cfg = json.loads((root / "config.json").read_text())
    assert cfg["fps"] == 24 and cfg["gui_port"] == 7860
    for d in ("models", "libraries", "projects"):
        assert (root / d).is_dir()
    assert workspace.resolve_workspace() == root


def test_init_keeps_existing_config(tmp_path):
    root = workspace.init_workspace(tmp_path / "w")
    cfg = json.loads((root / "config.json").read_text())
    cfg["fps"] = 12
    (root / "config.json").write_text(json.dumps(cfg))
    workspace.init_workspace(root)
    assert workspace.load_config(root)["fps"] == 12


def test_env_overrides_pointer(tmp_path, monkeypatch):
    a = workspace.init_workspace(tmp_path / "a")
    b = workspace.init_workspace(tmp_path / "b")
    assert workspace.resolve_workspace() == b
    monkeypatch.setenv(workspace.ENV_WORKSPACE, str(a))
    assert workspace.resolve_workspace() == a


def test_missing_workspace_is_user_error():
    with pytest.raises(UserError, match="workspace init"):
        workspace.resolve_workspace()


def test_create_project(ws, tmp_path):
    video = tmp_path / "ref.mp4"
    video.write_bytes(b"not really a video")
    pdir = project.create_project(video, "station-goodbye", date="2026-12-14")
    assert pdir == ws / "projects" / "2026-12-14_station-goodbye"
    for sub in ("source", "intake", "shots", "output"):
        assert (pdir / sub).is_dir()
    data = project.load_project(pdir)
    assert data["fps"] == 24
    assert data["chunk_budget"] == {"max_frames": 720, "max_shots": 8, "split_overlap_frames": 12}
    assert data["source"]["sha256"] == project.sha256_file(video)
    src = pdir / "source" / "ref.mp4"
    assert not os.stat(src).st_mode & stat.S_IWRITE, "source copy must be read-only"
    hist = project.read_history(pdir)
    assert hist[0]["event"] == "project_created"
    assert hist[0]["inputs_hash"] == f"sha256:{data['source']['sha256']}"


def test_history_is_append_only(ws, tmp_path):
    video = tmp_path / "ref.mp4"
    video.write_bytes(b"x")
    pdir = project.create_project(video, "p")
    first = (pdir / "history.jsonl").read_text()
    project.append_event(pdir, "gate_0", note="approved")
    text = (pdir / "history.jsonl").read_text()
    assert text.startswith(first)
    assert [e["event"] for e in project.read_history(pdir)] == ["project_created", "gate_0"]


@pytest.mark.parametrize("bad", ["Station", "a_b", "a b", "-a", ""])
def test_project_name_must_be_slug(ws, tmp_path, bad):
    video = tmp_path / "ref.mp4"
    video.write_bytes(b"x")
    with pytest.raises(UserError):
        project.create_project(video, bad)


def test_duplicate_project_rejected(ws, tmp_path):
    video = tmp_path / "ref.mp4"
    video.write_bytes(b"x")
    project.create_project(video, "p", date="2026-12-14")
    with pytest.raises(UserError, match="already exists"):
        project.create_project(video, "p", date="2026-12-14")


def test_resolve_project_by_name(ws, tmp_path):
    video = tmp_path / "ref.mp4"
    video.write_bytes(b"x")
    pdir = project.create_project(video, "p", date="2026-12-14")
    assert project.resolve_project("2026-12-14_p") == pdir
    assert project.resolve_project(pdir) == pdir
