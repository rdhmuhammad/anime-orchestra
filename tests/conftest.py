import shutil

import numpy as np
import pytest

from layered_engine import workspace
from layered_engine.project import create_project
from layered_engine.testing import synth


@pytest.fixture(scope="session", autouse=True)
def _session_isolated_config(tmp_path_factory):
    """Same protection for the session-scoped fixtures (they run before any per-test fixture): without this the
    shared synthetic project's `init_workspace` rewrote the real workspace pointer (found 2026-12-14)."""
    with pytest.MonkeyPatch.context() as mp:
        mp.setenv(workspace.ENV_CONFIG_HOME, str(tmp_path_factory.mktemp("config-home")))
        mp.delenv(workspace.ENV_WORKSPACE, raising=False)
        yield


@pytest.fixture(autouse=True)
def isolated_config(tmp_path, monkeypatch):
    """Never touch the real ~/.layered_engine pointer or $LVE_WORKSPACE."""
    monkeypatch.setenv(workspace.ENV_CONFIG_HOME, str(tmp_path / "config-home"))
    monkeypatch.delenv(workspace.ENV_WORKSPACE, raising=False)


@pytest.fixture
def ws(tmp_path):
    return workspace.init_workspace(tmp_path / "ws")


@pytest.fixture(scope="session")
def synth_clip(tmp_path_factory):
    """The default synthetic clip + truth, generated once per test session."""
    out = tmp_path_factory.mktemp("synth") / "synth.mp4"
    truth = synth.generate(out)
    return out, truth


@pytest.fixture(scope="session")
def synth_project(tmp_path_factory, synth_clip):
    """A project with the synthetic clip already normalized (proxy built). Treat as read-only."""
    from layered_engine.intake.normalize import make_proxy

    root = workspace.init_workspace(tmp_path_factory.mktemp("ws-synth"))
    project_dir = create_project(synth_clip[0], "synth-clip", root=root, date="2026-12-14")
    make_proxy(project_dir)
    return project_dir, synth_clip[1]


needs_ffmpeg = pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="FFmpeg not on PATH")


@pytest.fixture(scope="session")
def intake_done(synth_project):
    """Full Layer 0 run on the synthetic project, once per session: (project_dir, truth, result)."""
    from layered_engine.intake.pipeline import run_intake

    pdir, truth = synth_project
    return pdir, truth, run_intake(pdir)


@pytest.fixture
def proj_copy(intake_done, tmp_path):
    """A private, writable copy of the fully-intaken synthetic project (the session one is shared)."""
    import shutil

    src, _, _ = intake_done
    dst = tmp_path / src.name
    shutil.copytree(src, dst)
    return dst


@pytest.fixture
def fake_model(monkeypatch):
    """Cutout without weights: the 'model' paints a soft disc where the shot's storyboard frame has its centre."""
    def alpha_for(bgr, _session):
        h, w = bgr.shape[:2]
        yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
        return np.clip((min(h, w) * 0.25 - np.hypot(xx - w / 2, yy - h / 2)) / 4 + 0.5, 0, 1)

    from layered_engine.layers import cutout

    monkeypatch.setattr(cutout, "get_session", lambda *a, **k: None)
    monkeypatch.setattr(cutout, "predict_alpha", alpha_for)
