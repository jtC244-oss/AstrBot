"""Regression tests for the path guards in astrbot.core.utils.io."""

import os
import tempfile
from pathlib import Path

import pytest

from astrbot.core.utils import io
from astrbot.core.utils.astrbot_path import (
    get_astrbot_data_path,
    get_astrbot_system_tmp_path,
)


@pytest.fixture
def roots(monkeypatch, tmp_path):
    """Isolate both allowed roots under tmp_path."""
    monkeypatch.setenv("ASTRBOT_ROOT", str(tmp_path / "root"))
    monkeypatch.setattr(tempfile, "tempdir", str(tmp_path / "system_temp"))
    return tmp_path


def _create(path: Path) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    return path


def test_remove_dir_removes_file_and_tree_inside_data_root(roots):
    data_root = Path(get_astrbot_data_path())
    file_path = data_root / "plugins" / "demo" / "main.py"
    file_path.parent.mkdir(parents=True)
    file_path.write_text("x", encoding="utf-8")
    tree = data_root / "plugins" / "big"
    (tree / "sub").mkdir(parents=True)
    (tree / "sub" / "keep.txt").write_text("x", encoding="utf-8")

    assert io.remove_dir(str(file_path)) is True
    assert not file_path.exists()
    assert io.remove_dir(str(tree)) is True
    assert not tree.exists()


def test_remove_dir_is_noop_for_missing_path_inside_root(roots):
    missing = Path(get_astrbot_data_path()) / "plugins" / "ghost"

    assert io.remove_dir(str(missing)) is True


def test_remove_dir_accepts_paths_in_system_tmp_root(roots):
    system_tmp = Path(get_astrbot_system_tmp_path())
    system_tmp.mkdir(parents=True, exist_ok=True)
    backup = Path(tempfile.mkdtemp(dir=system_tmp))
    (backup / "payload.bin").write_text("x", encoding="utf-8")

    assert io.remove_dir(str(backup)) is True
    assert not backup.exists()


def test_remove_dir_rejects_absolute_path_outside_roots(roots):
    victim = roots / "outside" / "victim.txt"
    victim.parent.mkdir(parents=True)
    victim.write_text("keep", encoding="utf-8")

    with pytest.raises(PermissionError):
        io.remove_dir(str(victim))
    assert victim.exists()


def test_remove_dir_rejects_dotdot_traversal(roots):
    data_root = Path(get_astrbot_data_path())
    (data_root / "plugins").mkdir(parents=True, exist_ok=True)
    escape = os.path.join(str(data_root), "plugins", "..", "..", "escape")

    with pytest.raises(PermissionError):
        io.remove_dir(escape)
    assert not (roots / "escape").exists()


def test_remove_dir_rejects_symlink_escape(roots):
    target = roots / "outside" / "real_dir"
    target.mkdir(parents=True)
    link = Path(get_astrbot_data_path()) / "plugins" / "link"
    link.parent.mkdir(parents=True, exist_ok=True)
    try:
        os.symlink(target, link)
    except OSError:
        pytest.skip("symlink creation is not permitted on this platform")

    with pytest.raises(PermissionError):
        io.remove_dir(str(link))
    assert target.exists()


def test_on_error_rejects_path_outside_allowed_roots(roots):
    victim = roots / "outside" / "victim.txt"
    victim.parent.mkdir(parents=True)
    victim.write_text("keep", encoding="utf-8")

    with pytest.raises(PermissionError):
        io.on_error(os.remove, str(victim), (OSError, OSError("boom"), None))
    assert victim.exists()
