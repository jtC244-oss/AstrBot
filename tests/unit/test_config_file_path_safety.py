"""Path containment tests for dashboard config file services."""

import os
from pathlib import Path

import pytest

import astrbot.dashboard.services.config_service as config_service


@pytest.fixture
def plugin_data_root(tmp_path, monkeypatch):
    root = tmp_path / "plugin_data"
    root.mkdir()
    monkeypatch.setattr(
        config_service, "get_astrbot_plugin_data_path", lambda: str(root)
    )
    return root


def make_symlink_or_skip(link: Path, target: Path) -> None:
    try:
        link.symlink_to(target, target_is_directory=True)
    except (OSError, NotImplementedError):
        pytest.skip("symlink creation is not permitted on this platform")


def test_sanitize_filename_blocks_parent_traversal():
    assert config_service._sanitize_filename("../evil.png") == "evil.png"
    assert config_service._sanitize_filename("a/../../evil.png") == "evil.png"
    assert config_service._sanitize_filename("..") == ""
    assert config_service._sanitize_filename(".") == ""


def test_plugin_root_path_allows_normal_name(plugin_data_root):
    result = config_service.ConfigFileService._plugin_root_path("my_plugin")

    expected = Path(os.path.realpath(str(plugin_data_root / "my_plugin")))
    assert result == expected


def test_plugin_root_path_rejects_absolute_names(plugin_data_root):
    for name in ("/etc/passwd", "C:\\Windows\\evil"):
        with pytest.raises(ValueError, match="Invalid name parameter"):
            config_service.ConfigFileService._plugin_root_path(name)


def test_plugin_root_path_rejects_parent_traversal(plugin_data_root):
    for name in ("..", "safe/../../evil"):
        with pytest.raises(ValueError, match="Invalid name parameter"):
            config_service.ConfigFileService._plugin_root_path(name)


def test_plugin_root_path_rejects_symlink_escape(plugin_data_root, tmp_path):
    outside = tmp_path / "outside"
    outside.mkdir()
    make_symlink_or_skip(plugin_data_root / "link", outside)

    with pytest.raises(ValueError, match="Invalid name parameter"):
        config_service.ConfigFileService._plugin_root_path("link")


def test_safe_plugin_path_allows_normal_relative_path(plugin_data_root):
    result = config_service.ConfigFileService._safe_plugin_path(
        plugin_data_root, "files/images/a.png"
    )

    expected = Path(
        os.path.realpath(str(plugin_data_root / "files" / "images" / "a.png"))
    )
    assert result == expected


def test_safe_plugin_path_rejects_absolute_relative_path(plugin_data_root):
    assert (
        config_service.ConfigFileService._safe_plugin_path(
            plugin_data_root, "/etc/passwd"
        )
        is None
    )


def test_safe_plugin_path_rejects_parent_traversal(plugin_data_root):
    assert (
        config_service.ConfigFileService._safe_plugin_path(
            plugin_data_root, "files/../../escape.txt"
        )
        is None
    )


def test_safe_plugin_path_rejects_symlink_escape(plugin_data_root, tmp_path):
    outside = tmp_path / "outside"
    outside.mkdir()
    make_symlink_or_skip(plugin_data_root / "link", outside)

    assert (
        config_service.ConfigFileService._safe_plugin_path(
            plugin_data_root, "link/secret.txt"
        )
        is None
    )
