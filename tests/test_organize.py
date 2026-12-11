import json
import os
import time

import pytest

import actions
from safety import SafetyError


@pytest.fixture
def downloads(tmp_path, monkeypatch):
    folder = tmp_path / "Downloads"
    folder.mkdir()
    monkeypatch.setattr(actions, "_downloads_dir", lambda: folder)
    return folder


def old_file(path, content="x"):
    path.write_text(content, encoding="utf-8")
    stamp = time.time() - 300
    os.utime(path, (stamp, stamp))
    return path


def test_preview_touches_no_files(downloads):
    source = old_file(downloads / "report.pdf")
    text = actions.describe_organize({})
    assert "Organize 1 file(s)?" in text
    assert "report.pdf" in text
    assert source.exists()
    assert not (downloads / "Documents").exists()


def test_apply_moves_only_eligible_files(downloads):
    report = old_file(downloads / "report.pdf")
    photo = old_file(downloads / "photo.jpg")
    partial = old_file(downloads / "movie.mp4.crdownload")
    hidden = old_file(downloads / ".hidden.txt")
    fresh = downloads / "fresh.txt"
    fresh.write_text("x", encoding="utf-8")

    result = actions.organize_apply({})

    assert "Moved 2 file(s)" in result
    assert not report.exists() and not photo.exists()
    assert (downloads / "Documents" / "report.pdf").exists()
    assert (downloads / "Images" / "photo.jpg").exists()
    assert partial.exists()
    assert hidden.exists()
    assert fresh.exists()
    journal = json.loads(actions.JOURNAL_PATH.read_text(encoding="utf-8"))
    assert len(journal) == 2


def test_name_clash_produces_a_renamed_file(downloads):
    destination = downloads / "Documents"
    destination.mkdir()
    existing = destination / "report.pdf"
    existing.write_text("existing", encoding="utf-8")
    source = old_file(downloads / "report.pdf", "new")

    actions.organize_apply({})

    assert existing.read_text(encoding="utf-8") == "existing"
    assert not source.exists()
    renamed = destination / "report (1).pdf"
    assert renamed.read_text(encoding="utf-8") == "new"


def test_undo_restores_files_and_removes_journal(downloads):
    source = old_file(downloads / "report.pdf")
    actions.organize_apply({})
    assert actions.undo_preview({}) == "Restore 1 file(s) from the last organize run?"

    result = actions.undo_organize({})

    assert "Restored 1 file(s)" in result
    assert source.exists()
    assert not (downloads / "Documents" / "report.pdf").exists()
    assert not actions.JOURNAL_PATH.exists()


def test_undo_never_overwrites_a_reoccupied_name(downloads):
    source = old_file(downloads / "report.pdf", "original")
    actions.organize_apply({})
    source.write_text("occupied", encoding="utf-8")

    result = actions.undo_organize({})

    assert "No files were restored" in result
    assert source.read_text(encoding="utf-8") == "occupied"
    assert (downloads / "Documents" / "report.pdf").exists()
    assert not actions.JOURNAL_PATH.exists()


def test_undo_without_journal_raises(downloads):
    with pytest.raises(SafetyError):
        actions.undo_organize({})


def test_organize_skips_symlinks(downloads, tmp_path):
    target = old_file(tmp_path / "target.pdf")
    link = downloads / "link.pdf"
    try:
        link.symlink_to(target)
    except (OSError, NotImplementedError):
        pytest.skip("symlinks are not available on this machine")

    actions.organize_apply({})

    assert link.is_symlink()
    assert target.exists()
