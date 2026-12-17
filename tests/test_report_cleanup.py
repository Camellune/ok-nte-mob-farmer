import os
import time
from unittest.mock import Mock

from plugin.patrol.options import FULL
from plugin.patrol.report import RETENTION_SECONDS, Run, prune_old_runs


def make_run_dir(root, name, age):
    path = root / name
    path.mkdir(parents=True)
    (path / "001_shot.jpg").write_bytes(b"jpg")
    (path / "report.json").write_text("{}", encoding="utf-8")
    stamp = time.time() - age
    os.utime(path, (stamp, stamp))
    return path


def test_prune_old_runs_removes_only_expired_run_directories(tmp_path):
    old = make_run_dir(tmp_path, "20261201-100000-000001", RETENTION_SECONDS + 3600)
    recent = make_run_dir(tmp_path, "20261215-100000-000001", RETENTION_SECONDS - 3600)
    unrelated = make_run_dir(tmp_path, "keep-me", RETENTION_SECONDS + 3600)
    prune_old_runs(tmp_path)
    assert not old.exists()
    assert recent.exists() and (recent / "001_shot.jpg").exists()
    assert unrelated.exists()


def test_new_run_prunes_expired_directories(tmp_path):
    old = make_run_dir(tmp_path, "20261201-100000-000001", RETENTION_SECONDS + 3600)
    run = Run(Mock(), FULL, base=tmp_path)
    assert not old.exists()
    assert run.folder.is_dir()
