# 当天成功一次跳过模块
import json
from datetime import datetime, timedelta

import pytest

from plugin.patrol.errors import TaskError
from plugin.patrol.options import CHECK, DEFAULTS, DESCRIPTIONS, FULL, Options
from plugin.patrol.report import succeeded_today
from test_task_result import _GameInput, _make_task, patrol_module


def _receipt(root, day, status, mode, *, name_suffix="100000-000001"):
    folder = root / f"{day}-{name_suffix}"
    folder.mkdir(parents=True)
    (folder / "report.json").write_text(
        json.dumps({"status": status, "mode": mode}, ensure_ascii=False), encoding="utf-8"
    )
    return folder


def test_daily_once_option_defaults_on():
    assert DEFAULTS["当天成功一次后跳过"] is True
    assert "当天成功一次后跳过" in DESCRIPTIONS
    assert Options.parse({}).skip_after_daily_success is True
    assert Options.parse({"当天成功一次后跳过": False}).skip_after_daily_success is False
    with pytest.raises(TaskError):
        Options.parse({"当天成功一次后跳过": "no"})


def test_succeeded_today_requires_todays_full_success(tmp_path):
    now = datetime.now().astimezone()
    today = now.strftime("%Y%m%d")
    yesterday = (now - timedelta(days=1)).strftime("%Y%m%d")
    assert succeeded_today(tmp_path) is False
    _receipt(tmp_path, yesterday, "success", FULL)
    assert succeeded_today(tmp_path) is False
    _receipt(tmp_path, today, "failed", FULL, name_suffix="110000-000001")
    assert succeeded_today(tmp_path) is False
    _receipt(tmp_path, today, "success", CHECK, name_suffix="120000-000001")
    assert succeeded_today(tmp_path) is False
    _receipt(tmp_path, today, "success", FULL, name_suffix="130000-000001")
    assert succeeded_today(tmp_path) is True


def test_do_run_skips_after_todays_success(patrol_module, tmp_path, monkeypatch):
    task = _make_task(patrol_module, tmp_path, monkeypatch, daily=True)
    root = tmp_path / "OK-NTE" / "PolicePatrol"
    _receipt(root, datetime.now().astimezone().strftime("%Y%m%d"), "success", FULL)
    assert task.do_run() is True
    assert task.info["本轮结果"] == "今日已成功一次，跳过"
    assert len(list(root.glob("*/report.json"))) == 1


def test_do_run_ignores_success_when_option_off(patrol_module, tmp_path, monkeypatch):
    from plugin.patrol import native, run

    class FakeGame:
        current = None

        def __init__(self, task, settings, report, *, owner=None, cloud=None):
            self.input = _GameInput(False)

    async def guarded(game):
        return "完成"

    monkeypatch.setattr(native, "NativeGame", FakeGame)
    monkeypatch.setattr(run, "run_guarded", guarded)
    task = _make_task(patrol_module, tmp_path, monkeypatch, daily=True)
    task.config = {"当天成功一次后跳过": False}
    root = tmp_path / "OK-NTE" / "PolicePatrol"
    _receipt(root, datetime.now().astimezone().strftime("%Y%m%d"), "success", FULL)
    assert task.do_run() is True
    assert len(list(root.glob("*/report.json"))) == 2
