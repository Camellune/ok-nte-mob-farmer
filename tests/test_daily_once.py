# 当天成功一次跳过模块
import json
from datetime import datetime, timedelta
from unittest.mock import Mock

import pytest

from plugin.patrol.errors import TaskError
from plugin.patrol.options import CHECK, DEFAULTS, DESCRIPTIONS, FULL, Options
from plugin.patrol.report import GAME_DAY_RESET_HOUR, Run, game_day, succeeded_today
from test_task_result import _GameInput, _make_task, patrol_module


def _receipt(root, day, status, mode, *, name_suffix="100000-000001", recorded_day=None, filename="report.json"):
    folder = root / f"{day}-{name_suffix}"
    folder.mkdir(parents=True)
    data = {"status": status, "mode": mode}
    if recorded_day is not None:
        data["game_day"] = recorded_day
    (folder / filename).write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
    return folder


def test_daily_once_option_defaults_on():
    assert DEFAULTS["当天成功一次后跳过"] is True
    assert "当天成功一次后跳过" in DESCRIPTIONS
    assert Options.parse({}).skip_after_daily_success is True
    assert Options.parse({"当天成功一次后跳过": False}).skip_after_daily_success is False
    with pytest.raises(TaskError):
        Options.parse({"当天成功一次后跳过": "no"})


def test_game_day_resets_at_five():
    assert GAME_DAY_RESET_HOUR == 5
    assert game_day(datetime(2026, 12, 28, 4, 59, 59)) == "20261227"
    assert game_day(datetime(2026, 12, 28, 5, 0, 0)) == "20261228"


def test_succeeded_today_requires_todays_full_success(tmp_path):
    today = game_day()
    yesterday = game_day(datetime.now().astimezone() - timedelta(days=1))
    assert succeeded_today(tmp_path) is False
    _receipt(tmp_path, yesterday, "success", FULL)
    assert succeeded_today(tmp_path) is False
    _receipt(tmp_path, today, "failed", FULL, name_suffix="110000-000001")
    assert succeeded_today(tmp_path) is False
    _receipt(tmp_path, today, "success", CHECK, name_suffix="120000-000001")
    assert succeeded_today(tmp_path) is False
    _receipt(tmp_path, today, "success", FULL, name_suffix="130000-000001")
    assert succeeded_today(tmp_path) is True


def test_succeeded_today_follows_game_day_reset(tmp_path):
    before_reset = datetime(2026, 12, 28, 4, 50, 0)
    after_reset = datetime(2026, 12, 28, 5, 10, 0)
    _receipt(tmp_path, "20261228", "success", FULL, name_suffix="043000-000001")
    assert succeeded_today(tmp_path, now=before_reset) is True
    assert succeeded_today(tmp_path, now=after_reset) is False
    _receipt(tmp_path, "20261228", "success", FULL, name_suffix="050500-000001")
    assert succeeded_today(tmp_path, now=after_reset) is True


def test_succeeded_today_reads_fallback_and_finished_game_day(tmp_path):
    now = datetime(2026, 12, 28, 5, 10, 0)
    folder = _receipt(tmp_path, "20261227", "running", FULL, name_suffix="235500-000001")
    data = json.loads((folder / "report.json").read_text(encoding="utf-8"))
    data.update(status="success", game_day="20261228")
    (folder / "report-1798399999000000000.json").write_text(
        json.dumps(data, ensure_ascii=False), encoding="utf-8"
    )
    assert succeeded_today(tmp_path, now=now) is True


def test_finish_records_game_day(tmp_path):
    run = Run(Mock(), FULL, base=tmp_path)
    run.finish("success", "已完成全部 17 段巡场，已确认零星")
    data = json.loads((run.folder / "report.json").read_text(encoding="utf-8"))
    assert data["game_day"] == game_day()
    assert game_day(datetime.fromisoformat(data["finished_at"])) == data["game_day"]


def test_do_run_skips_after_todays_success(patrol_module, tmp_path, monkeypatch):
    task = _make_task(patrol_module, tmp_path, monkeypatch, daily=True)
    root = tmp_path / "OK-NTE" / "PolicePatrol"
    _receipt(root, game_day(), "success", FULL)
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
    _receipt(root, game_day(), "success", FULL)
    assert task.do_run() is True
    assert len(list(root.glob("*/report.json"))) == 2
