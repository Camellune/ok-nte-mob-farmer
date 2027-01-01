import asyncio
import contextlib
import json
import sys
import types

import pytest

from plugin.patrol.errors import Stopped, TaskError


class _DailyTaskDisabled(Exception):
    pass


class _GameInput:
    def __init__(self, user_stopped):
        self.user_stopped = user_stopped
        self.reason = None

    def active(self):
        return contextlib.nullcontext()

    def release_now(self):
        pass


@pytest.fixture
def patrol_module(monkeypatch):
    ok = types.ModuleType("ok")
    ok.TaskDisabledException = _DailyTaskDisabled
    one_time = types.ModuleType("src.tasks.NTEOneTimeTask")
    base_nte = types.ModuleType("src.tasks.BaseNTETask")
    host = types.ModuleType("src.tasks.daily.DailyRoutineTask")

    class NTEOneTimeTask:
        def run(self):
            pass

    class BaseNTETask:
        INFO_DAILY_FAILURE_REASON = "日常失败原因"

        def set_daily_failure_reason(self, reason):
            self.info_set(self.INFO_DAILY_FAILURE_REASON, reason)

    class DailyRoutineEntry:
        def __init__(self, task_id, task_class, enabled_by_default=False, exclusive_group=None, daily_config=False):
            self.task_id = task_id
            self.task_class = task_class
            self.enabled_by_default = enabled_by_default
            self.exclusive_group = exclusive_group
            self.daily_config = daily_config

    def register_daily_task(task_id, *, enabled_by_default=False, exclusive_group=None, daily_config=False):
        def decorate(cls):
            cls.daily_routine_entry = DailyRoutineEntry(
                task_id, cls, enabled_by_default, exclusive_group, daily_config
            )
            return cls

        return decorate

    class DailyRoutineTask:
        @staticmethod
        def normalize_items(self, *args, **kwargs):
            pass

    one_time.NTEOneTimeTask = NTEOneTimeTask
    base_nte.BaseNTETask = BaseNTETask
    host.DAILY_ROUTINE_ENTRIES = ()
    host.DailyRoutineEntry = DailyRoutineEntry
    host.register_daily_task = register_daily_task
    host.DailyRoutineTask = DailyRoutineTask
    for name, module in {
        "ok": ok,
        "src.tasks.NTEOneTimeTask": one_time,
        "src.tasks.BaseNTETask": base_nte,
        "src.tasks.daily.DailyRoutineTask": host,
    }.items():
        monkeypatch.setitem(sys.modules, name, module)
    monkeypatch.delitem(sys.modules, "plugin.police_task", raising=False)
    import plugin.police_task as module

    return module


def _make_task(patrol_module, tmp_path, monkeypatch, *, daily):
    from types import SimpleNamespace
    from unittest.mock import Mock

    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path))
    task = object.__new__(patrol_module.PolicePatrolTask)
    task.config = {}
    task._mode_override = None
    task._active_input = None
    routine = SimpleNamespace(current_task_key="nte_police_patrol" if daily else None)
    task.executor = SimpleNamespace(
        interaction=SimpleNamespace(move_mouse_relative=lambda *args: True),
        get_task_by_class=lambda cls: routine,
    )
    task.is_browser = Mock(return_value=False)
    task.bring_to_front = Mock(return_value=True)
    task.sleep = Mock()
    task.log_error = Mock()
    task.info = {}
    task.info_set = lambda key, value: task.info.__setitem__(key, value)
    task.log_info = Mock()
    return task


def _install_fake_run(patrol_module, monkeypatch, *, user_stopped, error):
    from plugin.patrol import native, run

    class FakeGame:
        current = None

        def __init__(self, task, settings, report, *, owner=None, cloud=None):
            self.input = _GameInput(user_stopped)

    async def guarded(game):
        raise error

    monkeypatch.setattr(native, "NativeGame", FakeGame)
    monkeypatch.setattr(run, "run_guarded", guarded)


def _report(tmp_path):
    reports = list(tmp_path.rglob("report.json"))
    assert len(reports) == 1
    return json.loads(reports[0].read_text("utf-8"))


async def test_daily_failure_returns_false_for_whole_routine(patrol_module, tmp_path, monkeypatch):
    task = _make_task(patrol_module, tmp_path, monkeypatch, daily=True)
    _install_fake_run(
        patrol_module, monkeypatch, user_stopped=False, error=TaskError("party", "对不上")
    )
    assert await asyncio.to_thread(task.do_run) is False
    assert _report(tmp_path)["status"] == "failed"
    assert "日常失败原因" in task.info and "对不上" in task.info["日常失败原因"]


async def test_standalone_failure_still_raises(patrol_module, tmp_path, monkeypatch):
    task = _make_task(patrol_module, tmp_path, monkeypatch, daily=False)
    _install_fake_run(
        patrol_module, monkeypatch, user_stopped=False, error=TaskError("party", "对不上")
    )
    with pytest.raises(TaskError):
        await asyncio.to_thread(task.do_run)
    assert _report(tmp_path)["status"] == "failed"


async def test_daily_environment_stop_counts_as_failure(patrol_module, tmp_path, monkeypatch):
    task = _make_task(patrol_module, tmp_path, monkeypatch, daily=True)
    _install_fake_run(
        patrol_module,
        monkeypatch,
        user_stopped=False,
        error=Stopped("已到本轮时限，已松键，请核对现场"),
    )
    assert await asyncio.to_thread(task.do_run) is False
    report = _report(tmp_path)
    assert report["status"] == "failed" and report["code"] == "Stopped"


async def test_daily_user_stop_still_aborts_routine(patrol_module, tmp_path, monkeypatch):
    task = _make_task(patrol_module, tmp_path, monkeypatch, daily=True)
    _install_fake_run(
        patrol_module,
        monkeypatch,
        user_stopped=True,
        error=Stopped("已暂停。为防止续跑时错位，本轮已结束"),
    )
    with pytest.raises(_DailyTaskDisabled):
        await asyncio.to_thread(task.do_run)
    assert _report(tmp_path)["status"] == "stopped"
