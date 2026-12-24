# 演训场日常注册测试
import sys
import types
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from plugin.patrol.daily import ROW, current_routine


@pytest.fixture
def host_module(monkeypatch):
    ok = types.ModuleType("ok")
    ok.TaskDisabledException = type("TaskDisabledException", (Exception,), {})
    one_time = types.ModuleType("src.tasks.NTEOneTimeTask")
    base_nte = types.ModuleType("src.tasks.BaseNTETask")
    host = types.ModuleType("src.tasks.daily.DailyRoutineTask")

    class NTEOneTimeTask:
        def run(self):
            pass

    class BaseNTETask:
        pass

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
    return host


def test_decorator_registers_original_row(host_module):
    import plugin.police_task as module

    entry = module.PolicePatrolTask.daily_routine_entry
    assert entry.task_id == ROW
    assert entry.task_class is module.PolicePatrolTask
    assert entry.enabled_by_default is True
    assert entry.daily_config is False
    assert host_module.DAILY_ROUTINE_ENTRIES == ()


def test_current_routine_uses_executor_lookup(host_module):
    routine = object()
    executor = types.SimpleNamespace(
        get_task_by_class=lambda cls: routine if cls is host_module.DailyRoutineTask else None
    )
    task = types.SimpleNamespace(executor=executor)
    assert current_routine(task) is routine
    assert current_routine(None) is None
    assert current_routine(types.SimpleNamespace(executor=None)) is None
