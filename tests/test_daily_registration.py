# 演训场日常注册测试
import sys
import types
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

STORES = {}
DISK = {}


class FakeConfig(dict):
    def __init__(self, name, default, folder=None, validator=None):
        super().__init__(STORES.get(name, default))
        self.name = name
        self.config_file = None

    def save_file(self):
        STORES[self.name] = dict(self)


class FakeEntry:
    def __init__(self, task_id, task_class, enabled_by_default=False):
        self.task_id = task_id
        self.task_class = task_class
        self.enabled_by_default = enabled_by_default


class FakeRoutine:
    CONF_ITEMS = "Routine Items"

    def __init__(self, items, settings):
        self.config = FakeConfig("DailyRoutineTask", {self.CONF_ITEMS: items})
        self.routine_task_configs = FakeConfig("DailyRoutineTaskConfigs", settings)

    def normalize_items(self):
        host = sys.modules[HOST_MODULE]
        ids = [entry.task_id for entry in host.DAILY_ROUTINE_ENTRIES]
        dict.__setitem__(
            self.config,
            self.CONF_ITEMS,
            [it for it in self.config[self.CONF_ITEMS] if it.get("id") in ids],
        )


BASE_NORMALIZE = FakeRoutine.normalize_items


class FakeModule:
    def __init__(self, entries=()):
        self.DailyRoutineEntry = FakeEntry
        self.DAILY_ROUTINE_ENTRIES = tuple(entries)


def fake_read(path):
    return DISK.get(path)


ok = types.ModuleType("ok")
util = types.ModuleType("ok.util")
config_mod = types.ModuleType("ok.util.config")
config_mod.Config = FakeConfig
file_mod = types.ModuleType("ok.util.file")
file_mod.read_json_file = fake_read
sys.modules.update(
    {"ok": ok, "ok.util": util, "ok.util.config": config_mod, "ok.util.file": file_mod}
)

from plugin.patrol.daily import (
    _BOOTSTRAP_MARK,
    HOST_MODULE,
    ROW,
    Registration,
    ensure_entry,
    install_bootstrap,
    register_entry,
)


class DailyRegistrationTests(unittest.TestCase):
    def setUp(self):
        STORES.clear()
        DISK.clear()
        self.routine = FakeRoutine([{"id": "coffee", "enabled": True}], {})
        self.module = FakeModule()
        self.task = object()

    def registered_item(self):
        for item in self.routine.config[self.routine.CONF_ITEMS]:
            if item.get("id") == ROW:
                return item
        return None

    def test_host_value_wins(self):
        self.routine.config[self.routine.CONF_ITEMS].append({"id": ROW, "enabled": True})
        registration = Registration(self.module, self.routine, self.task)
        try:
            self.assertTrue(self.registered_item()["enabled"])
        finally:
            registration.close()

    def test_disk_value_survives_host_drop(self):
        self.routine.config.config_file = "/fake/DailyRoutineTask.json"
        DISK[self.routine.config.config_file] = {
            "Routine Items": [{"id": ROW, "enabled": True}]
        }
        STORES["PolicePatrolDaily"] = {"row": {"enabled": False, "index": 9}, "settings": {}}
        registration = Registration(self.module, self.routine, self.task)
        try:
            item = self.registered_item()
            self.assertIsNotNone(item)
            self.assertTrue(item["enabled"])
        finally:
            registration.close()

    def test_missing_value_defaults_on(self):
        STORES["PolicePatrolDaily"] = {"row": {"enabled": False, "index": 9}, "settings": {}}
        registration = Registration(self.module, self.routine, self.task)
        try:
            self.assertTrue(self.registered_item()["enabled"])
        finally:
            registration.close()

    def test_save_keeps_only_index(self):
        self.routine.config.config_file = "/fake/DailyRoutineTask.json"
        DISK[self.routine.config.config_file] = {"Routine Items": []}
        registration = Registration(self.module, self.routine, self.task)
        try:
            registration._save_row()
            row = registration.store.get("row", {})
            self.assertEqual(row, {"index": 1})
            self.assertNotIn("enabled", row)
        finally:
            registration.close()

    def test_entry_registers_without_routine_instance(self):
        task_class = type("PolicePatrolTask", (), {})
        entry = register_entry(task_class, module=self.module)
        self.assertIsNotNone(entry)
        ids = [e.task_id for e in self.module.DAILY_ROUTINE_ENTRIES]
        self.assertIn(ROW, ids)
        self.assertIs(self.module.DAILY_ROUTINE_ENTRIES[ids.index(ROW)].task_class, task_class)

    def test_entry_registration_is_idempotent(self):
        task_class = type("PolicePatrolTask", (), {})
        first = register_entry(task_class, module=self.module)
        second = register_entry(object, module=self.module)
        self.assertIs(first, second)
        self.assertEqual(
            len([e for e in self.module.DAILY_ROUTINE_ENTRIES if e.task_id == ROW]), 1
        )

    def test_entry_registration_defers_normalization_to_host(self):
        calls = []

        class DailyRoutineTask:
            def normalize_items(self):
                calls.append(1)

        executor = types.SimpleNamespace(get_all_tasks=lambda: [DailyRoutineTask()])
        ok.og = types.SimpleNamespace(
            task_manager=types.SimpleNamespace(task_executor=executor)
        )
        try:
            task_class = type("PolicePatrolTask", (), {})
            register_entry(task_class, module=self.module)
            self.assertEqual(calls, [])
        finally:
            del ok.og

    def test_registration_reuses_preregistered_entry(self):
        task_class = type("PolicePatrolTask", (), {})
        entry = register_entry(task_class, module=self.module)
        registration = Registration(self.module, self.routine, self.task)
        try:
            self.assertIs(registration.entry, entry)
            self.assertIsNotNone(self.registered_item())
            self.assertEqual(len(self.module.DAILY_ROUTINE_ENTRIES), 1)
        finally:
            registration.close()

    def test_close_keeps_user_row(self):
        self.routine.config[self.routine.CONF_ITEMS].append({"id": ROW, "enabled": True})
        registration = Registration(self.module, self.routine, self.task)
        registration.close()
        item = self.registered_item()
        self.assertIsNotNone(item)
        self.assertTrue(item["enabled"])

    def test_registration_keeps_routine_settings(self):
        self.routine.routine_task_configs[ROW] = {"出场角色": "2 号位"}
        registration = Registration(self.module, self.routine, self.task)
        try:
            self.assertEqual(self.routine.routine_task_configs[ROW], {"出场角色": "2 号位"})
        finally:
            registration.close()


class BootstrapTests(unittest.TestCase):
    def setUp(self):
        STORES.clear()
        DISK.clear()
        self.module = types.ModuleType(HOST_MODULE)
        self.module.DailyRoutineEntry = FakeEntry
        self.module.DAILY_ROUTINE_ENTRIES = ()
        self.module.DailyRoutineTask = FakeRoutine
        sys.modules[HOST_MODULE] = self.module
        self.task_class = type("PolicePatrolTask", (), {})
        self.routine = FakeRoutine(
            [{"id": ROW, "enabled": True}, {"id": "coffee", "enabled": True}], {}
        )

    def tearDown(self):
        FakeRoutine.normalize_items = BASE_NORMALIZE
        if hasattr(FakeRoutine, _BOOTSTRAP_MARK):
            delattr(FakeRoutine, _BOOTSTRAP_MARK)
        sys.modules.pop(HOST_MODULE, None)

    def test_entry_survives_late_normalize(self):
        install_bootstrap(self.task_class)
        self.module.DAILY_ROUTINE_ENTRIES = ()
        self.routine.normalize_items()
        ids = [entry.task_id for entry in self.module.DAILY_ROUTINE_ENTRIES]
        self.assertIn(ROW, ids)
        rows = [it for it in self.routine.config[self.routine.CONF_ITEMS] if it.get("id") == ROW]
        self.assertEqual(len(rows), 1)
        self.assertTrue(rows[0]["enabled"])

    def test_bootstrap_is_idempotent(self):
        install_bootstrap(self.task_class)
        first = self.module.DAILY_ROUTINE_ENTRIES
        install_bootstrap(self.task_class)
        self.assertIs(self.module.DAILY_ROUTINE_ENTRIES, first)
        self.assertEqual(len([e for e in first if e.task_id == ROW]), 1)

    def test_ensure_entry_finds_late_loaded_task_class(self):
        late = types.ModuleType("plugin.police_task")
        late.PolicePatrolTask = self.task_class
        sys.modules["plugin.police_task"] = late
        try:
            self.assertIsNotNone(ensure_entry(module=self.module))
        finally:
            sys.modules.pop("plugin.police_task", None)


if __name__ == "__main__":
    unittest.main()
