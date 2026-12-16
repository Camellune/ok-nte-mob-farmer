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

from plugin.patrol.daily import ROW, Registration, register_entry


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

    def test_missing_value_defaults_off(self):
        STORES["PolicePatrolDaily"] = {"row": {"enabled": True, "index": 9}, "settings": {}}
        registration = Registration(self.module, self.routine, self.task)
        try:
            self.assertFalse(self.registered_item()["enabled"])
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


if __name__ == "__main__":
    unittest.main()
