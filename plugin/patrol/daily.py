# 日常任务注册模块
from copy import deepcopy
from importlib import import_module

ROW = "nte_police_patrol"
_BINDING = "_nte_police_patrol_binding"
HOST_MODULE = "src.tasks.daily.DailyRoutineTask"


def _warn(message):
    try:
        from ok import logger

        logger.warning(message)
    except Exception:
        print(message)


def register_entry(task_class, module=None):
    try:
        host = module or import_module(HOST_MODULE)
        entries = getattr(host, "DAILY_ROUTINE_ENTRIES", None)
        if not isinstance(entries, tuple):
            return None
        for entry in entries:
            if getattr(entry, "task_id", None) == ROW:
                return entry
        entry = host.DailyRoutineEntry(ROW, task_class, enabled_by_default=False)
        host.DAILY_ROUTINE_ENTRIES = (*entries, entry)
        _refresh_existing_instance()
        return entry
    except Exception as error:
        _warn(f"注册日常任务条目失败(不影响独立任务): {error}")
        return None


def _refresh_existing_instance():
    try:
        from ok import og

        executor = getattr(getattr(og, "task_manager", None), "task_executor", None)
        if executor is None:
            return
        for task in executor.get_all_tasks():
            if type(task).__name__ == "DailyRoutineTask":
                task.normalize_items()
                return
    except Exception:
        pass


class Registration:
    def __init__(self, module, routine, task):
        from ok.util.config import Config

        self.module = module
        self.routine = routine
        self.tasks = [task]
        self.entry = register_entry(type(task), module)
        if self.entry is None:
            raise ValueError("日常任务条目未注册")
        self.store = Config("PolicePatrolDaily", {"row": {}, "settings": {}})
        self.listeners = []
        self.items_key = routine.CONF_ITEMS
        self.items = routine.config
        self.settings = routine.routine_task_configs
        existing = self.items.get(self.items_key, [])
        saved = self.store.get("row", {})
        settings = self.store.get("settings", {})
        if not isinstance(existing, list) or not all(isinstance(item, dict) for item in existing):
            raise ValueError("日常任务列表格式不兼容")
        if not all(
            isinstance(c, dict) and callable(getattr(c, "save_file", None))
            for c in (self.items, self.settings)
        ):
            raise ValueError("日常任务配置接口不兼容")
        try:
            items = [it for it in existing if it.get("id") != ROW]
            position = saved.get("index", len(items))
            if type(position) is not int or position < 0:
                position = len(items)
            items.insert(position, {"id": ROW, "enabled": self._saved_enabled(existing)})
            dict.__setitem__(self.items, self.items_key, items)
            dict.__setitem__(self.settings, ROW, deepcopy(settings))
            self._observe(self.items, self._save_row)
            self._observe(self.settings, self._save_settings)
            setattr(routine, _BINDING, self)
        except Exception:
            self.close()
            raise

    def _saved_enabled(self, existing):
        for item in existing:
            if isinstance(item, dict) and item.get("id") == ROW:
                return item.get("enabled") is True
        config_file = getattr(self.items, "config_file", None)
        if not config_file:
            return False
        try:
            from ok.util.file import read_json_file

            raw = read_json_file(config_file) or {}
        except Exception:
            return False
        raw_items = raw.get(self.items_key)
        if not isinstance(raw_items, list):
            return False
        for item in raw_items:
            if isinstance(item, dict) and item.get("id") == ROW:
                return item.get("enabled") is True
        return False

    def _observe(self, config, save_own):
        previous = config.save_file

        def save():
            previous()
            save_own()

        config.save_file = save
        self.listeners.append((config, previous, save))

    def _save_row(self):
        for index, item in enumerate(self.items.get(self.items_key, [])):
            if isinstance(item, dict) and item.get("id") == ROW:
                self.store["row"] = {"index": index}
                return

    def _save_settings(self):
        if ROW in self.settings:
            self.store["settings"] = deepcopy(self.settings[ROW])

    def detach(self, task):
        self.tasks = [t for t in self.tasks if t is not task]
        if not self.tasks:
            self.close()

    def close(self):
        for config, previous, save in self.listeners:
            if config.save_file is save:
                config.save_file = previous
        self.listeners.clear()
        self.module.DAILY_ROUTINE_ENTRIES = tuple(
            e for e in self.module.DAILY_ROUTINE_ENTRIES if e is not self.entry
        )
        items = self.items.get(self.items_key, [])
        dict.__setitem__(self.items, self.items_key, [it for it in items if it.get("id") != ROW])
        dict.pop(self.settings, ROW, None)
        if getattr(self.routine, _BINDING, None) is self:
            delattr(self.routine, _BINDING)


def register(task):
    module = import_module(HOST_MODULE)
    routine = task.get_task_by_class(module.DailyRoutineTask)
    if routine is None or not isinstance(module.DAILY_ROUTINE_ENTRIES, tuple):
        return None
    existing = getattr(routine, _BINDING, None)
    if existing is not None:
        if task not in existing.tasks:
            existing.tasks.append(task)
        return existing
    return Registration(module, routine, task)
