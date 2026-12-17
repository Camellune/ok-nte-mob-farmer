# 日常任务注册模块
import sys
from importlib import import_module

ROW = "nte_police_patrol"
_BINDING = "_nte_police_patrol_binding"
HOST_MODULE = "src.tasks.daily.DailyRoutineTask"
_BOOTSTRAP_MARK = "_nte_police_patrol_bootstrap"


def _log(message, level="info"):
    try:
        from ok import logger

        getattr(logger, level)(message)
    except Exception:
        print(message)


def _warn(message):
    _log(message, "warning")


def ensure_entry(task_class=None, module=None):
    host = module or import_module(HOST_MODULE)
    entries = getattr(host, "DAILY_ROUTINE_ENTRIES", None)
    if not isinstance(entries, tuple):
        return None
    for entry in entries:
        if getattr(entry, "task_id", None) == ROW:
            return entry
    cls = task_class
    if cls is None:
        for loaded in list(sys.modules.values()):
            if getattr(loaded, "__name__", "").endswith(".police_task") and hasattr(loaded, "PolicePatrolTask"):
                cls = loaded.PolicePatrolTask
                break
    if cls is None:
        return None
    entry = host.DailyRoutineEntry(ROW, cls, enabled_by_default=True)
    host.DAILY_ROUTINE_ENTRIES = (*entries, entry)
    _log(f"[PolicePatrol] 日常条目已注册: {ROW} -> {cls.__module__}.{cls.__name__}")
    return entry


def install_bootstrap(task_class=None):
    host = import_module(HOST_MODULE)
    routine_cls = host.DailyRoutineTask
    if getattr(routine_cls, _BOOTSTRAP_MARK, False):
        ensure_entry(task_class, host)
        return
    original = routine_cls.normalize_items

    def normalize_items(self, *args, **kwargs):
        ensure_entry(task_class, host)
        return original(self, *args, **kwargs)

    normalize_items.__name__ = original.__name__
    routine_cls.normalize_items = normalize_items
    setattr(routine_cls, _BOOTSTRAP_MARK, True)
    ensure_entry(task_class, host)
    _log("[PolicePatrol] normalize_items 兜底钩子已安装")


def register_entry(task_class, module=None):
    try:
        entry = ensure_entry(task_class, module)
        if entry is None:
            _warn("注册日常任务条目失败: 找不到宿主日常模块或任务类")
            return None
        return entry
    except Exception as error:
        _warn(f"注册日常任务条目失败(不影响独立任务): {error}")
        return None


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
        existing = self.items.get(self.items_key, [])
        _log(f"[PolicePatrol] 配置现有行: {[i for i in existing if isinstance(i, dict) and i.get('id') == ROW]}")
        saved = self.store.get("row", {})
        if not isinstance(existing, list) or not all(isinstance(item, dict) for item in existing):
            raise ValueError("日常任务列表格式不兼容")
        if not all(
            isinstance(c, dict) and callable(getattr(c, "save_file", None))
            for c in (self.items, self.store)
        ):
            raise ValueError("日常任务配置接口不兼容")
        try:
            items = [it for it in existing if it.get("id") != ROW]
            position = saved.get("index", len(items))
            if type(position) is not int or position < 0:
                position = len(items)
            enabled = self._saved_enabled(existing)
            items.insert(position, {"id": ROW, "enabled": enabled})
            _log(f"[PolicePatrol] 写回行 enabled={enabled}, index={position}")
            dict.__setitem__(self.items, self.items_key, items)
            self._observe(self.items, self._save_row)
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
            return True
        try:
            from ok.util.file import read_json_file

            raw = read_json_file(config_file) or {}
        except Exception:
            return True
        raw_items = raw.get(self.items_key)
        if not isinstance(raw_items, list):
            return True
        for item in raw_items:
            if isinstance(item, dict) and item.get("id") == ROW:
                return item.get("enabled") is True
        return True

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

    def detach(self, task):
        self.tasks = [t for t in self.tasks if t is not task]
        if not self.tasks:
            self.close()

    def close(self):
        _log("[PolicePatrol] 注销日常条目")
        for config, previous, save in self.listeners:
            if config.save_file is save:
                config.save_file = previous
        self.listeners.clear()
        self.module.DAILY_ROUTINE_ENTRIES = tuple(
            e for e in self.module.DAILY_ROUTINE_ENTRIES if e is not self.entry
        )
        if getattr(self.routine, _BINDING, None) is self:
            delattr(self.routine, _BINDING)


def following_tasks(task):
    if task is None:
        return []
    daily = getattr(task, "_daily", None)
    routine = getattr(daily, "routine", None) if daily is not None else None
    if routine is None or getattr(routine, "_active_routine_task", None) is not task:
        return []
    normalize = getattr(routine, "normalize_items", None)
    if not callable(normalize):
        return []
    try:
        items = normalize()
    except Exception:
        return []
    index = next(
        (i for i, item in enumerate(items) if isinstance(item, dict) and item.get("id") == ROW),
        -1,
    )
    if index < 0:
        return []
    status = getattr(routine, "task_status", None)
    pending = status.get("pending") if isinstance(status, dict) else None
    remaining = set(pending) if isinstance(pending, list) else None
    lookup = getattr(routine, "task_for_id", None)
    out = []
    for item in items[index + 1 :]:
        if not isinstance(item, dict) or not item.get("enabled"):
            continue
        task_id = item.get("id")
        if remaining is not None and task_id not in remaining:
            continue
        if callable(lookup):
            try:
                if lookup(task_id) is None:
                    continue
            except Exception:
                pass
        out.append(task_id)
    return out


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
