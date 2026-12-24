# 日常任务注册模块
from importlib import import_module

ROW = "nte_police_patrol"
HOST_MODULE = "src.tasks.daily.DailyRoutineTask"


def _log(message, level="info"):
    try:
        from ok import logger

        getattr(logger, level)(message)
    except Exception:
        print(message)


def _warn(message):
    _log(message, "warning")


def current_routine(task):
    executor = getattr(task, "executor", None)
    get_task = getattr(executor, "get_task_by_class", None)
    if not callable(get_task):
        return None
    try:
        host = import_module(HOST_MODULE)
        return get_task(host.DailyRoutineTask)
    except Exception:
        return None


def following_tasks(task):
    if task is None:
        return []
    routine = current_routine(task)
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
