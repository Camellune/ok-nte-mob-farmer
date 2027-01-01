# 分组锁定与任务页内联模块

from __future__ import annotations

import inspect


class FixedGroup:
    def __init__(self, name: str) -> None:
        self.name = name

    def __get__(self, instance, owner=None) -> str:
        return self.name

    def __set__(self, instance, value) -> None:
        return None


def _warn(message: str) -> None:
    try:
        from ok import logger

        logger.warning(message)
    except Exception:
        print(message)


def _finish(namespace: str, entry) -> None:
    try:
        from ok.core.plugin_staging import finish_plugin_update
    except Exception as error:
        _warn(f"宿主插件暂存接口不可用，未确认插件更新: {error}")
        return
    errors = entry.get("tab_errors") if isinstance(entry, dict) else None
    text = "\n".join(errors.values()) if isinstance(errors, dict) else None
    try:
        finish_plugin_update(namespace, error=text or None)
    except Exception as error:
        _warn(f"确认插件更新失败: {error}")


def inline_task_tab(namespace: str) -> bool:
    try:
        from ok.ui.qt.plugins import imported_tabs as module

        cls = module.ImportedTabs
        namespaces = getattr(cls, "_inline_task_namespaces", None)
        if namespaces is None:
            original = cls._create
            parameters = list(inspect.signature(original).parameters)
            if len(parameters) != 3 or parameters[1:3] != ["namespace", "entry"]:
                _warn("宿主 ImportedTabs._create 签名变化，跳过内联（任务将显示在独立插件页）")
                return False
            namespaces = set()

            def _create(self, namespace, entry):
                if namespace not in namespaces:
                    return original(self, namespace, entry)
                _finish(namespace, entry)

            cls._create = _create
            cls._inline_task_namespaces = namespaces
        namespaces.add(namespace)
        return True
    except Exception as error:
        _warn(f"内联插件任务失败（任务将显示在独立插件页）: {error}")
        return False
