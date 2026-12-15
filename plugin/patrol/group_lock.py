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


def inline_task_tab(namespace: str) -> bool:
    try:
        from ok.ui.qt.plugins import imported_tabs as module

        cls = module.ImportedTabs
        namespaces = getattr(cls, "_inline_task_namespaces", None)
        if namespaces is None:
            original = cls._create
            if list(inspect.signature(original).parameters)[1:3] != ["namespace", "entry"]:
                _warn("宿主 ImportedTabs._create 签名变化，跳过内联")
                return False
            namespaces = set()

            def _create(self, namespace, entry):
                if namespace not in namespaces:
                    return original(self, namespace, entry)
                from ok.core.plugin_staging import finish_plugin_update

                finish_plugin_update(
                    namespace,
                    error="\n".join(entry.get("tab_errors", {}).values()) or None,
                )

            cls._create = _create
            cls._inline_task_namespaces = namespaces
        namespaces.add(namespace)
        return True
    except Exception as error:
        _warn(f"内联插件任务失败（侧栏仍会单独显示）: {error}")
        return False
