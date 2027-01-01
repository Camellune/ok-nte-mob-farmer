# 任务页内联加固测试
import sys
import types

from plugin.patrol.group_lock import FixedGroup, inline_task_tab


def _install(monkeypatch, create_source=None, finish_error=None):
    calls = {"finish": [], "warned": [], "original": []}

    class ImportedTabs:
        def _create(self, namespace, entry):
            calls["original"].append((namespace, entry))

    if create_source is not None:
        holder = {}
        exec(create_source, holder)
        ImportedTabs = holder["ImportedTabs"]

    imported_tabs = types.ModuleType("ok.ui.qt.plugins.imported_tabs")
    imported_tabs.ImportedTabs = ImportedTabs

    def finish_plugin_update(namespace, error=None):
        calls["finish"].append((namespace, error))
        if finish_error is not None:
            raise finish_error

    ok = types.ModuleType("ok")
    ok.__path__ = []
    ok.logger = types.SimpleNamespace(warning=lambda message: calls["warned"].append(message))
    ui = types.ModuleType("ok.ui")
    ui.__path__ = []
    qt = types.ModuleType("ok.ui.qt")
    qt.__path__ = []
    plugins = types.ModuleType("ok.ui.qt.plugins")
    plugins.__path__ = []
    plugins.imported_tabs = imported_tabs
    core = types.ModuleType("ok.core")
    core.__path__ = []
    staging = types.ModuleType("ok.core.plugin_staging")
    staging.finish_plugin_update = finish_plugin_update
    for name, module in {
        "ok": ok,
        "ok.ui": ui,
        "ok.ui.qt": qt,
        "ok.ui.qt.plugins": plugins,
        "ok.ui.qt.plugins.imported_tabs": imported_tabs,
        "ok.core": core,
        "ok.core.plugin_staging": staging,
    }.items():
        monkeypatch.setitem(sys.modules, name, module)
    return ImportedTabs, calls


def test_fixed_group_ignores_host_overwrite():
    class Target:
        group_name = FixedGroup("日常/周常")

    task = Target()
    task.group_name = "异环 · 自动废弃演训场"
    assert task.group_name == "日常/周常"


def test_inlined_namespace_skips_tab_and_finishes_update(monkeypatch):
    tabs, calls = _install(monkeypatch)
    assert inline_task_tab("nte_police_patrol") is True
    tabs()._create("nte_police_patrol", {"tab_errors": {}})
    tabs()._create("other_plugin", {"tab_errors": {}})
    assert calls["finish"] == [("nte_police_patrol", None)]
    assert calls["original"] == [("other_plugin", {"tab_errors": {}})]


def test_tab_errors_forwarded_to_finish(monkeypatch):
    tabs, calls = _install(monkeypatch)
    inline_task_tab("nte_police_patrol")
    tabs()._create("nte_police_patrol", {"tab_errors": {"mod.Tab": "boom"}})
    assert calls["finish"] == [("nte_police_patrol", "boom")]


def test_signature_change_skips_inlining_with_warning(monkeypatch):
    source = "class ImportedTabs:\n    def _create(self, namespace, entry, extra=None):\n        pass\n"
    tabs, calls = _install(monkeypatch, create_source=source)
    assert inline_task_tab("nte_police_patrol") is False
    assert calls["finish"] == []
    assert any("签名变化" in message for message in calls["warned"])
    assert not hasattr(tabs, "_inline_task_namespaces")


def test_finish_failure_is_swallowed_with_warning(monkeypatch):
    tabs, calls = _install(monkeypatch, finish_error=RuntimeError("staging gone"))
    inline_task_tab("nte_police_patrol")
    tabs()._create("nte_police_patrol", {})
    assert any("确认插件更新失败" in message for message in calls["warned"])
