# 回家传送与后续任务判定测试
import sys
import types
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import numpy as np
import pytest

from plugin.patrol import home, run
from plugin.patrol.daily import ROW, following_tasks
from plugin.patrol.errors import TaskError


class FakeHomeGame:
    def __init__(self):
        self.state = "world"
        self.selected = None
        self.presses = []
        self.taps = []
        self.wait_map = AsyncMock()

    async def frame(self, fresh=False):
        return SimpleNamespace(pixels=np.zeros((1080, 1920, 3), np.uint8))

    async def press(self, key, settle=0.8):
        self.presses.append(key)
        if key == "F5" and self.state == "world":
            self.state = "f5"

    async def tap(self, x, y, settle=0.8):
        self.taps.append((x, y))
        if self.state == "f5" and abs(x - home.HOUSE_BUTTON[0]) < 1e-4:
            self.state = "house"
        elif self.state == "house" and abs(x - home.CARD_X) < 1e-4:
            self.selected = round((y - home.CARD_TOP) / home.CARD_GAP)
        elif (
            self.state == "house"
            and abs(x - home.DEPART_BUTTON[0]) < 1e-4
            and abs(y - home.DEPART_BUTTON[1]) < 1e-4
            and self.selected == 1
        ):
            self.state = "map_wait"
            self.selected = None
        elif self.state == "map_wait":
            self.state = "arrived"


def fake_look(state):
    async def look(game, name, region=None, threshold=home.THRESHOLD):
        if name == "house_panel":
            return {"x": 0.05, "y": 0.05, "score": 0.9} if game.state == "house" else None
        if name == "f5":
            return {"x": 0.05, "y": 0.05, "score": 0.9} if game.state == "f5" else None
        if name == "lock":
            return {"x": 0.05, "y": region[1], "score": 0.9} if region[1] < 0.3 else None
        if name == "teleport":
            return {"x": 0.85, "y": 0.88, "score": 0.9} if game.state == "map_wait" else None
        return None

    return look


async def test_go_home_opens_f5_and_house_then_teleports(monkeypatch):
    game = FakeHomeGame()
    monkeypatch.setattr(home, "_look", fake_look(game))
    result = await home.go_home(game)
    assert result == {"ok": True, "house_row": 2, "arrival": "confirmed"}
    assert game.presses == ["F5"]
    assert game.taps == [
        home.HOUSE_BUTTON,
        (home.CARD_X, pytest.approx(home.CARD_TOP + home.CARD_GAP)),
        home.DEPART_BUTTON,
        (0.85, 0.88),
    ]
    game.wait_map.assert_awaited_once()
    assert game.state == "arrived"


async def test_go_home_fails_when_f5_panel_missing(monkeypatch):
    game = FakeHomeGame()
    monkeypatch.setattr(home, "_look", fake_look(game))
    monkeypatch.setattr(home, "F5_TIMEOUT", 0.01)
    game.press = AsyncMock()
    with pytest.raises(TaskError) as error:
        await home.go_home(game)
    assert error.value.code == "home_f5_panel_missing"
    assert game.press.await_count == 2


async def test_go_home_fails_when_house_panel_missing(monkeypatch):
    game = FakeHomeGame()
    game.state = "f5"
    monkeypatch.setattr(home, "_look", fake_look(game))
    monkeypatch.setattr(home, "PANEL_TIMEOUT", 0.01)
    monkeypatch.setattr(home, "HOUSE_ENTRY_WAIT", 0.01)
    async def ignore_house_tap(x, y, settle=0.8):
        game.taps.append((x, y))
    game.tap = ignore_house_tap
    with pytest.raises(TaskError) as error:
        await home.go_home(game)
    assert error.value.code == "home_house_panel_missing"
    assert game.taps.count(home.HOUSE_BUTTON) == 3


async def test_go_home_retaps_house_entry_until_panel_opens(monkeypatch):
    game = FakeHomeGame()
    game.state = "f5"
    clicks = []

    async def flaky_tap(x, y, settle=0.8):
        if abs(x - home.HOUSE_BUTTON[0]) < 1e-4:
            clicks.append((x, y))
            if len(clicks) >= 2:
                game.state = "house"
            return
        await FakeHomeGame.tap(game, x, y, settle)

    game.tap = flaky_tap
    monkeypatch.setattr(home, "_look", fake_look(game))
    monkeypatch.setattr(home, "HOUSE_ENTRY_WAIT", 0.01)
    result = await home.go_home(game)
    assert result == {"ok": True, "house_row": 2, "arrival": "confirmed"}
    assert len(clicks) == 2


async def test_go_home_reports_no_unlocked_house(monkeypatch):
    game = FakeHomeGame()
    game.state = "house"
    async def all_locked(game, name, region=None, threshold=home.THRESHOLD):
        if name == "house_panel":
            return {"x": 0.05, "y": 0.05, "score": 0.9} if game.state == "house" else None
        return {"x": 0.05, "y": 0.5, "score": 0.9} if name == "lock" else None
    monkeypatch.setattr(home, "_look", all_locked)
    with pytest.raises(TaskError) as error:
        await home.go_home(game)
    assert error.value.code == "home_no_unlocked_house"


async def test_go_home_reports_departure_not_triggered(monkeypatch):
    game = FakeHomeGame()
    game.state = "house"
    monkeypatch.setattr(home, "_look", fake_look(game))
    monkeypatch.setattr(home, "DEPART_TIMEOUT", 0.01)
    async def tap_card_only(x, y, settle=0.8):
        game.taps.append((x, y))
        if abs(x - home.CARD_X) < 1e-4:
            game.selected = round((y - home.CARD_TOP) / home.CARD_GAP)
    game.tap = tap_card_only
    with pytest.raises(TaskError) as error:
        await home.go_home(game)
    assert error.value.code == "home_departure_missing"


async def test_go_home_reports_missing_travel_button(monkeypatch):
    game = FakeHomeGame()
    game.state = "map_wait"
    monkeypatch.setattr(home, "TRAVEL_TIMEOUT", 0.01)
    monkeypatch.setattr(home, "_open_house_panel", AsyncMock())
    monkeypatch.setattr(home, "_depart_home", AsyncMock(return_value=1))
    async def no_teleport(game_, name, region=None, threshold=home.THRESHOLD):
        return None
    monkeypatch.setattr(home, "_look", no_teleport)
    with pytest.raises(TaskError) as error:
        await home.go_home(game)
    assert error.value.code == "home_travel_button_missing"


async def test_go_home_stops_when_tap_does_not_close_panel(monkeypatch):
    game = FakeHomeGame()
    game.state = "house"
    async def locked_first_only(game_, name, region=None, threshold=home.THRESHOLD):
        if name == "house_panel":
            return {"x": 0.05, "y": 0.05, "score": 0.9}
        if name == "lock":
            return {"x": 0.05, "y": region[1], "score": 0.9} if region[1] < 0.3 else None
        return None
    monkeypatch.setattr(home, "_look", locked_first_only)
    monkeypatch.setattr(home, "DEPART_TIMEOUT", 0.01)
    async def keep_open(x, y, settle=0.8):
        game.taps.append((x, y))
    game.tap = keep_open
    with pytest.raises(TaskError) as error:
        await home.go_home(game)
    assert error.value.code == "home_departure_missing"


async def test_match_finds_template_at_known_position():
    template = home._template("f5")
    th, tw = template.shape[:2]
    rng = np.random.default_rng(7)
    pixels = rng.integers(0, 255, (1080, 1920, 3), dtype=np.uint8)
    x, y = 300, 400
    pixels[y : y + th, x : x + tw] = template
    hit = home._match(pixels, "f5")
    assert hit is not None
    assert hit["x"] == pytest.approx((x + tw / 2) / 1920, abs=1e-3)
    assert hit["y"] == pytest.approx((y + th / 2) / 1080, abs=1e-3)
    assert hit["score"] > 0.99


def fake_routine(items, pending=None, unsupported=()):
    class _Status:
        def __init__(self, name):
            self.name = name

    active = pending is not None and ROW in pending
    status = {}
    if pending is not None:
        for task_id in pending:
            status[task_id] = _Status("RUNNING" if task_id == ROW else "PENDING")
    routine = SimpleNamespace(
        normalize_items=lambda: items,
        task_for_id=lambda task_id: None if task_id in unsupported else object(),
        task_status=status,
        current_task_key=ROW if active else None,
    )
    host = sys.modules.get("src.tasks.daily.DailyRoutineTask")
    if host is None:
        host = types.ModuleType("src.tasks.daily.DailyRoutineTask")
        host.DailyRoutineTask = type("DailyRoutineTask", (), {})
        sys.modules["src.tasks.daily.DailyRoutineTask"] = host
    task = SimpleNamespace(
        executor=SimpleNamespace(get_task_by_class=lambda cls: routine)
    )
    return task


def test_following_tasks_returns_enabled_supported_remaining_after_current():
    items = [
        {"id": "coffee", "enabled": True},
        {"id": ROW, "enabled": True},
        {"id": "daily_claim", "enabled": True},
        {"id": "furniture", "enabled": False},
        {"id": "gift", "enabled": True},
        {"id": "store_purchase", "enabled": True},
    ]
    task = fake_routine(
        items,
        pending=[ROW, "daily_claim", "furniture", "gift", "store_purchase"],
        unsupported=("store_purchase",),
    )
    assert following_tasks(task) == ["daily_claim", "gift"]


def test_following_tasks_excludes_items_no_longer_pending():
    items = [
        {"id": ROW, "enabled": True},
        {"id": "daily_claim", "enabled": True},
        {"id": "gift", "enabled": True},
    ]
    task = fake_routine(items, pending=[ROW, "gift"])
    assert following_tasks(task) == ["gift"]


def test_following_tasks_empty_when_last_or_inactive():
    last = fake_routine([{"id": ROW, "enabled": True}], pending=[ROW])
    assert following_tasks(last) == []

    items = [{"id": ROW, "enabled": True}, {"id": "daily_claim", "enabled": True}]
    task = fake_routine(items)
    task.executor.get_task_by_class(object).current_task_key = None
    assert following_tasks(task) == []

    task.executor.get_task_by_class = lambda cls: None
    assert following_tasks(task) == []
    assert following_tasks(None) == []


def test_following_tasks_empty_without_current_row():
    items = [{"id": "coffee", "enabled": True}, {"id": "daily_claim", "enabled": True}]
    assert following_tasks(fake_routine(items)) == []


async def test_finish_after_success_skips_home_with_following_tasks(monkeypatch):
    logs = []
    game = SimpleNamespace(
        ctx=SimpleNamespace(log=logs.append),
        task=SimpleNamespace(),
    )
    report = SimpleNamespace(flush=Mock())
    attempt = {}
    go_home = AsyncMock()
    monkeypatch.setattr(run, "following_tasks", lambda task: ["daily_claim", "gift"])
    monkeypatch.setattr(run, "go_home", go_home)
    await run.finish_after_success(game, report, attempt)
    go_home.assert_not_awaited()
    assert attempt["home"] == {"skipped": True, "following": ["daily_claim", "gift"]}
    assert any("原地停留" in line for line in logs)
    report.flush.assert_called()


async def test_finish_after_success_records_home_result(monkeypatch):
    logs = []
    game = SimpleNamespace(
        ctx=SimpleNamespace(log=logs.append),
        task=SimpleNamespace(),
    )
    report = SimpleNamespace(flush=Mock())
    attempt = {}
    go_home = AsyncMock(return_value={"ok": True, "house_row": 3, "arrival": "confirmed"})
    monkeypatch.setattr(run, "following_tasks", lambda task: [])
    monkeypatch.setattr(run, "go_home", go_home)
    await run.finish_after_success(game, report, attempt)
    go_home.assert_awaited_once_with(game)
    assert attempt["home"] == {"ok": True, "house_row": 3, "arrival": "confirmed"}
    assert any("第 3 张房产" in line for line in logs)


async def test_finish_after_success_keeps_success_when_home_fails(monkeypatch):
    logs = []
    game = SimpleNamespace(
        ctx=SimpleNamespace(log=logs.append),
        task=SimpleNamespace(),
    )
    report = SimpleNamespace(flush=Mock())
    attempt = {}
    go_home = AsyncMock(side_effect=TaskError("home_house_panel_missing", "未识别到房产面板"))
    monkeypatch.setattr(run, "following_tasks", lambda task: [])
    monkeypatch.setattr(run, "go_home", go_home)
    await run.finish_after_success(game, report, attempt)
    assert attempt["home"] == {
        "ok": False,
        "error": "home_house_panel_missing",
        "message": "未识别到房产面板",
    }
    assert any("传送回家未完成" in line for line in logs)


async def test_successful_execute_keeps_summary_when_home_fails(tmp_path, monkeypatch):
    from plugin.patrol.options import FULL, Options
    from plugin.patrol.report import Run

    game = SimpleNamespace(
        ctx=Run(Mock(), FULL, base=tmp_path),
        options=Options.testing(mode=FULL, pickups=False),
        capture_evidence=AsyncMock(return_value="frame.jpg"),
        input=SimpleNamespace(reason=None, release=AsyncMock()),
        task=SimpleNamespace(),
    )

    async def one_round(game, opt, run, attempt):
        return "完成"

    monkeypatch.setattr(run, "verify_machine", AsyncMock(return_value=None))
    monkeypatch.setattr(run, "one_round", one_round)
    monkeypatch.setattr(run.flow, "restore_original_party", AsyncMock(return_value=None))
    monkeypatch.setattr(run, "following_tasks", lambda task: [])
    monkeypatch.setattr(
        run, "go_home", AsyncMock(side_effect=TaskError("home_f5_panel_missing", "未识别到主面板"))
    )
    assert await run.execute(game) == "完成"
    assert game.ctx.data["attempts"][0]["home"]["ok"] is False
    assert game.ctx.data["attempts"][0]["home"]["error"] == "home_f5_panel_missing"


async def test_go_home_captures_home_screenshots_when_house_panel_missing(monkeypatch):
    game = FakeHomeGame()
    game.state = "f5"
    shots = []

    async def capture(label, **kwargs):
        shots.append(label)
        return "shot.jpg"

    game.capture_evidence = capture
    monkeypatch.setattr(home, "_look", fake_look(game))
    monkeypatch.setattr(home, "PANEL_TIMEOUT", 0.01)
    monkeypatch.setattr(home, "HOUSE_ENTRY_WAIT", 0.01)

    async def ignore_house_tap(x, y, settle=0.8):
        game.taps.append((x, y))

    game.tap = ignore_house_tap
    with pytest.raises(TaskError) as error:
        await home.go_home(game)
    assert error.value.code == "home_house_panel_missing"
    assert "home_f5_panel" in shots
    assert "home_house_entry_tapped" in shots
    assert "home_house_panel_missing" in shots
    assert "home_failed_home_house_panel_missing" in shots
