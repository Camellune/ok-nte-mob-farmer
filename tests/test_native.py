import asyncio
import json
import threading
import time
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import cv2
import numpy as np
import pytest

from plugin.patrol import native, run
from plugin.patrol.errors import Stopped, TaskError
from plugin.patrol.modules.overworld_v2 import detention
from plugin.patrol.modules.overworld_v2.vision import phone_menu_visible
from plugin.patrol.options import FULL, HERE, Options
from plugin.patrol.report import Run


def game_stub(tmp_path, _options=None, **config):
    channel = Mock()
    executor = SimpleNamespace(
        exit_event=threading.Event(),
        current_job=None,
        paused=False,
        debug_mode=False,
        interaction=channel,
        next_frame=Mock(),
    )
    task = Mock(executor=executor, _enabled=True)
    task.is_foreground.return_value = True
    options = _options or Options.parse(config)
    game = native.NativeGame(task, options, Run(task, options.mode, base=tmp_path))
    return game, channel


def test_first_run_is_full_without_automatic_spending():
    opt = Options.parse({})
    assert opt.mode == FULL
    assert (opt.budget, opt.max_retries) == (0, 3)
    assert (opt.pickups, opt.screenshots) == (True, True)
    assert (opt.strafe, opt.camera_scale, opt.minutes) == (1.3, 7.0, 30)


def test_windows_locked_report_has_fallback(tmp_path, monkeypatch):
    game, _ = game_stub(tmp_path)
    monkeypatch.setattr(type(tmp_path), "replace", Mock(side_effect=PermissionError("locked")))
    game.ctx.finish("success", "complete")
    (backup,) = game.ctx.folder.glob("report-*.json")
    assert json.loads(backup.read_text("utf-8"))["status"] == "success"


@pytest.mark.parametrize(
    "values",
    [
        {"统计素材": "false"},
        {"保留现场截图": 1},
    ],
)
def test_reject_bad_config(values):
    with pytest.raises(TaskError):
        Options.parse(values)


def test_written_down_values_ignore_config_override():
    opt = Options.parse(
        {
            "失败重试次数": 99,
            "本轮时限（分钟）": -5,
            "罚款总上限（方斯）": -1,
            "电话亭左移（毫秒）": 99999,
            "镜头每度移动量": float("nan"),
            "运行到": "仅核对电话亭和编队",
            "起点": "已在南侧电话亭，核对后出发",
        }
    )
    assert (opt.max_retries, opt.minutes, opt.budget) == (3, 30, 0)
    assert (opt.strafe, opt.camera_scale) == (1.3, 7.0)
    assert (opt.mode, opt.start) == (FULL, "自动传送至南侧电话亭")


@pytest.mark.parametrize("event", ["pause", "disable", "job", "exit", "change"])
async def test_release_keys_on_host_interruption(tmp_path, event):
    game, channel = game_stub(tmp_path)
    ctl, executor = game.input, game.task.executor
    await ctl.key_down("W")
    await ctl.key_down("w")
    await ctl.key_down("ShiftLeft")
    if event == "pause":
        executor.paused = True
    if event == "disable":
        game.task._enabled = False
    if event == "job":
        executor.current_job = SimpleNamespace(cancel_requested=True)
    if event == "exit":
        executor.exit_event.set()
    if event == "change":
        executor.interaction = Mock()
    with pytest.raises(Stopped):
        await ctl.key_down("D")
    assert not ctl.held
    assert ctl.user_stopped
    assert [c.args[0] for c in channel.send_key_down.call_args_list] == ["w", "shift"]
    assert sorted(c.args[0] for c in channel.send_key_up.call_args_list) == ["shift", "w"]
    with pytest.raises(Stopped):
        await game.tap(0.5, 0.5, settle=0)
    game.task.click.assert_not_called()


async def test_focus_loss_waits_until_window_returns(tmp_path):
    game, channel = game_stub(tmp_path)
    ctl = game.input
    await ctl.key_down("w")
    game.task.is_foreground.return_value = False
    outcome = {}

    def resume():
        ctl.check()
        outcome["resumed"] = True

    worker = threading.Thread(target=resume)
    worker.start()
    deadline = time.monotonic() + 2
    while not channel.send_key_up.called and time.monotonic() < deadline:
        time.sleep(0.02)
    assert channel.send_key_up.called
    assert not ctl.held and ctl.reason is None and not ctl.user_stopped
    assert worker.is_alive()
    game.task.is_foreground.return_value = True
    worker.join(2)
    assert outcome.get("resumed") and not worker.is_alive()
    assert ctl.reason is None


async def test_focus_wait_still_honors_pause(tmp_path):
    game, channel = game_stub(tmp_path)
    ctl, executor = game.input, game.task.executor
    game.task.is_foreground.return_value = False
    outcome = {}

    def wait():
        try:
            ctl.check()
        except Stopped as error:
            outcome["reason"] = str(error)

    worker = threading.Thread(target=wait)
    worker.start()
    deadline = time.monotonic() + 2
    while not ctl._window_waiting and time.monotonic() < deadline:
        time.sleep(0.02)
    assert ctl._window_waiting
    executor.paused = True
    worker.join(2)
    assert not worker.is_alive()
    assert "已暂停" in outcome["reason"]
    assert ctl.user_stopped


async def test_missing_frame_is_a_failure_not_a_user_stop(tmp_path):
    game, _ = game_stub(tmp_path)
    game.task.executor.next_frame.return_value = None
    with pytest.raises(Stopped, match="游戏截图不可用"):
        await game.frame(fresh=True)
    assert game.input.reason == "游戏截图不可用"
    assert not game.input.user_stopped


async def test_watchdog_releases_through_blocking_capture(tmp_path):
    game, channel = game_stub(tmp_path)
    done = threading.Event()
    channel.send_key_up.side_effect = lambda key: done.set()
    with game.input.active():
        await game.input.key_down("w")
        game.task.executor.paused = True
        assert done.wait(1.0)
        assert not game.input.held
        assert game.input.reason
    assert not game.input.watch.is_alive()


async def test_cancellation_interrupts_long_leg_without_issuing_recovery(tmp_path, monkeypatch):
    game, channel = game_stub(tmp_path)

    async def leg(game):
        await game.input.key_down("a")
        game.task.executor.paused = True
        await asyncio.sleep(10)

    monkeypatch.setattr(run, "execute", leg)
    monkeypatch.setattr(run, "recover_failure", AsyncMock())
    with pytest.raises(Stopped):
        await asyncio.wait_for(run.run_guarded(game), 1)
    run.recover_failure.assert_not_called()
    channel.send_key_up.assert_called_once_with("a")


async def test_ocr_screen_scaling_and_evidence_mask(tmp_path):
    game, _ = game_stub(tmp_path)
    game.task.executor.next_frame.return_value = np.full((1440, 2560, 4), 253, np.uint8)
    game.task.ocr.return_value = [
        SimpleNamespace(x=1466, y=770, width=140, height=44, name="编 队", confidence=0.92)
    ]
    hit = await game.find("编队", (0.5, 0.5, 0.25, 0.25))
    assert hit.x == pytest.approx(0.6)
    assert hit.y == pytest.approx(0.55)
    await game.texts((0.5, 0.5, 0.25, 0.25))
    game.task.ocr.assert_called_once()
    assert game.task.ocr.call_args.kwargs["frame"].shape == (1440, 2560, 3)
    assert (
        game.task.ocr.call_args.kwargs["x"],
        game.task.ocr.call_args.kwargs["y"],
        game.task.ocr.call_args.kwargs["to_x"],
        game.task.ocr.call_args.kwargs["to_y"],
    ) == (0.5, 0.5, 0.75, 0.75)
    frame = game.current
    await game.tap(hit.x, hit.y, settle=0)
    assert game.task.click.call_args.args == (1536, 792)
    assert game.current is None
    name = await game.capture_evidence("现场/安全", frame=frame)
    game.ctx.finish("success", "测试")
    data = json.loads((game.ctx.folder / "report.json").read_text("utf-8"))
    assert data["images"] == [name] and data["status"] == "success"
    image = cv2.imdecode(np.frombuffer((game.ctx.folder / name).read_bytes(), np.uint8), cv2.IMREAD_COLOR)
    assert image[-20:].max() < 10 and frame.pixels[-1].min() == 253


async def test_read_pickups_uses_full_device_frame_region_ocr(tmp_path):
    game, _ = game_stub(tmp_path)
    game.task.executor.next_frame.return_value = np.full((1440, 2560, 3), 253, np.uint8)
    await game.frame(fresh=True)
    game.task.ocr.return_value = [
        SimpleNamespace(x=120, y=600, width=27, height=27, name="甲硬币 × 44", confidence=0.95)
    ]
    region = (0.0, 448 / 1080, 420 / 1920, 345 / 1080)
    crop = np.zeros((345, 420, 3), np.uint8)
    result = await game.read_pickups(crop, region)
    kwargs = game.task.ocr.call_args.kwargs
    assert kwargs["frame"].shape == (1440, 2560, 3)
    assert kwargs["x"] == pytest.approx(0.0)
    assert kwargs["y"] == pytest.approx(448 / 1080)
    assert kwargs["to_x"] == pytest.approx(420 / 1920)
    assert kwargs["to_y"] == pytest.approx((448 + 345) / 1080)
    assert result["texts"] == ["甲硬币 × 44"]
    box = result["boxes"][0]
    assert box[0][0] == pytest.approx(90.0)
    assert box[0][1] == pytest.approx(2.0)


async def test_on_other_device_notice_no_more_input(tmp_path):
    game, _ = game_stub(tmp_path)
    game.task.executor.next_frame.return_value = np.zeros((1080, 1920, 3), np.uint8)
    game.task.ocr.return_value = [
        SimpleNamespace(
            x=600,
            y=510,
            width=690,
            height=45,
            confidence=0.97,
            name="账号已在其他设备登录，此客户端被强制下线",
        )
    ]
    with pytest.raises(Stopped):
        await game.texts()
    assert game.input.reason
    game.task.click.assert_not_called()


async def test_manual_start_requires_player_near_booth(tmp_path, monkeypatch):
    game, channel = game_stub(tmp_path, _options=Options.testing(start=HERE))
    game.task.executor.next_frame.return_value = np.zeros((1080, 1920, 3), np.uint8)
    monkeypatch.setattr(native, "open_map", AsyncMock())
    monkeypatch.setattr(native, "find_north", AsyncMock(return_value=(700, 370)))
    monkeypatch.setattr(native, "arrow", lambda *args: None)
    with pytest.raises(TaskError, match="未在南侧电话亭旁"):
        await game.start_from_booth()
    channel.send_key_down.assert_not_called()
    game.task.click.assert_not_called()
    assert game.manual_start


async def test_zero_budget_stops_before_detention_dialogue(tmp_path):
    game, channel = game_stub(tmp_path)
    with pytest.raises(TaskError, match="自动交罚款未启用"):
        await detention.leave_detention(game, teleport=True)
    channel.send_key_down.assert_not_called()
    game.task.click.assert_not_called()
    game.task.executor.next_frame.assert_not_called()


async def test_total_budget_checked_before_modal_confirmation(tmp_path):
    game, _ = game_stub(tmp_path, _options=Options.testing(budget=1000, screenshots=False))
    game.record_fine(800)
    game.find = AsyncMock(return_value=SimpleNamespace(x=0.8, y=0.8))
    game.texts = AsyncMock(return_value=[SimpleNamespace(text="缴纳罚款 300", score=0.97)])
    with pytest.raises(TaskError, match="超出本轮剩余额度"):
        await detention._confirm_fine_modal(game)
    assert game.detention_fine_limit == 200 and game.ctx.data["fines"] == [800]
    game.task.click.assert_not_called()


def menu_hit(text, score=0.9):
    return SimpleNamespace(text=text, score=score)


@pytest.mark.parametrize(
    ("texts", "expected"),
    [
        ([menu_hit("猎人等级 51"), menu_hit("鉴别等级 6")], True),
        ([menu_hit("猎人等级51"), menu_hit("鉴别等级")], True),
        ([menu_hit("猎人等级 51 鉴别等级 6")], True),
        ([menu_hit("猎人等级 51")], False),
        ([menu_hit("鉴别等级 6")], False),
        ([menu_hit("猎人等级 51"), menu_hit("等级 6")], False),
        ([menu_hit("鉴别等级 6"), menu_hit("等级 51")], False),
        ([menu_hit("猎人等级 51"), menu_hit("鉴别")], False),
        ([menu_hit("猎人"), menu_hit("鉴别等级 6")], False),
        ([menu_hit("猎人等级"), menu_hit("鉴别等级")], True),
        ([menu_hit("等级 51"), menu_hit("等级 6")], False),
        ([menu_hit("猎人等级 51", 0.5), menu_hit("鉴别等级 6", 0.5)], False),
        ([menu_hit("商城"), menu_hit("活动"), menu_hit("时间系统")], False),
        ([menu_hit("环期赏令", 0.9)], False),
        ([menu_hit("警戒"), menu_hit("通缉")], False),
    ],
)
def test_phone_menu_detection_uses_level_rows(texts, expected):
    assert phone_menu_visible(texts) is expected


async def test_phone_detects_open_menu_without_sending_input(tmp_path):
    game, _ = game_stub(tmp_path)
    game.task.executor.next_frame.return_value = np.zeros((1080, 1920, 3), np.uint8)
    game.task.ocr.return_value = [
        SimpleNamespace(x=0, y=0, width=10, height=10, name="猎人等级 51", confidence=0.92),
        SimpleNamespace(x=0, y=0, width=10, height=10, name="鉴别等级 6", confidence=0.91),
    ]
    game.press = AsyncMock()
    await game.phone()
    game.press.assert_not_awaited()


async def test_phone_opens_with_escape_and_waits_for_menu(tmp_path):
    game, _ = game_stub(tmp_path)
    game.ensure_map = AsyncMock()
    game.press = AsyncMock()
    game.phone_menu_open = AsyncMock(side_effect=[False, False, True])
    await game.phone()
    game.ensure_map.assert_awaited_once()
    game.press.assert_awaited_once_with("Escape")


async def test_phone_reports_unknown_page(tmp_path, monkeypatch):
    game, _ = game_stub(tmp_path)
    game.ensure_map = AsyncMock()
    game.press = AsyncMock()
    game.phone_menu_open = AsyncMock(return_value=False)
    monkeypatch.setattr(native, "time", SimpleNamespace(monotonic=iter([0.0, 99.0]).__next__))
    with pytest.raises(TaskError, match="未识别到手机主菜单"):
        await game.phone()
    assert game.press.await_args_list[-1].args == ("Escape",)


async def test_dismiss_overlays_closes_clock_page(tmp_path):
    game, _ = game_stub(tmp_path)
    game.task.executor.next_frame.return_value = np.zeros((1080, 1920, 3), np.uint8)
    game.task.ocr.return_value = [
        SimpleNamespace(x=0, y=0, width=10, height=10, name="时间系统", confidence=0.9),
    ]
    game.press = AsyncMock()
    assert await game.dismiss_overlays() is True
    game.press.assert_awaited_once_with("Escape", settle=0.5)


async def test_wait_map_dismisses_phone_menu(tmp_path):
    game, _ = game_stub(tmp_path)
    game.task.executor.next_frame.return_value = np.zeros((1080, 1920, 3), np.uint8)
    game.task.ocr.return_value = []
    game.press = AsyncMock()
    game.phone_menu_open = AsyncMock(return_value=True)
    game.map_ready = AsyncMock(side_effect=[False, True])
    await game.wait_map(timeout=2)
    game.press.assert_awaited_once_with("Escape", settle=0.5)
