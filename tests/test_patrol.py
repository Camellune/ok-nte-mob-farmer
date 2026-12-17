import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import numpy as np
import pytest

from plugin.patrol import run
from plugin.patrol.assets_io import read_image
from plugin.patrol.common.party import PartyPanel
from plugin.patrol.errors import TaskError
from plugin.patrol.modules.overworld_v2 import vision
from plugin.patrol.modules.overworld_v2 import workflow as flow
from plugin.patrol.modules.overworld_v2.driving import CruiseResult
from plugin.patrol.options import BOARD, CHECK, FULL, GATE, ROAD, Options
from plugin.patrol.report import Run

FIXTURES = Path(__file__).parent / "fixtures" / "overworld_v2"


def test_vehicle_model_on_cruiser():
    cars = vision.vehicle_candidates(read_image(FIXTURES / "cruiser_under_fire.jpg"))
    assert cars and cars[0].confidence > 0.32
    assert cars[0].center == pytest.approx((0.5022, 0.4928), abs=0.015)


def test_drive_prompt_must_be_selected():
    frame = np.zeros((1080, 1920, 3), np.uint8)
    frame[515:661, 1090:1340] = read_image(FIXTURES / "police_driver_prompt.png")
    assert vision.selected_drive_row(frame)
    key = frame[535:580, 1090:1145].copy()
    frame[535:580, 1090:1145] = 0
    frame[598:643, 1090:1145] = key
    assert not vision.selected_drive_row(frame)
    assert vision.drive_scroll_direction(frame) == -120


@pytest.mark.parametrize(
    ("mode", "expect"),
    [
        (CHECK, ["booth"]),
        (ROAD, ["booth", "road"]),
        (BOARD, ["booth", "road", "clock", "star", "board", "clear"]),
        (GATE, ["booth", "road", "clock", "star", "board", "gate", "clear"]),
        (FULL, ["booth", "road", "clock", "star", "board", "gate", "patrol", "clear"]),
    ],
)
async def test_selected_endpoints_and_final_receipt(tmp_path, monkeypatch, mode, expect):
    # Swap the game-facing stages for deterministic observations, but keep the
    # actual stage sequencing, route construction, callbacks and JSON serialization.
    game = SimpleNamespace(
        ctx=Run(Mock(), mode, base=tmp_path),
        options=Options.testing(mode=mode, pickups=False),
        capture_evidence=AsyncMock(return_value="frame.jpg"),
        last_parked_world_map=(100, None, None),
    )
    seen = []

    def stage(key, reply):
        async def do(*args, **kwargs):
            seen.append(key)
            return reply

        return do

    monkeypatch.setattr(run, "verify_machine", AsyncMock(return_value=None))
    monkeypatch.setattr(
        run, "go_home", AsyncMock(return_value={"ok": True, "house_row": 1, "arrival": "confirmed"})
    )
    party = {"team_slot": 6, "slot": 2, "name": "残虹"}
    monkeypatch.setattr(
        flow, "stage_prepare", stage("booth", {"party_selection": party, "phone": "active"})
    )
    monkeypatch.setattr(flow, "stage_flag_and_camp", stage("road", {}))
    monkeypatch.setattr(flow, "stage_set_camp_time", stage("clock", {}))
    monkeypatch.setattr(flow, "stage_trigger_wanted", stage("star", {}))
    monkeypatch.setattr(
        flow,
        "stealth_and_board",
        stage("board", {"boarded": True, "camp_departure": {"point": [0.2, 1.5]}}),
    )
    monkeypatch.setattr(
        run,
        "drive_to_doorstep",
        stage("gate", {"stopped": True, "gate": run.DOORSTEP.point, "heading": 0.0, "position_error": 0.0}),
    )
    monkeypatch.setattr(
        flow, "stage_clear_wanted_via_tutorial", stage("clear", {"stars": 0, "wanted_cleared": True})
    )
    monkeypatch.setattr(flow, "_brake_to_rest", AsyncMock())
    monkeypatch.setattr(flow, "set_patrol_reference", AsyncMock())
    monkeypatch.setattr(flow, "wait_at_central_parking", AsyncMock(return_value={}))

    async def follow_route(game, legs, *, on_leg_done, **kwargs):
        seen.append("patrol")
        results = []
        assert len(legs) == 17 and legs[0].start == run.DOORSTEP.point
        for leg in legs:
            result = CruiseResult(
                leg.index,
                leg.from_name,
                leg.to_name,
                leg.terrain,
                leg.end,
                3,
                0,
                True,
                heading=0,
                stopped_map_verified=True,
            )
            await on_leg_done(result)
            results.append(result)
        return results

    monkeypatch.setattr(flow, "cruise_circuit", follow_route)
    message = await run.execute(game)
    game.ctx.finish("success", message)
    assert seen == expect
    receipt = json.loads((game.ctx.folder / "report.json").read_text("utf-8"))
    assert receipt["attempts"][0]["party"] == party
    if mode == FULL:
        assert receipt["patrol"]["legs_completed"] == 17
        assert len(receipt["patrol"]["patrol_photos"]) == 17
        assert receipt["tutorial"]["stars"] == 0
    if mode in (CHECK, ROAD):
        assert "tutorial" not in receipt


async def test_no_driver_confirmed_means_no_cruising(monkeypatch, tmp_path):
    game = SimpleNamespace(
        ctx=Run(Mock(), FULL, base=tmp_path),
        options=Options.testing(),
        capture_evidence=AsyncMock(),
    )
    monkeypatch.setattr(run, "verify_machine", AsyncMock(return_value=None))
    monkeypatch.setattr(
        flow, "stage_prepare", AsyncMock(return_value={"phone": "active", "party_selection": {}})
    )
    for name in ("stage_flag_and_camp", "stage_set_camp_time", "stage_trigger_wanted", "stealth_and_board"):
        monkeypatch.setattr(flow, name, AsyncMock(return_value={}))
    monkeypatch.setattr(run, "drive_to_doorstep", AsyncMock())
    with pytest.raises(TaskError, match="未确认驾驶位"):
        await run.execute(game)
    run.drive_to_doorstep.assert_not_called()


async def test_current_party_with_canhong_is_confirmed_without_scanning(monkeypatch):
    game = SimpleNamespace(input=AsyncMock(), capture_evidence=AsyncMock(return_value=None))
    read = AsyncMock(
        return_value={"slot": 3, "members": ["角色甲", "残虹", "角色丙", "角色丁"]}
    )
    focus = AsyncMock()
    monkeypatch.setattr(flow, "open_party", AsyncMock(return_value=PartyPanel(3, True)))
    monkeypatch.setattr(flow, "focus_preset", focus)
    monkeypatch.setattr(flow, "read_party", read)
    monkeypatch.setattr(flow, "enable_selected", AsyncMock())
    monkeypatch.setattr(flow, "close_party", AsyncMock())
    party = await flow.verify_canhong_party(game)
    assert party["slot"] == 3
    assert game.police_pickup_member == (2, "残虹")
    assert game.police_original_party is None
    focus.assert_not_awaited()
    flow.enable_selected.assert_not_awaited()
    flow.close_party.assert_awaited_once()


async def test_missing_canhong_records_current_party_then_scans_presets(monkeypatch):
    game = SimpleNamespace(input=AsyncMock(), capture_evidence=AsyncMock(return_value=None))
    observed = []
    current = ["角色甲", "角色乙", "角色丙", "角色丁"]

    async def focus(_, slot):
        observed.append(slot)
        return PartyPanel(slot, slot == 3)

    async def read(_, slot, **kwargs):
        return {"slot": slot, "members": current if slot == 3 else ["角色甲", "残虹"]}

    monkeypatch.setattr(flow, "open_party", AsyncMock(return_value=PartyPanel(3, True)))
    monkeypatch.setattr(flow, "focus_preset", focus)
    monkeypatch.setattr(flow, "read_party", read)
    monkeypatch.setattr(flow, "enable_selected", AsyncMock())
    monkeypatch.setattr(flow, "close_party", AsyncMock())
    party = await flow.verify_canhong_party(game)
    assert party["slot"] == 1 and game.police_pickup_member == (2, "残虹")
    assert game.police_original_party == {"team_slot": 3, "members": current}
    assert observed == [1]
    flow.enable_selected.assert_awaited_once_with(game, PartyPanel(1, False))
    flow.close_party.assert_awaited_once()


async def test_no_canhong_in_any_preset_aborts_after_recording_current(monkeypatch):
    game = SimpleNamespace(input=AsyncMock(), capture_evidence=AsyncMock(return_value=None))
    observed = []
    current = ["角色甲", "角色乙", "角色丙", "角色丁"]

    async def focus(_, slot):
        observed.append(slot)
        return PartyPanel(slot, slot == 6)

    async def read(_, slot, **kwargs):
        return {"slot": slot, "members": current if slot == 6 else ["角色甲", "角色乙"]}

    async def abort(game, code, message, **kwargs):
        raise TaskError(code, message, details=kwargs.get("state"))

    monkeypatch.setattr(flow, "open_party", AsyncMock(return_value=PartyPanel(6, True)))
    monkeypatch.setattr(flow, "focus_preset", focus)
    monkeypatch.setattr(flow, "read_party", read)
    monkeypatch.setattr(flow, "enable_selected", AsyncMock())
    monkeypatch.setattr(flow, "close_party", AsyncMock())
    monkeypatch.setattr(flow, "safe_abort", abort)
    with pytest.raises(TaskError, match="未读到残虹"):
        await flow.verify_canhong_party(game)
    assert observed == [1, 2, 3, 4, 5]
    assert game.police_original_party == {"team_slot": 6, "members": current}
    flow.enable_selected.assert_not_awaited()
    flow.close_party.assert_awaited_once()


@pytest.mark.parametrize("position", [1, 2, 3, 4])
async def test_canhong_slot_found_at_any_position(monkeypatch, position):
    game = SimpleNamespace(input=AsyncMock(), capture_evidence=AsyncMock(return_value=None))
    members = ["角色甲", "角色乙", "角色丙", "角色丁"]
    members[position - 1] = "残虹"

    async def read(_, slot, **kwargs):
        return {"slot": slot, "members": members}

    monkeypatch.setattr(flow, "open_party", AsyncMock(return_value=PartyPanel(3, True)))
    monkeypatch.setattr(flow, "focus_preset", AsyncMock(return_value=PartyPanel(3, True)))
    monkeypatch.setattr(flow, "read_party", read)
    monkeypatch.setattr(flow, "close_party", AsyncMock())
    party = await flow.verify_canhong_party(game)
    assert party["slot"] == 3
    assert game.police_pickup_member == (position, "残虹")
    flow.close_party.assert_awaited_once()


@pytest.mark.parametrize(
    ("details", "can_retry"),
    [
        ({}, False),
        ({"recovery": {"wanted_cleared": True}}, True),
        ({"recovery": {"wanted_cleared": True}, "driver_evidence": "proof.jpg"}, False),
        ({"recovery": {"wanted_cleared": True}, "driver_evidence": None}, False),
        ({"detention": {"released": True, "phone": "locked"}}, False),
        ({"detention": {"released": True, "phone": "active"}}, True),
    ],
)
async def test_retry_only_from_verified_recovery(details, can_retry):
    game = SimpleNamespace(input=AsyncMock())
    error = TaskError("overworld_v2_boarding_failed", "blocked", details=details)
    attempt = AsyncMock(side_effect=[error, {"ok": True}])
    if can_retry:
        assert await flow.pickup_with_retries(game, attempt, 1, AsyncMock()) == {"ok": True}
        assert attempt.await_count == 2
    else:
        with pytest.raises(TaskError):
            await flow.pickup_with_retries(game, attempt, 1, AsyncMock())
        assert attempt.await_count == 1


async def test_board_mode_stops_before_throttle(monkeypatch):
    game = SimpleNamespace(
        input=AsyncMock(),
        options=Options.testing(mode=BOARD),
        frame=AsyncMock(return_value=SimpleNamespace(pixels=np.zeros((1080, 1920, 3), np.uint8))),
        capture_evidence=AsyncMock(),
    )
    monkeypatch.setattr(flow, "police_driver_meter", lambda img: True)
    monkeypatch.setattr(flow, "_brake_to_rest", AsyncMock())
    monkeypatch.setattr(flow, "launch_toward_west", AsyncMock())
    result = await flow._launch_locked_cruiser(game, "test", 0, to_camp=True)
    assert result["boarded"] and "camp_departure" not in result
    flow._brake_to_rest.assert_awaited_once_with(game, "Space")
    flow.launch_toward_west.assert_not_called()



def _retry_game(tmp_path, *, mode=FULL, retries=3):
    return SimpleNamespace(
        ctx=Run(Mock(), mode, base=tmp_path),
        options=Options.testing(mode=mode, pickups=False, max_retries=retries),
        input=SimpleNamespace(reason=None, release=AsyncMock()),
        capture_evidence=AsyncMock(return_value="frame.jpg"),
    )


def _fail_until(monkeypatch, code, message, failures, *, boarded=True):
    calls = []

    async def one_round(game, opt, run, attempt):
        calls.append(attempt)
        if len(calls) <= failures:
            attempt["boarded"] = boarded
            raise TaskError(code, message)
        attempt["boarded"] = True
        return "完成"

    monkeypatch.setattr(run, "verify_machine", AsyncMock(return_value=None))
    monkeypatch.setattr(run, "one_round", one_round)
    monkeypatch.setattr(
        run, "go_home", AsyncMock(return_value={"ok": True, "house_row": 1, "arrival": "confirmed"})
    )
    return calls


async def test_boarded_failure_dismounts_clears_and_restarts(tmp_path, monkeypatch):
    game = _retry_game(tmp_path)
    calls = _fail_until(monkeypatch, "overworld_v2_patrol_end_unconfirmed", "地图确认位置失败", 1)
    recovery = AsyncMock(return_value=True)
    monkeypatch.setattr(flow, "restart_clear_wanted", recovery)
    assert await run.execute(game) == "完成"
    assert len(calls) == 2
    recovery.assert_awaited_once()
    assert game.ctx.data["attempts"][0]["failure"]["code"] == "overworld_v2_patrol_end_unconfirmed"
    assert game.ctx.data["attempts"][0]["recovery"] is True
    assert game.ctx.data["attempts"][1]["retry"] == 1


async def test_before_board_failure_restarts_without_dismount(tmp_path, monkeypatch):
    game = _retry_game(tmp_path)
    calls = _fail_until(monkeypatch, "boarding_unconfirmed", "未确认驾驶位", 1, boarded=False)
    recovery = AsyncMock()
    monkeypatch.setattr(flow, "restart_clear_wanted", recovery)
    assert await run.execute(game) == "完成"
    assert len(calls) == 2
    recovery.assert_not_awaited()
    assert "recovery" not in game.ctx.data["attempts"][0]


async def test_retry_cap_stops_after_three(tmp_path, monkeypatch):
    game = _retry_game(tmp_path, retries=3)
    calls = _fail_until(monkeypatch, "overworld_v2_patrol_end_unconfirmed", "地图确认位置失败", 99)
    monkeypatch.setattr(flow, "restart_clear_wanted", AsyncMock(return_value=True))
    with pytest.raises(TaskError, match="地图确认位置失败"):
        await run.execute(game)
    assert len(calls) == 4
    assert len(game.ctx.data["attempts"]) == 4


async def test_non_retryable_error_stops_immediately(tmp_path, monkeypatch):
    game = _retry_game(tmp_path)
    calls = _fail_until(monkeypatch, "no_video", "截图纯色", 99)
    monkeypatch.setattr(flow, "restart_clear_wanted", AsyncMock(return_value=True))
    with pytest.raises(TaskError, match="截图纯色"):
        await run.execute(game)
    assert len(calls) == 1


async def test_check_and_road_never_retry(tmp_path, monkeypatch):
    for mode in (CHECK, ROAD):
        game = _retry_game(tmp_path, mode=mode)
        calls = _fail_until(monkeypatch, "boarding_unconfirmed", "未确认驾驶位", 99)
        monkeypatch.setattr(flow, "restart_clear_wanted", AsyncMock(return_value=True))
        with pytest.raises(TaskError, match="未确认驾驶位"):
            await run.execute(game)
        assert len(calls) == 1


def test_plugin_task_group_locked():
    from plugin.patrol.group_lock import FixedGroup

    class Dummy:
        group_name = FixedGroup("日常/周常")

    task = Dummy()
    task.group_name = "异环 · 自动废弃演训场"
    assert task.group_name == "日常/周常"


def test_config_layout_sub_config_and_hidden():
    from plugin.patrol.options import CHOICES, DEFAULTS, HIDDEN

    assert set(CHOICES) == set()
    assert set(DEFAULTS) == {"统计素材", "保留现场截图"}
    assert {
        "失败重试次数",
        "脱困重试次数",
        "本轮时限（分钟）",
        "罚款总上限（方斯）",
        "电话亭左移（毫秒）",
        "镜头每度移动量",
        "运行到",
        "起点",
    } <= set(HIDDEN)
    assert {"取车方式", "出场角色", "编队"}.isdisjoint(DEFAULTS)



async def test_restore_original_party_skips_without_original(monkeypatch):
    game = SimpleNamespace(police_original_party=None)
    open_party = AsyncMock()
    monkeypatch.setattr(flow, "open_party", open_party)
    assert await flow.restore_original_party(game) is None
    open_party.assert_not_awaited()


async def test_restore_original_party_switches_back_and_enables(monkeypatch):
    game = SimpleNamespace(
        police_original_party={"team_slot": 2, "members": ["甲", "乙", "丙", "丁"]},
        ctx=SimpleNamespace(log=Mock()),
    )
    monkeypatch.setattr(flow, "open_party", AsyncMock(return_value=PartyPanel(5, True)))
    focus = AsyncMock(return_value=PartyPanel(2, False))
    monkeypatch.setattr(flow, "focus_preset", focus)
    enable = AsyncMock()
    monkeypatch.setattr(flow, "enable_selected", enable)
    close = AsyncMock()
    monkeypatch.setattr(flow, "close_party", close)
    result = await flow.restore_original_party(game)
    assert result == {"restored": True, "team_slot": 2}
    focus.assert_awaited_once_with(game, 2)
    enable.assert_awaited_once_with(game, PartyPanel(2, False))
    close.assert_awaited_once_with(game)


async def test_restore_original_party_keeps_slot_when_already_active(monkeypatch):
    game = SimpleNamespace(police_original_party={"team_slot": 4, "members": []})
    monkeypatch.setattr(flow, "open_party", AsyncMock(return_value=PartyPanel(4, True)))
    focus = AsyncMock()
    monkeypatch.setattr(flow, "focus_preset", focus)
    enable = AsyncMock()
    monkeypatch.setattr(flow, "enable_selected", enable)
    monkeypatch.setattr(flow, "close_party", AsyncMock())
    result = await flow.restore_original_party(game)
    assert result == {"restored": True, "team_slot": 4}
    focus.assert_not_awaited()
    enable.assert_awaited_once_with(game, PartyPanel(4, True))


async def test_restore_original_party_failure_is_reported_without_raising(monkeypatch):
    game = SimpleNamespace(police_original_party={"team_slot": 3, "members": []})
    monkeypatch.setattr(
        flow, "open_party", AsyncMock(side_effect=TaskError("party_open_failed", "未打开编队页面"))
    )
    close = AsyncMock()
    monkeypatch.setattr(flow, "close_party", close)
    result = await flow.restore_original_party(game)
    assert result == {"restored": False, "team_slot": 3, "error": "party_open_failed"}
    close.assert_awaited_once()


async def test_second_attempt_keeps_first_original_party_record(monkeypatch):
    game = SimpleNamespace(input=AsyncMock(), capture_evidence=AsyncMock(return_value=None))
    game.police_original_party = {"team_slot": 3, "members": ["甲", "乙", "丙", "丁"]}

    async def read(_, slot, **kwargs):
        return {"slot": slot, "members": ["残虹", "乙", "丙", "丁"]}

    monkeypatch.setattr(flow, "open_party", AsyncMock(return_value=PartyPanel(1, True)))
    monkeypatch.setattr(flow, "read_party", read)
    monkeypatch.setattr(flow, "close_party", AsyncMock())
    party = await flow.verify_canhong_party(game)
    assert party["slot"] == 1
    assert game.police_original_party == {"team_slot": 3, "members": ["甲", "乙", "丙", "丁"]}


async def test_successful_round_restores_original_party(tmp_path, monkeypatch):
    game = _retry_game(tmp_path)

    async def one_round(game, opt, run, attempt):
        game.police_original_party = {"team_slot": 2, "members": []}
        return "完成"

    monkeypatch.setattr(run, "verify_machine", AsyncMock(return_value=None))
    monkeypatch.setattr(run, "one_round", one_round)
    restore = AsyncMock(return_value={"restored": True, "team_slot": 2})
    monkeypatch.setattr(flow, "restore_original_party", restore)
    home = AsyncMock(return_value={"ok": True, "house_row": 1, "arrival": "confirmed"})
    monkeypatch.setattr(run, "go_home", home)
    assert await run.execute(game) == "完成"
    restore.assert_awaited_once_with(game)
    home.assert_awaited_once_with(game)
    assert game.ctx.data["attempts"][0]["party_restore"] == {"restored": True, "team_slot": 2}
    assert game.ctx.data["attempts"][0]["home"] == {"ok": True, "house_row": 1, "arrival": "confirmed"}


async def test_failed_round_does_not_restore_original_party(tmp_path, monkeypatch):
    game = _retry_game(tmp_path, retries=0)

    async def one_round(game, opt, run, attempt):
        raise TaskError("overworld_v2_patrol_end_unconfirmed", "地图确认位置失败")

    monkeypatch.setattr(run, "verify_machine", AsyncMock(return_value=None))
    monkeypatch.setattr(run, "one_round", one_round)
    restore = AsyncMock()
    monkeypatch.setattr(flow, "restore_original_party", restore)
    with pytest.raises(TaskError, match="地图确认位置失败"):
        await run.execute(game)
    restore.assert_not_awaited()


class _ClockGame:
    def __init__(self, locked_states):
        self.locked = list(locked_states)
        self.taps = []
        self.escapes = 0
        self.phone_calls = 0
        self.logs = []
        self.ctx = SimpleNamespace(log=self.logs.append)

    async def find(self, labels, region=None, *, fresh=False, contains=False, score=0.75):
        return None

    async def wait_text(self, labels, region=None, **kwargs):
        return SimpleNamespace(x=0.82, y=0.30, text=str(labels), score=0.9)

    async def tap(self, x, y, **kwargs):
        self.taps.append((x, y))

    async def phone(self):
        self.phone_calls += 1

    async def press(self, key, **kwargs):
        if key == "Escape":
            self.escapes += 1

    async def frame(self, fresh=False):
        return SimpleNamespace(pixels=np.zeros((1080, 1920, 3), np.uint8))

    async def texts(self, region=None, fresh=False):
        if region == flow.TIME_LOCK_ROI:
            locked = self.locked.pop(0) if self.locked else False
            if locked:
                return [SimpleNamespace(text="当前任务时间已锁定，如需变更，请先取消任务追踪。", score=0.92)]
            return []
        return []


async def test_time_lock_backs_out_clears_quest_and_retries(monkeypatch):
    game = _ClockGame([True, False])
    clear = AsyncMock()
    monkeypatch.setattr(flow, "clear_quest", clear)
    checks = {"count": 0}

    def hud(pixels):
        checks["count"] += 1
        return checks["count"] > 1

    monkeypatch.setattr(flow, "field_hud", hud)
    await flow._ensure_clock_unlocked(game)
    clear.assert_awaited_once_with(game)
    assert game.escapes == 1
    assert len(game.taps) == 2
    assert any("时间已锁定" in line for line in game.logs)


async def test_time_still_locked_after_clear_quest_aborts(monkeypatch):
    game = _ClockGame([True, True])
    clear = AsyncMock()
    monkeypatch.setattr(flow, "clear_quest", clear)
    monkeypatch.setattr(flow, "field_hud", lambda pixels: True)
    with pytest.raises(TaskError, match="仍锁定"):
        await flow._ensure_clock_unlocked(game)
    clear.assert_awaited_once_with(game)
    assert len(game.taps) == 2


async def test_time_lock_polls_for_banner_that_appears_late(monkeypatch):
    game = _ClockGame([False, False, True, False])
    clear = AsyncMock()
    monkeypatch.setattr(flow, "clear_quest", clear)
    checks = {"count": 0}

    def hud(pixels):
        checks["count"] += 1
        return checks["count"] > 1

    monkeypatch.setattr(flow, "field_hud", hud)
    await flow._ensure_clock_unlocked(game)
    clear.assert_awaited_once_with(game)
    assert game.escapes == 1
    assert len(game.taps) == 2


class _ApproachGame:
    def __init__(self, prompts, offsets):
        self.prompts = list(prompts)
        self.offsets = list(offsets)
        self.frames = 0
        self.logs = []
        self.ctx = SimpleNamespace(log=self.logs.append)

    async def texts(self, region=None, fresh=False):
        shown = self.prompts.pop(0) if self.prompts else False
        return [SimpleNamespace(text="飞鸟", score=0.9, x=0.61, y=0.56)] if shown else []

    async def frame(self, fresh=False):
        self.frames += 1
        return SimpleNamespace(pixels=np.array([self.frames]))


class _ApproachCtl:
    def __init__(self):
        self.holds = []

    async def hold(self, key, seconds):
        self.holds.append((key, seconds))


async def test_feiniao_approach_walks_until_flag_offset_within_ten(monkeypatch):
    game = _ApproachGame([False, False, False, False], [])
    ctl = _ApproachCtl()
    offsets = [(22.0, 0.0), (14.0, 0.0), (8.0, 0.0)]
    monkeypatch.setattr(flow, "reference", lambda frame: frame.pixels)
    monkeypatch.setattr(
        flow, "melee_flag_offset", lambda pixels: offsets[min(int(pixels[0]), len(offsets) - 1)]
    )
    pixels, offset, corrections, near_prompt = await flow._approach_feiniao(
        game, ctl, np.array([0]), from_parking=True, align_endpoint=False
    )
    assert offset == (8.0, 0.0)
    assert near_prompt is False
    assert corrections == [("s", 0.45), ("s", 0.4)]
    assert ctl.holds == [("s", 0.45), ("s", 0.4)]


async def test_feiniao_approach_stops_when_interaction_prompt_seen(monkeypatch):
    game = _ApproachGame([True], [])
    ctl = _ApproachCtl()
    monkeypatch.setattr(flow, "reference", lambda frame: frame.pixels)
    monkeypatch.setattr(flow, "melee_flag_offset", lambda pixels: (24.0, 0.0))
    pixels, offset, corrections, near_prompt = await flow._approach_feiniao(
        game, ctl, np.array([0]), from_parking=True, align_endpoint=False
    )
    assert near_prompt is True
    assert corrections == []
    assert ctl.holds == []
    assert offset == (24.0, 0.0)


async def test_feiniao_approach_aborts_when_never_aligned(monkeypatch):
    game = _ApproachGame([], [])
    ctl = _ApproachCtl()
    monkeypatch.setattr(flow, "reference", lambda frame: frame.pixels)
    monkeypatch.setattr(flow, "melee_flag_offset", lambda pixels: (30.0, 0.0))
    abort = AsyncMock(side_effect=TaskError("overworld_v2_feiniao_not_aligned", "未确认"))
    monkeypatch.setattr(flow, "safe_abort", abort)
    with pytest.raises(TaskError, match="未确认"):
        await flow._approach_feiniao(
            game, ctl, np.array([0]), from_parking=True, align_endpoint=False
        )
    assert len(ctl.holds) == 6
    assert abort.await_args.args[1] == "overworld_v2_feiniao_not_aligned"
    state = abort.await_args.kwargs["state"]
    assert state["offset"] == (30.0, 0.0)
    assert len(state["steps"]) == 6


class _RoadCtl:
    def __init__(self):
        self.holds = []
        self.steps = []

    async def hold(self, key, seconds):
        self.holds.append((key, round(seconds, 2)))

    async def key_down(self, key):
        self.steps.append(("down", key))

    async def key_up(self, key):
        self.steps.append(("up", key))

    async def release(self):
        pass


class _RoadGame:
    def __init__(self, frames):
        self.frames = list(frames)
        self.index = 0
        self.logs = []
        self.ctx = SimpleNamespace(log=self.logs.append)
        self.input = _RoadCtl()

    async def frame(self, fresh=False):
        item = self.frames[min(self.index, len(self.frames) - 1)]
        self.index += 1
        return SimpleNamespace(pixels=item, video_frames=self.index)

    async def capture_evidence(self, name, frame=None, required=False):
        return "frame.jpg"


def _road_patches(monkeypatch):
    monkeypatch.setattr(flow, "reference", lambda frame: frame.pixels)
    monkeypatch.setattr(flow, "road_geometry", lambda pixels: pixels["road"])
    monkeypatch.setattr(flow, "ground_is_grass", lambda pixels: pixels["grass"])
    monkeypatch.setattr(flow, "melee_heading", lambda pixels: pixels.get("heading"))


async def test_return_road_fine_tunes_when_star_already_on_road(monkeypatch):
    _road_patches(monkeypatch)
    game = _RoadGame(
        [
            {"road": None, "grass": False},
            {"road": (90.0, 37.5), "grass": False},
            {"road": (90.0, 32.9), "grass": False},
            {"road": (90.0, 3.2), "grass": False},
        ]
    )
    result = await flow._return_from_feiniao(game, "t", "jump", "飞鸟", 47, 1)
    assert result["at_road"] is True
    assert result["road_offset"] == 3.2
    assert game.input.holds == [("a", 0.9), ("a", 0.9)]
    assert game.input.steps == []


async def test_return_road_from_grass_walks_toward_road_by_offset_sign(monkeypatch):
    _road_patches(monkeypatch)
    game = _RoadGame(
        [
            {"road": None, "grass": False},
            {"road": (90.0, -12.4), "grass": True},
            {"road": (90.0, -8.1), "grass": True},
            {"road": (90.0, 3.4), "grass": False},
        ]
    )
    result = await flow._return_from_feiniao(game, "t", "jump", "飞鸟", 47, 1)
    assert result["at_road"] is True
    assert game.input.steps == [("down", "d"), ("up", "d"), ("down", "d"), ("up", "d")]
    assert game.input.holds == [("Space", 0.08), ("Space", 0.08)]
    assert all(line.startswith("脚下仍是草地，按 D") for line in game.logs if "草地" in line)


async def test_return_road_waits_for_road_reading_before_walking(monkeypatch):
    _road_patches(monkeypatch)
    game = _RoadGame(
        [
            {"road": None, "grass": False},
            {"road": None, "grass": True},
            {"road": None, "grass": True},
            {"road": (90.0, 3.4), "grass": False},
        ]
    )
    result = await flow._return_from_feiniao(game, "t", "jump", "飞鸟", 47, 1)
    assert result["at_road"] is True
    assert game.input.holds == []
    assert game.input.steps == []


def test_melee_heading_reads_minimap_arrow():
    frame = np.zeros((1080, 1920, 3), np.uint8)
    for x in range(60):
        half = max(0, (59 - x) // 3)
        frame[160 - half : 160 + half + 1, 100 + x] = (0, 255, 255)
    heading = vision.melee_heading(frame)
    assert heading is not None
    assert heading[0] > 0.9
    assert abs(heading[1]) < 0.1


def test_road_cross_section_accepts_road_far_below_center():
    frame = np.zeros((1080, 1920, 3), np.uint8)
    frame[55 + 108 : 55 + 133, 73 + 20 : 73 + 146] = (100, 100, 100)
    section = vision.road_cross_section(frame)
    assert section is not None
    assert section[1] == pytest.approx(37.0, abs=0.5)


def test_jump_direction_follows_minimap_heading():
    assert flow.jump_direction((10.0, 0.0), "s") == "s"
    assert flow.jump_direction((10.0, 0.0), "s", (0.0, 1.0)) == "a"
    assert flow.jump_direction((0.0, 10.0), "a", (1.0, 0.0)) == "d"


async def test_return_road_steers_by_heading_after_camera_turned(monkeypatch):
    _road_patches(monkeypatch)
    game = _RoadGame(
        [
            {"road": None, "grass": False},
            {"road": (90.0, 37.5), "grass": False, "heading": (0.0, 1.0)},
            {"road": (90.0, 12.0), "grass": False, "heading": (0.0, 1.0)},
            {"road": (90.0, 3.3), "grass": False, "heading": (0.0, 1.0)},
        ]
    )
    result = await flow._return_from_feiniao(game, "t", "jump", "飞鸟", 47, 1)
    assert result["at_road"] is True
    assert game.input.holds == [("w", 0.9), ("w", 0.9)]


async def test_return_road_grass_jumps_toward_road_center_by_heading(monkeypatch):
    _road_patches(monkeypatch)
    game = _RoadGame(
        [
            {"road": None, "grass": False},
            {"road": (90.0, 41.0), "grass": True, "heading": (1.0, 0.0)},
            {"road": (90.0, 3.2), "grass": False, "heading": (1.0, 0.0)},
        ]
    )
    result = await flow._return_from_feiniao(game, "t", "jump", "飞鸟", 47, 1)
    assert result["at_road"] is True
    assert game.input.steps == [("down", "d"), ("up", "d")]
    assert game.input.holds == [("Space", 0.08)]
