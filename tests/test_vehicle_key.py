import sys
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import cv2
import numpy as np
import pytest

from plugin.patrol.common import vehicle_key as vk
from plugin.patrol.errors import TaskError


ASSETS = Path(__file__).resolve().parents[1] / "plugin" / "patrol" / "assets"


def test_template_files_exist():
    for name in ("vehicle_novis_st950", "vehicle_rover_a1", "vehicle_summoned_bike"):
        assert (ASSETS / f"{name}.png").exists()


def test_priority_order():
    assert vk.BIKE_PRIORITY == (
        "vehicle_draco",
        "vehicle_blizzard_v4",
        "vehicle_novis_st950",
        "vehicle_rover_a1",
    )


def test_missing_template_skipped():
    assert vk._template("vehicle_draco") is None
    assert vk._template("vehicle_blizzard_v4") is None


def _blank(w=1920, h=1080):
    return np.zeros((h, w, 3), dtype=np.uint8)


def _place(tpl_name):
    frame = _blank()
    tpl = cv2.imread(str(ASSETS / f"{tpl_name}.png"))
    x = round(vk.SUMMON_REGION[0] * frame.shape[1]) + 5
    y = round(vk.SUMMON_REGION[1] * frame.shape[0]) + 5
    frame[y : y + tpl.shape[0], x : x + tpl.shape[1]] = tpl
    return frame


@pytest.mark.parametrize(
    ("tpl_name", "expected"),
    [
        ("vehicle_novis_st950", "vehicle_novis_st950"),
        ("vehicle_rover_a1", "vehicle_rover_a1"),
    ],
)
def test_current_bike_detects_model(tpl_name, expected):
    frame = _place(tpl_name)
    name, score = vk.current_bike(frame)
    assert name == expected
    assert score >= vk.MATCH_SCORE


def test_current_bike_generic_motor_fallback():
    name, score = vk.current_bike(_place("vehicle_summoned_bike"))
    assert name is None
    assert score >= vk.MATCH_SCORE


def test_current_bike_absent():
    assert vk.current_bike(_blank()) == (None, 0.0)


def test_slot_mapping():
    frame = _blank()
    score, center = vk._match(frame, "vehicle_novis_st950", vk.KEY_REGION)
    assert center is not None
    slot = min(range(6), key=lambda i: abs(vk.SLOT_X[i] - center[0] / frame.shape[1])) + 1
    assert 1 <= slot <= 6


@pytest.mark.asyncio
async def test_ensure_current_bike_presses_t(monkeypatch):
    calls = []

    class Ctx:
        def log(self, msg):
            calls.append(("log", msg))

    game = SimpleNamespace(
        ctx=Ctx(),
        frame=_async_frame(_blank()),
        press=_async_press(calls),
    )
    monkeypatch.setattr(vk, "current_bike", lambda pixels: ("vehicle_novis_st950", 0.95))

    result = await vk.ensure_summon_bike(game)
    assert result["mode"] == "current"
    assert result["template"] == "vehicle_novis_st950"
    assert ("press", "t") in calls
    assert ("log", "召唤了 Novis ST-X 950") in calls
    assert ("log", "召唤了 当前钥匙摩托") not in calls


@pytest.mark.asyncio
async def test_ensure_current_unknown_model_logs_generic(monkeypatch):
    calls = []

    class Ctx:
        def log(self, msg):
            calls.append(("log", msg))

    game = SimpleNamespace(
        ctx=Ctx(),
        frame=_async_frame(_blank()),
        press=_async_press(calls),
    )
    monkeypatch.setattr(vk, "current_bike", lambda pixels: (None, 0.95))

    result = await vk.ensure_summon_bike(game)
    assert result["mode"] == "current"
    assert result["template"] is None
    assert ("log", "召唤了 当前钥匙摩托") in calls


@pytest.mark.asyncio
async def test_ensure_missing_bike_raises(monkeypatch):
    class Input:
        async def hold(self, key, seconds):
            pass

    game = SimpleNamespace(
        frame=_async_frame(_blank()),
        press=_async_press([]),
        input=Input(),
        capture_evidence=_async_evidence(),
    )
    monkeypatch.setattr(vk, "current_bike", lambda pixels: (None, 0.0))
    monkeypatch.setattr(vk, "slot_bikes", lambda pixels: [])

    with pytest.raises(TaskError) as exc:
        await vk.ensure_summon_bike(game)
    assert exc.value.code == "vehicle_key_missing"


def _async_frame(pixels):
    async def frame(*, fresh=False):
        return SimpleNamespace(pixels=pixels)

    return frame


def _async_press(calls):
    async def press(key, *, settle=0.8):
        calls.append(("press", key))

    return press


def _async_evidence():
    async def evidence(*a, **kw):
        return None

    return evidence


@pytest.mark.asyncio
async def test_ensure_selected_bike_logs_model(monkeypatch):
    calls = []

    class Input:
        async def hold(self, key, seconds):
            pass

    class Ctx:
        def log(self, msg):
            calls.append(("log", msg))

    async def press(key, *, settle=0.8):
        calls.append(("press", key))

    game = SimpleNamespace(
        ctx=Ctx(),
        frame=_async_frame(_blank()),
        input=Input(),
        press=press,
    )
    monkeypatch.setattr(vk, "current_bike", lambda pixels: (None, 0.0))
    monkeypatch.setattr(vk, "slot_bikes", lambda pixels: [("vehicle_novis_st950", 2, 0.9)])

    result = await vk.ensure_summon_bike(game)
    assert result["template"] == "vehicle_novis_st950"
    assert ("log", "召唤了 Novis ST-X 950") in calls
