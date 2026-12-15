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


def test_summoned_bike_detected():
    frame = _blank()
    tpl = cv2.imread(str(ASSETS / "vehicle_summoned_bike.png"))
    x = round(vk.SUMMON_REGION[0] * frame.shape[1]) + 5
    y = round(vk.SUMMON_REGION[1] * frame.shape[0]) + 5
    frame[y : y + tpl.shape[0], x : x + tpl.shape[1]] = tpl
    assert vk.summoned_bike(frame) >= vk.MATCH_SCORE


def test_summoned_bike_absent():
    assert vk.summoned_bike(_blank()) == 0.0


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
    monkeypatch.setattr(vk, "summoned_bike", lambda pixels: 0.95)

    result = await vk.ensure_summon_bike(game)
    assert result["mode"] == "current"
    assert ("press", "t") in calls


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
    monkeypatch.setattr(vk, "summoned_bike", lambda pixels: 0.0)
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
