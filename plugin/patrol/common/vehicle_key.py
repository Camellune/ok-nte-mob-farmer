# 智能选车模块
import asyncio
from pathlib import Path

import cv2

from ..assets_io import read_image
from ..errors import TaskError

ASSETS = Path(__file__).resolve().parents[1] / "assets"

SLOT_X = (0.513, 0.552, 0.590, 0.629, 0.668, 0.706)
KEY_REGION = (0.503, 0.818, 0.220, 0.062)
SUMMON_REGION = (0.575, 0.905, 0.055, 0.062)
MATCH_SCORE = 0.72

BIKE_PRIORITY = (
    "vehicle_draco",
    "vehicle_blizzard_v4",
    "vehicle_novis_st950",
    "vehicle_rover_a1",
)
_cached = {}


def _template(name):
    if name not in _cached:
        path = ASSETS / f"{name}.png"
        _cached[name] = read_image(str(path)) if path.exists() else None
    return _cached[name]


def _match(pixels, name, region):
    tpl = _template(name)
    if tpl is None:
        return 0.0, None
    x0 = round(region[0] * pixels.shape[1])
    y0 = round(region[1] * pixels.shape[0])
    x1 = round((region[0] + region[2]) * pixels.shape[1])
    y1 = round((region[1] + region[3]) * pixels.shape[0])
    view = pixels[y0:y1, x0:x1]
    if view.size == 0:
        return 0.0, None
    result = cv2.matchTemplate(view, tpl, cv2.TM_CCOEFF_NORMED)
    _, score, _, (left, top) = cv2.minMaxLoc(result)
    return float(score), (x0 + left + tpl.shape[1] / 2, y0 + top + tpl.shape[0] / 2)


def summoned_bike(pixels):
    score, _ = _match(pixels, "vehicle_summoned_bike", SUMMON_REGION)
    return score if score >= MATCH_SCORE else 0.0


def slot_bikes(pixels):
    found = []
    for name in BIKE_PRIORITY:
        score, center = _match(pixels, name, KEY_REGION)
        if score < MATCH_SCORE or center is None:
            continue
        slot = min(range(6), key=lambda i: abs(SLOT_X[i] - center[0] / pixels.shape[1])) + 1
        found.append((name, slot, score))
    return found


async def ensure_summon_bike(game):
    frame = await game.frame(fresh=True)
    if summoned_bike(frame.pixels):
        await game.press("t")
        game.ctx.log("当前钥匙为智能驾驶摩托，直接呼唤")
        return {"mode": "current", "slot": None}
    await game.input.hold("t", 0.9)
    await asyncio.sleep(0.35)
    frame = await game.frame(fresh=True)
    bikes = slot_bikes(frame.pixels)
    if not bikes:
        await game.capture_evidence("vehicle_key_missing", frame=frame, required=True)
        raise TaskError(
            "vehicle_key_missing",
            "快捷钥匙链6个位置未找到指定摩托，已停止",
            details={"slots_scanned": 6},
        )
    name, slot, score = bikes[0]
    await game.press(str(slot), settle=0.5)
    await asyncio.sleep(1.0)
    await game.press("t")
    game.ctx.log(f"快捷钥匙链第 {slot} 格选中指定摩托，已呼唤")
    return {"mode": "selected", "slot": slot, "template": name, "score": round(score, 3)}
