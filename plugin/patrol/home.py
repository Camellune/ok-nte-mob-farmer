# 回家传送模块
import asyncio
import time
from pathlib import Path

import cv2
import numpy as np

from .assets_io import read_image
from .errors import TaskError

ASSETS = Path(__file__).with_name("assets")
TEMPLATES = {
    "f5": "home_f5_panel.png",
    "house_panel": "home_house_panel.png",
    "lock": "home_house_lock.png",
    "teleport": "home_teleport.png",
}
THRESHOLD = 0.70
TOP_LEFT = (0.0, 0.0, 0.15, 0.15)
BOTTOM_RIGHT = (0.66, 0.74, 1.0, 1.0)
HOUSE_BUTTON = (0.273047, 0.393056)
CARD_X = 0.079
CARD_TOP = 0.308
CARD_GAP = 0.183
CARD_ROWS = 4
DEPART_BUTTON = (0.891, 0.951)
F5_TIMEOUT = 6.0
PANEL_TIMEOUT = 8.0
HOUSE_ENTRY_TAPS = 3
HOUSE_ENTRY_WAIT = 0.5
DEPART_TIMEOUT = 12.0
TRAVEL_TIMEOUT = 15.0
ARRIVAL_TIMEOUT = 120.0

_CACHE = {}


def _log(game, message):
    log = getattr(getattr(game, "ctx", None), "log", None)
    if callable(log):
        log(message)


async def _shot(game, label):
    capture = getattr(game, "capture_evidence", None)
    if capture is None:
        return None
    return await capture(f"home_{label}", fresh=True)


def _template(name):
    image = _CACHE.get(name)
    if image is None:
        image = read_image(ASSETS / TEMPLATES[name])
        _CACHE[name] = image
    return image


def _match(pixels, name, region=None, threshold=THRESHOLD):
    template = _template(name)
    height, width = pixels.shape[:2]
    if region is None:
        x1, y1, x2, y2 = 0, 0, width, height
    else:
        x1 = max(0, min(width - 1, round(region[0] * width)))
        y1 = max(0, min(height - 1, round(region[1] * height)))
        x2 = max(x1 + 1, min(width, round(region[2] * width)))
        y2 = max(y1 + 1, min(height, round(region[3] * height)))
    search = pixels[y1:y2, x1:x2]
    th, tw = template.shape[:2]
    if search.shape[0] < th or search.shape[1] < tw:
        return None
    result = cv2.matchTemplate(search, template, cv2.TM_CCOEFF_NORMED)
    _, score, _, loc = cv2.minMaxLoc(result)
    if score < threshold:
        return None
    cx = x1 + loc[0] + tw / 2.0
    cy = y1 + loc[1] + th / 2.0
    return {"x": cx / width, "y": cy / height, "score": float(score)}


async def _look(game, name, region=None, threshold=THRESHOLD):
    frame = await game.frame(fresh=True)
    return await asyncio.to_thread(_match, frame.pixels, name, region, threshold)


async def _wait_for(game, name, region, timeout, threshold=THRESHOLD):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        hit = await _look(game, name, region, threshold)
        if hit is not None:
            return hit
        await asyncio.sleep(0.3)
    return None


async def _wait_gone(game, name, region, timeout, threshold=THRESHOLD):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if await _look(game, name, region, threshold) is None:
            return True
        await asyncio.sleep(0.3)
    return False


def _lock_region(row):
    y = CARD_TOP + CARD_GAP * row
    return (0.023, y - 0.1, 0.077, y - 0.1 + 0.079)


async def _open_house_panel(game):
    if await _look(game, "house_panel", TOP_LEFT) is not None:
        _log(game, "回家：已在房产面板")
        return
    if await _look(game, "f5", TOP_LEFT) is None:
        await game.press("F5", settle=0.8)
        if await _wait_for(game, "f5", TOP_LEFT, F5_TIMEOUT) is None:
            await game.press("F5", settle=0.8)
            if await _wait_for(game, "f5", TOP_LEFT, F5_TIMEOUT) is None:
                await _shot(game, "f5_panel_missing")
                raise TaskError("home_f5_panel_missing", "按 F5 后未识别到主面板")
    _log(game, "回家：已识别到都市闲趣面板，点击房产入口")
    await _shot(game, "f5_panel")
    for attempt in range(1, HOUSE_ENTRY_TAPS + 1):
        await game.tap(*HOUSE_BUTTON, settle=HOUSE_ENTRY_WAIT)
        if attempt == 1:
            await _shot(game, "house_entry_tapped")
        if attempt < HOUSE_ENTRY_TAPS:
            hit = await _look(game, "house_panel", TOP_LEFT)
        else:
            hit = await _wait_for(game, "house_panel", TOP_LEFT, PANEL_TIMEOUT)
        if hit is not None:
            _log(game, f"回家：第 {attempt} 次点击房产入口后已识别到房产面板")
            return
        _log(game, f"回家：第 {attempt} 次点击房产入口后 {HOUSE_ENTRY_WAIT * 1000:.0f} 毫秒内未见房产面板")
    await _shot(game, "house_panel_missing")
    raise TaskError("home_house_panel_missing", "点击房产入口后未识别到房产面板")


async def _depart_home(game):
    attempted = False
    for row in range(CARD_ROWS):
        if await _look(game, "lock", _lock_region(row)) is not None:
            continue
        attempted = True
        y = CARD_TOP + CARD_GAP * row
        _log(game, f"回家：房产面板第 {row + 1} 张卡片可点，选中并点出发")
        await game.tap(CARD_X, y, settle=1.0)
        await game.tap(*DEPART_BUTTON, settle=1.0)
        if await _wait_gone(game, "house_panel", TOP_LEFT, DEPART_TIMEOUT):
            return row + 1
    if attempted:
        raise TaskError("home_departure_missing", "房产面板未能进入传送流程")
    raise TaskError("home_no_unlocked_house", "房产面板前 4 张卡片均未解锁")


async def _confirm_travel(game):
    hit = await _wait_for(game, "teleport", BOTTOM_RIGHT, TRAVEL_TIMEOUT)
    if hit is None:
        raise TaskError("home_travel_button_missing", "未识别到传送按钮")
    _log(game, "回家：已识别到传送按钮，点击传送")
    await game.tap(hit["x"], hit["y"], settle=0.8)
    if not await _wait_gone(game, "teleport", BOTTOM_RIGHT, DEPART_TIMEOUT):
        await game.tap(hit["x"], hit["y"], settle=0.8)
        if not await _wait_gone(game, "teleport", BOTTOM_RIGHT, DEPART_TIMEOUT):
            raise TaskError("home_teleport_unconfirmed", "点击传送按钮后未进入传送")
    await game.wait_map(timeout=ARRIVAL_TIMEOUT)


async def go_home(game):
    try:
        await _open_house_panel(game)
        row = await _depart_home(game)
        await _confirm_travel(game)
    except TaskError as error:
        await _shot(game, f"failed_{error.code}")
        _log(game, f"回家失败：{error.message}")
        raise
    return {"ok": True, "house_row": row, "arrival": "confirmed"}
