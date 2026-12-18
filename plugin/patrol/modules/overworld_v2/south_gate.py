from __future__ import annotations

import asyncio

from ..overworld.overworld_navigation import reference
from .vision import cruiser_speed_band


async def _parking_hud_after_map(game):
    """Wait for the driving HUD to reappear and check that the released car stays still."""
    zeros = 0
    await asyncio.sleep(0.3)
    for _ in range(18):
        scene = await game.frame(fresh=True)
        band = cruiser_speed_band(reference(scene))
        if band in {"1-9", "10-19", "20+"}:
            return scene, "moving"
        zeros = zeros + 1 if band == "zero" else 0
        if zeros == 2:
            return scene, "zero"
        await asyncio.sleep(0.15)
    game.ctx.log("大地图关闭后 18 帧内未确认零速仪表")
    return scene, "unknown"
