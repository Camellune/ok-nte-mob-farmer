# 预设槽位与编队打开回归模块
import asyncio
from types import SimpleNamespace as NS
from unittest.mock import AsyncMock

import cv2
import numpy as np

from plugin.patrol.common import party


def ring_frame(slot, *, dim=False):
    frame = np.zeros((1080, 1920, 3), np.uint8)
    y = party.SLOT_Y[slot - 1]
    cy, cx = round(y * 1080), round(0.06 * 1920)
    color = (60, 30, 110) if dim else (150, 60, 220)
    cv2.circle(frame, (cx, cy), 30, color, -1)
    return frame


def test_preset_ring_reads_at_full_saturation():
    frame = ring_frame(3)
    assert party.selected_slot(NS(pixels=frame)) == 3


def test_preset_ring_reads_when_dimmed():
    frame = ring_frame(2, dim=True)
    assert party.selected_slot(NS(pixels=frame)) == 2


def test_preset_ring_ambiguous_raises():
    frame = np.zeros((1080, 1920, 3), np.uint8)
    try:
        party.selected_slot(NS(pixels=frame))
    except Exception as e:
        assert e.code == "party_preset_unreadable"
    else:
        raise AssertionError("expected party_preset_unreadable")


async def test_open_party_retries_l_before_phone(monkeypatch):
    states = [None, None, party.PartyPanel(1, True)]
    monkeypatch.setattr(party, "wait_panel", AsyncMock(side_effect=states))
    game = NS(press=AsyncMock(), phone=AsyncMock(), frame=AsyncMock())
    state = await party.open_party(game)
    assert state.slot == 1
    assert game.press.await_count == 3
    game.phone.assert_not_awaited()
