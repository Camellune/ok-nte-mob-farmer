from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import numpy as np
import pytest

from plugin.patrol.modules.overworld_v2 import camp_drive, routes


def test_passed_bend_axis_radius_rejects_a_near_but_off_axis_pose():
    start = (0.300, 0.700)
    end = (0.320, 0.700)
    off_axis = (0.320, 0.710)
    assert camp_drive.passed_bend(off_axis, start, end, None, 0.02) is True
    assert camp_drive.passed_bend(off_axis, start, end, None, 0.02, axis_radius=0.005) is False
    assert camp_drive.passed_bend((0.320, 0.702), start, end, None, 0.02, axis_radius=0.005) is True


async def test_northeast_zero_reverse_rejoins_measured_staging_after_direction_change(monkeypatch):
    leg = routes.build_demo_route()[13]
    index = leg.points.index((0.603, 0.430))
    frame = np.zeros((1080, 1920, 3), np.uint8)
    control = SimpleNamespace(held=set(), release=AsyncMock())
    game = SimpleNamespace(
        ctx=SimpleNamespace(log=Mock()),
        input=control,
        last_parked_world_map=(0, None, frame),
        capture_evidence=AsyncMock(return_value="scene"),
    )
    car = camp_drive.CampCar(game, None, (0.6173, 0.4315), 329.0)
    car.waypoint = (leg, index)
    car.relocalize = AsyncMock()

    async def pinned_reverse(*_args, **_kwargs):
        return None

    async def forward_to_staging(_car, aim, *, travel, seconds):
        assert not (travel <= 0 or seconds <= 0)
        assert 0.0 <= aim <= 360.0
        car.position = leg.points[5]
        car.heading = 4.0

    monkeypatch.setattr(camp_drive, "back_to_clearance", pinned_reverse)
    monkeypatch.setattr(camp_drive, "pull_forward_from_reverse", forward_to_staging)
    monkeypatch.setattr(camp_drive, "_brake_to_rest", AsyncMock())

    used, strikes = await camp_drive.reverse_past_obstacle(car, leg.points[index], 0, 5, 2)

    assert (used, strikes) == (1, 3)
    assert car._camp_route_rejoin_index == 6
    assert car.position == leg.points[5]
    assert any("零速无位移" in call.args[0] for call in game.ctx.log.call_args_list)


async def test_rejoin_route_axis_after_map_fix_returns_false_when_already_on_axis(monkeypatch):
    leg = routes.build_demo_route()[0]
    car = camp_drive.CampCar(SimpleNamespace(ctx=SimpleNamespace(log=Mock())), None, leg.points[-2], 0.0)
    assert await camp_drive.rejoin_route_axis_after_map_fix(car, leg, 0.010) is False

def test_path_progress_exposes_the_closest_point_on_the_polyline():
    line = ((0.0, 0.0), (1.0, 0.0))
    result = routes.path_progress((0.5, 0.3), line)
    assert result["closest"] == pytest.approx((0.5, 0.0))
    assert routes.path_progress((0.2, 0.4), ((0.2, 0.5),))["closest"] == (0.2, 0.5)


def test_the_west_shifted_12_8_stop_backs_out_to_the_lane():
    assert camp_drive.south_entry_stop_needs_backout((0.450, 0.789)) is True
    assert camp_drive.south_entry_stop_needs_backout((0.449, 0.794)) is True
    assert camp_drive.south_entry_stop_needs_backout((0.459, 0.793)) is False
    assert camp_drive.south_entry_stop_needs_backout((0.462, 0.797)) is False


def test_fence_stall_at_the_tent_shoulder_is_recognised():
    from plugin.patrol.modules.overworld_v2 import doorstep

    assert doorstep._at_fence("帐篷西侧向北", (0.106, 1.612), 1.0) is True
    assert doorstep._at_fence("帐篷西端右转", (0.131, 1.640), 0.0) is True
    assert doorstep._at_fence("上坡", (0.106, 1.612), 1.0) is False
    assert doorstep._at_fence("帐篷西侧向北", (0.250, 1.400), 1.0) is False


def test_the_south_corner_gets_a_map_check_before_the_last_turn():
    assert (12, 7) in camp_drive.WAIT_POINTS
