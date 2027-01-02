from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from plugin.patrol.modules.overworld_v2 import parking


@pytest.mark.parametrize(
    ("point", "heading", "steer"),
    [
        ((0.27554, 1.58059), 272.54, "a"),  # Round 2 hit the right guardrail on this bearing.
        ((0.28000, 1.60200), 245.73, "d"),
        ((0.27300, 1.60300), 250.80, None),
    ],
)
async def test_west_launch_steers_from_actual_pose_to_the_road_turn(monkeypatch, point, heading, steer):
    from plugin.patrol.modules.overworld_v2 import doorstep

    game = SimpleNamespace(ctx=SimpleNamespace(log=lambda _: None))
    pulse = AsyncMock()
    monkeypatch.setattr(doorstep, "pulse_throttle", pulse)
    launch = await doorstep.launch_toward_west(game, (point, heading))
    assert launch["point"] == point and launch["heading"] == heading
    assert pulse.await_args.kwargs["steer_key"] == steer
    assert pulse.await_args.args[1] > 0
    _, aim, _ = doorstep._course("公路直行", point, heading)
    assert aim == pytest.approx(doorstep.bearing_deg(point, doorstep.ROAD_TURN) % 360.0)


def test_upper_hill_turns_north_before_the_tree_seen_in_round_16():
    from plugin.patrol.modules.overworld_v2 import doorstep

    _, aim, speed = doorstep._course("上坡", (0.439, 1.132), 72.0)
    assert aim < 65.0 and speed == 43.0
    _, _, lower_speed = doorstep._course("上坡", (0.352, 1.183), 65.0)
    assert lower_speed == 54.0
    _, _, early_speed = doorstep._course("上坡", (0.300, 1.250), 65.0)
    assert early_speed == 54.0


def test_northbound_lane_correction_turns_back_before_the_fence():
    from plugin.patrol.modules.overworld_v2 import doorstep

    centered = doorstep._northbound_aim((0.102, 1.560))
    east_of_lane = doorstep._northbound_aim((0.112, 1.560))
    west_of_lane = doorstep._northbound_aim((0.094, 1.560))
    assert east_of_lane < centered < west_of_lane
    assert centered == pytest.approx(0.0, abs=2.0)
    _, north_aim, north_speed = doorstep._course("帐篷西侧向北", (0.118238, 1.590596), 1.3)
    assert north_aim < -5.0 and north_speed == 32.0


@pytest.mark.parametrize(
    ("stage", "point", "desired", "error", "expected"),
    [
        ("上坡", (0.352, 1.183), 54.0, 8.0, 30.0),
        ("上坡", (0.439, 1.132), 43.0, 8.0, 31.0),
        ("上坡", (0.404, 1.179), 54.0, 70.0, 18.0),
        ("门前", (0.519, 1.066), 35.0, -52.0, 18.0),
    ],
)
def test_gate_slope_speed_limit_precedes_steering(stage, point, desired, error, expected):
    from plugin.patrol.modules.overworld_v2 import doorstep

    assert doorstep._slope_speed_limit(stage, point, desired, error) == expected


def test_gate_slope_turn_guard_brakes_before_large_steering_error():
    from plugin.patrol.modules.overworld_v2 import doorstep

    assert doorstep._slope_turn_guard("上坡", 70.0, 19.0) is True
    assert doorstep._slope_turn_guard("上坡", -70.0, 18.0) is False
    assert doorstep._slope_turn_guard("帐篷西侧向北", 70.0, 48.0) is True


def test_lower_slope_off_lane_is_classified_before_the_car_reaches_the_trees():
    from plugin.patrol.modules.overworld_v2 import doorstep

    assert doorstep._slope_obstacle((0.3335237202804915, 1.220561891816048)) == "lower_slope_off_lane"
    assert doorstep._slope_obstacle((0.404, 1.179)) == "upper_approach"
    assert doorstep._slope_obstacle((0.31, 1.222)) is None


def test_gate_bend_leaves_room_on_both_sides_of_the_successful_line():
    from plugin.patrol.modules.overworld_v2 import doorstep

    _, inside_aim, _ = doorstep._course("门前", (0.475, 1.106), 34.0)
    _, outside_aim, _ = doorstep._course("门前", (0.484, 1.123), 74.0)
    _, straight_aim, _ = doorstep._course("门前", (0.519, 1.066), 17.0)
    assert 60.0 < inside_aim < 82.0
    assert 20.0 < outside_aim < 44.0
    assert abs(straight_aim) < 14.0


def test_slope_entry_turns_in_before_the_corner():
    from plugin.patrol.modules.overworld_v2 import doorstep

    late = doorstep._northbound_aim((0.103, 1.470))
    entry = doorstep._northbound_aim((0.103, 1.485))
    assert 20.0 < entry < 45.0
    assert entry < late < 60.0


def test_off_lane_slope_aim_looks_ahead_instead_of_back_at_the_closest_point():
    from plugin.patrol.modules.overworld_v2 import doorstep
    from plugin.patrol.modules.overworld_v2.routes import angle_diff_deg

    point = (0.108, 1.437)
    lane = doorstep.path_progress(point, doorstep.SLOPE)
    assert lane["deviation"] > 0.010
    aim = doorstep._lane_aim(point, lane["deviation"])
    _, course_aim, _ = doorstep._course("上坡", point, 29.0)
    assert 30.0 < aim < 70.0
    assert abs(angle_diff_deg(aim, course_aim)) <= 12.0
    west = (0.100, 1.449)
    west_aim = doorstep._lane_aim(west, doorstep.path_progress(west, doorstep.SLOPE)["deviation"])
    assert 25.0 < west_aim < 70.0


def test_off_lane_lower_slope_stall_is_classified_for_recovery():
    from plugin.patrol.modules.overworld_v2 import doorstep

    assert doorstep._stall_obstacle("上坡", (0.171, 1.355), 330.0) == "lower_slope_off_lane"
    assert doorstep._stall_obstacle("上坡", (0.1695, 1.3489), 310.0) == "lower_slope_off_lane"
    assert doorstep._stall_obstacle("上坡", (0.150, 1.406), 45.0) is None
    assert doorstep._stall_obstacle("公路直行", (0.171, 1.355), 330.0) is None


async def test_upper_tree_backoff_confirms_location_and_actual_motion(monkeypatch):
    from plugin.patrol.modules.overworld_v2 import doorstep, driving

    game = SimpleNamespace(
        input=AsyncMock(), gate_obstacle_recoveries=[], ctx=SimpleNamespace(log=lambda *_: None)
    )
    maps = AsyncMock(side_effect=[((0.484, 1.123), 74.0), ((0.461, 1.128), 48.0)])
    monkeypatch.setattr(doorstep, "vehicle_map_fix", maps)
    monkeypatch.setattr(doorstep, "_brake_to_rest", AsyncMock())
    retreat = AsyncMock()
    monkeypatch.setattr(driving, "recover_from_stuck", retreat)
    assert await doorstep._back_from_slope_tree(game) == ((0.461, 1.128), 48.0)
    assert maps.await_count == 2 and retreat.await_count == 1
    assert game.gate_map_phase == "driving" and game.gate_obstacle_recoveries[0]["before"] == (0.484, 1.123)


@pytest.mark.parametrize(
    ("start", "cleared", "turn", "seconds", "scene"),
    [
        (((0.50097, 1.08704), 48.5), ((0.490, 1.099), 72.0), 31.5, 2.0, "slope_gate_tree"),
        (((0.350, 1.166), 15.0), ((0.345, 1.181), 38.0), 80.0, 1.6, "slope_middle_tree"),
    ],
)
async def test_slope_tree_reverses_toward_open_ground_from_measured_pose(
    monkeypatch, start, cleared, turn, seconds, scene
):
    from plugin.patrol.modules.overworld_v2 import doorstep, driving

    game = SimpleNamespace(
        input=AsyncMock(), gate_obstacle_recoveries=[], ctx=SimpleNamespace(log=lambda _: None)
    )
    monkeypatch.setattr(doorstep, "vehicle_map_fix", AsyncMock(side_effect=[start, cleared]))
    monkeypatch.setattr(doorstep, "_brake_to_rest", AsyncMock())
    retreat = AsyncMock()
    monkeypatch.setattr(driving, "recover_from_stuck", retreat)
    assert await doorstep._back_from_slope_tree(game) == cleared
    retreat.assert_awaited_once_with(game, 1, turn_error=turn, reverse_sec=seconds, scene=scene)


@pytest.mark.parametrize(
    ("point", "heading", "passes"),
    [
        ((0.52275, 0.99613), 357.85, True),
        ((0.52469, 0.99226), 355.81, True),
        ((0.5237, 0.9942), 345.0, True),
        ((0.5237, 0.9942), 344.9, False),
        ((0.5350, 0.9942), 0.0, False),
        ((0.518, 0.959), 0.0, False),
    ],
)
def test_demo_stop_uses_its_measured_position_and_final_heading(point, heading, passes):
    assert parking.DOORSTEP.accepts(point, heading) is passes


def test_demo_stop_can_adjust_on_the_outer_side_of_the_door():
    point = (0.5237, 1.017)
    assert not parking.can_align_parking(point)
    step, turn = parking.parking_move(point, 0.0, 900.0, entrance=True, parking_target=parking.DOORSTEP)
    assert turn == 0 and step == pytest.approx(1.017 - 0.9942)
