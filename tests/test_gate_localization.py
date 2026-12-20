from pathlib import Path

import cv2
import numpy as np
import pytest

from plugin.patrol.modules.overworld_v2.vision import gate_minimap_translation, moving_gate_position


def test_two_icons_calibrate_high_speed_zoom_in_manual_drive():
    mini = cv2.imread(str(Path(__file__).parent / "fixtures/overworld_v2/gate_moving_minimap.png"))
    frame = np.zeros((243, 262, 3), np.uint8)
    frame[67:243, 86:262] = mini
    # Flag at (-27, +57), gate at (+18, -38), equivalent to about 177 px per map unit.
    assert moving_gate_position(frame) == pytest.approx((0.424, 1.277), abs=0.005)
    frame[67:243, 86:262] = cv2.flip(mini, 1)
    assert moving_gate_position(frame) is None


def test_position_fix_budget_rejects_single_frame_jump():
    from plugin.patrol.modules.overworld_v2.doorstep import _position_fix_ok

    previous = ((0.270, 1.259), 10.0)
    assert not _position_fix_ok((0.281, 1.185), (0.270, 1.259), previous, 10.8, 61.0)
    assert _position_fix_ok((0.271, 1.222), (0.270, 1.259), previous, 10.8, 61.0)
    assert _position_fix_ok((0.281, 1.185), (0.275, 1.210), previous, 12.0, 61.0)
    assert not _position_fix_ok((0.400, 1.185), (0.275, 1.210), previous, 10.8, 61.0)
    assert not _position_fix_ok((0.270, 1.210), (0.270, 1.225), previous, 10.15, 61.0)


def test_paired_measurement_anchors_gate_landmark_zoom():
    from plugin.patrol.modules.overworld_v2 import vision

    mini = cv2.imread(str(Path(__file__).parent / "fixtures/overworld_v2/gate_moving_minimap.png"))
    frame = np.zeros((243, 262, 3), np.uint8)
    frame[67:243, 86:262] = mini
    vision.reset_paired_gate_scale()
    assert vision.gate_landmark_scale(49.0) == pytest.approx(200.42, abs=0.05)
    assert vision.moving_gate_position(frame, 49.0) == pytest.approx((0.424, 1.277), abs=0.005)
    assert vision.gate_landmark_scale(49.0) == pytest.approx(177.3, abs=1.5)
    assert vision.gate_landmark_scale(69.0) == pytest.approx(156.9, abs=2.0)
    vision.reset_paired_gate_scale()


def test_slope_limits_speed_early_before_upper_bend():
    from plugin.patrol.modules.overworld_v2.doorstep import _slope_speed_limit

    assert _slope_speed_limit("上坡", (0.374, 1.176), 54.0, 8.0) == 38.0
    assert _slope_speed_limit("上坡", (0.405, 1.158), 43.0, 8.0) == 31.0
    assert _slope_speed_limit("上坡", (0.300, 1.250), 54.0, 8.0) == 30.0
    assert _slope_speed_limit("上坡", (0.404, 1.179), 54.0, 70.0) == 18.0


def test_registration_agrees_with_two_parked_world_map_positions():
    fixtures = Path(__file__).parent / "fixtures" / "overworld_v2"
    west, east = (
        cv2.imread(str(fixtures / f"gate_road_texture_{side}.png"), cv2.IMREAD_GRAYSCALE)
        for side in ("west", "east")
    )
    # World maps read just before these two game frames at zero speed.
    delta = (0.51113262 - 0.50145208, 1.03388190 - 1.01936108)
    assert gate_minimap_translation(west, east) == pytest.approx(delta, abs=1 / 230)
    assert gate_minimap_translation(east, west) == pytest.approx(tuple(-v for v in delta), abs=1 / 230)
    assert gate_minimap_translation(east, east) == pytest.approx((0.0, 0.0), abs=1e-5)


def test_registration_rejects_static_hud_without_visible_road():
    blank = np.full((176, 176), 18, np.uint8)
    cv2.circle(blank, (88, 88), 72, 240, 2)
    cv2.circle(blank, (88, 88), 7, 220, -1)
    assert gate_minimap_translation(blank, blank) is None
