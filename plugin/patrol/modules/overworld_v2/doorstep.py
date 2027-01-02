import asyncio
import math
import time

import cv2
import numpy as np

from ...combat.combat_capture import VideoTileSource
from ...errors import TaskError
from ..overworld.overworld_patrol import arrow
from .departure import westbound_pickup
from .parking import DOORSTEP, align_parking
from .routes import angle_diff_deg, bearing_deg, distance, path_progress, segment_progress
from .south_gate import _parking_hud_after_map
from .speed_control import dashboard_kmh
from .vehicle_control import (
    _brake_to_rest,
    _roadside_pose,
    limit_gate_map_reads,
    patrol_start_taps,
    pulse_throttle,
    vehicle_map_fix,
)
from .vision import (
    MINIMAP_BOX,
    SOUTH_GATE_LANDMARK,
    _vehicle_landmark_offset,
    cruiser_speed_band,
    driving_minimap_gray,
    gate_landmark_scale,
    moving_gate_position,
    police_driver_meter,
    reset_paired_gate_scale,
)

DOORSTEP_ROUTE = "south-gate-doorstep-west-8"
# The third drive turned from the yellow centre line here. Its approach leaves
# a lane of turning room before the right shoulder, even from an angled pickup.
ROAD_TURN = (0.150, 1.646)
# Upstream fence shoulder: a loose panel can ride up against the car a little
# past the shoulder; the car at (.106, 1.612) in 帐篷西侧向北 stalled there.
FENCE_SHOULDER = 8.0 / 168.0
FENCE_EDGE_Y = ROAD_TURN[1] - FENCE_SHOULDER
FENCE_CLEAR_Y = FENCE_EDGE_Y - 2.0 / 168.0
# The successful approaches passed north of the first tree, then east of the
# second trunk at (.501, 1.087) before straightening on the gate's dirt road.
SLOPE = (
    (0.102, 1.466),
    (0.302, 1.217),
    (0.355, 1.191),
    (0.426, 1.143),
    (0.461, 1.123),
    (0.485, 1.106),
    (0.505, 1.092),
    (0.519, 1.080),
    (0.5237, 1.059),
    DOORSTEP.point,
)
MAP_UNITS_PER_KMH_SECOND = 0.00084
# The arrow covers the gate icon on the final straight. At a .013 margin the
# third drive's stopped world map still placed the car .0078 inside the target.
DOORSTEP_BRAKE_MARGIN = 0.008
MINIMAP = MINIMAP_BOX
METER = (830, 940, 214, 72)


def _road_heading(point):
    return max(241.0, min(279.0, bearing_deg(point, ROAD_TURN) % 360.0))


async def launch_toward_west(game, pose):
    point, heading = pose
    if not westbound_pickup(point, heading):
        raise TaskError(
            "overworld_v2_reference_spawn",
            "本轮警车不在西向路肩起点",
            details={"position": point, "heading": heading},
        )
    game.police_pickup_position = point
    game.police_first_gas_at = time.monotonic()
    aim = _road_heading(point)
    error = angle_diff_deg(aim, heading)
    steer = ("d" if error > 0 else "a") if abs(error) > 4.5 else None
    steer_seconds = min(0.67, abs(error) / 45.0) if steer else 0.0
    await pulse_throttle(game, 1.15, 0.0, steer_key=steer, steer_seconds=steer_seconds)
    game.ctx.log(f"沿公路向西起步，车头 {heading:.1f}°，驶向车道内侧 {aim:.1f}°")
    return {
        "point": point,
        "heading": heading,
        "target_heading": aim,
        "steer_key": steer,
        "steer_seconds": steer_seconds,
    }


def _slope_aim(point, lead=None):
    # Look through the bend early enough to finish turning before the gate.
    projections = [segment_progress(point, a, b) for a, b in zip(SLOPE, SLOPE[1:])]
    index = min(range(len(projections)), key=lambda i: projections[i]["deviation"])
    start = projections[index]["closest"]
    if lead is None:
        lead = 0.075 if point[0] < 0.45 else 0.030
    for end in SLOPE[index + 1 :]:
        length = distance(start, end)
        if lead < length:
            return tuple(a + lead / length * (b - a) for a, b in zip(start, end))
        lead -= length
        start = end
    return DOORSTEP.point


def _lane_aim(point, deviation):
    lead = 0.050 if deviation > 0.014 else 0.075
    return bearing_deg(point, _slope_aim(point, lead=lead))


def _northbound_aim(point):
    if distance(point, SLOPE[0]) > 0.045:
        aim = bearing_deg(point, SLOPE[0])
    else:
        aim = bearing_deg(point, _slope_aim(point, lead=0.060))
    lateral = point[0] - SLOPE[0][0]
    if abs(lateral) > 0.0075:
        correction = min(12.0, (abs(lateral) - 0.0075) * 1800.0)
        aim += -correction if lateral > 0 else correction
    return aim


def _slope_speed_limit(stage, point, desired_speed, error):
    if stage == "帐篷西侧向北":
        return min(desired_speed, 32.0)
    if stage == "上坡":
        if 0.30 <= point[0] < 0.405 and 1.18 <= point[1] <= 1.25:
            desired_speed = min(desired_speed, 30.0)
        elif point[0] >= 0.405:
            desired_speed = min(desired_speed, 31.0)
        elif point[0] >= 0.34:
            desired_speed = min(desired_speed, 38.0)
    if stage in ("上坡", "门前") and abs(error) >= 45.0:
        return min(desired_speed, 18.0)
    return desired_speed


def _slope_turn_guard(stage, error, speed):
    return stage in ("帐篷西侧向北", "上坡", "门前") and abs(error) >= 45.0 and speed > 18.0


def _position_fix(pixels, speed):
    paired = moving_gate_position(pixels, speed)
    if paired is not None:
        return paired
    mini = driving_minimap_gray(pixels)
    # The moving map zooms out. The manual run measured 177 px/unit at 72 km/h.
    scale = gate_landmark_scale(speed)
    for name, center in ((SOUTH_GATE_LANDMARK, (0.5240, 1.0033)), ("road_race_flag.png", (0.273, 1.54))):
        offset = _vehicle_landmark_offset(mini, name)
        if offset is None and name == SOUTH_GATE_LANDMARK:
            offset = _vehicle_landmark_offset(mini, name, scale=1.1)
        if offset is not None:
            return center[0] - offset[0] / scale, center[1] - offset[1] / scale
    return None


def _position_fix_ok(fix, point, previous, now, speed):
    if distance(point, fix) > 0.14:
        return False
    if previous is None:
        return True
    last_fix, last_at = previous
    elapsed = max(0.0, now - last_at)
    if elapsed <= 0.6 and distance(last_fix, fix) > 0.03:
        return False
    budget = max(0.05, speed * MAP_UNITS_PER_KMH_SECOND * elapsed * 1.25 + 0.005)
    return distance(last_fix, fix) <= budget


def _course(stage, point, heading):
    if stage == "公路直行" and point[0] <= ROAD_TURN[0] + 0.005:
        stage = "帐篷西端右转"
    if stage == "帐篷西端右转" and abs(angle_diff_deg(0.0, heading)) < 14.0:
        stage = "帐篷西侧向北"
    if stage == "帐篷西侧向北" and point[1] <= SLOPE[0][1]:
        stage = "上坡"
    if stage == "公路直行":
        return stage, _road_heading(point), 40.0
    if stage == "帐篷西端右转":
        return stage, 0.0, 43.0
    if stage == "帐篷西侧向北":
        return stage, _northbound_aim(point), 32.0
    if point[1] > 1.125:
        bend_speed = 43.0 if point[0] >= 0.405 else 54.0
        return stage, bearing_deg(point, _slope_aim(point)), bend_speed
    ahead = point[1] - DOORSTEP.point[1]
    return "门前", bearing_deg(point, _slope_aim(point)), min(35.0, max(9.0, ahead * 300.0))


def _at_fence(stage, point, heading):
    # Only back into the lane we just crossed, never out of the woods.
    return (
        stage in ("帐篷西端右转", "帐篷西侧向北")
        and abs(angle_diff_deg(0.0, heading)) <= 20.0
        and abs(point[0] - SLOPE[0][0]) <= FENCE_SHOULDER
        and FENCE_CLEAR_Y <= point[1] <= ROAD_TURN[1]
    )


def _stall_obstacle(stage, point, heading):
    if _at_fence(stage, point, heading):
        return "fence"
    obstacle = _slope_obstacle(point)
    if obstacle is None and stage == "上坡" and point[0] < 0.30:
        if path_progress(point, SLOPE)["deviation"] > 0.012:
            return "lower_slope_off_lane"
    return obstacle


async def _back_from_fence(game, stage):
    await game.input.release()
    await _brake_to_rest(game, "Space")
    game.gate_map_phase = "recovery"
    try:
        before, yaw = await vehicle_map_fix(game)
    finally:
        game.gate_map_phase = "driving"
    if not _at_fence(stage, before, yaw):
        return None
    game.ctx.log("铁网口持续给油无位移，沿车身直退一次，停车核对路肩位置")
    await game.input.hold("s", 1.0)
    await _brake_to_rest(game, "Space")
    game.gate_map_phase = "recovery"
    try:
        after, heading = await vehicle_map_fix(game)
    finally:
        game.gate_map_phase = "driving"
    game.gate_obstacle_recoveries.append(
        {"obstacle": "fence", "before": before, "after": after,
         "heading_before": yaw, "heading_after": heading}
    )
    if after[1] - before[1] < 0.006 or abs(angle_diff_deg(0.0, heading)) > 20.0:
        return None
    return after, heading


def _slope_obstacle(point):
    lane = path_progress(point, SLOPE)
    if 0.30 <= point[0] <= 0.38 and 1.18 <= point[1] <= 1.25 and lane["deviation"] > 0.012:
        return "lower_slope_off_lane"
    if 0.320 < point[0] < 0.385 and 1.145 < point[1] < 1.197:
        return "middle_tree"
    if 0.385 <= point[0] <= 0.445 and 1.14 < point[1] < 1.19:
        return "upper_approach"
    if 0.445 < point[0] < 0.53 and 1.08 < point[1] < 1.17:
        return "upper_bend"
    return None


async def _back_from_slope_tree(game, *, fallback_obstacle=None):
    from .driving import recover_from_stuck

    await game.input.release()
    await _brake_to_rest(game, "Space")
    game.gate_map_phase = "recovery"
    try:
        before, heading = await vehicle_map_fix(game)
        game.ctx.log(f"上坡受阻停车地图实测 {before[0]:.3f},{before[1]:.3f}，车头 {heading:.0f}°")
        obstacle = _slope_obstacle(before) or fallback_obstacle
        if not obstacle:
            return None
        near_gate_tree = before[0] >= 0.489 and before[1] <= 1.104
        if obstacle == "lower_slope_off_lane":
            lane = path_progress(before, SLOPE)
            aim = bearing_deg(before, lane["closest"])
            game.ctx.log("上坡已偏离记录车道，先沿安全点方向倒出并重新读大地图")
            await recover_from_stuck(
                game,
                1,
                turn_error=angle_diff_deg(aim, heading),
                reverse_sec=1.8,
                steer_while_reversing=True,
                scene="slope_off_lane",
            )
        elif obstacle == "middle_tree":
            game.ctx.log("地图已确认坡中斜树位置，倒出车头后从树的东南侧接回上坡路")
            await recover_from_stuck(
                game, 1, turn_error=angle_diff_deg(95.0, heading), reverse_sec=1.6, scene="slope_middle_tree"
            )
        elif near_gate_tree:
            game.ctx.log("门外树旁已核对车位，先直退，倒挡后段把车头转向右侧土路")
            await recover_from_stuck(
                game, 1, turn_error=angle_diff_deg(80.0, heading), reverse_sec=2.0, scene="slope_gate_tree"
            )
        else:
            game.ctx.log("上坡末弯停车地图已确认，短倒留出车头向北转弯的空间")
            await recover_from_stuck(
                game,
                1,
                turn_error=angle_diff_deg(0.0, heading),
                reverse_sec=1.2,
                steer_while_reversing=True,
                scene="slope_upper_bend",
            )
        point, new_heading = await vehicle_map_fix(game)
        game.gate_obstacle_recoveries.append(
            {
                "obstacle": obstacle,
                "before": before,
                "after": point,
                "heading_before": heading,
                "heading_after": new_heading,
            }
        )
        if distance(before, point) < 0.006 or (
            obstacle == "lower_slope_off_lane" and path_progress(point, SLOPE)["deviation"] > 0.012
        ):
            return None
        return point, new_heading
    finally:
        game.gate_map_phase = "driving"


async def _drive_slope(game, launch):
    ctl = game.input
    source = VideoTileSource(game, capture_key="__ntePoliceSlope")
    source.set_extra_regions({"map": MINIMAP, "speed": METER}, include_combat=False)
    pixels = np.zeros((1012, 1044, 3), dtype=np.uint8)
    point, heading = launch["point"], launch["heading"]
    speed = 10.0
    peak = 0
    stage = "公路直行"
    started = previous = last_yaw = last_speed = last_log = time.monotonic()
    fix_seen = None
    last_moving = started
    last_driver = started
    recovered_obstacles = set()
    launch_retries = 0
    trace = game.gate_approach_fixes
    reset_paired_gate_scale()
    try:
        while time.monotonic() - started < 65.0:
            sample = await source.capture()
            now = time.monotonic()
            if sample is None:
                if now - previous > 2.0:
                    raise TaskError("no_video", "警车驾驶画面停止更新", details={"position": point})
                await asyncio.sleep(0.05)
                continue
            for name, (x, y, w, h) in (("map", MINIMAP), ("speed", METER)):
                pixels[y : y + h, x : x + w] = sample.tile(name)
            dt = min(now - previous, 1.0)
            previous = now
            measured_yaw = arrow(sample.tile("map"), (88, 88), refine_north=True)
            old_heading = heading
            if measured_yaw is not None:
                heading = math.degrees(measured_yaw) % 360.0
            band = cruiser_speed_band(pixels)
            kmh = dashboard_kmh(pixels, band)
            if kmh is not None:
                last_speed = now
                speed = kmh
                peak = max(peak, kmh)
            elif now - last_speed > 0.6:
                speed = {"zero": 0.0, "1-9": 6.0, "10-19": 15.0, "20+": max(25.0, speed)}.get(band, speed)
            if band != "unknown" or kmh is not None or police_driver_meter(pixels):
                last_driver = now
            if now - last_driver > 1.8:
                raise TaskError(
                    "overworld_v2_driver_hud_lost", "上坡途中驾驶仪表消失", details={"position": point}
                )
            yaw_change = angle_diff_deg(heading, old_heading)
            yaw = math.radians(old_heading + yaw_change * 0.5)
            step = speed * MAP_UNITS_PER_KMH_SECOND * dt
            point = point[0] + math.sin(yaw) * step, point[1] - math.cos(yaw) * step
            fix = _position_fix(pixels, speed)
            if fix is not None and _position_fix_ok(fix, point, fix_seen, now, speed):
                fix_seen = fix, now
                # Smooth single-pixel icon quantization across steering samples.
                point = tuple(a + 0.35 * (b - a) for a, b in zip(point, fix))
            stage, aim, desired_speed = _course(stage, point, heading)
            game.gate_drive_stage = stage
            if stage in ("上坡", "门前"):
                lane = path_progress(point, SLOPE)
                if lane["deviation"] > 0.010:
                    aim = _lane_aim(point, lane["deviation"])
                    desired_speed = min(desired_speed, 18.0 if lane["deviation"] > 0.014 else 24.0)
                    if now - last_log >= 0.8:
                        game.ctx.log(
                            f"{stage}偏离记录坡线 {lane['deviation']:.3f}，向坡线前点回正，限速 {desired_speed:.0f}"
                        )
            if stage == "门前" and point[1] <= DOORSTEP.point[1] + DOORSTEP_BRAKE_MARGIN + max(
                0.003, speed * 0.00038
            ):
                break
            if speed > 5.0:
                last_moving = now
            if now - last_moving > 3.2 and "w" in ctl.held:
                if (
                    stage == "公路直行"
                    and distance(point, launch["point"]) < 0.045
                    and launch_retries < 2
                    and westbound_pickup(point, heading)
                ):
                    launch_retries += 1
                    await ctl.release()
                    await _brake_to_rest(game, "Space")
                    if launch_retries == 1:
                        game.ctx.log("公路起步零速，重新挂前进挡，短按油门起步")
                        await patrol_start_taps(ctl, count=5)
                    else:
                        game.ctx.log("公路起步仍受阻，倒出车距后向右错开前车")
                        await ctl.hold("s", 1.45)
                        parked = await _brake_to_rest(game, "Space")
                        pose = _roadside_pose(parked)
                        if pose and distance(point, pose[0]) < 0.09:
                            point, heading = pose
                        await pulse_throttle(game, 0.9, 0.0, steer_key="d", steer_seconds=0.45)
                    previous = last_moving = last_yaw = last_speed = time.monotonic()
                    continue
                obstacle = _stall_obstacle(stage, point, heading)
                if obstacle and obstacle not in recovered_obstacles:
                    recovered_obstacles.add(obstacle)
                    settled = (
                        await _back_from_fence(game, stage)
                        if obstacle == "fence"
                        else await _back_from_slope_tree(game, fallback_obstacle=obstacle)
                    )
                    if settled is not None:
                        point, heading = settled
                        fix_seen = None
                        speed = 0.0
                        previous = last_moving = last_driver = last_yaw = last_speed = time.monotonic()
                        continue
                    if (
                        game.gate_obstacle_recoveries
                        and game.gate_obstacle_recoveries[-1]["obstacle"] == obstacle
                    ):
                        fix = game.gate_obstacle_recoveries[-1]
                        raise TaskError(
                            "overworld_v2_road_stalled",
                            "倒车后未确认足够的起步空间或朝向"
                            if obstacle == "fence"
                            else "上坡树旁倒车后未取得足够间距",
                            details={
                                "position": fix["after"],
                                "map_pose": {"position": fix["after"], "heading": fix["heading_after"]},
                            },
                        )
                raise TaskError(
                    "overworld_v2_road_stalled", "持续给油仍停在原地", details={"position": point}
                )
            lead_yaw = 0.0
            if measured_yaw is not None:
                lead_yaw = max(-18.0, min(18.0, 0.22 * yaw_change / max(0.08, now - last_yaw)))
                last_yaw = now
            error = angle_diff_deg(aim, heading + lead_yaw)
            desired_speed = _slope_speed_limit(stage, point, desired_speed, error)
            turn_guard = _slope_turn_guard(stage, error, speed)
            if abs(error) > 42.0 and stage != "帐篷西端右转":
                desired_speed = min(desired_speed, 24.0)
            steer = (
                ("d" if error > 0 else "a")
                if not turn_guard and abs(error) > 4.5 and now - last_yaw < 0.65
                else None
            )
            keys = set()
            if turn_guard:
                keys.add("Space")
                if now - last_log >= 0.8:
                    game.ctx.log(f"{stage}大角度偏航 {error:.0f}°，先刹车降速再转向")
            elif steer is not None:
                keys.add(steer)
            brake_margin = 8.0 if stage in ("上坡", "门前") else 13.0
            if speed < desired_speed or ("w" in ctl.held and speed < desired_speed + 3.0):
                keys.add("w")
            elif speed >= desired_speed + brake_margin:
                keys.add("Space")
            for key in sorted(ctl.held - keys):
                await ctl.key_up(key)
            for key in sorted(keys - ctl.held):
                await ctl.key_down(key)
            if now - last_log >= 0.8:
                trace.append(
                    {
                        "point": point,
                        "heading": heading,
                        "speed_kmh": kmh,
                        "band": band,
                        "stage": stage,
                        "target_heading": aim,
                        "keys": sorted(keys),
                        "seconds": round(now - started, 2),
                    }
                )
                game.ctx.log(
                    f"{stage}，车位 {point[0]:.3f},{point[1]:.3f}，车头 {heading:.0f}°，"
                    f"目标 {aim:.0f}°，仪表 {kmh if kmh is not None else band}"
                )
                last_log = now
            await asyncio.sleep(0.12)
        else:
            raise TaskError(
                "overworld_v2_gate_approach_timeout", "上坡路段超时", details={"position": point}
            )
    except TaskError as exc:
        exc.details.update(peak_speed_kmh=peak, drive_trace=trace.copy())
        raise
    finally:
        await ctl.release()
        await source.close()
    return peak


@limit_gate_map_reads
async def drive_to_doorstep(game, launch):
    started = time.monotonic()
    peak = await _drive_slope(game, launch)
    game.gate_drive_stage = "门口停车"
    await _brake_to_rest(game, "Space")
    game.gate_map_phase = "final"
    try:
        point, heading = await vehicle_map_fix(game)
    finally:
        game.gate_map_phase = "driving"
    game.ctx.log(f"门口首次停车实测 {point[0]:.4f},{point[1]:.4f}，车头 {heading:.1f}°")
    first_map = game.last_parked_world_map
    try:
        point, heading, moves = await align_parking(
            game, tracked_pose=(point, heading), entrance=True, parking_target=DOORSTEP
        )
    except TaskError as exc:
        exc.details.update(
            first_parked_position=point,
            first_parked_heading=heading,
            peak_speed_kmh=peak,
            drive_trace=game.gate_approach_fixes.copy(),
        )
        if first_map is not None:
            exc.details["first_parked_map"] = await game.capture_evidence(
                f"police_doorstep_first_map_{time.time_ns()}", frame=first_map[2], required=True
            )
        raise
    frame, band = await _parking_hud_after_map(game)
    parked_map = game.last_parked_world_map
    if band != "zero" or not parked_map or parked_map[0] < started or parked_map[1] != point:
        raise TaskError(
            "overworld_v2_gate_stop_unconfirmed",
            "门口停车缺少本轮零速仪表或对应的放大地图",
            details={"position": point, "heading": heading},
        )
    stamp = time.time_ns()
    scene = await game.capture_evidence(f"police_doorstep_{stamp}", frame=frame, required=True)
    map_scene = await game.capture_evidence(
        f"police_doorstep_map_{stamp}", frame=parked_map[2], required=True
    )
    return {
        "gate": point,
        "heading": heading,
        "target": DOORSTEP.point,
        "position_tolerance": DOORSTEP.radius,
        "position_error": distance(point, DOORSTEP.point),
        "stopped": True,
        "stopped_at": time.monotonic(),
        "evidence": scene,
        "map_evidence": map_scene,
        "parking_moves": moves,
        "peak_speed_kmh": peak,
        "fixes": game.gate_approach_fixes,
    }
