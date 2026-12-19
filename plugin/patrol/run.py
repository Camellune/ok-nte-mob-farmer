"""One independent patrol, or a user-selected verification segment."""

import asyncio

from . import detector
from .daily import following_tasks
from .errors import Stopped, TaskError
from .home import go_home
from .modules.overworld_v2 import workflow as flow
from .modules.overworld_v2.doorstep import DOORSTEP_ROUTE, drive_to_doorstep
from .modules.overworld_v2.parking import DOORSTEP
from .modules.overworld_v2.pickups import collect_patrol_pickups
from .modules.overworld_v2.routes import DEMO_CIRCUIT_REVISION, build_demo_route
from .modules.overworld_v2.vision import vehicle_candidates
from .options import BOARD, CHECK, FULL, GATE, PREFLIGHT, ROAD


async def verify_machine(game):
    run = game.ctx
    run.stage("检查模型、游戏画面和输入通道")
    await asyncio.to_thread(detector.warm_up)
    frame = await game.frame(fresh=True)
    if frame.pixels[::12, ::12].std() < 3:
        raise TaskError("no_video", "截图接近纯色，请确认游戏画面可见并检查截图方式")
    candidates = await asyncio.to_thread(vehicle_candidates, frame.pixels)
    hits = await game.texts((2 / 3, 0, 1 / 3, 1 / 6))
    run.data["environment"] = {
        "resolution": [game.width, game.height],
        "vehicle_candidates": len(candidates),
        "ocr_boxes": len(hits),
        "route": DEMO_CIRCUIT_REVISION,
        "gate": DOORSTEP_ROUTE,
    }
    run.log(f"{game.width}×{game.height}，OpenVINO 车辆模型推理通过，右上角 OCR 读到 {len(hits)} 项")
    if game.options.mode == PREFLIGHT:
        await game.capture_evidence("preflight", frame=frame)
        if not hits:
            raise TaskError("ocr_empty", "模型和截图通过，右上角未读到文字，请回到大世界检查 HUD 和 OCR")
        return "自检通过，模型、截图和 OCR 可用"


async def _round_with_limit(game, opt, run, attempt):
    try:
        async with asyncio.timeout(opt.minutes * 60):
            return await one_round(game, opt, run, attempt)
    except TimeoutError as err:
        game.input.stop("已到本轮时限")
        raise Stopped("已到本轮时限，已松键，请核对现场") from err


async def execute(game):
    run, opt = game.ctx, game.options
    if summary := await verify_machine(game):
        return summary

    game.police_original_party = None
    retryable = opt.mode in {BOARD, GATE, FULL}
    for number in range(1, opt.max_retries + 2):
        attempt = {"round": number}
        if number > 1:
            attempt["retry"] = number - 1
        run.data["attempts"].append(attempt)
        try:
            summary = await _round_with_limit(game, opt, run, attempt)
        except TaskError as error:
            attempt["failure"] = {
                "attempt": number,
                "code": error.code,
                "message": error.message,
            }
            run.flush()
            boarded = attempt.get("boarded", False)
            if not retryable or number > opt.max_retries or not _can_retry(game, error, boarded):
                raise
            release = getattr(getattr(game, "input", None), "release", None)
            if callable(release):
                await release()
            if boarded:
                attempt["recovery"] = await flow.restart_clear_wanted(game, error)
                if not attempt["recovery"]:
                    raise
                await _log(game, f"第 {number}/{opt.max_retries} 次整轮重试，已下车消星，从头再来")
            else:
                await _log(game, f"第 {number}/{opt.max_retries} 次整轮重试，尚未拿到警车，从头再来")
            run.flush()
        else:
            restored = await flow.restore_original_party(game)
            if restored is not None:
                attempt["party_restore"] = restored
                run.flush()
            await finish_after_success(game, run, attempt)
            return summary


async def finish_after_success(game, run, attempt):
    following = following_tasks(getattr(game, "task", None))
    if following:
        attempt["home"] = {"skipped": True, "following": following}
        await _log(game, f"后续还有 {len(following)} 项日常任务，原地停留")
        run.flush()
        return
    try:
        result = await go_home(game)
    except TaskError as error:
        attempt["home"] = {"ok": False, "error": error.code, "message": error.message}
        await _log(game, f"传送回家未完成：{error.message}")
        run.flush()
        return
    attempt["home"] = result
    await _log(game, f"已传送回家（第 {result['house_row']} 张房产）")
    run.flush()


def _can_retry(game, error, boarded):
    if error.code in {"no_video", "account_in_use", "detention_manual", "phone_locked", "on_vehicle"}:
        return False
    if getattr(getattr(game, "input", None), "reason", None):
        return False
    return True


async def _log(game, msg):
    log = getattr(getattr(game, "ctx", None), "log", None)
    if callable(log):
        log(msg)


async def one_round(game, opt, run, attempt):
    run.stage("南侧电话亭与编队")
    prep = await flow.stage_prepare(game, settings=opt)
    if prep["phone"] != "active":
        raise TaskError("phone_locked", "请先激活废弃演训场南侧电话亭")
    attempt["party"] = prep["party_selection"]
    await game.capture_evidence("booth_and_party", fresh=True)
    if opt.mode == CHECK:
        return f"已核对南侧电话亭，第 {attempt['party']['team_slot']} 队 {attempt['party']['slot']} 号位 {attempt['party']['name']}"
    run.stage("追踪演训场、召车和智能驾驶")
    attempt["road"] = await flow.stage_flag_and_camp(game)
    if opt.mode == ROAD:
        return "已确认公路停车、下车和取消演训场追踪"
    run.stage("调至晴天 12:00")
    attempt["clock"] = await flow.stage_set_camp_time(game, daylight=True)
    run.stage("飞鸟附近触发一星、返回路肩")
    attempt["wanted"] = await flow.stage_trigger_wanted(game)
    run.stage("寻找警车、核对驾驶位")
    boarded = await flow.stealth_and_board(game, to_camp=True)
    if not boarded.get("boarded"):
        raise TaskError("boarding_unconfirmed", "未确认驾驶位")
    attempt["boarding"] = boarded
    attempt["boarded"] = True
    if opt.mode != BOARD:
        async with collect_patrol_pickups(game, run.data):
            run.stage("公路起步至南门示范点")
            launch = boarded.get("camp_departure")
            if not launch:
                raise TaskError("launch_missing", "缺少本轮独立取车起步车位")
            gate = await drive_to_doorstep(game, launch)
            run.data["gate"] = gate
            if not gate.get("stopped") or not DOORSTEP.accepts(gate["gate"], gate["heading"]):
                raise TaskError("gate_unconfirmed", "南门停车位置或车头角度超出容差")
            run.log(f"南门定位通过，位置误差 {gate['position_error']:.4f}，朝向 {gate['heading']:.1f}°")
            if opt.mode == FULL:
                run.stage("营内巡场")
                trip = await flow.patrol_camp(game, opt, gate, run.data, run.checkpoint)
                run.data["patrol"] = trip
                if trip["legs_completed"] != len(build_demo_route()):
                    raise TaskError("route_incomplete", "巡场路段未完成")
    run.stage("角色教学消星并核对零星")
    result = await flow.stage_clear_wanted_via_tutorial(game, from_driver=True)
    run.data["tutorial"] = result
    if not result.get("wanted_cleared") or result.get("stars") != 0:
        raise TaskError("zero_star_missing", "消星结果未确认")
    return {BOARD: "已确认驾驶位", GATE: "已在南门示范点停稳", FULL: "已完成全部 17 段巡场"}[
        opt.mode
    ] + "，已确认零星"


async def recover_failure(game, err):
    """Only clear wanted once, when the active session still shows the right HUD."""
    run = game.ctx
    if err.code in {"no_video", "account_in_use", "detention_manual"} or game.input.reason:
        return
    if game.options.screenshots and game.current and not err.details.get("evidence"):
        err.details["evidence"] = run.save_image("failure", game.current.pixels)
    if run.data["stage"] not in {
        "寻找警车、核对驾驶位",
        "公路起步至南门示范点",
        "营内巡场",
        "飞鸟附近触发一星、返回路肩",
    } or any(key in err.details for key in ("recovery", "recovery_error", "recovery_attempted")):
        return
    try:
        if await flow._wanted_driver(game):
            err.details["recovery"] = await flow.stage_clear_wanted_via_tutorial(game, from_driver=True)
    except TaskError as secondary:
        err.details["recovery_error"] = secondary.message


async def run_guarded(game):
    """Check cancellation even during long fixed routes, without pausing and resuming motion."""

    async def protected():
        try:
            return await execute(game)
        except TaskError as err:
            await game.input.release()
            await recover_failure(game, err)
            raise

    work = asyncio.create_task(protected())
    try:
        while not work.done():
            game.input.check()
            await asyncio.wait({work}, timeout=0.05)
        game.input.check()
        return await work
    finally:
        if not work.done():
            work.cancel()
        await asyncio.gather(work, return_exceptions=True)
        await game.input.release()
