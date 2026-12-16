# 演训场任务入口模块

import asyncio
from dataclasses import replace
from pathlib import Path

from ok import TaskDisabledException
from src.tasks.BaseNTETask import BaseNTETask
from src.tasks.NTEOneTimeTask import NTEOneTimeTask

from .patrol.errors import Stopped, TaskError
from .patrol.group_lock import FixedGroup
from .patrol.options import CHOICES, DEFAULTS, DESCRIPTIONS, HIDDEN, Options, STEALTH


class PolicePatrolTask(NTEOneTimeTask, BaseNTETask):
    group_name = FixedGroup("日常/周常")

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.name = "异环 · 自动废弃演训场"
        self.description = "从废弃演训场南侧电话亭出发，完整巡场并消星。支持 Windows 端游和 OK-NTE 云游戏。"
        self.support_schedule_task = True
        self.icon = str(Path(__file__).with_name("patrol.svg"))
        self.instructions = (
            "中文界面，16:9，至少 1920×1080，界面缩放和热键用默认值。"
            "先激活南侧电话亭，把支持智能驾驶的摩托车设为 T 当前载具。"
            "选残虹隐身时先在下方指定编队，脚本自动读取 1–4 号位找出残虹；其他角色选直接取车。"
            "每次固定完整巡场并消星。端游临时切走或最小化时会松键等待切回后继续；云游戏请保持游戏标签页可见。"
        )
        self.default_config.update(DEFAULTS)
        self.config_description.update(DESCRIPTIONS)
        self.config_type.update(
            {key: {"type": "drop_down", "options": list(choices)} for key, choices in CHOICES.items()}
        )
        self.config_type["取车方式"]["sub_configs"] = {STEALTH: "编队"}
        for key in HIDDEN:
            self.config_type[key] = {"hidden": True}
        self._active_input = None
        self._daily = None
        self._mode_override = None

    def on_create(self):
        super().on_create()
        from .patrol.daily import register

        try:
            self._daily = register(self)
        except Exception as error:
            from .patrol.daily import _warn

            _warn(f"[PolicePatrol] 日常注册失败，可从一次性任务启动: {error}")
            self._daily = None

    def run(self):
        super().run()
        return self.do_run()

    def do_run(self):
        from .patrol.native import NativeGame
        from .patrol.report import Run
        from .patrol.run import run_guarded

        if self._daily is None:
            from .patrol.daily import register

            try:
                self._daily = register(self)
            except Exception:
                pass
        routine = self._daily.routine if self._daily else None
        daily = getattr(routine, "_active_routine_task", None) is self
        owner = routine if daily else self
        settings = Options.parse(self.config)
        if self._mode_override:
            settings = replace(settings, mode=self._mode_override)
        report = Run(self, settings.mode)
        report.data["entry"] = "daily" if daily else "onetime"
        game = None
        try:
            cloud = None
            if self.is_browser():
                from .patrol.cloud import CloudSession

                report.data["device"] = "browser"
                cloud = CloudSession(self.executor.interaction)
                report.log("使用 OK-NTE 已连接的云游戏画面")
            else:
                report.data["device"] = "windows"
                if not callable(getattr(self.executor.interaction, "move_mouse_relative", None)):
                    raise TaskError("device", "请选择 Windows 异环端游或 OK-NTE 云游戏")
                front = False
                for _ in range(3):
                    if self.bring_to_front(after_sleep=0.25):
                        front = True
                        break
                    self.sleep(0.5)
                if not front:
                    raise TaskError("window_not_foreground", "未能将异环窗口置于前台")
            game = NativeGame(self, settings, report, owner=owner, cloud=cloud)
            self._active_input = game.input
            with game.input.active():
                summary = asyncio.run(run_guarded(game))
            report.finish("success", summary)
            return True
        except TaskDisabledException as err:
            report.finish("stopped", str(err) or "任务已停止")
            raise
        except Exception as err:
            if isinstance(err, Stopped) and (
                game is None or not getattr(game.input, "user_stopped", False)
            ):
                pass
            elif isinstance(err, Stopped):
                detail = str(err) or "任务已停止"
                report.finish("stopped", detail)
                raise TaskDisabledException(detail) from err
            if isinstance(err, TaskError):
                report.data.update(code=err.code, details=err.details)
            else:
                report.data["code"] = type(err).__name__
            captured = isinstance(err, TaskError) and err.details.get("evidence")
            if game and game.current and settings.screenshots and not game.input.reason and not captured:
                report.save_image("last_frame", game.current.pixels)
            detail = f"{report.data['stage']}中断，{err}"
            report.finish("failed", detail)
            self.log_error(detail)
            setter = getattr(self, "set_daily_failure_reason", None)
            if callable(setter):
                setter(detail)
            if daily:
                # 日常任务里失败只让本项记为失败，继续跑完并正常结束，宿主才会执行「任务完成后退出」。
                return False
            raise
        finally:
            if game:
                game.input.release_now()
            self._active_input = None

    def on_destroy(self):
        if self._active_input:
            self._active_input.stop("插件已卸载")
        if self._daily:
            self._daily.detach(self)
            self._daily = None
        from .patrol.detector import unload

        unload()
        super().on_destroy()


try:
    from .patrol.daily import install_bootstrap, register_entry

    register_entry(PolicePatrolTask)
    install_bootstrap(PolicePatrolTask)
except Exception as error:
    from .patrol.daily import _warn

    _warn(f"[PolicePatrol] 模块级日常注册失败: {error}")

try:
    from .patrol.group_lock import inline_task_tab

    inline_task_tab("nte_police_patrol")
except Exception:
    pass
