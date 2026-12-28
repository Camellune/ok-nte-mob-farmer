"""Plain config values shared by the ok-script task card and offline tests."""

from dataclasses import dataclass, replace

from .errors import TaskError

AUTO = "自动传送至南侧电话亭"
HERE = "已在南侧电话亭，核对后出发"
FULL = "完整巡场并消星"
CHECK = "仅核对电话亭和编队"
ROAD = "公路下车并取消追踪"
BOARD = "取车后消星"
GATE = "到示范门口后消星"
PREFLIGHT = "仅自检模型和截图，不操作游戏"
CHOICES = {}
DEFAULTS = {
    "统计素材": True,
    "保留现场截图": True,
    "当天成功一次后跳过": True,
}
DESCRIPTIONS = {
    "统计素材": "读取左侧获得道具通知，去重后记入本轮报告。可能漏读。",
    "保留现场截图": "在本机保存遮住底部 UID 的关键帧及失败画面。关掉后只写报告。",
    "当天成功一次后跳过": "当天（05:00 刷新）完整巡场成功一次后，再次启动直接跳过，不再重复巡场。",
}

HIDDEN = [
    "运行到",
    "起点",
    "失败重试次数",
    "脱困重试次数",
    "本轮时限（分钟）",
    "罚款总上限（方斯）",
    "电话亭左移（毫秒）",
    "镜头每度移动量",
]

GENERATED = {
    "mode": FULL,
    "start": AUTO,
    "max_retries": 3,
    "max_stuck_retries": 5,
    "minutes": 30,
    "budget": 0,
    "strafe": 1.3,
    "camera_scale": 7.0,
}


@dataclass(frozen=True)
class Options:
    mode: str
    start: str
    max_retries: int
    max_stuck_retries: int
    minutes: int
    budget: int
    pickups: bool
    screenshots: bool
    skip_after_daily_success: bool
    strafe: float
    camera_scale: float

    @classmethod
    def parse(cls, config):
        values = {key: config.get(key, default) for key, default in DEFAULTS.items()}
        for key, items in CHOICES.items():
            if values[key] not in items:
                raise TaskError("invalid_config", f"请重新选择「{key}」")
        for key in DEFAULTS:
            if type(values[key]) is not bool:
                raise TaskError("invalid_config", f"请重新设置「{key}」")
        return cls(
            **GENERATED,
            pickups=values["统计素材"],
            screenshots=values["保留现场截图"],
            skip_after_daily_success=values["当天成功一次后跳过"],
        )

    @classmethod
    def testing(cls, **overrides):
        return replace(cls.parse({}), **overrides)
