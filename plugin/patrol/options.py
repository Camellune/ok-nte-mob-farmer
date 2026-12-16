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
CURRENT = "当前队伍"
SEARCH = "自动找残虹"
PRESETS = [f"第 {n} 队" for n in range(1, 7)]
STEALTH = "残虹隐身"
DIRECT = "直接取车"
SLOTS = [f"{n} 号位" for n in range(1, 5)]

CHOICES = {
    "取车方式": [STEALTH, DIRECT],
    "编队": [CURRENT, SEARCH, *PRESETS],
    "出场角色": SLOTS,
}
DEFAULTS = {
    **{key: values[0] for key, values in CHOICES.items()},
    "统计素材": True,
    "保留现场截图": True,
}
DESCRIPTIONS = {
    "取车方式": "默认残虹隐身，选择后可在下方指定编队；其他角色选直接取车。",
    "编队": "仅残虹隐身时显示：自动找残虹会逐队查找 1–6 队，在队内 1–4 号位中找出残虹并启用；也可指定当前队伍或第 1–6 队。",
    "出场角色": "直接取车时指定几号位角色上场，会读取该号位角色并切到前台。残虹隐身时自动读取 1–4 号位找出残虹，无需选择。",
    "统计素材": "读取左侧获得道具通知，去重后记入本轮报告。可能漏读。",
    "保留现场截图": "在本机保存遮住底部 UID 的关键帧及失败画面。关掉后只写报告。",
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
    team_slot: int | None
    auto_find: bool
    has_canhong: bool
    member_slot: int
    max_retries: int
    max_stuck_retries: int
    minutes: int
    budget: int
    pickups: bool
    screenshots: bool
    strafe: float
    camera_scale: float

    @classmethod
    def parse(cls, config):
        values = {key: config.get(key, default) for key, default in DEFAULTS.items()}
        for key, items in CHOICES.items():
            if values[key] not in items:
                raise TaskError("invalid_config", f"请重新选择「{key}」")
        for key in ("保留现场截图", "统计素材"):
            if type(values[key]) is not bool:
                raise TaskError("invalid_config", f"请重新设置「{key}」")
        stealth = values["取车方式"] == STEALTH
        team = values["编队"] if stealth else CURRENT
        return cls(
            **GENERATED,
            team_slot=PRESETS.index(team) + 1 if team in PRESETS else None,
            auto_find=team == SEARCH,
            has_canhong=stealth,
            member_slot=SLOTS.index(values["出场角色"]) + 1,
            pickups=values["统计素材"],
            screenshots=values["保留现场截图"],
        )

    @classmethod
    def testing(cls, **overrides):
        return replace(cls.parse({}), **overrides)
