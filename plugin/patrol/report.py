"""Local receipts are kept outside the plugin so updates cannot erase them."""

import json
import os
import re
import shutil
import time
from datetime import datetime, timedelta
from pathlib import Path

import cv2
import numpy as np

from .options import FULL


RETENTION_SECONDS = 7 * 24 * 60 * 60
GAME_DAY_RESET_HOUR = 5
RUN_DIR_PATTERN = re.compile(r"^\d{8}-\d{6}-\d{6}$")


def game_day(when=None):
    moment = datetime.now().astimezone() if when is None else when
    return (moment - timedelta(hours=GAME_DAY_RESET_HOUR)).strftime("%Y%m%d")


def _receipt_game_day(entry, data):
    recorded = data.get("game_day")
    if isinstance(recorded, str) and len(recorded) == 8 and recorded.isdigit():
        return recorded
    return game_day(datetime.strptime(entry.name, "%Y%m%d-%H%M%S-%f"))


def prune_old_runs(root, *, now=None):
    if not root.is_dir():
        return
    cutoff = (time.time() if now is None else now) - RETENTION_SECONDS
    for entry in root.iterdir():
        if not entry.is_dir() or not RUN_DIR_PATTERN.match(entry.name):
            continue
        try:
            if entry.stat().st_mtime <= cutoff:
                shutil.rmtree(entry, ignore_errors=True)
        except OSError:
            pass


def json_default(value):
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, (set, frozenset)):
        return sorted(value)
    if isinstance(value, np.ndarray):
        return {"shape": list(value.shape)}
    return str(value)


def succeeded_today(base=None, *, now=None):
    root = base or Path(os.getenv("LOCALAPPDATA") or Path.home()) / "OK-NTE" / "PolicePatrol"
    if not root.is_dir():
        return False
    today = game_day(now)
    for entry in root.iterdir():
        if not entry.is_dir() or not RUN_DIR_PATTERN.match(entry.name):
            continue
        reports = [entry / "report.json"] + sorted(entry.glob("report-*.json"))
        for report in reports:
            try:
                data = json.loads(report.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                continue
            if (
                data.get("status") == "success"
                and data.get("mode") == FULL
                and _receipt_game_day(entry, data) == today
            ):
                return True
    return False


class Run:
    def __init__(self, task, mode, *, base=None):
        self.task = task
        self.run_id = datetime.now().astimezone().strftime("%Y%m%d-%H%M%S-%f")
        root = base or Path(os.getenv("LOCALAPPDATA") or Path.home()) / "OK-NTE" / "PolicePatrol"
        prune_old_runs(root)
        self.folder = root / self.run_id
        self.folder.mkdir(parents=True)
        self.t0 = time.monotonic()
        self.number = 0
        self.data = {
            "run": self.run_id,
            "mode": mode,
            "status": "running",
            "stage": "初始化",
            "materials": {},
            "visited_legs": [],
            "attempts": [],
            "fines": [],
            "images": [],
        }
        self.task.info_set("本轮报告", str(self.folder))
        self.log(f"本轮报告目录 %LOCALAPPDATA%/OK-NTE/PolicePatrol/{self.run_id}")
        self.flush()

    def log(self, text):
        self.task.log_info(f"[警车] {text}")
        try:
            with (self.folder / "run.log").open("a", encoding="utf-8") as stream:
                stream.write(f"{time.monotonic() - self.t0:8.2f}  {text}\n")
        except OSError:
            pass

    def stage(self, name):
        self.data["stage"] = name
        self.task.info_set("当前阶段", name)
        self.log(name)
        self.flush()

    def checkpoint(self, label):
        done = len(self.data["visited_legs"])
        self.task.info_set("营内巡场", f"{done}/{self.data['total_legs']} · {label.split('->')[-1]}")
        self.flush()

    def save_image(self, label, pixels):
        self.number += 1
        label = re.sub(r"[^A-Za-z0-9_-]", "_", label)[:96]
        name = f"{self.number:03d}_{label}.jpg"
        image = pixels.copy()
        if image.shape[:2] == (1080, 1920):
            image[1046:, :] = 0
        try:
            ok, encoded = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, 92])
            if ok:
                (self.folder / name).write_bytes(encoded.tobytes())
                self.data["images"].append(name)
                return name
        except (OSError, cv2.error) as error:
            self.log(f"截图未保存 {error}")
        return None

    def flush(self):
        self.data["elapsed_seconds"] = round(time.monotonic() - self.t0, 2)
        tmp = self.folder / "report.tmp"
        contents = json.dumps(self.data, ensure_ascii=False, indent=2, default=json_default)
        try:
            tmp.write_text(contents, encoding="utf-8")
            tmp.replace(self.folder / "report.json")
        except OSError:
            # A Windows previewer or file indexer can lock the previous receipt.
            # Do not wait while a driving key might still be held.
            backup = self.folder / f"report-{time.time_ns()}.json"
            try:
                backup.write_text(contents, encoding="utf-8")
                self.log(f"报告文件正在使用，本次记录已另存到 {backup.name}")
            except OSError as error:
                self.log(f"无法保存本次记录 {error}")

    def finish(self, status, detail):
        moment = datetime.now().astimezone()
        self.data.update(
            status=status,
            message=detail,
            finished_at=moment.isoformat(timespec="seconds"),
            game_day=game_day(moment),
        )
        self.flush()
        self.task.info_set("本轮结果", detail)
        self.log(detail)
        items = self.data["materials"]
        if items:
            self.task.info_set("素材", "、".join(f"{k}×{v}" for k, v in items.items()))
