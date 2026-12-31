"""1 Hz quota checks; stopping is latched and never deletes historical evidence."""
from dataclasses import dataclass
import logging
import os
import shutil

from .paths import checked


GB = 1_000_000_000
DEFAULT_QUOTA_BYTES = 40*GB
MIN_FREE_BYTES = 2*GB


@dataclass(frozen=True)
class DiskStatus:
    disk_used_pct: float
    free_bytes: int
    warning: bool
    stopped: bool
    reason: str | None


def _size(path):
    total = 0
    for root, dirs, files in os.walk(path):
        for directory in dirs:
            checked(os.path.join(root, directory))
        for file in files:
            try:
                total += os.lstat(os.path.join(root, file)).st_size
            except FileNotFoundError:
                pass  # concurrently published .part
    return total


class DiskGuard:
    def __init__(self, base_dir, quota_bytes=DEFAULT_QUOTA_BYTES, *, used_bytes=_size, disk_usage=shutil.disk_usage):
        if type(quota_bytes) is not int or quota_bytes <= 0:
            raise ValueError("磁盘配额必须为正整数")
        self.base_dir = checked(base_dir)
        self.quota_bytes = quota_bytes
        self.used_bytes = used_bytes
        self.disk_usage = disk_usage
        self.status = DiskStatus(0., 0, False, False, None)

    @property
    def stopped(self):
        return self.status.stopped

    def check(self, *, _manual=False):
        try:
            base = checked(self.base_dir)
            nearest = next(p for p in (base, *base.parents) if p.exists())
            free = self.disk_usage(nearest).free
            used = self.used_bytes(base)
            if min(used, free) < 0:
                raise ValueError("无效的磁盘读数")
            pct = 100*used/self.quota_bytes
            reason = ("物理剩余空间不足 2 GB" if free < MIN_FREE_BYTES else
                      "已达配额的 95%" if pct >= 95 else None)
        except (ValueError, OSError) as exc:
            free, pct, reason = 0, self.status.disk_used_pct, f"磁盘探测失败 {exc}"
        if not reason and self.stopped and not (_manual and pct < 80):
            reason = "等待水位恢复及人工确认"
        warning = pct >= 80 or bool(reason)
        if warning and (not self.status.warning or bool(reason) != self.stopped):
            logging.getLogger(__name__).warning("DAQ %.2f%% %s", pct, reason or "达到配额告警线")
        self.status = DiskStatus(pct, free, warning, bool(reason), reason)
        return self.status

    def resume(self):
        if self.check(_manual=True).stopped:
            raise RuntimeError("须低于 80% 配额且剩余空间至少为 2 GB")
        return self.status
