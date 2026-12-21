"""Lightweight in-memory IP-based rate limiter (sliding window + per-IP concurrency cap)."""
from __future__ import annotations

import math
import time
from collections import deque
from dataclasses import dataclass


@dataclass
class RateLimitDecision:
    allowed: bool
    retry_after_s: int = 0
    reason: str = ""
    client_ip: str = ""


class IPRateLimiter:
    """Enforces per-IP requests/minute and per-IP concurrent active generation requests.

    Designed for single-box public demos (`chat.casimirlab.nl`) with zero external deps.
    """

    def __init__(
        self,
        *,
        requests_per_minute: int = 20,
        max_concurrent_per_ip: int = 2,
        window_seconds: float = 60.0,
        trust_proxy: bool = False,
        max_tracked_ips: int = 10_000,
    ):
        self.rpm = max(0, int(requests_per_minute))
        self.max_concurrent = max(0, int(max_concurrent_per_ip))
        self.window_seconds = float(window_seconds)
        self.trust_proxy = bool(trust_proxy)
        self.max_tracked_ips = max(100, int(max_tracked_ips))

        self._history: dict[str, deque[float]] = {}
        self._active: dict[str, int] = {}
        self._last_prune: float = time.monotonic()

        # Telemetry
        self.rejected_rpm: int = 0
        self.rejected_concurrency: int = 0

    @property
    def enabled(self) -> bool:
        return self.rpm > 0 or self.max_concurrent > 0

    def extract_ip(self, peer_ip: str, headers: dict[str, str]) -> str:
        """Resolve client IP, trusting Cloudflare/proxy headers only when `trust_proxy=True`."""
        if self.trust_proxy:
            cf_ip = headers.get("cf-connecting-ip", "").strip()
            if cf_ip:
                return cf_ip
            xff = headers.get("x-forwarded-for", "").strip()
            if xff:
                first = xff.split(",", 1)[0].strip()
                if first:
                    return first
            real_ip = headers.get("x-real-ip", "").strip()
            if real_ip:
                return real_ip
        return peer_ip or "unknown"

    def _prune_stale(self, now: float) -> None:
        if now - self._last_prune < self.window_seconds and len(self._history) < self.max_tracked_ips:
            return
        self._last_prune = now
        cutoff = now - self.window_seconds
        stale = [
            ip
            for ip, q in self._history.items()
            if (not q or q[-1] < cutoff) and self._active.get(ip, 0) <= 0
        ]
        for ip in stale:
            self._history.pop(ip, None)
            self._active.pop(ip, None)

    def acquire(self, ip: str, *, now: float | None = None) -> RateLimitDecision:
        """Check limits and reserve an active concurrency slot if allowed."""
        if not self.enabled:
            return RateLimitDecision(allowed=True, client_ip=ip)

        t = time.monotonic() if now is None else float(now)
        self._prune_stale(t)

        if self.max_concurrent > 0:
            cur = self._active.get(ip, 0)
            if cur >= self.max_concurrent:
                self.rejected_concurrency += 1
                return RateLimitDecision(
                    allowed=False,
                    retry_after_s=3,
                    reason=f"Too many concurrent requests from your IP (max {self.max_concurrent}).",
                    client_ip=ip,
                )

        if self.rpm > 0:
            q = self._history.get(ip)
            if q is None:
                q = deque()
                self._history[ip] = q
            cutoff = t - self.window_seconds
            while q and q[0] <= cutoff:
                q.popleft()
            if len(q) >= self.rpm:
                self.rejected_rpm += 1
                retry_s = max(1, int(math.ceil(q[0] + self.window_seconds - t)))
                return RateLimitDecision(
                    allowed=False,
                    retry_after_s=retry_s,
                    reason=f"Rate limit exceeded ({self.rpm} requests/min per IP). Try again in {retry_s}s.",
                    client_ip=ip,
                )
            q.append(t)

        if self.max_concurrent > 0:
            self._active[ip] = self._active.get(ip, 0) + 1

        return RateLimitDecision(allowed=True, client_ip=ip)

    def release(self, ip: str) -> None:
        """Release an active concurrency slot when a request finishes or disconnects."""
        if self.max_concurrent <= 0:
            return
        cur = self._active.get(ip, 0)
        if cur <= 1:
            self._active.pop(ip, None)
        else:
            self._active[ip] = cur - 1

    def stats(self) -> dict[str, int]:
        return {
            "enabled": int(self.enabled),
            "rpm_limit": self.rpm,
            "max_concurrent_per_ip": self.max_concurrent,
            "tracked_ips": len(self._history),
            "active_ips": len(self._active),
            "rejected_rpm": self.rejected_rpm,
            "rejected_concurrency": self.rejected_concurrency,
        }
