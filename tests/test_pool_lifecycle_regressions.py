"""Regressions for the pooled-browser lifecycle as this fork deploys it.

The fork runs one shared server with ``KINDLY_NODRIVER_BROWSER_POOL_SIZE=10``,
``KINDLY_WEB_SEARCH_MAX_CONCURRENCY=10`` and a 1800 s idle close configured
through the fork's older variable name, ``KINDLY_NODRIVER_IDLE_TTL_SECONDS``.
Before this integration it shipped its own idle expiry on a first in, first out
queue, which rotated light sequential traffic across every slot so that no
browser was ever idle long enough to expire, and an unpooled fallback whose
browser and profile outlived a cancelled request. Upstream's warm-first queue,
idle close and process-tree termination replace that code; these cases pin the
behaviour the deployment relies on, end to end through
:func:`fetch_html_via_nodriver` rather than against the pool alone:

* the old variable name still turns the idle close -- and with it the
  warm-first queue -- on, and the upstream name wins when both are set;
* sequential requests on a pool of ten are served by one warm browser;
* once traffic stops, every pooled browser is closed and the pool drops to zero
  running browsers, with their profile directories removed;
* a request cancelled the way the MCP SDK cancels one -- an ``anyio`` cancel
  scope, which re-delivers the cancellation at every ``await`` until the task
  leaves the scope -- while the pool is saturated leaves no browser process
  running, no profile directory behind, and every slot back in the queue;
* a mixed load of successes, worker failures that take the restart path,
  timeouts and cancellations never lends one slot to two requests at once and
  ends with every slot queued exactly once.

The pooled "browsers" here are real processes in sessions of their own, as
Chromium is, so termination is exercised against the real signalling code; the
cancellation case also spawns a real worker whose detached child stands in for
the unpooled Chromium. POSIX only: the process-tree walk reads ``/proc``.
"""

from __future__ import annotations

import asyncio
import os
import shutil
import sys
import tempfile
import textwrap
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any

import anyio
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from kindly_web_search_mcp_server.scrape import chromium_pool, universal_html
from kindly_web_search_mcp_server.scrape import nodriver_worker as worker

pytestmark = pytest.mark.skipif(
    not sys.platform.startswith("linux"),
    reason="the process-tree walk under test reads /proc",
)

#: The fork's name for the idle close, kept as a fallback.
LEGACY_VARIABLE = "KINDLY_NODRIVER_IDLE_TTL_SECONDS"
#: Upstream's name for the idle close.
UPSTREAM_VARIABLE = "KINDLY_NODRIVER_BROWSER_IDLE_TIMEOUT_SECONDS"
#: Bound on every wait for an effect; a real defect fails at it too.
WAIT_BOUND_SECONDS = 15.0
#: Prefix of every profile directory a fake pooled browser is given.
POOL_PROFILE_PREFIX = "kindly-test-fork-pool-"


def _pid_alive(pid: int) -> bool:
    """Say whether ``pid`` is a process that has not exited.

    A zombie has exited; it only waits for its parent to reap it.

    Args:
        pid: The process id to check.

    Returns:
        ``True`` while the process exists and is not a zombie.
    """
    try:
        stat = Path(f"/proc/{pid}/stat").read_text(encoding="ascii", errors="replace")
    except (FileNotFoundError, ProcessLookupError):
        return False
    state = stat.rsplit(")", 1)[-1].split()[0]
    return state not in ("Z", "X")


async def _until(predicate: Callable[[], bool], what: str) -> None:
    """Wait, bounded, for ``predicate`` to hold.

    Args:
        predicate: The state being waited for.
        what: Named in the failure message.

    Raises:
        AssertionError: If it does not hold within :data:`WAIT_BOUND_SECONDS`.
    """
    loop = asyncio.get_running_loop()
    deadline = loop.time() + WAIT_BOUND_SECONDS
    while not predicate():
        if loop.time() > deadline:
            raise AssertionError(f"timed out waiting for {what}")
        await asyncio.sleep(0.01)


def _queued(pool: chromium_pool.ChromiumPool) -> list[chromium_pool.ChromiumSlot]:
    """List the slots currently free in ``pool``'s queue.

    Args:
        pool: The pool to inspect.

    Returns:
        The queued slots, in the queue's internal order.
    """
    return list(pool.queue._queue)  # type: ignore[attr-defined]


def _assert_every_slot_queued_once(pool: chromium_pool.ChromiumPool) -> None:
    """Assert the queue holds each of the pool's slots exactly once.

    Args:
        pool: The pool to check.
    """
    queued_ids = sorted(slot.slot_id for slot in _queued(pool))
    assert queued_ids == list(range(pool.size)), (
        f"queue holds slots {queued_ids}; expected each of 0..{pool.size - 1} once "
        "(a repeat is a slot lent twice, a gap is a slot lost)"
    )


class BrowserLauncher:
    """Replace ``ChromiumSlot._start`` with a real long-lived process per launch.

    Each "browser" is a Python process sleeping in a session of its own, which
    is how the real launch starts Chromium, so the pool's real terminate --
    ``killpg`` on that session -- is what ends it.

    Attributes:
        procs: Every process launched, in launch order.
        profiles: Every profile directory handed out, by path.
    """

    def __init__(self) -> None:
        """Start with nothing launched."""
        self.procs: list[asyncio.subprocess.Process] = []
        self.profiles: list[str] = []

    async def start(
        self,
        slot: chromium_pool.ChromiumSlot,
        *,
        user_agent: str,
        port_range: Any,
        diagnostics: Any,
    ) -> None:
        """Launch a stand-in browser for ``slot`` and give it a profile directory.

        Args:
            slot: The slot being started.
            user_agent: Unused.
            port_range: Unused.
            diagnostics: Unused.
        """
        if slot.user_data_dir is None:
            slot.user_data_dir = tempfile.TemporaryDirectory(
                prefix=POOL_PROFILE_PREFIX, ignore_cleanup_errors=True
            )
            self.profiles.append(slot.user_data_dir.name)
        slot.port = chromium_pool._pick_port(slot.host, None)
        slot.proc = await asyncio.create_subprocess_exec(
            sys.executable,
            "-c",
            "import time; time.sleep(600)",
            start_new_session=True,
        )
        self.procs.append(slot.proc)

    def running(self) -> list[asyncio.subprocess.Process]:
        """Return the launched processes that are still alive.

        Returns:
            Every launched process whose pid is still a live process.
        """
        return [proc for proc in self.procs if _pid_alive(proc.pid)]

    def kill_all(self) -> None:
        """Kill every launched process, for teardown."""
        for proc in self.procs:
            if proc.returncode is None:
                with_suppressed_kill(proc.pid)


def with_suppressed_kill(pid: int) -> None:
    """SIGKILL ``pid``'s session group and ``pid``, ignoring a process already gone.

    Args:
        pid: The process to kill.
    """
    for action in (lambda: os.killpg(pid, 9), lambda: os.kill(pid, 9)):
        try:
            action()
        except (ProcessLookupError, PermissionError):
            pass


@pytest.fixture
def launcher(monkeypatch: pytest.MonkeyPatch) -> Iterator[BrowserLauncher]:
    """Install a :class:`BrowserLauncher` and a DevTools probe that always succeeds.

    Args:
        monkeypatch: pytest fixture that scopes and reverses the changes.

    Yields:
        The launcher, so a case can inspect what it started.
    """
    browsers = BrowserLauncher()

    async def fake_start(self: chromium_pool.ChromiumSlot, **kwargs: Any) -> None:
        await browsers.start(self, **kwargs)

    async def ready(**_kwargs: Any) -> None:
        return None

    monkeypatch.setattr(chromium_pool.ChromiumSlot, "_start", fake_start)
    monkeypatch.setattr(worker, "_wait_for_devtools_ready", ready)
    monkeypatch.setattr(universal_html, "reuse_enabled", lambda: True)
    yield browsers
    browsers.kill_all()
    for path in browsers.profiles:
        if os.path.isdir(path):
            shutil.rmtree(path, ignore_errors=True)


@pytest.fixture
def fresh_pool_env(monkeypatch: pytest.MonkeyPatch) -> None:
    """Clear the pool variables and the process-wide pool for a case.

    Args:
        monkeypatch: pytest fixture that scopes and reverses the changes.
    """
    for name in (
        LEGACY_VARIABLE,
        UPSTREAM_VARIABLE,
        "KINDLY_NODRIVER_BROWSER_POOL_SIZE",
        "KINDLY_NODRIVER_ACQUIRE_TIMEOUT_SECONDS",
        "KINDLY_NODRIVER_PORT_RANGE",
    ):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr(chromium_pool, "_POOL", None)
    monkeypatch.setattr(chromium_pool, "_register_shutdown", lambda _pool: None)


def _use_pool(monkeypatch: pytest.MonkeyPatch, pool: chromium_pool.ChromiumPool) -> None:
    """Make ``fetch_html_via_nodriver`` use ``pool``.

    Args:
        monkeypatch: pytest fixture that scopes and reverses the change.
        pool: The pool to hand out.
    """

    async def get_pool(diagnostics: Any = None) -> chromium_pool.ChromiumPool:
        return pool

    monkeypatch.setattr(universal_html, "get_chromium_pool", get_pool)


def _port_of(cmd: list[str]) -> int | None:
    """Read the pooled browser port a worker command attaches to.

    Args:
        cmd: The worker argv.

    Returns:
        The ``--remote-port`` value, or ``None`` for an unpooled worker.
    """
    if "--remote-port" not in cmd:
        return None
    return int(cmd[cmd.index("--remote-port") + 1])


# --- configuration -------------------------------------------------------------------


@pytest.mark.parametrize(
    ("env", "expected"),
    [
        ({}, None),
        ({LEGACY_VARIABLE: "1800"}, 1800.0),
        ({LEGACY_VARIABLE: "0"}, None),
        ({LEGACY_VARIABLE: "1800", UPSTREAM_VARIABLE: "600"}, 600.0),
        ({LEGACY_VARIABLE: "1800", UPSTREAM_VARIABLE: ""}, 1800.0),
        ({LEGACY_VARIABLE: "1800", UPSTREAM_VARIABLE: "0"}, None),
        ({UPSTREAM_VARIABLE: "1800"}, 1800.0),
    ],
)
def test_the_idle_timeout_honours_the_legacy_name_as_a_fallback(
    monkeypatch: pytest.MonkeyPatch,
    fresh_pool_env: None,
    env: dict[str, str],
    expected: float | None,
) -> None:
    """Keep a deployment configured with the fork's old name on its timeout.

    Args:
        monkeypatch: pytest fixture that scopes and reverses the changes.
        fresh_pool_env: Clears the variables under test.
        env: The variables set for the row.
        expected: The timeout the resolver must return.
    """
    for name, value in env.items():
        monkeypatch.setenv(name, value)
    assert chromium_pool._resolve_idle_timeout_seconds() == expected


async def test_the_deployed_configuration_builds_a_warm_first_pool_of_ten(
    monkeypatch: pytest.MonkeyPatch, fresh_pool_env: None
) -> None:
    """Build the process-wide pool from the deployment's variables.

    Warm-first is only engaged when the idle close is on, so an alias that set
    the timeout but not the queue would bring back the rotation this
    integration exists to remove.

    Args:
        monkeypatch: pytest fixture that scopes and reverses the changes.
        fresh_pool_env: Clears the variables and the process-wide pool.
    """
    monkeypatch.setenv("KINDLY_NODRIVER_BROWSER_POOL_SIZE", "10")
    monkeypatch.setenv(LEGACY_VARIABLE, "1800")
    pool = await chromium_pool.get_chromium_pool()
    assert pool.size == 10
    assert pool.idle_timeout_seconds == 1800.0
    assert isinstance(pool.queue, chromium_pool._WarmFirstQueue)


# --- warm-first and expiry -----------------------------------------------------------


async def test_sequential_requests_on_a_pool_of_ten_keep_one_browser_warm(
    monkeypatch: pytest.MonkeyPatch,
    fresh_pool_env: None,
    launcher: BrowserLauncher,
) -> None:
    """Serve twenty sequential requests from one browser on the deployed pool.

    The fork's first in, first out queue launched all ten here, one per request,
    and kept them all warm under any steady trickle of traffic.

    Args:
        monkeypatch: pytest fixture that scopes and reverses the changes.
        fresh_pool_env: Clears the variables and the process-wide pool.
        launcher: Starts the stand-in browsers.
    """
    monkeypatch.setenv("KINDLY_NODRIVER_BROWSER_POOL_SIZE", "10")
    monkeypatch.setenv(LEGACY_VARIABLE, "1800")
    ports: list[int | None] = []

    async def fake_run(cmd: list[str], **_kwargs: Any) -> str:
        ports.append(_port_of(cmd))
        return "<html><body>ok</body></html>"

    monkeypatch.setattr(universal_html, "_run_worker_command", fake_run)
    for index in range(20):
        html = await universal_html.fetch_html_via_nodriver(f"https://example.test/{index}")
        assert "ok" in html

    pool = await chromium_pool.get_chromium_pool()
    assert len(launcher.procs) == 1, f"{len(launcher.procs)} browsers launched for sequential traffic"
    assert len(set(ports)) == 1 and None not in ports
    assert len(launcher.running()) == 1
    _assert_every_slot_queued_once(pool)
    await pool.shutdown()


async def test_an_idle_pool_drops_to_zero_running_browsers(
    monkeypatch: pytest.MonkeyPatch, launcher: BrowserLauncher
) -> None:
    """Close every pooled browser once a burst that warmed all of them is over.

    Args:
        monkeypatch: pytest fixture that scopes and reverses the changes.
        launcher: Starts the stand-in browsers.
    """
    pool = chromium_pool.ChromiumPool(
        size=10, acquire_timeout_seconds=5.0, port_range=None, idle_timeout_seconds=0.3
    )
    _use_pool(monkeypatch, pool)
    gate = asyncio.Event()
    in_flight = 0

    async def fake_run(cmd: list[str], **_kwargs: Any) -> str:
        nonlocal in_flight
        in_flight += 1
        await gate.wait()
        return "<html><body>ok</body></html>"

    monkeypatch.setattr(universal_html, "_run_worker_command", fake_run)
    burst = [
        asyncio.create_task(universal_html.fetch_html_via_nodriver(f"https://example.test/{i}"))
        for i in range(10)
    ]
    await _until(lambda: in_flight == 10, "ten requests holding ten slots")
    assert len(launcher.running()) == 10
    gate.set()
    await asyncio.gather(*burst)

    await _until(
        lambda: not launcher.running() and not pool.retiring,
        "every pooled browser closed for being idle",
    )
    assert all(slot.proc is None and slot.user_data_dir is None for slot in pool.slots)
    assert not [path for path in launcher.profiles if os.path.exists(path)]
    _assert_every_slot_queued_once(pool)

    # And the pool is still usable afterwards: the next request cold-starts one.
    await universal_html.fetch_html_via_nodriver("https://example.test/after")
    assert len(launcher.running()) == 1
    await pool.shutdown()


# --- cancellation under saturation ---------------------------------------------------

#: A worker stand-in: starts a detached child in a session of its own (as the
#: unpooled Chromium is), records its pid, writes into the profile it was given,
#: then blocks until killed.
_BLOCKING_WORKER = textwrap.dedent(
    """
    import os, subprocess, sys, time
    pid_dir, profile = sys.argv[1], sys.argv[2]
    child = subprocess.Popen(
        [sys.executable, "-c", "import time; time.sleep(600)"],
        start_new_session=True,
    )
    if profile != "-":
        with open(os.path.join(profile, "Local State"), "w") as fh:
            fh.write("{}")
    with open(os.path.join(pid_dir, f"{os.getpid()}.{child.pid}"), "w"):
        pass
    time.sleep(600)
    """
)


async def test_cancelling_requests_under_saturation_leaves_nothing_behind(
    monkeypatch: pytest.MonkeyPatch,
    launcher: BrowserLauncher,
    tmp_path: Path,
) -> None:
    """Cancel five requests on a pool of two the way the MCP SDK cancels a request.

    Two requests hold the pool's slots and three fall back to an unpooled
    browser after the acquire timeout. Each runs inside its own ``anyio`` cancel
    scope, as a tool call does under the SDK's request responder; cancelling the
    scope re-delivers the cancellation at every ``await`` in the request's
    cleanup. Afterwards no worker, no unpooled child and no pooled browser may be
    running, no profile directory may remain, and both slots must be queued.

    Args:
        monkeypatch: pytest fixture that scopes and reverses the changes.
        launcher: Starts the stand-in pooled browsers.
        tmp_path: Holds the pid records the workers write.
    """
    pool = chromium_pool.ChromiumPool(
        size=2, acquire_timeout_seconds=0.3, port_range=None, idle_timeout_seconds=1800.0
    )
    _use_pool(monkeypatch, pool)
    pid_dir = tmp_path / "pids"
    pid_dir.mkdir()
    unpooled_profiles: list[str] = []
    real_build = universal_html._build_worker_command

    def build(**kwargs: Any) -> list[str]:
        real_build(**kwargs)  # still validated by the real builder
        profile = kwargs.get("unpooled_user_data_dir")
        if kwargs.get("slot") is None and profile is not None:
            unpooled_profiles.append(profile)
        return [sys.executable, "-c", _BLOCKING_WORKER, str(pid_dir), profile or "-"]

    monkeypatch.setattr(universal_html, "_build_worker_command", build)
    scopes: list[anyio.CancelScope] = []

    async def request(index: int) -> None:
        with anyio.CancelScope() as scope:
            scopes.append(scope)
            await universal_html.fetch_html_via_nodriver(f"https://example.test/{index}")

    tasks = [asyncio.create_task(request(i)) for i in range(5)]
    await _until(lambda: len(list(pid_dir.iterdir())) == 5, "five workers running")
    assert len(unpooled_profiles) == 3
    assert len(launcher.running()) == 2

    for scope in scopes:
        scope.cancel()
    await asyncio.wait_for(asyncio.gather(*tasks, return_exceptions=True), WAIT_BOUND_SECONDS)

    worker_pids = [int(entry.name.split(".")[0]) for entry in pid_dir.iterdir()]
    child_pids = [int(entry.name.split(".")[1]) for entry in pid_dir.iterdir()]
    try:
        await _until(
            lambda: not any(_pid_alive(pid) for pid in worker_pids + child_pids),
            "every worker and its detached child gone",
        )
        await _until(
            lambda: not launcher.running() and not pool.retiring,
            "both pooled browsers recycled",
        )
        await _until(
            lambda: not [p for p in unpooled_profiles + launcher.profiles if os.path.exists(p)],
            "every profile directory removed",
        )
        _assert_every_slot_queued_once(pool)
    finally:
        for pid in worker_pids + child_pids:
            with_suppressed_kill(pid)
    await pool.shutdown()


# --- recovery under mixed load -------------------------------------------------------


async def test_mixed_failures_never_lend_a_slot_twice_or_lose_one(
    monkeypatch: pytest.MonkeyPatch, launcher: BrowserLauncher
) -> None:
    """Drive a pool of three with successes, restarts, timeouts and cancellations.

    Args:
        monkeypatch: pytest fixture that scopes and reverses the changes.
        launcher: Starts the stand-in pooled browsers.
    """
    pool = chromium_pool.ChromiumPool(
        size=3, acquire_timeout_seconds=0.5, port_range=None, idle_timeout_seconds=0.2
    )
    _use_pool(monkeypatch, pool)
    held: dict[int, int] = {}
    overlaps: list[int] = []
    unpooled_profiles: list[str] = []
    real_build = universal_html._build_worker_command

    def build(**kwargs: Any) -> list[str]:
        if kwargs.get("slot") is None and kwargs.get("unpooled_user_data_dir"):
            unpooled_profiles.append(kwargs["unpooled_user_data_dir"])
        return real_build(**kwargs)

    async def fake_run(cmd: list[str], **_kwargs: Any) -> str:
        port = _port_of(cmd)
        if port is not None:
            if held.get(port):
                overlaps.append(port)
            held[port] = held.get(port, 0) + 1
        try:
            url = cmd[cmd.index("--url") + 1]
            mode = int(url.rsplit("/", 1)[-1]) % 5
            await asyncio.sleep(0.01)
            if mode == 1:
                raise RuntimeError("nodriver worker failed: Failed to create pooled target")
            if mode == 2:
                raise TimeoutError()
            if mode in (3, 4):
                await asyncio.sleep(600)
            return "<html><body>ok</body></html>"
        finally:
            if port is not None:
                held[port] -= 1

    monkeypatch.setattr(universal_html, "_build_worker_command", build)
    monkeypatch.setattr(universal_html, "_run_worker_command", fake_run)

    async def request(index: int) -> None:
        url = f"https://example.test/{index}"
        if index % 5 == 3:
            # A deadline, as the server's own tool budget applies one.
            with pytest.raises(asyncio.TimeoutError):
                await asyncio.wait_for(universal_html.fetch_html_via_nodriver(url), 0.05)
            return
        if index % 5 == 4:
            # A cancellation, as the MCP SDK delivers one.
            with anyio.move_on_after(0.05):
                await universal_html.fetch_html_via_nodriver(url)
            return
        try:
            await universal_html.fetch_html_via_nodriver(url)
        except (TimeoutError, RuntimeError):
            pass

    for wave in range(4):
        await asyncio.gather(*(request(wave * 15 + i) for i in range(15)))
        assert not overlaps, f"ports lent to two requests at once: {overlaps}"
        _assert_every_slot_queued_once(pool)

    await _until(
        lambda: not launcher.running() and not pool.retiring,
        "the pool idle-closed back to zero browsers",
    )
    assert not [p for p in unpooled_profiles + launcher.profiles if os.path.exists(p)]
    _assert_every_slot_queued_once(pool)
    await pool.shutdown()
