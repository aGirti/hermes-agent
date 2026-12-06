"""A dashboard ``tui`` chat view whose WS went half-open stops fencing its chat forever (t_33a2b5f0).

An unclean browser teardown can leave the /api/ws handler parked on a half-open TCP whose close frame
never arrives: the transport never reads dead, so the TTL/LRU reapers exempt the resident record,
_own_live_lease_ids keeps vouching for its lease, and the stored session stays un-adoptable
(``runtime_coordination_required``) until the whole dashboard restarts. The reaper's idle arm releases
the lease once the viewer stopped delivering ANY client frame (the app-level heartbeat a live tab never
stops sending) — the record itself stays resident for a warm reopen, and the next turn re-claims.
"""

from __future__ import annotations

import json
import threading
import time

import pytest

from hermes_cli.active_sessions import (
    active_session_liveness_guard,
    active_session_registry_snapshot,
    try_acquire_active_session,
)
from tui_gateway import server
from tui_gateway.transport import FanoutTransport


class _WSSocket:
    """A chat-tab WS peer: never closed (the class is exactly that the close frame never arrived),
    with the per-connection client-frame clock the viewer arm reads."""

    _closed = False

    def __init__(self, *, last_frame_ago: float) -> None:
        self.last_client_frame_at = time.time() - last_frame_ago

    def write(self, obj):  # Transport protocol; the reaper never writes to a fake peer
        return True

    def close(self):
        self._closed = True


class _PlainSocket:
    """A live peer without the client-frame clock (stdio / compute-host relay class)."""

    _closed = False

    def write(self, obj):
        return True

    def close(self):
        self._closed = True


def _tui_record(key: str, transport, **extra) -> dict:
    ready = threading.Event()
    ready.set()
    long_ago = time.time() - 3600
    return {
        "agent": None, "session_key": key, "source": "tui", "history": [],
        "history_lock": threading.Lock(), "history_version": 0, "running": False, "agent_ready": ready,
        "transport": transport, "created_at": long_ago, "last_active": long_ago, **extra}


@pytest.fixture
def resident(monkeypatch):
    monkeypatch.setattr(server, "_emit", lambda *a, **k: None)
    added: list[str] = []

    def add(sid: str, record: dict) -> dict:
        server._sessions[sid] = record
        added.append(sid)
        assert server._ensure_active_session_slot(sid, record) is None
        return record

    yield add
    for sid in added:
        server._release_active_session_slot(server._sessions.pop(sid, None))


def _held() -> list[str]:
    return sorted(entry["session_id"] for entry in active_session_registry_snapshot())


def _chat_is_leased(key: str) -> bool:
    with active_session_liveness_guard(key) as leased:
        return leased


def test_stuck_viewer_releases_its_lease_and_unfences_the_chat(resident):
    """The card's acceptance: after the reaper tick the phantom view's session is claimable by
    another surface (and adoptable), while the record stays resident for a warm reopen."""
    stuck = resident("dead-tab", _tui_record("stored-phantom", _WSSocket(last_frame_ago=7200)))
    assert _held() == ["stored-phantom"] and _chat_is_leased("stored-phantom")

    server._reap_idle_sessions()
    leased_after_tick = _chat_is_leased("stored-phantom")

    other_surface, refusal = try_acquire_active_session(
        session_id="stored-phantom", surface="telegram", config={})
    try:
        assert {
            "leased_after_tick": leased_after_tick,
            "other_surface_refusal": refusal,
            "record_resident": server._sessions.get("dead-tab") is stuck,
            "writer_fence_armed": stuck.get("_lease_idle_released"),
        } == {"leased_after_tick": False, "other_surface_refusal": None,
              "record_resident": True, "writer_fence_armed": "dead-tab"}
    finally:
        if other_surface is not None:
            other_surface.release()
    assert _held() == []


def test_live_viewer_heartbeat_keeps_the_lease(resident):
    """A tab that keeps sending frames (gateway.ping class) is a live viewer: idle or not, its
    lease — and the exclusivity it fences — are untouched."""
    resident("live-tab", _tui_record("stored-live", _WSSocket(last_frame_ago=5.0)))
    server._reap_idle_sessions()
    assert _held() == ["stored-live"] and _chat_is_leased("stored-live")


def test_viewer_within_the_grace_window_keeps_the_lease(resident, monkeypatch):
    """Reconnect grace stays intact in the other direction too: a viewer quiet for less than
    ``_VIEWER_GONE_S`` (flaky link, paused tab) keeps its lease."""
    monkeypatch.setattr(server, "_VIEWER_GONE_S", 300.0)
    resident("quiet-tab", _tui_record("stored-grace", _WSSocket(last_frame_ago=100.0)))
    server._reap_idle_sessions()
    assert _held() == ["stored-grace"]


def test_mid_turn_stuck_viewer_keeps_the_lease(resident):
    """The quiescence exemptions apply to the new arm exactly as to the Desktop one: a running
    turn is never lease-stripped, whatever the transport looks like."""
    resident("busy-tab", _tui_record("stored-busy", _WSSocket(last_frame_ago=7200), running=True))
    server._reap_idle_sessions()
    assert _held() == ["stored-busy"]


def test_untracked_record_without_a_ws_clock_is_untouched(resident):
    """Regression guard on the untracked gate: a resident untracked lease whose peers carry no
    client-frame clock (stdio/compute-host class) is NOT released on plain idle — only proven
    viewer-gone WS records qualify."""
    resident("relay-view", _tui_record("stored-relay", _PlainSocket()))
    server._reap_idle_sessions()
    assert _held() == ["stored-relay"]


def test_fanout_one_live_viewer_keeps_the_lease(resident):
    """A second live tab (watcher) vouches for the shared record: the stuck peer alone must not
    strip the lease."""
    fanout = FanoutTransport(_WSSocket(last_frame_ago=7200), _WSSocket(last_frame_ago=2.0))
    resident("two-tabs", _tui_record("stored-fanout", fanout))
    server._reap_idle_sessions()
    assert _held() == ["stored-fanout"]


def test_fanout_all_viewers_stuck_releases_the_lease(resident):
    fanout = FanoutTransport(_WSSocket(last_frame_ago=7200), _WSSocket(last_frame_ago=900.0))
    resident("dead-tabs", _tui_record("stored-fanout-gone", fanout))
    server._reap_idle_sessions()
    assert _held() == [] and not _chat_is_leased("stored-fanout-gone")


def test_next_turn_reclaims_the_released_lease(resident):
    """Warm reopen: the released record keeps its slot's writer identity, and the next real turn
    (``_ensure_active_session_slot`` on prompt admission) re-claims the lease and clears the
    writer fence."""
    record = resident("reopen-tab", _tui_record("stored-reopen", _WSSocket(last_frame_ago=7200)))
    server._reap_idle_sessions()
    assert _held() == [] and record.get("_lease_idle_released") == "reopen-tab"

    assert server._ensure_active_session_slot("reopen-tab", record) is None
    assert _held() == ["stored-reopen"] and record.get("_lease_idle_released") is None


def test_ws_transport_clock_starts_at_connection_and_advances_on_frames(monkeypatch):
    """handle_ws stamps the clock on every received frame: drive the real read loop with one
    gateway.ping and show the frozen-at-construction clock moving."""
    import asyncio

    from tui_gateway import ws as ws_mod

    captured: dict = {}
    orig_init = ws_mod.WSTransport.__init__

    def _frozen_init(self, *a, **k):
        orig_init(self, *a, **k)
        self.last_client_frame_at = 0.0  # as if the connection opened in the epoch

    monkeypatch.setattr(ws_mod.WSTransport, "__init__", _frozen_init)
    monkeypatch.setattr(server, "resolve_skin", dict)
    monkeypatch.setattr(server, "_ensure_skin_watcher", lambda: None)
    monkeypatch.setattr(server, "register_live_transport", lambda t: captured.setdefault("transport", t))
    monkeypatch.setattr(server, "_start_backend_heartbeat_refresher", lambda: None)
    monkeypatch.setattr(server, "_schedule_startup_orphan_sweep", lambda: None, raising=False)
    monkeypatch.setattr(server, "_WS_ORPHAN_REAP_GRACE_S", 0)

    frames_in = iter([json.dumps({"jsonrpc": "2.0", "id": 1, "method": "gateway.ping"})])

    class FakeWS:
        async def accept(self):
            pass

        async def send_text(self, line):
            pass

        async def receive_text(self):
            frame = next(frames_in, None)
            if frame is None:
                raise ws_mod._WebSocketDisconnect()
            return frame

        async def close(self):
            pass

    asyncio.run(ws_mod.handle_ws(FakeWS()))
    assert captured["transport"].last_client_frame_at > 0.0
