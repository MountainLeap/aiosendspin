"""Tests for SendspinServer.close teardown robustness."""

from __future__ import annotations

import asyncio
import socket
from unittest.mock import AsyncMock, MagicMock

import aiohttp
import pytest
from aiohttp import web

from aiosendspin.models.core import ClientHelloPayload
from aiosendspin.models.player import ClientHelloPlayerSupport, SupportedAudioFormat
from aiosendspin.models.types import AudioCodec, PlayerCommand, Roles
from aiosendspin.noise.keys import Identity
from aiosendspin.noise.trust_store import InMemoryServerPairingStore
from aiosendspin.server import SendspinServer


def _make_server() -> SendspinServer:
    loop = asyncio.get_running_loop()
    client_session = MagicMock()
    client_session.closed = True
    client_session.close = AsyncMock()
    return SendspinServer(
        loop=loop,
        identity=Identity.generate(),
        server_name="server",
        client_session=client_session,
        pairing_store=InMemoryServerPairingStore(),
    )


class _DummyConnection:
    async def disconnect(self, *, retry_connection: bool = True) -> None:  # noqa: ARG002
        return

    def send_message(self, message: object) -> None:  # noqa: ARG002
        return

    def send_role_message(self, role: str, message: object) -> None:  # noqa: ARG002
        return

    def send_binary(self, data: bytes, **kwargs: object) -> bool:  # noqa: ARG002
        return True


def _player_hello(client_id: str) -> ClientHelloPayload:
    return ClientHelloPayload(
        client_id=client_id,
        name=client_id,
        version=1,
        supported_roles=[Roles.PLAYER.value],
        player_support=ClientHelloPlayerSupport(
            supported_formats=[
                SupportedAudioFormat(
                    codec=AudioCodec.PCM, channels=2, sample_rate=48000, bit_depth=16
                )
            ],
            buffer_capacity=100_000,
            supported_commands=[PlayerCommand.VOLUME, PlayerCommand.MUTE],
        ),
    )


@pytest.mark.asyncio
async def test_close_skips_unprepared_pending_connection() -> None:
    """A pending connection not past wsock.prepare() is skipped, not closed."""
    server = _make_server()
    conn = MagicMock()
    conn.websocket_connection = MagicMock(spec=web.WebSocketResponse)
    conn.websocket_connection.closed = False
    conn.websocket_connection.prepared = False
    conn.websocket_connection.close = AsyncMock()
    server._pending_connections.add(conn)  # noqa: SLF001

    await server.close()  # must not raise

    conn.websocket_connection.close.assert_not_awaited()


@pytest.mark.asyncio
async def test_close_disarms_registry_timers() -> None:
    """close() cancels reclaim, external-registration, and per-client cleanup timers."""
    server = _make_server()
    server._schedule_reclaim_timeout("a", 100.0)  # noqa: SLF001
    server._schedule_external_registration_timeout("b", 100.0)  # noqa: SLF001

    client = server.get_or_create_client("c")
    client.attach_connection(
        _DummyConnection(),
        client_info=_player_hello("c"),
        negotiated_roles=[Roles.PLAYER.value],
        active_roles=[Roles.PLAYER.value],
    )
    client.mark_connected()
    client.detach_connection(goodbye_reason=None)
    assert client._cleanup_handle is not None  # noqa: SLF001

    await server.close()

    assert not server._reclaim_timeouts  # noqa: SLF001
    assert not server._external_registration_timeouts  # noqa: SLF001
    assert client._cleanup_handle is None  # noqa: SLF001


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


class _FakeAsyncZeroconf:
    """Zeroconf double whose goodbye completes only once `release_goodbye` is set."""

    release_goodbye: asyncio.Event
    goodbye_started: asyncio.Event

    def __init__(self, **_kwargs: object) -> None:
        self.zeroconf = MagicMock()
        self.async_register_service = AsyncMock()
        self.async_unregister_service = AsyncMock(side_effect=self._slow_unregister)
        self.async_close = AsyncMock()

    async def _slow_unregister(self, _info: object) -> asyncio.Future[None]:
        type(self).goodbye_started.set()
        await type(self).release_goodbye.wait()
        done: asyncio.Future[None] = asyncio.get_running_loop().create_future()
        done.set_result(None)
        return done


class _SlowDisconnectConnection(_DummyConnection):
    """Connection whose disconnect() completes only once `release` is set."""

    def __init__(self) -> None:
        self.release = asyncio.Event()

    async def disconnect(self, *, retry_connection: bool = True) -> None:  # noqa: ARG002
        await self.release.wait()


async def _assert_new_connection_is_turned_away(port: int, server: SendspinServer) -> int | None:
    """Try to connect and return the HTTP status of a refusal, or None if the port is closed."""
    url = f"ws://127.0.0.1:{port}{server.API_PATH}"
    async with aiohttp.ClientSession() as session:
        try:
            ws = await session.ws_connect(url)
        except aiohttp.WSServerHandshakeError as err:
            return err.status
        except aiohttp.ClientError:
            return None
        try:
            message = await asyncio.wait_for(ws.receive(), timeout=2.0)
        except TimeoutError:
            pytest.fail("a connection made while the server was closing was accepted")
        assert message.type in {aiohttp.WSMsgType.CLOSE, aiohttp.WSMsgType.CLOSED}
        return None


@pytest.mark.asyncio
async def test_close_turns_away_clients_connecting_during_mdns_goodbye(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A client connecting while close() waits for the mDNS goodbye does not hold close()."""
    _FakeAsyncZeroconf.release_goodbye = asyncio.Event()
    _FakeAsyncZeroconf.goodbye_started = asyncio.Event()
    monkeypatch.setattr("aiosendspin.server.server.AsyncZeroconf", _FakeAsyncZeroconf)
    server = _make_server()
    port = _free_port()
    await server.start_server(
        port=port, host="127.0.0.1", advertise_addresses=["127.0.0.1"], discover_clients=False
    )
    close_task = asyncio.ensure_future(server.close())
    try:
        await asyncio.wait_for(_FakeAsyncZeroconf.goodbye_started.wait(), timeout=5.0)

        await _assert_new_connection_is_turned_away(port, server)
    finally:
        _FakeAsyncZeroconf.release_goodbye.set()
    await asyncio.wait_for(close_task, timeout=5.0)


@pytest.mark.asyncio
async def test_close_rejects_clients_connecting_while_it_disconnects_clients(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A client connecting while close() disconnects the known clients gets HTTP 503."""
    _FakeAsyncZeroconf.release_goodbye = asyncio.Event()
    _FakeAsyncZeroconf.goodbye_started = asyncio.Event()
    _FakeAsyncZeroconf.release_goodbye.set()
    monkeypatch.setattr("aiosendspin.server.server.AsyncZeroconf", _FakeAsyncZeroconf)
    server = _make_server()
    port = _free_port()
    await server.start_server(
        port=port, host="127.0.0.1", advertise_addresses=["127.0.0.1"], discover_clients=False
    )
    connection = _SlowDisconnectConnection()
    client = server.get_or_create_client("known")
    client.attach_connection(
        connection,  # type: ignore[arg-type]
        client_info=_player_hello("known"),
        negotiated_roles=[Roles.PLAYER.value],
        active_roles=[Roles.PLAYER.value],
    )
    close_task = asyncio.ensure_future(server.close())
    try:
        await asyncio.sleep(0.05)
        assert not close_task.done()

        assert await _assert_new_connection_is_turned_away(port, server) == 503
    finally:
        connection.release.set()
    await asyncio.wait_for(close_task, timeout=5.0)
