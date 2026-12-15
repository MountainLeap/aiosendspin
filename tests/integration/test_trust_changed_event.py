"""End-to-end tests for ClientTrustChangedEvent."""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from dataclasses import replace

import pytest
from aiohttp import web
from aiohttp.test_utils import TestServer

from aiosendspin.client.models import PairingSupport
from aiosendspin.models.types import PairingCodeFormat, PairMethod, Roles
from aiosendspin.noise import PairingAttempt
from aiosendspin.noise.keys import Identity, generate_psk, psk_id_for
from aiosendspin.noise.pairing import InvalidPairingCodeError
from aiosendspin.noise.trust_store import (
    ClientPairingRecord,
    InMemoryClientPairingStore,
    InMemoryServerPairingStore,
    PairingPsk,
    ServerPairingRecord,
    StagedPairingPsk,
)
from aiosendspin.server import ClientTrustChangedEvent, SendspinEvent
from aiosendspin.server.server import SendspinServer
from tests.conftest import make_sdk_client


def _make_server(store: InMemoryServerPairingStore) -> SendspinServer:
    return SendspinServer(
        loop=asyncio.get_running_loop(),
        identity=Identity.generate(),
        server_name="test-server",
        pairing_store=store,
        allow_noncompliant_clients=True,
    )


@asynccontextmanager
async def _serve(server: SendspinServer) -> AsyncIterator[str]:
    app = web.Application()
    app.router.add_get(SendspinServer.API_PATH, server.on_client_connect)
    test_server = TestServer(app)
    await test_server.start_server()
    try:
        yield f"ws://127.0.0.1:{test_server.port}{SendspinServer.API_PATH}"
    finally:
        await test_server.close()
        await server.close()


def _record_trust_events(server: SendspinServer) -> list[ClientTrustChangedEvent]:
    events: list[ClientTrustChangedEvent] = []

    def _on_event(_server: SendspinServer, event: SendspinEvent) -> None:
        if isinstance(event, ClientTrustChangedEvent):
            events.append(event)

    server.add_event_listener(_on_event)
    return events


async def _unpaired_enabled_store() -> InMemoryClientPairingStore:
    store = InMemoryClientPairingStore()
    config = await store.get_pairing_config()
    await store.store_pairing_config(replace(config, unpaired_access_enabled=True))
    return store


async def _await_connected(server: SendspinServer, client_id: str) -> None:
    async with asyncio.timeout(5):
        while True:
            client = server.get_client(client_id)
            if client is not None and client.is_connected and client.connection is not None:
                return
            await asyncio.sleep(0.01)


async def test_approve_and_revoke_emit_when_state_changes() -> None:
    """Approving and revoking unpaired access each emit once with the resulting state."""
    server = _make_server(InMemoryServerPairingStore())
    events = _record_trust_events(server)

    await server.approve_unpaired("c")
    assert events == [ClientTrustChangedEvent("c", paired=False, unpaired_approved=True)]

    await server.revoke_unpaired("c")
    assert events[1:] == [ClientTrustChangedEvent("c", paired=False, unpaired_approved=False)]
    assert len(events) == 2


async def test_unchanged_approve_and_revoke_emit_nothing() -> None:
    """Repeating an approval, or revoking one that is not there, changes nothing."""
    server = _make_server(InMemoryServerPairingStore())
    await server.approve_unpaired("c")
    events = _record_trust_events(server)

    await server.approve_unpaired("c")
    await server.revoke_unpaired("other")

    assert events == []


async def test_changing_approved_roles_keeps_the_trust_state() -> None:
    """Replacing the approved roles leaves paired and unpaired_approved as they were."""
    server = _make_server(InMemoryServerPairingStore())
    await server.approve_unpaired("c")
    events = _record_trust_events(server)

    await server.approve_unpaired("c", approved_roles={"source"})

    assert events == []


async def test_unpair_emits_once_with_paired_false() -> None:
    """Unpairing a paired client emits once; the client's later close adds nothing."""
    server_store = InMemoryServerPairingStore()
    server = _make_server(server_store)
    identity = Identity.generate()
    client_store = InMemoryClientPairingStore()
    psk = generate_psk()
    await server_store.store_record(
        ServerPairingRecord(
            psk_id=psk_id_for(psk), psk=psk, client_id=identity.peer_id, pair_methods=[]
        )
    )
    await client_store.store_record(
        ClientPairingRecord(psk_id=psk_id_for(psk), psk=psk, server_id=server.id)
    )
    events = _record_trust_events(server)

    async with _serve(server) as url:
        client = make_sdk_client(
            identity=identity,
            pairing_store=client_store,
            client_name="c",
            roles=[Roles.CONTROLLER],
        )
        try:
            await client.connect(url)
            await _await_connected(server, identity.peer_id)

            await server.unpair(identity.peer_id)
            await asyncio.sleep(0.1)

            assert events == [
                ClientTrustChangedEvent(identity.peer_id, paired=False, unpaired_approved=False)
            ]
        finally:
            await client.disconnect()


async def test_unpair_of_an_unpaired_client_emits_nothing() -> None:
    """A client that holds no pairing record has no trust to lose."""
    server_store = InMemoryServerPairingStore()
    server = _make_server(server_store)
    identity = Identity.generate()
    events = _record_trust_events(server)

    async with _serve(server) as url:
        client = make_sdk_client(
            identity=identity,
            pairing_store=await _unpaired_enabled_store(),
            client_name="c",
            roles=[Roles.CONTROLLER],
        )
        try:
            await client.connect(url)
            await _await_connected(server, identity.peer_id)

            await server.unpair(identity.peer_id)

            assert events == []
        finally:
            await client.disconnect()


async def test_successful_pairing_emits_once_with_paired_true() -> None:
    """A completed pairing emits once, and the approval it supersedes is reported gone."""
    server_store = InMemoryServerPairingStore()
    server = _make_server(server_store)
    identity = Identity.generate()
    client_store = InMemoryClientPairingStore()
    pairing = generate_psk()
    await client_store.set_pairing_psk(PairingPsk(psk_id=psk_id_for(pairing), psk=pairing))
    await server_store.stage_pairing_psk(
        identity.peer_id, StagedPairingPsk(psk_id=psk_id_for(pairing), psk=pairing)
    )
    await server.approve_unpaired(identity.peer_id)
    events = _record_trust_events(server)

    async with _serve(server) as url:
        client = make_sdk_client(
            identity=identity,
            pairing_store=client_store,
            client_name="c",
            roles=[Roles.CONTROLLER],
        )
        try:
            await client.connect(url)
            async with asyncio.timeout(5):
                while not events:  # noqa: ASYNC110
                    await asyncio.sleep(0.01)
            await asyncio.sleep(0.1)

            assert events == [
                ClientTrustChangedEvent(identity.peer_id, paired=True, unpaired_approved=False)
            ]
        finally:
            await client.disconnect()


async def test_failed_pairing_emits_nothing() -> None:
    """An attempt that ends on invalid operator input leaves trust, and so events, alone."""
    server = _make_server(InMemoryServerPairingStore())
    identity = Identity.generate()
    events = _record_trust_events(server)

    async def display(pairing_code: str | None, **_kwargs: object) -> None:
        pass

    async def typo() -> str:
        return "12x456"

    async with _serve(server) as url:
        client = make_sdk_client(
            identity=identity,
            pairing_store=InMemoryClientPairingStore(),
            client_name="c",
            roles=[Roles.CONTROLLER],
            pairing_support=PairingSupport(pairing_code_display=display),
        )
        try:
            await client.connect(url)
            await _await_connected(server, identity.peer_id)

            with pytest.raises(InvalidPairingCodeError):
                await server.initiate_pairing(
                    identity.peer_id,
                    PairingAttempt(
                        method=PairMethod.DYNAMIC_PAIRING_CODE,
                        pairing_code_provider=typo,
                        pairing_format=PairingCodeFormat.DIGITS,
                    ),
                )

            assert events == []
        finally:
            await client.disconnect()


def test_pairing_attempt_is_exported_with_its_error_types() -> None:
    """A caller of initiate_pairing finds the attempt and the errors it raises in one package."""
    from aiosendspin import noise  # noqa: PLC0415

    for name in (
        "PairingAttempt",
        "PairingCodeProvider",
        "PairingAbortError",
        "PairingTimeoutError",
    ):
        assert name in noise.__all__
        assert hasattr(noise, name)
