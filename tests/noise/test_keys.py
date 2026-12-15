"""Tests for :mod:`aiosendspin.noise.keys`."""

import json
import logging
import os
import stat
import sys
import threading
from pathlib import Path

import pytest

from aiosendspin.noise import keys as keys_module
from aiosendspin.noise.keys import (
    PEER_ID_SIZE,
    PSK_SIZE,
    Identity,
    b64url_decode,
    b64url_encode,
    generate_psk,
    psk_id_for,
)


def test_generate_psk_size_and_uniqueness() -> None:
    """generate_psk returns 32 bytes from a CSPRNG (no collisions)."""
    a = generate_psk()
    b = generate_psk()
    assert len(a) == PSK_SIZE
    assert a != b


def test_psk_id_rejects_wrong_size() -> None:
    """psk_id_for raises on non-32-byte input."""
    with pytest.raises(ValueError, match="PSK must be 32 bytes"):
        psk_id_for(b"\x00" * 16)


def test_psk_id_is_43_chars_no_padding() -> None:
    """psk_id is base64url SHA-256 — 43 chars, no '=' padding."""
    pid = psk_id_for(b"\x00" * PSK_SIZE)
    assert len(pid) == PEER_ID_SIZE
    assert "=" not in pid


def test_b64url_roundtrip() -> None:
    """b64url_encode / b64url_decode invert each other on arbitrary bytes."""
    original = b"\xde\xad\xbe\xef" * 8
    assert b64url_decode(b64url_encode(original)) == original


def test_b64url_decode_tolerates_missing_padding() -> None:
    """b64url_decode accepts unpadded input (the format we always emit)."""
    assert b64url_decode("Zm9vYg") == b"foob"
    assert b64url_decode("Zm9vYmE") == b"fooba"


def test_b64url_uses_url_safe_alphabet() -> None:
    """b64url_encode uses '-' and '_' rather than '+' and '/'."""
    data = bytes([0xFB, 0xFF, 0xBF])
    enc = b64url_encode(data)
    assert "+" not in enc
    assert "/" not in enc


def test_identity_generate_shapes() -> None:
    """Identity.generate returns 32-byte keys and a 43-char peer_id."""
    identity = Identity.generate()
    assert len(identity.private_bytes) == 32
    assert len(identity.public_bytes) == 32
    assert len(identity.peer_id) == PEER_ID_SIZE


def test_identity_from_private_bytes_roundtrip() -> None:
    """Identity.from_private_bytes reproduces the original public key."""
    original = Identity.generate()
    rehydrated = Identity.from_private_bytes(original.private_bytes)
    assert rehydrated.public_bytes == original.public_bytes
    assert rehydrated.peer_id == original.peer_id


def test_identity_from_private_bytes_rejects_wrong_size() -> None:
    """from_private_bytes raises on non-32-byte input."""
    with pytest.raises(ValueError, match="32 bytes"):
        Identity.from_private_bytes(b"\x00" * 16)


def test_identity_private_b64u_roundtrips_through_b64url_decode() -> None:
    """private_b64u serializes the raw private key in base64url."""
    identity = Identity.generate()
    decoded = b64url_decode(identity.private_b64u)
    assert decoded == identity.private_bytes


def test_identity_load_reads_what_load_or_create_wrote(tmp_path: Path) -> None:
    """load_or_create persists the key, and load returns the same identity from the file."""
    path = tmp_path / "identity.json"
    created = Identity.load_or_create(path)

    assert json.loads(path.read_text(encoding="utf-8")) == {"private_key": created.private_b64u}
    assert Identity.load(path) == created


def test_identity_load_reads_the_documented_format(tmp_path: Path) -> None:
    """A file holding a base64url private key under "private_key" loads, extra keys ignored."""
    original = Identity.generate()
    path = tmp_path / "identity.json"
    path.write_text(
        json.dumps({"private_key": original.private_b64u, "note": "x"}), encoding="utf-8"
    )

    assert Identity.load(path).peer_id == original.peer_id


def test_identity_load_missing_file_raises_file_not_found(tmp_path: Path) -> None:
    """Load does not create anything."""
    path = tmp_path / "identity.json"
    with pytest.raises(FileNotFoundError):
        Identity.load(path)
    assert not path.exists()


def test_identity_load_or_create_creates_missing_directories(tmp_path: Path) -> None:
    """The key file's parent directories are created."""
    path = tmp_path / "a" / "b" / "identity.json"
    identity = Identity.load_or_create(path)
    assert Identity.load(path) == identity


@pytest.mark.skipif(sys.platform == "win32", reason="POSIX file modes")
def test_identity_load_or_create_writes_owner_only_file(tmp_path: Path) -> None:
    """The private key is never readable by other users, whatever the umask."""
    path = tmp_path / "identity.json"
    old_umask = os.umask(0)
    try:
        Identity.load_or_create(path)
    finally:
        os.umask(old_umask)

    assert stat.S_IMODE(path.stat().st_mode) == 0o600


@pytest.mark.skipif(sys.platform == "win32", reason="POSIX file modes")
def test_identity_load_warns_when_readable_by_others(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """Loading a key file with group or other permission bits logs a warning."""
    path = tmp_path / "identity.json"
    Identity.load_or_create(path)
    path.chmod(0o640)

    with caplog.at_level(logging.WARNING):
        Identity.load(path)

    assert "accessible to other users" in caplog.text


def test_identity_load_or_create_returns_the_same_identity_again(tmp_path: Path) -> None:
    """A second call loads the stored identity instead of generating another."""
    path = tmp_path / "identity.json"
    first = Identity.load_or_create(path)
    before = path.read_bytes()

    second = Identity.load_or_create(path)

    assert second == first
    assert path.read_bytes() == before


@pytest.mark.parametrize(
    "content",
    [
        b"",
        b"not json",
        b"\xff\xfe",
        b"[]",
        b"{}",
        b'{"private_key": 5}',
        b'{"private_key": ""}',
        b'{"private_key": "AAAA"}',
        b'{"private_key": "' + b"A" * 43 + b'!"}',
        b'{"private_key": "\xc3\xa9' + b"A" * 42 + b'"}',
        b'{"private_key": "' + b"A" * 44 + b'"}',
    ],
)
def test_identity_corrupt_file_raises_and_is_left_untouched(tmp_path: Path, content: bytes) -> None:
    """A file that is not a valid key is never replaced, so the client id cannot change."""
    path = tmp_path / "identity.json"
    path.write_bytes(content)

    with pytest.raises(ValueError, match="identity"):
        Identity.load(path)
    with pytest.raises(ValueError, match="identity"):
        Identity.load_or_create(path)

    assert path.read_bytes() == content
    assert list(tmp_path.iterdir()) == [path]


@pytest.mark.skipif(sys.platform == "win32", reason="POSIX symlinks")
def test_identity_load_or_create_does_not_follow_a_dangling_symlink(tmp_path: Path) -> None:
    """A path that exists, even as a broken link, is not overwritten."""
    path = tmp_path / "identity.json"
    path.symlink_to(tmp_path / "elsewhere.json")

    with pytest.raises(FileNotFoundError):
        Identity.load_or_create(path)

    assert not (tmp_path / "elsewhere.json").exists()


def test_identity_load_or_create_from_two_threads_yields_one_identity(tmp_path: Path) -> None:
    """Racing creators agree on a single stored identity."""
    path = tmp_path / "identity.json"
    barrier = threading.Barrier(2)
    results: list[Identity] = []
    errors: list[BaseException] = []

    def create() -> None:
        try:
            barrier.wait(timeout=5)
            results.append(Identity.load_or_create(path))
        except BaseException as err:  # noqa: BLE001
            errors.append(err)

    threads = [threading.Thread(target=create) for _ in range(2)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=10)

    assert errors == []
    assert len(results) == 2
    assert results[0] == results[1]
    assert Identity.load(path) == results[0]
    assert list(tmp_path.iterdir()) == [path]


def test_identity_load_or_create_adopts_the_identity_that_won_the_race(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A creator that finds the file appeared meanwhile returns that identity, not its own."""
    path = tmp_path / "identity.json"
    real_publish = keys_module._publish_new_file  # noqa: SLF001
    winners: list[Identity] = []

    def racing_publish(source: Path, target: Path) -> None:
        monkeypatch.setattr(keys_module, "_publish_new_file", real_publish)
        winners.append(Identity.load_or_create(path))
        real_publish(source, target)

    monkeypatch.setattr(keys_module, "_publish_new_file", racing_publish)

    identity = Identity.load_or_create(path)

    assert identity == winners[0]
    assert Identity.load(path) == winners[0]
    assert list(tmp_path.iterdir()) == [path]
